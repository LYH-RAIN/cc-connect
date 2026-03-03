package qoder

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"os"
	"os/exec"
	"strings"
	"sync"
	"sync/atomic"
	"unicode/utf8"

	"github.com/chenhg5/cc-connect/core"
)

// qoderSession manages multi-turn conversations with the Qoder CLI.
// Each Send() launches a new `qodercli -p --output-format stream-json` process
// with -r for conversation continuity.
type qoderSession struct {
	cmd      string
	workDir  string
	model    string
	mode     string
	extraEnv []string
	events   chan core.Event
	chatID   atomic.Value // stores string — Qoder session ID
	ctx      context.Context
	cancel   context.CancelFunc
	wg       sync.WaitGroup
	alive    atomic.Bool
}

func newQoderSession(ctx context.Context, cmd, workDir, model, mode, resumeID string, extraEnv []string) (*qoderSession, error) {
	sessionCtx, cancel := context.WithCancel(ctx)

	qs := &qoderSession{
		cmd:      cmd,
		workDir:  workDir,
		model:    model,
		mode:     mode,
		extraEnv: extraEnv,
		events:   make(chan core.Event, 64),
		ctx:      sessionCtx,
		cancel:   cancel,
	}
	qs.alive.Store(true)

	if resumeID != "" {
		qs.chatID.Store(resumeID)
	}

	return qs, nil
}

func (qs *qoderSession) Send(prompt string, images []core.ImageAttachment) error {
	if len(images) > 0 {
		slog.Warn("qoderSession: images not yet supported in CLI mode, ignoring")
	}
	if !qs.alive.Load() {
		return fmt.Errorf("session is closed")
	}

	chatID := qs.CurrentSessionID()
	isResume := chatID != ""

	args := []string{
		"--output-format", "stream-json",
	}

	if qs.mode == "yolo" {
		args = append(args, "--yolo")
	}

	if isResume {
		args = append(args, "-r", chatID)
	}

	args = append(args, "-w", qs.workDir)

	// Append the prompt with -p flag
	args = append(args, "-p", prompt)

	slog.Debug("qoderSession: launching", "resume", isResume, "args", args)

	cmd := exec.CommandContext(qs.ctx, qs.cmd, args...)
	cmd.Dir = qs.workDir
	env := os.Environ()
	if len(qs.extraEnv) > 0 {
		env = core.MergeEnv(env, qs.extraEnv)
	}
	cmd.Env = env

	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return fmt.Errorf("qoderSession: stdout pipe: %w", err)
	}

	var stderrBuf bytes.Buffer
	cmd.Stderr = &stderrBuf

	if err := cmd.Start(); err != nil {
		return fmt.Errorf("qoderSession: start: %w", err)
	}

	qs.wg.Add(1)
	go qs.readLoop(cmd, stdout, &stderrBuf)

	return nil
}

func (qs *qoderSession) readLoop(cmd *exec.Cmd, stdout io.ReadCloser, stderrBuf *bytes.Buffer) {
	defer qs.wg.Done()
	defer func() {
		if err := cmd.Wait(); err != nil {
			stderrMsg := strings.TrimSpace(stderrBuf.String())
			if stderrMsg != "" {
				slog.Error("qoderSession: process failed", "error", err, "stderr", stderrMsg)
				qs.events <- core.Event{Type: core.EventError, Error: fmt.Errorf("%s", stderrMsg)}
			}
		}
	}()

	scanner := bufio.NewScanner(stdout)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)

	for scanner.Scan() {
		line := scanner.Text()
		if line == "" {
			continue
		}

		var raw map[string]any
		if err := json.Unmarshal([]byte(line), &raw); err != nil {
			slog.Debug("qoderSession: non-JSON line", "line", line)
			continue
		}

		qs.handleEvent(raw)
	}

	if err := scanner.Err(); err != nil {
		slog.Error("qoderSession: scanner error", "error", err)
		qs.events <- core.Event{Type: core.EventError, Error: fmt.Errorf("read stdout: %w", err)}
	}
}

// Qoder CLI stream-json event types (compatible with multiple naming conventions):
//
//	system / init     — session_id, model
//	assistant / message — role (user/assistant), content, delta
//	tool_use / tool_call — tool invocation
//	tool_result       — tool execution result
//	result            — final turn result
//	error             — error event
func (qs *qoderSession) handleEvent(raw map[string]any) {
	eventType, _ := raw["type"].(string)

	switch eventType {
	case "system", "init":
		qs.handleInit(raw)
	case "message":
		qs.handleMessage(raw)
	case "assistant":
		qs.handleAssistant(raw)
	case "user":
		// User echo — nothing to do
	case "thinking":
		// Thinking events — ignore (internal reasoning)
	case "tool_use":
		qs.handleToolUse(raw)
	case "tool_call":
		qs.handleToolCall(raw)
	case "tool_result":
		qs.handleToolResult(raw)
	case "error":
		qs.handleError(raw)
	case "result":
		qs.handleResult(raw)
	default:
		slog.Debug("qoderSession: unhandled event", "type", eventType)
	}
}

func (qs *qoderSession) handleInit(raw map[string]any) {
	sid, _ := raw["session_id"].(string)
	model, _ := raw["model"].(string)

	if sid != "" {
		qs.chatID.Store(sid)
		slog.Debug("qoderSession: session init", "session_id", sid, "model", model)

		qs.events <- core.Event{
			Type:      core.EventText,
			SessionID: sid,
			Content:   "",
			ToolName:  model,
		}
	}
}

// handleMessage handles Gemini-style message events: {"type":"message","role":"assistant","content":"..."}
func (qs *qoderSession) handleMessage(raw map[string]any) {
	role, _ := raw["role"].(string)
	content, _ := raw["content"].(string)

	if role == "user" {
		return
	}

	// assistant message
	if content != "" {
		qs.events <- core.Event{
			Type:    core.EventText,
			Content: content,
		}
	}
}

// handleAssistant handles Cursor-style assistant events with nested message.content array.
func (qs *qoderSession) handleAssistant(raw map[string]any) {
	msg, ok := raw["message"].(map[string]any)
	if !ok {
		// Fallback: try direct content field
		if content, ok := raw["content"].(string); ok && content != "" {
			qs.events <- core.Event{
				Type:    core.EventText,
				Content: content,
			}
		}
		return
	}
	contentArr, ok := msg["content"].([]any)
	if !ok {
		return
	}
	for _, contentItem := range contentArr {
		item, ok := contentItem.(map[string]any)
		if !ok {
			continue
		}
		contentType, _ := item["type"].(string)
		if contentType == "text" {
			if text, ok := item["text"].(string); ok && text != "" {
				qs.events <- core.Event{
					Type:    core.EventText,
					Content: text,
				}
			}
		}
	}
}

// handleToolUse handles Gemini-style tool_use events.
func (qs *qoderSession) handleToolUse(raw map[string]any) {
	toolName, _ := raw["tool_name"].(string)
	toolID, _ := raw["tool_id"].(string)
	params, _ := raw["parameters"].(map[string]any)

	input := formatToolParams(toolName, params)

	slog.Debug("qoderSession: tool_use", "tool", toolName, "id", toolID)
	qs.events <- core.Event{
		Type:      core.EventToolUse,
		ToolName:  toolName,
		ToolInput: input,
	}
}

// handleToolCall handles Cursor-style tool_call events.
func (qs *qoderSession) handleToolCall(raw map[string]any) {
	subtype, _ := raw["subtype"].(string)
	tc, _ := raw["tool_call"].(map[string]any)
	if tc == nil {
		return
	}

	if subtype == "started" || subtype == "" {
		name, input := extractToolCallInfo(tc)
		if name != "" {
			qs.events <- core.Event{
				Type:      core.EventToolUse,
				ToolName:  name,
				ToolInput: input,
			}
		}
	}
	if subtype == "completed" {
		name, _ := extractToolCallInfo(tc)
		slog.Debug("qoderSession: tool completed", "tool", name)
	}
}

func (qs *qoderSession) handleToolResult(raw map[string]any) {
	toolID, _ := raw["tool_id"].(string)
	status, _ := raw["status"].(string)
	output, _ := raw["output"].(string)

	slog.Debug("qoderSession: tool_result", "tool_id", toolID, "status", status)

	if status == "error" {
		errObj, _ := raw["error"].(map[string]any)
		if errObj != nil {
			errMsg, _ := errObj["message"].(string)
			if errMsg != "" {
				output = "Error: " + errMsg
			}
		}
	}

	if output != "" {
		qs.events <- core.Event{
			Type:     core.EventToolResult,
			ToolName: toolID,
			Content:  truncate(output, 500),
		}
	}
}

func (qs *qoderSession) handleError(raw map[string]any) {
	severity, _ := raw["severity"].(string)
	message, _ := raw["message"].(string)

	if message != "" {
		slog.Warn("qoderSession: error event", "severity", severity, "message", message)
		qs.events <- core.Event{
			Type:  core.EventError,
			Error: fmt.Errorf("[%s] %s", severity, message),
		}
	}
}

func (qs *qoderSession) handleResult(raw map[string]any) {
	var content string
	if result, ok := raw["result"].(string); ok {
		content = result
	} else if msg, ok := raw["message"].(map[string]any); ok {
		if contentArr, ok := msg["content"].([]any); ok {
			var parts []string
			for _, itemAny := range contentArr {
				if item, ok := itemAny.(map[string]any); ok {
					if t, _ := item["type"].(string); t == "text" {
						if text, ok := item["text"].(string); ok && text != "" {
							parts = append(parts, text)
						}
					}
				}
			}
			content = strings.Join(parts, "\n")
		}
	}
	// Check for error in result
	status, _ := raw["status"].(string)
	if status == "error" {
		errObj, _ := raw["error"].(map[string]any)
		if errObj != nil {
			if errMsg, ok := errObj["message"].(string); ok && errMsg != "" {
				content = errMsg
			}
		}
	}

	if sid, ok := raw["session_id"].(string); ok && sid != "" {
		qs.chatID.Store(sid)
	}

	sid := qs.CurrentSessionID()

	if status == "error" && content != "" {
		qs.events <- core.Event{
			Type:      core.EventResult,
			Content:   content,
			SessionID: sid,
			Done:      true,
			Error:     fmt.Errorf("%s", content),
		}
	} else {
		qs.events <- core.Event{
			Type:      core.EventResult,
			Content:   content,
			SessionID: sid,
			Done:      true,
		}
	}
}

// RespondPermission is a no-op — Qoder CLI permissions are handled via --yolo flag.
func (qs *qoderSession) RespondPermission(_ string, _ core.PermissionResult) error {
	return nil
}

func (qs *qoderSession) Events() <-chan core.Event {
	return qs.events
}

func (qs *qoderSession) CurrentSessionID() string {
	v, _ := qs.chatID.Load().(string)
	return v
}

func (qs *qoderSession) Alive() bool {
	return qs.alive.Load()
}

func (qs *qoderSession) Close() error {
	qs.alive.Store(false)
	qs.cancel()
	qs.wg.Wait()
	close(qs.events)
	return nil
}

// ── Helper functions ────────────────────────────────────────────

// formatToolParams extracts a human-readable summary from tool parameters (Gemini-style).
func formatToolParams(toolName string, params map[string]any) string {
	if params == nil {
		return ""
	}

	switch toolName {
	case "Bash", "shell", "run_shell_command":
		if cmd, ok := params["command"].(string); ok {
			return truncate(cmd, 200)
		}
	case "Read", "read_file":
		if p, ok := params["file_path"].(string); ok {
			return p
		}
		if p, ok := params["path"].(string); ok {
			return p
		}
	case "Write", "write_file", "Edit", "replace":
		if p, ok := params["file_path"].(string); ok {
			return p
		}
		if p, ok := params["path"].(string); ok {
			return p
		}
	case "Grep":
		if q, ok := params["pattern"].(string); ok {
			return truncate(q, 200)
		}
		if q, ok := params["query"].(string); ok {
			return truncate(q, 200)
		}
	case "Glob", "LS":
		if p, ok := params["pattern"].(string); ok {
			return truncate(p, 200)
		}
		if p, ok := params["path"].(string); ok {
			return p
		}
	case "WebFetch", "web_fetch":
		if u, ok := params["url"].(string); ok {
			return truncate(u, 200)
		}
	}

	b, _ := json.Marshal(params)
	return truncate(string(b), 200)
}

// extractToolCallInfo parses tool_call info from Cursor-style nested structure.
func extractToolCallInfo(tc map[string]any) (name string, input string) {
	toolTypes := []struct {
		key      string
		toolName string
	}{
		{"shellToolCall", "Bash"},
		{"readToolCall", "Read"},
		{"editToolCall", "Edit"},
		{"writeToolCall", "Write"},
		{"listToolCall", "List"},
		{"searchToolCall", "Search"},
		{"grepToolCall", "Grep"},
		{"globToolCall", "Glob"},
	}

	for _, tt := range toolTypes {
		if call, ok := tc[tt.key].(map[string]any); ok {
			name = tt.toolName
			input = extractToolCallInput(name, call)
			return
		}
	}

	// Try tool_name / name field directly
	if n, ok := tc["tool_name"].(string); ok && n != "" {
		name = n
		if params, ok := tc["parameters"].(map[string]any); ok {
			input = formatToolParams(name, params)
		}
		return
	}
	if n, ok := tc["name"].(string); ok && n != "" {
		name = n
		if params, ok := tc["args"].(map[string]any); ok {
			input = formatToolParams(name, params)
		}
		return
	}

	// Generic: try "description" field
	if desc, ok := tc["description"].(string); ok && desc != "" {
		return "Tool", truncate(desc, 200)
	}

	return "", ""
}

func extractToolCallInput(toolName string, call map[string]any) string {
	args, _ := call["args"].(map[string]any)
	if args == nil {
		if desc, ok := call["description"].(string); ok {
			return truncate(desc, 200)
		}
		return ""
	}

	switch toolName {
	case "Bash":
		if cmd, ok := args["command"].(string); ok {
			return truncate(cmd, 200)
		}
	case "Read":
		if p, ok := args["path"].(string); ok {
			return p
		}
	case "Edit", "Write":
		if p, ok := args["path"].(string); ok {
			return p
		}
		if p, ok := args["filePath"].(string); ok {
			return p
		}
	case "Grep":
		if p, ok := args["pattern"].(string); ok {
			return p
		}
	case "Glob":
		if p, ok := args["pattern"].(string); ok {
			return p
		}
	}

	if desc, ok := call["description"].(string); ok && desc != "" {
		return truncate(desc, 200)
	}

	b, _ := json.Marshal(args)
	return truncate(string(b), 200)
}

func truncate(s string, maxRunes int) string {
	if utf8.RuneCountInString(s) <= maxRunes {
		return s
	}
	return string([]rune(s)[:maxRunes]) + "..."
}
