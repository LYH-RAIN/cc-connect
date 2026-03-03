package qoder_test

import (
	"context"
	"fmt"
	"testing"
	"time"

	"github.com/chenhg5/cc-connect/agent/qoder"

)

func TestQoderEndToEnd(t *testing.T) {
	opts := map[string]any{
		"work_dir": ".",
		"mode":     "yolo",
	}

	agent, err := qoder.New(opts)
	if err != nil {
		t.Fatalf("Failed to create qoder agent: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	sess, err := agent.StartSession(ctx, "")
	if err != nil {
		t.Fatalf("Failed to start session: %v", err)
	}

	// Wait for the session to finish in a goroutine
	done := make(chan struct{})
	go func() {
		defer close(done)
		for event := range sess.Events() {
			fmt.Printf("EVENT: %s | Content: %s | Tool: %s\n", event.Type, event.Content, event.ToolName)
			if event.Done {
				fmt.Println("SESSION DONE")
				break
			}
		}
	}()

	fmt.Println("Sending prompt to Qoder...")
	err = sess.Send("你好，这是一个自动测试，请回复“我是一个 cc-connect 集成测试代理”。无需做其他任何操作。", nil)
	if err != nil {
		t.Fatalf("Send failed: %v", err)
	}

	<-done
}
