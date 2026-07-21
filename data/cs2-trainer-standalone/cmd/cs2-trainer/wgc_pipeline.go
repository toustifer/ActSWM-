package main

import (
	"bufio"
	"fmt"
	"os"
	"os/exec"
	"strconv"
	"strings"
	"time"
)

// startWgcPipeline launches WgcCapture.exe and pipes its stdout to ffmpeg.
// WGC captures the window content directly (GPU compositor), no desktop coordinates needed.
func startWgcPipeline(wgcPath, ffmpegPath, windowTitle string, framerate int, outputPath string, durationSec float64) (*exec.Cmd, *exec.Cmd, error) {
	// Use OS pipe for WGC stdout -> ffmpeg stdin (bypasses Go io.Pipe)
	osPipeR, osPipeW, err := os.Pipe()
	if err != nil {
		return nil, nil, fmt.Errorf("os.Pipe: %w", err)
	}

	// Start WgcCapture
	wgcCmd := exec.Command(wgcPath, windowTitle, strconv.Itoa(framerate))
	wgcCmd.Stdout = osPipeW
	wgcStderr, err := wgcCmd.StderrPipe()
	if err != nil {
		osPipeR.Close()
		osPipeW.Close()
		return nil, nil, fmt.Errorf("WGC stderr pipe: %w", err)
	}

	if err := wgcCmd.Start(); err != nil {
		osPipeR.Close()
		osPipeW.Close()
		return nil, nil, fmt.Errorf("WGC start: %w", err)
	}

	// Close our write end so only WgcCapture has it
	osPipeW.Close()

	// Read stderr for SIZE + READY before starting ffmpeg
	type dims struct{ w, h int }
	dimsCh := make(chan dims, 1)

	go func() {
		scanner := bufio.NewScanner(wgcStderr)
		var gotSize bool
		for scanner.Scan() {
			line := scanner.Text()
			if !gotSize && strings.HasPrefix(line, "SIZE:") {
				var w, h int
				if _, err := fmt.Sscanf(line, "SIZE:%dx%d", &w, &h); err == nil && w > 0 && h > 0 {
					dimsCh <- dims{w, h}
					gotSize = true
				}
			}
			if strings.HasPrefix(line, "FRAMES:") || strings.HasPrefix(line, "READY") {
				fmt.Printf("  [wgc] %s\n", line)
				continue
			}
			if strings.HasPrefix(line, "FRAME_ERR:") || strings.HasPrefix(line, "ERROR:") {
				fmt.Printf("  [wgc] %s\n", line)
			}
		}
		close(dimsCh)
	}()

	// Wait for SIZE
	var d dims
	select {
	case d = <-dimsCh:
		if d.w == 0 {
			osPipeR.Close()
			wgcCmd.Process.Kill()
			return nil, nil, fmt.Errorf("WGC did not report valid SIZE")
		}
	case <-time.After(30 * time.Second):
		osPipeR.Close()
		wgcCmd.Process.Kill()
		return nil, nil, fmt.Errorf("WGC SIZE timeout")
	}

	if d.h%2 != 0 { d.h-- }
	if d.w%2 != 0 { d.w-- }
	fmt.Printf("  [wgc] Window %dx%d, starting ffmpeg...\n", d.w, d.h)

	// Start ffmpeg with OS pipe as stdin
	// Crop window chrome: title bar (~30px) + 1-2px borders
	cropW := d.w - 2
	cropH := d.h - 32
	if cropW%2 != 0 { cropW-- }
	if cropH%2 != 0 { cropH-- }
	ffmpegArgs := []string{
		"-f", "rawvideo",
		"-pix_fmt", "bgra",
		"-s", fmt.Sprintf("%dx%d", d.w, d.h),
		"-use_wallclock_as_timestamps", "1",
		"-r", strconv.Itoa(framerate),
		"-i", "pipe:0",
		"-vf", fmt.Sprintf("crop=%d:%d:1:30,trim=start=3.5,setpts=PTS-STARTPTS", cropW, cropH),
		"-t", strconv.FormatFloat(durationSec, 'f', 1, 64),
		"-c:v", "libx264",
		"-preset", "ultrafast",
		"-crf", "18",
		"-pix_fmt", "yuv420p",
		"-y",
		outputPath,
	}
	ffmpegCmd := exec.Command(ffmpegPath, ffmpegArgs...)
	ffmpegCmd.Stdin = osPipeR
	ffmpegCmd.Stdout = os.Stdout
	ffmpegCmd.Stderr = os.Stderr

	if err := ffmpegCmd.Start(); err != nil {
		osPipeR.Close()
		wgcCmd.Process.Kill()
		return nil, nil, fmt.Errorf("ffmpeg start: %w", err)
	}

	// Close our read end so only ffmpeg has it
	osPipeR.Close()

	return wgcCmd, ffmpegCmd, nil
}

// stopWgcPipeline stops WGC capture and waits for ffmpeg to finish.
// Safe to call multiple times (idempotent via ProcessState check).
func stopWgcPipeline(wgcCmd, ffmpegCmd *exec.Cmd) {
	if wgcCmd != nil && wgcCmd.Process != nil && wgcCmd.ProcessState == nil {
		fmt.Println("  [wgc] Stopping WGC capture...")
		wgcCmd.Process.Kill()
		wgcCmd.Wait()
	}

	if ffmpegCmd != nil && ffmpegCmd.Process != nil && ffmpegCmd.ProcessState == nil {
		fmt.Println("  [wgc] Waiting for ffmpeg to finish...")
		done := make(chan struct{})
		go func() { ffmpegCmd.Wait(); close(done) }()
		select {
		case <-done:
			fmt.Println("  [wgc] Capture complete")
		case <-time.After(30 * time.Second):
			fmt.Println("  [wgc] Timeout, force killing ffmpeg...")
			ffmpegCmd.Process.Kill()
			<-done
		}
	}
}
