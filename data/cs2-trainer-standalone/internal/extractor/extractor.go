package extractor

import (
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
)

// Config holds extractor configuration
type Config struct {
	FFmpegPath  string
	InputDir    string  // Directory containing raw frames (TGA/PNG)
	OutputDir   string  // Directory to output processed frames
	Width       int
	Height      int
	Quality     int     // JPEG quality (1-100)
}

// Extractor handles frame extraction and processing
type Extractor struct {
	config Config
}

// NewExtractor creates a new frame extractor
func NewExtractor(cfg Config) *Extractor {
	return &Extractor{config: cfg}
}

// ProcessFrames converts raw frames to optimized format
func (e *Extractor) ProcessFrames() (int, error) {
	// Create output directory
	if err := os.MkdirAll(e.config.OutputDir, 0755); err != nil {
		return 0, fmt.Errorf("failed to create output dir: %w", err)
	}

	// Find all frame files
	frames, err := e.findFrameFiles()
	if err != nil {
		return 0, err
	}

	if len(frames) == 0 {
		return 0, fmt.Errorf("no frame files found in %s", e.config.InputDir)
	}

	fmt.Printf("Found %d frames to process\n", len(frames))

	// Process each frame
	processed := 0
	for i, frame := range frames {
		outFile := filepath.Join(e.config.OutputDir, fmt.Sprintf("frame_%06d.jpg", i+1))

		if err := e.convertFrame(frame, outFile); err != nil {
			fmt.Printf("Warning: failed to convert %s: %v\n", frame, err)
			continue
		}
		processed++

		if processed%100 == 0 {
			fmt.Printf("Processed %d/%d frames\n", processed, len(frames))
		}
	}

	return processed, nil
}

// ProcessFramesWithFFmpeg uses FFmpeg to batch process frames (faster)
func (e *Extractor) ProcessFramesWithFFmpeg() (int, error) {
	if err := os.MkdirAll(e.config.OutputDir, 0755); err != nil {
		return 0, fmt.Errorf("failed to create output dir: %w", err)
	}

	// Find input pattern
	pattern, err := e.detectInputPattern()
	if err != nil {
		return 0, err
	}

	outPattern := filepath.Join(e.config.OutputDir, "frame_%06d.jpg")

	args := []string{
		"-y",
		"-i", pattern,
		"-vf", fmt.Sprintf("scale=%d:%d", e.config.Width, e.config.Height),
		"-q:v", strconv.Itoa(100 - e.config.Quality), // FFmpeg uses inverse quality
		outPattern,
	}

	cmd := exec.Command(e.config.FFmpegPath, args...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr

	if err := cmd.Run(); err != nil {
		return 0, fmt.Errorf("ffmpeg failed: %w", err)
	}

	// Count output files
	files, _ := filepath.Glob(filepath.Join(e.config.OutputDir, "frame_*.jpg"))
	return len(files), nil
}

// findFrameFiles finds all frame files in the input directory
func (e *Extractor) findFrameFiles() ([]string, error) {
	var frames []string

	entries, err := os.ReadDir(e.config.InputDir)
	if err != nil {
		return nil, err
	}

	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}

		ext := strings.ToLower(filepath.Ext(entry.Name()))
		if ext == ".tga" || ext == ".png" || ext == ".jpg" || ext == ".bmp" {
			frames = append(frames, filepath.Join(e.config.InputDir, entry.Name()))
		}
	}

	// Sort frames by name
	sort.Strings(frames)
	return frames, nil
}

// detectInputPattern detects the input file pattern for FFmpeg
func (e *Extractor) detectInputPattern() (string, error) {
	entries, err := os.ReadDir(e.config.InputDir)
	if err != nil {
		return "", err
	}

	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}

		name := entry.Name()
		ext := strings.ToLower(filepath.Ext(name))

		if ext == ".tga" {
			// Try common patterns
			if strings.Contains(name, "%") {
				return filepath.Join(e.config.InputDir, name), nil
			}
			// Assume sequential naming
			return filepath.Join(e.config.InputDir, "*.tga"), nil
		}

		if ext == ".png" {
			return filepath.Join(e.config.InputDir, "*.png"), nil
		}
	}

	return "", fmt.Errorf("could not detect input pattern")
}

// convertFrame converts a single frame using FFmpeg
func (e *Extractor) convertFrame(input, output string) error {
	args := []string{
		"-y",
		"-i", input,
		"-vf", fmt.Sprintf("scale=%d:%d", e.config.Width, e.config.Height),
		"-q:v", strconv.Itoa((100 - e.config.Quality) / 5), // Convert to FFmpeg quality scale
		output,
	}

	cmd := exec.Command(e.config.FFmpegPath, args...)
	return cmd.Run()
}

// ExtractFromVideo extracts JPEG frames from a video file using FFmpeg.
// Frames are written as frame_000001.jpg, frame_000002.jpg, ... in framesDir.
// Returns the number of frames extracted.
func ExtractFromVideo(ffmpegPath, videoPath, framesDir string, width, height int) (int, error) {
	if err := os.MkdirAll(framesDir, 0755); err != nil {
		return 0, fmt.Errorf("failed to create frames dir: %w", err)
	}

	outPattern := filepath.Join(framesDir, "frame_%06d.jpg")

	args := []string{
		"-i", videoPath,
		"-q:v", "2",
		"-vf", fmt.Sprintf("scale=%d:%d", width, height),
		outPattern,
		"-y",
	}

	cmd := exec.Command(ffmpegPath, args...)
	cmd.Stderr = os.Stderr

	if err := cmd.Run(); err != nil {
		return 0, fmt.Errorf("ffmpeg frame extraction failed: %w", err)
	}

	files, _ := filepath.Glob(filepath.Join(framesDir, "frame_*.jpg"))
	return len(files), nil
}


// CleanupRawFrames removes the raw frame files
func (e *Extractor) CleanupRawFrames() error {
	frames, err := e.findFrameFiles()
	if err != nil {
		return err
	}

	for _, frame := range frames {
		os.Remove(frame)
	}

	return nil
}

// GetFrameCount returns the number of processed frames
func (e *Extractor) GetFrameCount() (int, error) {
	files, err := filepath.Glob(filepath.Join(e.config.OutputDir, "frame_*.jpg"))
	if err != nil {
		return 0, err
	}
	return len(files), nil
}
