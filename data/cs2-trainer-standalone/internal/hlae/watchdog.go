package hlae

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"sync"
	"time"
)

// WatchdogConfig holds watchdog configuration
type WatchdogConfig struct {
	// FramesDir is the directory where HLAE outputs frames
	FramesDir string

	// CheckInterval is how often to check for new frames
	CheckInterval time.Duration

	// StuckThreshold is the number of consecutive checks with no new frames
	// before considering CS2 as stuck
	StuckThreshold int

	// StartupGrace is the grace period after launch before monitoring starts
	// (CS2 needs time to load the demo)
	StartupGrace time.Duration
}

// DefaultWatchdogConfig returns the default watchdog configuration
func DefaultWatchdogConfig(framesDir string) WatchdogConfig {
	return WatchdogConfig{
		FramesDir:      framesDir,
		CheckInterval:  5 * time.Second,
		StuckThreshold: 3,           // 3 checks = 15 seconds with no new frames
		StartupGrace:   90 * time.Second, // Wait 90s for CS2 to load
	}
}

// WatchdogStatus represents the current state of the watchdog
type WatchdogStatus struct {
	IsStuck       bool
	FrameCount    int
	LastFrameTime time.Time
	StuckCount    int
	Message       string
}

// Watchdog monitors CS2/HLAE recording progress
type Watchdog struct {
	config WatchdogConfig
	ctrl   *Controller

	mu            sync.RWMutex
	status        WatchdogStatus
	onStuck       func() // callback when stuck detected
	lastProgress  int64  // total bytes of media files
}

// NewWatchdog creates a new watchdog instance
func NewWatchdog(cfg WatchdogConfig, ctrl *Controller) *Watchdog {
	return &Watchdog{
		config: cfg,
		ctrl:   ctrl,
		status: WatchdogStatus{
			Message: "initialized",
		},
	}
}

// OnStuck sets a callback to be called when CS2 is detected as stuck
func (w *Watchdog) OnStuck(fn func()) {
	w.onStuck = fn
}

// Status returns the current watchdog status (thread-safe)
func (w *Watchdog) Status() WatchdogStatus {
	w.mu.RLock()
	defer w.mu.RUnlock()
	return w.status
}

// Run starts the watchdog monitoring loop. It blocks until:
// - ctx is cancelled
// - CS2 exits normally
// - CS2 is detected as stuck (returns ErrStuck)
func (w *Watchdog) Run(ctx context.Context) error {
	w.updateStatus(func(s *WatchdogStatus) {
		s.Message = "waiting for startup grace period"
	})

	fmt.Printf("  [watchdog] Started, grace period: %v\n", w.config.StartupGrace)

	// Wait for startup grace period
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-time.After(w.config.StartupGrace):
	}

	// Check if CS2 is still running after grace period
	if !w.ctrl.IsCS2Running() {
		w.updateStatus(func(s *WatchdogStatus) {
			s.Message = "CS2 exited during grace period"
		})
		fmt.Println("  [watchdog] CS2 exited during grace period")
		return nil
	}

	w.updateStatus(func(s *WatchdogStatus) {
		s.Message = "monitoring frames"
	})

	fmt.Printf("  [watchdog] Monitoring frames in: %s\n", w.config.FramesDir)
	fmt.Printf("  [watchdog] Check interval: %v, stuck threshold: %d checks\n",
		w.config.CheckInterval, w.config.StuckThreshold)

	// Initial progress
	w.lastProgress = w.getProgress()

	ticker := time.NewTicker(w.config.CheckInterval)
	defer ticker.Stop()

	consecutiveStuck := 0

	for {
		select {
		case <-ctx.Done():
			return ctx.Err()

		case <-ticker.C:
			// Check if CS2 is still running
			if !w.ctrl.IsCS2Running() {
				w.updateStatus(func(s *WatchdogStatus) {
					s.Message = "CS2 exited normally"
				})
				fmt.Println("  [watchdog] CS2 exited normally")
				return nil
			}

			// Get current progress (total bytes of media files)
			currentProgress := w.getProgress()

			if currentProgress > w.lastProgress {
				// Progress detected - reset stuck counter
				delta := currentProgress - w.lastProgress
				consecutiveStuck = 0
				w.updateStatus(func(s *WatchdogStatus) {
					s.FrameCount = int(currentProgress / 1024) // KB as pseudo-count
					s.LastFrameTime = time.Now()
					s.StuckCount = 0
					s.IsStuck = false
					s.Message = fmt.Sprintf("recording: %d KB", currentProgress/1024)
				})

				fmt.Printf("  [watchdog] Progress: %d KB (+%d KB)\n",
					currentProgress/1024, delta/1024)

				w.lastProgress = currentProgress
			} else {
				// No progress
				consecutiveStuck++
				w.updateStatus(func(s *WatchdogStatus) {
					s.StuckCount = consecutiveStuck
					s.Message = fmt.Sprintf("no progress (%d/%d)",
						consecutiveStuck, w.config.StuckThreshold)
				})

				fmt.Printf("  [watchdog] No progress (%d/%d threshold), total: %d KB\n",
					consecutiveStuck, w.config.StuckThreshold, currentProgress/1024)

				if consecutiveStuck >= w.config.StuckThreshold {
					w.updateStatus(func(s *WatchdogStatus) {
						s.IsStuck = true
						s.Message = "STUCK DETECTED - CS2 is frozen"
					})

					fmt.Printf("  [watchdog] STUCK DETECTED! No progress for %v\n",
						time.Duration(consecutiveStuck)*w.config.CheckInterval)

					if w.onStuck != nil {
						w.onStuck()
					}

					return fmt.Errorf("CS2 stuck: no progress for %v (total: %d KB)",
						time.Duration(consecutiveStuck)*w.config.CheckInterval, currentProgress/1024)
				}
			}
		}
	}
}

// getProgress returns total bytes of all media files (images + mp4) in the monitored directory.
func (w *Watchdog) getProgress() int64 {
	entries, err := os.ReadDir(w.config.FramesDir)
	if err != nil {
		return 0
	}

	var totalSize int64
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		ext := filepath.Ext(entry.Name())
		switch ext {
		case ".tga", ".png", ".jpg", ".bmp", ".mp4":
			info, err := entry.Info()
			if err == nil {
				totalSize += info.Size()
			}
		}
	}
	return totalSize
}

// updateStatus safely updates the watchdog status
func (w *Watchdog) updateStatus(fn func(*WatchdogStatus)) {
	w.mu.Lock()
	defer w.mu.Unlock()
	fn(&w.status)
}
