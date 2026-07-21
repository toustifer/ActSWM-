package hlae

import (
	"context"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"time"
)

type Config struct {
	HLAEPath    string
	CS2Path     string
	DemoPath    string
	OutputDir   string
	Width       int
	Height      int
	Framerate   int
	ExtraParams string
}

type Controller struct {
	config       Config
	gameInfoPath string
}

func NewController(cfg Config) *Controller {
	gameDir := filepath.Dir(filepath.Dir(filepath.Dir(cfg.CS2Path)))
	gameInfoPath := filepath.Join(gameDir, "csgo", "gameinfo.gi")
	return &Controller{config: cfg, gameInfoPath: gameInfoPath}
}

func (c *Controller) InstallPlugin() error {
	content, err := os.ReadFile(c.gameInfoPath)
	if err != nil {
		return fmt.Errorf("failed to read gameinfo.gi: %w", err)
	}
	text := string(content)
	if strings.Contains(text, "csgo/csdm") {
		fmt.Println("  [plugin] csgo/csdm already installed")
		return nil
	}
	backupPath := c.gameInfoPath + ".backup"
	if _, err := os.Stat(backupPath); os.IsNotExist(err) {
		if err := os.WriteFile(backupPath, content, 0644); err != nil {
			return fmt.Errorf("failed to backup gameinfo.gi: %w", err)
		}
	}
	patterns := []struct{ old, new string }{
		{"\t\t\tGame\tcsgo\r\n", "\t\t\tGame\tcsgo/csdm\r\n\t\t\tGame\tcsgo\r\n"},
		{"\t\t\tGame\tcsgo\n", "\t\t\tGame\tcsgo/csdm\n\t\t\tGame\tcsgo\n"},
	}
	var newText string
	found := false
	for _, pat := range patterns {
		if strings.Contains(text, pat.old) {
			newText = strings.Replace(text, pat.old, pat.new, 1)
			found = true
			break
		}
	}
	if !found {
		return fmt.Errorf("gameinfo.gi has unexpected format: cannot find Game csgo entry")
	}
	if len(newText) < 500 || !strings.Contains(newText, "csgo/csdm") {
		return fmt.Errorf("gameinfo.gi modification failed validation")
	}
	if err := os.WriteFile(c.gameInfoPath, []byte(newText), 0644); err != nil {
		return fmt.Errorf("failed to write gameinfo.gi: %w", err)
	}
	fmt.Println("  [plugin] csgo/csdm installed to gameinfo.gi")
	return nil
}

// InstallServerPlugin copies CSDM server.dll to csgo/csdm/bin/
func (c *Controller) InstallServerPlugin() error {
	csgoDir := filepath.Join(filepath.Dir(filepath.Dir(filepath.Dir(c.config.CS2Path))), "csgo")
	pluginDir := filepath.Join(csgoDir, "csdm", "bin")
	targetDll := filepath.Join(pluginDir, "server.dll")
	if _, err := os.Stat(targetDll); err == nil {
		return nil // already installed
	}
	os.MkdirAll(pluginDir, 0755)
	// Find server.dll from CSDM repo
	srcDll := filepath.Join(filepath.Dir(filepath.Dir(c.config.HLAEPath)), "cs-demo-manager", "static", "cs2", "server.dll")
	data, err := os.ReadFile(srcDll)
	if err != nil {
		return fmt.Errorf("server.dll not found at %s: %w", srcDll, err)
	}
	if err := os.WriteFile(targetDll, data, 0644); err != nil {
		return err
	}
	fmt.Println("  [plugin] server.dll installed to csgo/csdm/bin/")
	return nil
}

func (c *Controller) GenerateCFG(outputDir string) (string, error) {
	outPath := strings.ReplaceAll(filepath.ToSlash(outputDir), " ", "")
	cfgContent := fmt.Sprintf(`mirv_streams add normal norm
mirv_streams edit norm settings afxFfmpegYuv420p
mirv_streams edit norm record name "%s/frames"

host_framerate %d
volume 0
cl_draw_only_deathnotices 0
cl_drawhud 1
sv_cheats 1
spec_show_xray 0
r_show_build_info 0

echo "[CS2-Trainer] Config loaded"
`, outPath, c.config.Framerate)
	cfgDir := filepath.Join(filepath.Dir(filepath.Dir(filepath.Dir(c.config.CS2Path))), "csgo", "cfg")
	cfgPath := filepath.Join(cfgDir, "cs2trainer_record.cfg")
	if err := os.WriteFile(cfgPath, []byte(cfgContent), 0644); err != nil {
		return "", fmt.Errorf("failed to write cfg: %w", err)
	}
	fmt.Printf("  [cfg] Written to %s\n", cfgPath)
	return "cs2trainer_record", nil
}

func (c *Controller) GenerateCFGForRound(streamOutputPath string, jumpToTick int, playerAccountID uint32, startTick, endTick int) (string, error) {
	_ = streamOutputPath
	cfgContent := fmt.Sprintf(`volume 0
sv_cheats 1
spec_show_xray 0
r_show_build_info 0
fps_max 0
cl_drawhud 0
cl_draw_only_deathnotices 1
r_drawviewmodel 0
net_graph 0
cl_showfps 0
cl_disablefreezecam 1
spec_hide_ui 1
cl_draw_demo_ui 0
	demoui false
demo_speed 1

mirv_cmd addAtTick 1 "demo_gototick %d"
mirv_cmd addAtTick 1 "demoui false"
mirv_cmd addAtTick %d "spec_mode 1"
mirv_cmd addAtTick %d "spec_player_by_accountid %d"
mirv_cmd addAtTick %d "cl_drawhud 0"
mirv_cmd addAtTick %d "cl_draw_only_deathnotices 1"
mirv_cmd addAtTick %d "spec_hide_ui 1"
mirv_cmd addAtTick %d "demoui false"
mirv_cmd addAtTick %d "quit"

echo "[CS2-Trainer] Round config loaded"
`, jumpToTick, startTick, startTick, playerAccountID, startTick, startTick, startTick, endTick+16)
	cfgDir := filepath.Join(filepath.Dir(filepath.Dir(filepath.Dir(c.config.CS2Path))), "csgo", "cfg")
	cfgPath := filepath.Join(cfgDir, "cs2trainer_record.cfg")
	if err := os.WriteFile(cfgPath, []byte(cfgContent), 0644); err != nil {
		return "", fmt.Errorf("failed to write cfg: %w", err)
	}
	fmt.Printf("  [cfg] Round recording cfg written to %s\n", cfgPath)
	return "cs2trainer_record", nil
}

func (c *Controller) CleanupCFG() {
	cfgDir := filepath.Join(filepath.Dir(filepath.Dir(filepath.Dir(c.config.CS2Path))), "csgo", "cfg")
	cfgPath := filepath.Join(cfgDir, "cs2trainer_record.cfg")
	os.Remove(cfgPath)
}

func (c *Controller) BuildLaunchArgs(cfgName string) []string {
	hlaeDir := filepath.Dir(c.config.HLAEPath)
	hookDllPath := filepath.Join(hlaeDir, "x64", "AfxHookSource2.dll")
	cmdLine := fmt.Sprintf(
		"-steam -novid -insecure -worldwide +sv_lan 1 +playdemo \"%s\" +exec \"%s\" -w %d -h %d -sw -afxDisableSteamStorage",
		filepath.ToSlash(c.config.DemoPath), cfgName, c.config.Width, c.config.Height,
	)
	if c.config.ExtraParams != "" {
		cmdLine += " " + c.config.ExtraParams
	}
	csgoDir := filepath.Join(filepath.Dir(filepath.Dir(filepath.Dir(c.config.CS2Path))), "csgo")
	return []string{
		"-customLoader", "-noGui", "-autoStart",
		"-hookDllPath", hookDllPath,
		"-programPath", c.config.CS2Path,
		"-cmdLine", cmdLine,
		"-addEnv", "USRLOCALCSGO=" + csgoDir,
	}
}

func (c *Controller) CopyVDM(vdmContent string) (string, error) {
	demoName := strings.TrimSuffix(filepath.Base(c.config.DemoPath), ".dem")
	demoDir := filepath.Dir(c.config.DemoPath)
	targetVDM := filepath.Join(demoDir, demoName+".vdm")
	if err := os.WriteFile(targetVDM, []byte(vdmContent), 0644); err != nil {
		return "", fmt.Errorf("failed to write VDM: %w", err)
	}
	fmt.Printf("  [vdm] Written to %s\n", targetVDM)
	return targetVDM, nil
}

func (c *Controller) Launch(ctx context.Context, cfgName string) error {
	if _, err := os.Stat(c.config.HLAEPath); os.IsNotExist(err) {
		return fmt.Errorf("HLAE not found: %s", c.config.HLAEPath)
	}
	if _, err := os.Stat(c.config.CS2Path); os.IsNotExist(err) {
		return fmt.Errorf("CS2 not found: %s", c.config.CS2Path)
	}
	args := c.BuildLaunchArgs(cfgName)
	cmd := exec.Command(c.config.HLAEPath, args...)
	cmd.Stdout = os.Stdout
	cmd.Stderr = os.Stderr
	cmd.Dir = filepath.Dir(c.config.HLAEPath)
	fmt.Printf("  [hlae] Launching via CustomLoader: %s\n", filepath.Base(c.config.HLAEPath))
	if err := cmd.Start(); err != nil {
		return fmt.Errorf("failed to start HLAE: %w", err)
	}
	// HLAE stays alive as CS2 launcher host; reap when it exits.
	// (Was CommandContext with root ctx — goroutines never released.)
	go func() { cmd.Wait() }()
	return nil
}

func (c *Controller) WaitForCS2Start(ctx context.Context, timeout time.Duration) error {
	deadline := time.Now().Add(timeout)
	fmt.Println("  [hlae] Waiting for CS2 to start...")
	for time.Now().Before(deadline) {
		select {
		case <-ctx.Done():
			return ctx.Err()
		default:
			if c.IsCS2Running() {
				fmt.Println("  [hlae] CS2 started")
				return nil
			}
			time.Sleep(2 * time.Second)
		}
	}
	return fmt.Errorf("timeout waiting for CS2 to start")
}

func (c *Controller) KillCS2() {
	fmt.Println("  [hlae] Killing CS2 and related processes...")
	exec.Command("taskkill", "/F", "/IM", "cs2.exe").Run()
	exec.Command("taskkill", "/F", "/IM", "HLAE.exe").Run()
	exec.Command("taskkill", "/F", "/IM", "AfxHookSource.exe").Run()
	exec.Command("taskkill", "/F", "/IM", "AfxHookSource2.exe").Run()
	time.Sleep(10 * time.Second)
}

// KillSteamWebHelper restarts the Steam embedded browser to release accumulated
// committed memory (steamwebhelper leaks over repeated CS2 launch/kill cycles).
// Steam auto-restarts it within seconds; login state is unaffected.
func KillSteamWebHelper() {
	fmt.Println("  [mem] Resetting Steam web helper to release committed memory...")
	exec.Command("taskkill", "/F", "/IM", "steamwebhelper.exe").Run()
	time.Sleep(3 * time.Second)
}

// RestartDWM kills the Desktop Window Manager to release accumulated GPU
// compositor resources (WGC captures stress DWM over long sessions).
// Windows auto-restarts dwm.exe within 1-2 seconds (screen flickers briefly).
func RestartDWM() {
	fmt.Println("  [gpu] Restarting DWM to release GPU resources...")
	exec.Command("taskkill", "/F", "/IM", "dwm.exe").Run()
	time.Sleep(3 * time.Second)
}

func (c *Controller) RecordWithWatchdog(ctx context.Context, cfgName string, watchdogCfg WatchdogConfig) error {
	if err := c.Launch(ctx, cfgName); err != nil {
		return fmt.Errorf("failed to launch HLAE: %w", err)
	}
	if err := c.WaitForCS2Start(ctx, 2*time.Minute); err != nil {
		return fmt.Errorf("CS2 failed to start: %w", err)
	}
	watchdog := NewWatchdog(watchdogCfg, c)
	watchdog.OnStuck(func() {
		fmt.Println("  [watchdog] Stuck callback triggered, killing CS2...")
		c.KillCS2()
	})
	err := watchdog.Run(ctx)
	status := watchdog.Status()
	fmt.Printf("  [watchdog] Final status: %s (frames: %d)\n", status.Message, status.FrameCount)
	return err
}

func (c *Controller) RecordWithRetry(ctx context.Context, cfgName, vdmContent string, watchdogCfg WatchdogConfig, maxRetries int) error {
	var lastErr error
	for attempt := 1; attempt <= maxRetries; attempt++ {
		if attempt > 1 {
			fmt.Printf("\n  [retry] Attempt %d/%d (waiting 5s before retry)...\n", attempt, maxRetries)
			select {
			case <-ctx.Done():
				return ctx.Err()
			case <-time.After(5 * time.Second):
			}
			c.KillCS2()
			if _, err := c.CopyVDM(vdmContent); err != nil {
				fmt.Printf("  [retry] Warning: failed to re-copy VDM: %v\n", err)
			}
		}
		fmt.Printf("  [record] Starting recording (attempt %d/%d)...\n", attempt, maxRetries)
		err := c.RecordWithWatchdog(ctx, cfgName, watchdogCfg)
		if err == nil {
			fmt.Printf("  [record] Recording completed successfully on attempt %d\n", attempt)
			return nil
		}
		lastErr = err
		fmt.Printf("  [record] Attempt %d failed: %v\n", attempt, err)
		if ctx.Err() != nil {
			return ctx.Err()
		}
	}
	return fmt.Errorf("recording failed after %d attempts, last error: %w", maxRetries, lastErr)
}

func (c *Controller) CleanupVDM() {
	demoName := strings.TrimSuffix(filepath.Base(c.config.DemoPath), ".dem")
	demoDir := filepath.Dir(c.config.DemoPath)
	targetVDM := filepath.Join(demoDir, demoName+".vdm")
	os.Remove(targetVDM)
}

func (c *Controller) IsCS2Running() bool {
	cmd := exec.Command("tasklist", "/FI", "IMAGENAME eq cs2.exe", "/NH")
	output, err := cmd.Output()
	if err != nil {
		return false
	}
	return strings.Contains(string(output), "cs2.exe")
}
