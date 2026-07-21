package main

import (
	"context"
	"crypto/md5"
	"database/sql"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"

	"cs2-trainer/internal/parser"

	"github.com/wailsapp/wails/v2/pkg/runtime"
	_ "modernc.org/sqlite"
)

// hiddenCmd creates an exec.Cmd that runs without a visible console window.
func hiddenCmd(name string, args ...string) *exec.Cmd {
	cmd := exec.Command(name, args...)
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	return cmd
}

// App struct
type App struct {
	ctx        context.Context
	db         *sql.DB
	mu         sync.Mutex
	cancel     context.CancelFunc
	isRunning  bool
	configPath string
	config     *AppConfig
}

// AppConfig holds application configuration
type AppConfig struct {
	CS2Path      string `json:"cs2_path"`
	HLAEPath     string `json:"hlae_path"`
	FFmpegPath   string `json:"ffmpeg_path"`
	CSDMPath     string `json:"csdm_path"`
	DemoFolder   string `json:"demo_folder"`
	OutputFolder string `json:"output_folder"`
	Framerate    int    `json:"framerate"`
	Width        int    `json:"width"`
	Height       int    `json:"height"`
	Speed        int    `json:"speed"` // Recording speed multiplier
}

type csdmCLI struct {
	Command    string
	ArgsPrefix []string
	WorkingDir string
	Env        []string
	Display    string
}

// DemoFile represents a demo file (not yet parsed)
type DemoFile struct {
	FilePath   string `json:"filePath"`
	FileName   string `json:"fileName"`
	FileSize   int64  `json:"fileSize"`
	ModTime    string `json:"modTime"`
	IsParsed   bool   `json:"isParsed"`
	DatabaseID int64  `json:"databaseId"` // 0 if not parsed
	MapName    string `json:"mapName"`    // Only for parsed demos
	RoundCount int    `json:"roundCount"` // Only for parsed demos
}

// DemoRecord represents a demo in the database
type DemoRecord struct {
	ID         int64   `json:"id"`
	Checksum   string  `json:"checksum"`
	FilePath   string  `json:"filePath"`
	FileName   string  `json:"fileName"`
	MapName    string  `json:"mapName"`
	TickRate   float64 `json:"tickRate"`
	Duration   float64 `json:"duration"`
	TotalTicks int     `json:"totalTicks"`
	ParsedAt   string  `json:"parsedAt"`
}

// PlayerRecord represents a player in a demo
type PlayerRecord struct {
	ID      int64  `json:"id"`
	DemoID  int64  `json:"demoId"`
	SteamID string `json:"steamId"`
	Name    string `json:"name"`
	Team    string `json:"team"`
}

// RoundRecord represents a round in a demo
type RoundRecord struct {
	ID          int64  `json:"id"`
	DemoID      int64  `json:"demoId"`
	RoundNumber int    `json:"roundNumber"`
	StartTick   int    `json:"startTick"`
	EndTick     int    `json:"endTick"`
	WinnerTeam  string `json:"winnerTeam"`
	WinReason   string `json:"winReason"`
}

// RecordingTask represents a recording task
type RecordingTask struct {
	DemoID      int64  `json:"demoId"`
	DemoPath    string `json:"demoPath"`
	PlayerID    uint64 `json:"playerId"`
	PlayerName  string `json:"playerName"`
	RoundNumber int    `json:"roundNumber"`
	StartTick   int    `json:"startTick"`
	EndTick     int    `json:"endTick"`
	Status      string `json:"status"` // pending, recording, extracting, completed, error
}

// NewApp creates a new App application struct
func NewApp() *App {
	return &App{}
}

// startup is called when the app starts
func (a *App) startup(ctx context.Context) {
	a.ctx = ctx
	a.loadConfig()
	a.initDatabase()
}

// shutdown is called when the app closes
func (a *App) shutdown(ctx context.Context) {
	if a.cancel != nil {
		a.cancel()
	}
	if a.db != nil {
		a.db.Close()
	}
}

// ============================================================
// Configuration
// ============================================================

// CSDMSettings represents the CSDM settings.json structure
type CSDMSettings struct {
	Playback struct {
		CS2ExecutablePath string `json:"cs2ExecutablePath"`
	} `json:"playback"`
	Video struct {
		HLAESettings struct {
			CustomExecutableLocation string `json:"customExecutableLocation"`
		} `json:"hlaeSettings"`
		FFmpegSettings struct {
			CustomExecutableLocation string `json:"customExecutableLocation"`
		} `json:"ffmpegSettings"`
	} `json:"video"`
}

func (a *App) loadConfig() {
	exePath, _ := os.Executable()
	exeDir := filepath.Dir(exePath)
	a.configPath = filepath.Join(exeDir, "config.json")

	// Default config
	a.config = &AppConfig{
		CS2Path:      "",
		HLAEPath:     "",
		FFmpegPath:   "",
		CSDMPath:     "",
		OutputFolder: filepath.Join(exeDir, "output"),
		Framerate:    25,
		Width:        640,
		Height:       480,
		Speed:        8,
	}

	// Try to load existing config first
	changed := false
	data, err := os.ReadFile(a.configPath)
	if err == nil {
		json.Unmarshal(data, a.config)
	}

	// If any path is empty, try to import from other config sources
	if a.config.CS2Path == "" || a.config.HLAEPath == "" || a.config.FFmpegPath == "" {
		changed = a.importFromOtherConfigs(exeDir) || changed
	}

	if a.config.CSDMPath == "" {
		if detected := detectInstalledCSDMPath(); detected != "" {
			a.config.CSDMPath = detected
			changed = true
		}
	}

	if changed {
		a.SaveConfig(a.config)
	}
}

// importFromOtherConfigs tries to fill missing paths from CSDM or standalone config
func (a *App) importFromOtherConfigs(exeDir string) bool {
	changed := false
	homeDir, _ := os.UserHomeDir()

	// Config sources to try (in priority order)
	sources := []string{
		filepath.Join(homeDir, ".csdm", "settings.json"),
		filepath.Join(homeDir, ".csdm-dev", "settings.json"),
	}

	// Also try standalone project config (walk up from exe dir to find config/settings.json)
	dir := exeDir
	for i := 0; i < 5; i++ {
		candidate := filepath.Join(dir, "config", "settings.json")
		if _, err := os.Stat(candidate); err == nil {
			sources = append(sources, candidate)
			break
		}
		dir = filepath.Dir(dir)
	}

	for _, src := range sources {
		data, err := os.ReadFile(src)
		if err != nil {
			continue
		}

		// Try CSDM format
		var csdmSettings CSDMSettings
		if err := json.Unmarshal(data, &csdmSettings); err == nil {
			if a.config.CS2Path == "" && csdmSettings.Playback.CS2ExecutablePath != "" {
				a.config.CS2Path = csdmSettings.Playback.CS2ExecutablePath
				changed = true
			}
			if a.config.HLAEPath == "" && csdmSettings.Video.HLAESettings.CustomExecutableLocation != "" {
				a.config.HLAEPath = csdmSettings.Video.HLAESettings.CustomExecutableLocation
				changed = true
			}
			if a.config.FFmpegPath == "" && csdmSettings.Video.FFmpegSettings.CustomExecutableLocation != "" {
				a.config.FFmpegPath = csdmSettings.Video.FFmpegSettings.CustomExecutableLocation
				changed = true
			}
		}

		// Try standalone format
		var standaloneSettings struct {
			CS2Path    string `json:"cs2_path"`
			HLAEPath   string `json:"hlae_path"`
			FFmpegPath string `json:"ffmpeg_path"`
		}
		if err := json.Unmarshal(data, &standaloneSettings); err == nil {
			if a.config.CS2Path == "" && standaloneSettings.CS2Path != "" {
				a.config.CS2Path = standaloneSettings.CS2Path
				changed = true
			}
			if a.config.HLAEPath == "" && standaloneSettings.HLAEPath != "" {
				a.config.HLAEPath = standaloneSettings.HLAEPath
				changed = true
			}
			if a.config.FFmpegPath == "" && standaloneSettings.FFmpegPath != "" {
				a.config.FFmpegPath = standaloneSettings.FFmpegPath
				changed = true
			}
		}
	}

	return changed
}

func (a *App) GetConfig() *AppConfig {
	return a.config
}

func (a *App) SaveConfig(cfg *AppConfig) error {
	a.config = cfg
	data, err := json.MarshalIndent(cfg, "", "  ")
	if err != nil {
		return err
	}
	return os.WriteFile(a.configPath, data, 0644)
}

func detectInstalledCSDMPath() string {
	var candidates []string

	if localAppData := os.Getenv("LOCALAPPDATA"); localAppData != "" {
		candidates = append(candidates, filepath.Join(localAppData, "Programs", "cs-demo-manager"))
	}

	homeDir, _ := os.UserHomeDir()
	if homeDir != "" {
		candidates = append(candidates, filepath.Join(homeDir, "AppData", "Local", "Programs", "cs-demo-manager"))
	}

	for _, candidate := range candidates {
		if _, err := os.Stat(candidate); err == nil {
			return candidate
		}
	}

	return ""
}

func normalizeCSDMRoot(candidate string) string {
	if candidate == "" {
		return ""
	}

	candidate = filepath.Clean(candidate)
	info, err := os.Stat(candidate)
	if err != nil {
		return ""
	}

	if info.IsDir() {
		return candidate
	}

	switch strings.ToLower(filepath.Base(candidate)) {
	case "csdm.cmd", "cs-demo-manager.exe":
		return filepath.Dir(candidate)
	}

	return ""
}

func buildCSDMCLI(root string) (*csdmCLI, bool) {
	exePath := filepath.Join(root, "cs-demo-manager.exe")
	asarPath := filepath.Join(root, "resources", "app.asar")
	if _, err := os.Stat(exePath); err == nil {
		if _, err := os.Stat(asarPath); err == nil {
			return &csdmCLI{
				Command:    exePath,
				ArgsPrefix: []string{filepath.Join(root, "resources", "app.asar", "cli.js")},
				WorkingDir: root,
				Env:        append(os.Environ(), "ELECTRON_RUN_AS_NODE=1"),
				Display:    filepath.Join(root, "csdm.cmd"),
			}, true
		}
	}

	cliPath := filepath.Join(root, "out", "cli.js")
	if _, err := os.Stat(cliPath); err == nil {
		return &csdmCLI{
			Command:    "node",
			ArgsPrefix: []string{"out/cli.js"},
			WorkingDir: root,
			Env:        os.Environ(),
			Display:    fmt.Sprintf("node %s", cliPath),
		}, true
	}

	return nil, false
}

func normalizeRecordingSpeed(speed int) int {
	if speed < 1 {
		return 1
	}

	return speed
}

// Installed CSDM rejects widths below 800 or heights below 600, so record at
// a compatible size and let FFmpeg scale frames back to the configured output.
func effectiveRecordingResolution(targetWidth, targetHeight int) (int, int) {
	const minWidth = 800
	const minHeight = 600

	if targetWidth <= 0 {
		targetWidth = minWidth
	}
	if targetHeight <= 0 {
		targetHeight = minHeight
	}

	scale := 1.0
	if targetWidth < minWidth {
		scale = float64(minWidth) / float64(targetWidth)
	}
	if heightScale := float64(minHeight) / float64(targetHeight); targetHeight < minHeight && heightScale > scale {
		scale = heightScale
	}

	recordingWidth := int(math.Ceil(float64(targetWidth) * scale))
	recordingHeight := int(math.Ceil(float64(targetHeight) * scale))

	if recordingWidth%2 != 0 {
		recordingWidth++
	}
	if recordingHeight%2 != 0 {
		recordingHeight++
	}

	return recordingWidth, recordingHeight
}

func parseSteamID(raw string) (uint64, error) {
	raw = strings.TrimSpace(raw)
	if raw == "" {
		return 0, fmt.Errorf("SteamID 不能为空")
	}

	steamID, err := strconv.ParseUint(raw, 10, 64)
	if err != nil {
		return 0, fmt.Errorf("SteamID 无效: %s", raw)
	}

	return steamID, nil
}

func (a *App) ensureDemoAnalyzedWithCSDM(ctx context.Context, csdmCLI *csdmCLI, demoPath string) error {
	a.emitLog("确保 Demo 已导入 CSDM 数据库...")

	analyzeArgs := append(append([]string{}, csdmCLI.ArgsPrefix...), "analyze", filepath.Clean(demoPath))
	cmd := exec.CommandContext(ctx, csdmCLI.Command, analyzeArgs...)
	cmd.Dir = csdmCLI.WorkingDir
	cmd.Env = csdmCLI.Env

	output, err := cmd.CombinedOutput()
	if len(output) > 0 {
		for _, line := range strings.Split(strings.ReplaceAll(string(output), "\r\n", "\n"), "\n") {
			line = strings.TrimSpace(line)
			if line == "" {
				continue
			}
			a.emitLog(fmt.Sprintf("[CSDM-ANALYZE] %s", line))
		}
	}
	if err != nil {
		return fmt.Errorf("CSDM 分析 Demo 失败: %w", err)
	}

	return nil
}

func (a *App) resolveCSDMCLI() (*csdmCLI, error) {
	candidates := []string{
		a.config.CSDMPath,
		detectInstalledCSDMPath(),
		"F:/cs/csdata/win-unpacked/win-unpacked/resources/cs-demo-manager",
	}

	seen := make(map[string]bool)
	var checked []string

	for _, candidate := range candidates {
		if candidate == "" {
			continue
		}

		root := normalizeCSDMRoot(candidate)
		if root == "" {
			continue
		}

		key := strings.ToLower(root)
		if seen[key] {
			continue
		}
		seen[key] = true
		checked = append(checked, root)

		if cli, ok := buildCSDMCLI(root); ok {
			return cli, nil
		}
	}

	return nil, fmt.Errorf("找不到可用的 CSDM CLI。已检查: %s", strings.Join(checked, "; "))
}

// ============================================================
// Database
// ============================================================

func (a *App) initDatabase() error {
	exePath, _ := os.Executable()
	exeDir := filepath.Dir(exePath)
	dbPath := filepath.Join(exeDir, "demos.db")

	db, err := sql.Open("sqlite", dbPath)
	if err != nil {
		return err
	}
	a.db = db

	// Create tables
	schema := `
	CREATE TABLE IF NOT EXISTS demos (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		checksum TEXT UNIQUE NOT NULL,
		file_path TEXT NOT NULL,
		file_name TEXT NOT NULL,
		map_name TEXT,
		tick_rate REAL,
		duration REAL,
		total_ticks INTEGER,
		parsed_at DATETIME DEFAULT CURRENT_TIMESTAMP
	);

	CREATE TABLE IF NOT EXISTS players (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		demo_id INTEGER NOT NULL,
		steam_id INTEGER NOT NULL,
		name TEXT,
		team TEXT,
		FOREIGN KEY (demo_id) REFERENCES demos(id),
		UNIQUE(demo_id, steam_id)
	);

	CREATE TABLE IF NOT EXISTS rounds (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		demo_id INTEGER NOT NULL,
		round_number INTEGER NOT NULL,
		start_tick INTEGER,
		end_tick INTEGER,
		winner_team TEXT,
		win_reason TEXT,
		FOREIGN KEY (demo_id) REFERENCES demos(id),
		UNIQUE(demo_id, round_number)
	);

	CREATE TABLE IF NOT EXISTS kills (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		demo_id INTEGER NOT NULL,
		round_number INTEGER NOT NULL,
		tick INTEGER NOT NULL,
		killer_steam_id INTEGER,
		killer_name TEXT,
		killer_team TEXT,
		victim_steam_id INTEGER NOT NULL,
		victim_name TEXT,
		victim_team TEXT,
		weapon TEXT,
		headshot INTEGER DEFAULT 0,
		penetrated INTEGER DEFAULT 0,
		through_smoke INTEGER DEFAULT 0,
		no_scope INTEGER DEFAULT 0,
		attacker_blind INTEGER DEFAULT 0,
		killer_pos_x REAL,
		killer_pos_y REAL,
		killer_pos_z REAL,
		victim_pos_x REAL,
		victim_pos_y REAL,
		victim_pos_z REAL,
		FOREIGN KEY (demo_id) REFERENCES demos(id)
	);

	CREATE TABLE IF NOT EXISTS damages (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		demo_id INTEGER NOT NULL,
		round_number INTEGER NOT NULL,
		tick INTEGER NOT NULL,
		attacker_steam_id INTEGER,
		attacker_name TEXT,
		attacker_team TEXT,
		victim_steam_id INTEGER NOT NULL,
		victim_name TEXT,
		victim_team TEXT,
		weapon TEXT,
		damage INTEGER,
		damage_armor INTEGER,
		health_remaining INTEGER,
		armor_remaining INTEGER,
		hitgroup TEXT,
		FOREIGN KEY (demo_id) REFERENCES demos(id)
	);

	CREATE TABLE IF NOT EXISTS player_positions (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		demo_id INTEGER NOT NULL,
		round_number INTEGER NOT NULL,
		tick INTEGER NOT NULL,
		steam_id INTEGER NOT NULL,
		pos_x REAL,
		pos_y REAL,
		pos_z REAL,
		yaw REAL,
		pitch REAL,
		velocity_x REAL,
		velocity_y REAL,
		velocity_z REAL,
		health INTEGER,
		armor INTEGER,
		active_weapon TEXT,
		is_ducking INTEGER DEFAULT 0,
		is_scoped INTEGER DEFAULT 0,
		is_walking INTEGER DEFAULT 0,
		is_in_air INTEGER DEFAULT 0,
		key_forward INTEGER DEFAULT 0,
		key_back INTEGER DEFAULT 0,
		key_left INTEGER DEFAULT 0,
		key_right INTEGER DEFAULT 0,
		key_jump INTEGER DEFAULT 0,
		key_duck INTEGER DEFAULT 0,
		key_attack INTEGER DEFAULT 0,
		key_attack2 INTEGER DEFAULT 0,
		key_reload INTEGER DEFAULT 0,
		FOREIGN KEY (demo_id) REFERENCES demos(id)
	);

	CREATE TABLE IF NOT EXISTS recording_tasks (
		id INTEGER PRIMARY KEY AUTOINCREMENT,
		demo_id INTEGER NOT NULL,
		player_steam_id INTEGER NOT NULL,
		round_number INTEGER NOT NULL,
		status TEXT DEFAULT 'pending',
		output_path TEXT,
		created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
		completed_at DATETIME,
		FOREIGN KEY (demo_id) REFERENCES demos(id),
		UNIQUE(demo_id, player_steam_id, round_number)
	);

	CREATE INDEX IF NOT EXISTS idx_players_demo ON players(demo_id);
	CREATE INDEX IF NOT EXISTS idx_rounds_demo ON rounds(demo_id);
	CREATE INDEX IF NOT EXISTS idx_tasks_demo ON recording_tasks(demo_id);
	CREATE INDEX IF NOT EXISTS idx_kills_demo ON kills(demo_id);
	CREATE INDEX IF NOT EXISTS idx_kills_round ON kills(demo_id, round_number);
	CREATE INDEX IF NOT EXISTS idx_damages_demo ON damages(demo_id);
	CREATE INDEX IF NOT EXISTS idx_damages_round ON damages(demo_id, round_number);
	CREATE INDEX IF NOT EXISTS idx_positions_demo ON player_positions(demo_id);
	CREATE INDEX IF NOT EXISTS idx_positions_round ON player_positions(demo_id, round_number);
	CREATE INDEX IF NOT EXISTS idx_positions_tick ON player_positions(demo_id, round_number, tick);
	`

	_, err = db.Exec(schema)
	return err
}

// ============================================================
// File Selection
// ============================================================

func (a *App) SelectDemoFile() (string, error) {
	return runtime.OpenFileDialog(a.ctx, runtime.OpenDialogOptions{
		Title:   "选择 Demo 文件",
		Filters: []runtime.FileFilter{{DisplayName: "Demo (*.dem)", Pattern: "*.dem"}},
	})
}

func (a *App) SelectOutputDir() (string, error) {
	return runtime.OpenDirectoryDialog(a.ctx, runtime.OpenDialogOptions{
		Title: "选择输出目录",
	})
}

func (a *App) SelectCS2Path() (string, error) {
	return runtime.OpenFileDialog(a.ctx, runtime.OpenDialogOptions{
		Title:   "选择 CS2 可执行文件",
		Filters: []runtime.FileFilter{{DisplayName: "CS2 (cs2.exe)", Pattern: "cs2.exe"}},
	})
}

func (a *App) SelectHLAEPath() (string, error) {
	return runtime.OpenFileDialog(a.ctx, runtime.OpenDialogOptions{
		Title:   "选择 HLAE 可执行文件",
		Filters: []runtime.FileFilter{{DisplayName: "HLAE (HLAE.exe)", Pattern: "HLAE.exe"}},
	})
}

func (a *App) SelectDemoFolder() (string, error) {
	folder, err := runtime.OpenDirectoryDialog(a.ctx, runtime.OpenDialogOptions{
		Title: "选择 Demo 文件夹",
	})
	if err != nil {
		return "", err
	}
	if folder != "" {
		// Save to config
		a.config.DemoFolder = folder
		a.SaveConfig(a.config)
	}
	return folder, nil
}

// ScanDemoFolder scans the demo folder and returns list of demo files
func (a *App) ScanDemoFolder() ([]DemoFile, error) {
	if a.config.DemoFolder == "" {
		return nil, fmt.Errorf("请先设置 Demo 文件夹")
	}

	var demoFiles []DemoFile

	err := filepath.Walk(a.config.DemoFolder, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return nil // Skip errors
		}
		if !info.IsDir() && strings.HasSuffix(strings.ToLower(info.Name()), ".dem") {
			df := DemoFile{
				FilePath: path,
				FileName: info.Name(),
				FileSize: info.Size(),
				ModTime:  info.ModTime().Format("2006-01-02 15:04"),
				IsParsed: false,
			}

			// Check if already in database by file path
			var dbID int64
			var mapName string
			err := a.db.QueryRow("SELECT id, map_name FROM demos WHERE file_path = ?", path).Scan(&dbID, &mapName)
			if err == nil {
				df.IsParsed = true
				df.DatabaseID = dbID
				df.MapName = mapName

				// Get round count
				var roundCount int
				a.db.QueryRow("SELECT COUNT(*) FROM rounds WHERE demo_id = ?", dbID).Scan(&roundCount)
				df.RoundCount = roundCount
			}

			demoFiles = append(demoFiles, df)
		}
		return nil
	})

	if err != nil {
		return nil, fmt.Errorf("扫描文件夹失败: %w", err)
	}

	return demoFiles, nil
}

// GetDemoFolder returns the current demo folder
func (a *App) GetDemoFolder() string {
	return a.config.DemoFolder
}

// ============================================================
// Demo Management
// ============================================================

// ImportDemo parses a demo file and saves to database
func (a *App) ImportDemo(demoPath string) (*DemoRecord, error) {
	a.emitLog(fmt.Sprintf("导入 Demo: %s", filepath.Base(demoPath)))

	// Calculate checksum
	checksum, err := a.calculateChecksum(demoPath)
	if err != nil {
		return nil, fmt.Errorf("计算校验和失败: %w", err)
	}

	// Check if already imported
	var existingID int64
	err = a.db.QueryRow("SELECT id FROM demos WHERE checksum = ?", checksum).Scan(&existingID)
	if err == nil {
		a.emitLog("Demo 已存在，跳过导入")
		return a.GetDemo(existingID)
	}

	// Parse demo
	a.emitLog("解析 Demo 文件...")
	p := parser.NewParser(demoPath)
	demoData, err := p.Parse()
	if err != nil {
		return nil, fmt.Errorf("解析失败: %w", err)
	}

	a.emitLog(fmt.Sprintf("地图: %s, 回合: %d, 玩家: %d", demoData.MapName, len(demoData.Rounds), len(demoData.Players)))

	// Insert demo
	result, err := a.db.Exec(`
		INSERT INTO demos (checksum, file_path, file_name, map_name, tick_rate, duration, total_ticks)
		VALUES (?, ?, ?, ?, ?, ?, ?)
	`, checksum, demoPath, filepath.Base(demoPath), demoData.MapName, demoData.TickRate, demoData.Duration, demoData.TotalTicks)
	if err != nil {
		return nil, fmt.Errorf("保存 Demo 失败: %w", err)
	}

	demoID, _ := result.LastInsertId()

	// Insert players
	for _, player := range demoData.Players {
		_, err = a.db.Exec(`
			INSERT OR IGNORE INTO players (demo_id, steam_id, name, team)
			VALUES (?, ?, ?, ?)
		`, demoID, player.SteamID, player.Name, player.Team)
		if err != nil {
			a.emitLog(fmt.Sprintf("保存玩家失败: %v", err))
		}
	}

	// Insert rounds
	for _, round := range demoData.Rounds {
		_, err = a.db.Exec(`
			INSERT OR IGNORE INTO rounds (demo_id, round_number, start_tick, end_tick, winner_team, win_reason)
			VALUES (?, ?, ?, ?, ?, ?)
		`, demoID, round.RoundNumber, round.StartTick, round.EndTick, round.WinnerTeam, round.WinReason)
		if err != nil {
			a.emitLog(fmt.Sprintf("保存回合失败: %v", err))
		}
	}

	// Insert kills
	a.emitLog(fmt.Sprintf("保存击杀数据: %d 条", len(demoData.Kills)))
	for _, kill := range demoData.Kills {
		_, err = a.db.Exec(`
			INSERT INTO kills (demo_id, round_number, tick, killer_steam_id, killer_name, killer_team,
				victim_steam_id, victim_name, victim_team, weapon, headshot, penetrated, through_smoke,
				no_scope, attacker_blind, killer_pos_x, killer_pos_y, killer_pos_z,
				victim_pos_x, victim_pos_y, victim_pos_z)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		`, demoID, kill.Round, kill.Tick, kill.KillerSteamID, kill.KillerName, kill.KillerTeam,
			kill.VictimSteamID, kill.VictimName, kill.VictimTeam, kill.Weapon,
			boolToInt(kill.IsHeadshot), boolToInt(kill.IsWallbang), boolToInt(kill.IsSmoke),
			boolToInt(kill.IsNoScope), boolToInt(kill.IsFlashed),
			kill.KillerPosX, kill.KillerPosY, kill.KillerPosZ,
			kill.VictimPosX, kill.VictimPosY, kill.VictimPosZ)
		if err != nil {
			a.emitLog(fmt.Sprintf("保存击杀失败: %v", err))
		}
	}

	// Insert damages
	a.emitLog(fmt.Sprintf("保存伤害数据: %d 条", len(demoData.Damages)))
	for _, dmg := range demoData.Damages {
		_, err = a.db.Exec(`
			INSERT INTO damages (demo_id, round_number, tick, attacker_steam_id, attacker_name, attacker_team,
				victim_steam_id, victim_name, victim_team, weapon, damage, damage_armor, hitgroup)
			VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
		`, demoID, dmg.Round, dmg.Tick, dmg.AttackerSteamID, dmg.AttackerName, "",
			dmg.VictimSteamID, dmg.VictimName, "", dmg.Weapon, dmg.HealthDamage, dmg.ArmorDamage, dmg.HitGroup)
		if err != nil {
			a.emitLog(fmt.Sprintf("保存伤害失败: %v", err))
		}
	}

	a.emitLog("Demo 导入完成")
	return a.GetDemo(demoID)
}

// ImportDemoFolder imports all .dem files from a folder
func (a *App) ImportDemoFolder(folderPath string) ([]DemoRecord, error) {
	a.emitLog(fmt.Sprintf("扫描文件夹: %s", folderPath))

	// Find all .dem files
	var demFiles []string
	err := filepath.Walk(folderPath, func(path string, info os.FileInfo, err error) error {
		if err != nil {
			return nil // Skip errors
		}
		if !info.IsDir() && strings.HasSuffix(strings.ToLower(info.Name()), ".dem") {
			demFiles = append(demFiles, path)
		}
		return nil
	})
	if err != nil {
		return nil, fmt.Errorf("扫描文件夹失败: %w", err)
	}

	if len(demFiles) == 0 {
		return nil, fmt.Errorf("文件夹中没有找到 .dem 文件")
	}

	a.emitLog(fmt.Sprintf("找到 %d 个 Demo 文件", len(demFiles)))

	var imported []DemoRecord
	for i, demPath := range demFiles {
		a.emitProgress(float64(i)/float64(len(demFiles))*100, fmt.Sprintf("导入 %d/%d: %s", i+1, len(demFiles), filepath.Base(demPath)))

		demo, err := a.ImportDemo(demPath)
		if err != nil {
			a.emitLog(fmt.Sprintf("跳过 %s: %v", filepath.Base(demPath), err))
			continue
		}
		imported = append(imported, *demo)
	}

	a.emitProgress(100, "导入完成")
	a.emitLog(fmt.Sprintf("成功导入 %d/%d 个 Demo", len(imported), len(demFiles)))

	return imported, nil
}

func (a *App) calculateChecksum(filePath string) (string, error) {
	f, err := os.Open(filePath)
	if err != nil {
		return "", err
	}
	defer f.Close()

	h := md5.New()
	if _, err := io.Copy(h, f); err != nil {
		return "", err
	}

	return hex.EncodeToString(h.Sum(nil)), nil
}

// GetAllDemos returns all imported demos
func (a *App) GetAllDemos() ([]DemoRecord, error) {
	rows, err := a.db.Query(`
		SELECT id, checksum, file_path, file_name, map_name, tick_rate, duration, total_ticks, parsed_at
		FROM demos ORDER BY parsed_at DESC
	`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var demos []DemoRecord
	for rows.Next() {
		var d DemoRecord
		err := rows.Scan(&d.ID, &d.Checksum, &d.FilePath, &d.FileName, &d.MapName, &d.TickRate, &d.Duration, &d.TotalTicks, &d.ParsedAt)
		if err != nil {
			continue
		}
		demos = append(demos, d)
	}
	return demos, nil
}

// GetDemo returns a demo by ID
func (a *App) GetDemo(id int64) (*DemoRecord, error) {
	var d DemoRecord
	err := a.db.QueryRow(`
		SELECT id, checksum, file_path, file_name, map_name, tick_rate, duration, total_ticks, parsed_at
		FROM demos WHERE id = ?
	`, id).Scan(&d.ID, &d.Checksum, &d.FilePath, &d.FileName, &d.MapName, &d.TickRate, &d.Duration, &d.TotalTicks, &d.ParsedAt)
	if err != nil {
		return nil, err
	}
	return &d, nil
}

// DeleteDemo removes a demo from database
func (a *App) DeleteDemo(id int64) error {
	_, err := a.db.Exec("DELETE FROM recording_tasks WHERE demo_id = ?", id)
	if err != nil {
		return err
	}
	_, err = a.db.Exec("DELETE FROM player_positions WHERE demo_id = ?", id)
	if err != nil {
		return err
	}
	_, err = a.db.Exec("DELETE FROM damages WHERE demo_id = ?", id)
	if err != nil {
		return err
	}
	_, err = a.db.Exec("DELETE FROM kills WHERE demo_id = ?", id)
	if err != nil {
		return err
	}
	_, err = a.db.Exec("DELETE FROM rounds WHERE demo_id = ?", id)
	if err != nil {
		return err
	}
	_, err = a.db.Exec("DELETE FROM players WHERE demo_id = ?", id)
	if err != nil {
		return err
	}
	_, err = a.db.Exec("DELETE FROM demos WHERE id = ?", id)
	return err
}

// GetDemoPlayers returns players for a demo
func (a *App) GetDemoPlayers(demoID int64) ([]PlayerRecord, error) {
	rows, err := a.db.Query(`
		SELECT id, demo_id, steam_id, name, team
		FROM players WHERE demo_id = ? ORDER BY name
	`, demoID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var players []PlayerRecord
	for rows.Next() {
		var p PlayerRecord
		var steamID uint64
		err := rows.Scan(&p.ID, &p.DemoID, &steamID, &p.Name, &p.Team)
		if err != nil {
			continue
		}
		p.SteamID = strconv.FormatUint(steamID, 10)
		players = append(players, p)
	}
	return players, nil
}

// GetDemoRounds returns rounds for a demo
func (a *App) GetDemoRounds(demoID int64) ([]RoundRecord, error) {
	rows, err := a.db.Query(`
		SELECT id, demo_id, round_number, start_tick, end_tick, winner_team, win_reason
		FROM rounds WHERE demo_id = ? ORDER BY round_number
	`, demoID)
	if err != nil {
		return nil, err
	}
	defer rows.Close()

	var rounds []RoundRecord
	for rows.Next() {
		var r RoundRecord
		err := rows.Scan(&r.ID, &r.DemoID, &r.RoundNumber, &r.StartTick, &r.EndTick, &r.WinnerTeam, &r.WinReason)
		if err != nil {
			continue
		}
		rounds = append(rounds, r)
	}
	return rounds, nil
}

// ============================================================
// Recording
// ============================================================

// StartRecording starts recording a specific player's round
func (a *App) StartRecording(demoID int64, playerSteamIDRaw string, roundNumber int) error {
	playerSteamID, err := parseSteamID(playerSteamIDRaw)
	if err != nil {
		return err
	}

	a.mu.Lock()
	if a.isRunning {
		a.mu.Unlock()
		return fmt.Errorf("已有录制任务在进行中")
	}

	ctx, cancel := context.WithCancel(a.ctx)
	a.cancel = cancel
	a.isRunning = true
	a.mu.Unlock()

	go func() {
		defer func() {
			a.mu.Lock()
			a.isRunning = false
			a.cancel = nil
			a.mu.Unlock()
		}()

		a.runRecording(ctx, demoID, playerSteamID, roundNumber)
	}()

	return nil
}

// StopRecording stops the current recording
func (a *App) StopRecording() error {
	a.mu.Lock()
	defer a.mu.Unlock()

	if !a.isRunning {
		return fmt.Errorf("没有正在进行的录制")
	}

	if a.cancel != nil {
		a.cancel()
	}

	// Kill CS2 processes
	hiddenCmd("taskkill", "/F", "/IM", "cs2.exe", "/T").Run()
	hiddenCmd("taskkill", "/F", "/IM", "hlae.exe", "/T").Run()

	return nil
}

// IsRecording returns whether recording is in progress
func (a *App) IsRecording() bool {
	a.mu.Lock()
	defer a.mu.Unlock()
	return a.isRunning
}

// StartBatchRecording starts recording multiple rounds for a player
func (a *App) StartBatchRecording(demoID int64, playerSteamIDRaw string, roundNumbers []int) error {
	playerSteamID, err := parseSteamID(playerSteamIDRaw)
	if err != nil {
		return err
	}

	a.mu.Lock()
	if a.isRunning {
		a.mu.Unlock()
		return fmt.Errorf("已有录制任务在进行中")
	}

	ctx, cancel := context.WithCancel(a.ctx)
	a.cancel = cancel
	a.isRunning = true
	a.mu.Unlock()

	go func() {
		defer func() {
			a.mu.Lock()
			a.isRunning = false
			a.cancel = nil
			a.mu.Unlock()
		}()

		a.runBatchRecording(ctx, demoID, playerSteamID, roundNumbers)
	}()

	return nil
}

func (a *App) runBatchRecording(ctx context.Context, demoID int64, playerSteamID uint64, roundNumbers []int) {
	runtime.EventsEmit(a.ctx, "recording:start", nil)

	totalRounds := len(roundNumbers)
	a.emitLog(fmt.Sprintf("批量录制: 共 %d 个回合", totalRounds))

	for i, roundNumber := range roundNumbers {
		select {
		case <-ctx.Done():
			a.emitLog("批量录制已取消")
			return
		default:
		}

		a.emitProgress(float64(i)/float64(totalRounds)*100, fmt.Sprintf("录制回合 %d (%d/%d)", roundNumber, i+1, totalRounds))
		a.runRecording(ctx, demoID, playerSteamID, roundNumber)
	}

	a.emitProgress(100, "批量录制完成")
	a.emitLog("========================================")
	a.emitLog(fmt.Sprintf("批量录制完成: %d 个回合", totalRounds))
	a.emitLog("========================================")
	runtime.EventsEmit(a.ctx, "recording:complete", nil)
}

// OpenOutputFolder opens the output folder in file explorer
func (a *App) OpenOutputFolder() error {
	if a.config.OutputFolder == "" {
		return fmt.Errorf("输出目录未设置")
	}

	// Create folder if not exists
	os.MkdirAll(a.config.OutputFolder, 0755)

	return exec.Command("explorer", a.config.OutputFolder).Start()
}

// OpenDemoFolder opens the folder containing the demo file
func (a *App) OpenDemoFolder(demoID int64) error {
	demo, err := a.GetDemo(demoID)
	if err != nil {
		return fmt.Errorf("获取 Demo 信息失败: %w", err)
	}

	folder := filepath.Dir(demo.FilePath)
	return exec.Command("explorer", folder).Start()
}

// OpenDemoOutputFolder opens the output folder for a specific demo
func (a *App) OpenDemoOutputFolder(demoID int64) error {
	demo, err := a.GetDemo(demoID)
	if err != nil {
		return fmt.Errorf("获取 Demo 信息失败: %w", err)
	}

	demoBaseName := strings.TrimSuffix(demo.FileName, ".dem")
	outputDir := filepath.Join(a.config.OutputFolder, demoBaseName)

	// Create folder if not exists
	os.MkdirAll(outputDir, 0755)

	return exec.Command("explorer", outputDir).Start()
}

func (a *App) runRecording(ctx context.Context, demoID int64, playerSteamID uint64, roundNumber int) {
	runtime.EventsEmit(a.ctx, "recording:start", nil)

	// Get demo info
	demo, err := a.GetDemo(demoID)
	if err != nil {
		a.emitError(fmt.Errorf("获取 Demo 信息失败: %w", err))
		return
	}

	// Get round info
	var startTick, endTick int
	err = a.db.QueryRow(`
		SELECT start_tick, end_tick FROM rounds
		WHERE demo_id = ? AND round_number = ?
	`, demoID, roundNumber).Scan(&startTick, &endTick)
	if err != nil {
		a.emitError(fmt.Errorf("获取回合信息失败: %w", err))
		return
	}

	// Get player name
	var playerName string
	a.db.QueryRow("SELECT name FROM players WHERE demo_id = ? AND steam_id = ?", demoID, playerSteamID).Scan(&playerName)
	if playerName == "" {
		playerName = fmt.Sprintf("%d", playerSteamID)
	}

	// Create output directory
	demoBaseName := strings.TrimSuffix(demo.FileName, ".dem")
	outputDir := filepath.Join(a.config.OutputFolder, demoBaseName, fmt.Sprintf("%s_%d_round%d", playerName, playerSteamID, roundNumber))
	os.MkdirAll(outputDir, 0755)

	videoPath := filepath.Join(outputDir, "recording.mp4")
	framesDir := filepath.Join(outputDir, "frames")

	a.emitLog(fmt.Sprintf("开始录制: %s, 玩家: %s, 回合: %d", demo.FileName, playerName, roundNumber))
	a.emitLog(fmt.Sprintf("Tick 范围: %d - %d", startTick, endTick))
	a.emitLog(fmt.Sprintf("输出目录: %s", outputDir))

	// Step 1: Record with HLAE
	a.emitProgress(10, "启动 HLAE 录制...")
	err = a.recordWithHLAE(ctx, demo.FilePath, playerSteamID, startTick, endTick, videoPath)
	if err != nil {
		a.emitError(fmt.Errorf("HLAE 录制失败: %w", err))
		return
	}

	// Check if cancelled
	select {
	case <-ctx.Done():
		a.emitLog("录制已取消")
		return
	default:
	}

	// Step 2: Extract frames with FFmpeg
	a.emitProgress(60, "提取帧...")
	frameCount, err := a.extractFrames(ctx, videoPath, framesDir)
	if err != nil {
		a.emitError(fmt.Errorf("帧提取失败: %w", err))
		return
	}

	a.emitLog(fmt.Sprintf("提取了 %d 帧", frameCount))

	// Step 3: Generate data.json
	a.emitProgress(90, "生成数据文件...")
	err = a.generateDataJSON(outputDir, demo, playerSteamID, playerName, roundNumber, startTick, endTick, frameCount)
	if err != nil {
		a.emitError(fmt.Errorf("生成数据失败: %w", err))
		return
	}

	// Update task status
	a.db.Exec(`
		INSERT OR REPLACE INTO recording_tasks (demo_id, player_steam_id, round_number, status, output_path, completed_at)
		VALUES (?, ?, ?, 'completed', ?, CURRENT_TIMESTAMP)
	`, demoID, playerSteamID, roundNumber, outputDir)

	a.emitProgress(100, "完成")
	a.emitLog("========================================")
	a.emitLog("         录制完成!")
	a.emitLog("========================================")
	a.emitLog(fmt.Sprintf("输出: %s", outputDir))
	a.emitLog(fmt.Sprintf("帧数: %d", frameCount))

	runtime.EventsEmit(a.ctx, "recording:complete", nil)
}

func (a *App) recordWithHLAE(ctx context.Context, demoPath string, playerSteamID uint64, startTick, endTick int, outputPath string) error {
	// Use CSDM's CLI tool to do the actual HLAE recording.
	// This delegates all the complexity (HLAE launch, WebSocket server, JSON actions,
	// mirv_streams setup, FFmpeg encoding) to CSDM which handles it correctly.
	csdmCLI, err := a.resolveCSDMCLI()
	if err != nil {
		return err
	}

	outputDir := filepath.Dir(outputPath)
	if err := os.MkdirAll(outputDir, 0755); err != nil {
		return fmt.Errorf("创建输出目录失败: %w", err)
	}

	if err := a.ensureDemoAnalyzedWithCSDM(ctx, csdmCLI, demoPath); err != nil {
		return err
	}

	// Kill any existing processes
	a.emitLog("关闭现有 CS2 进程...")
	hiddenCmd("taskkill", "/F", "/IM", "cs2.exe", "/T").Run()
	hiddenCmd("taskkill", "/F", "/IM", "hlae.exe", "/T").Run()
	hiddenCmd("taskkill", "/F", "/IM", "AfxHookSource2.exe", "/T").Run()
	time.Sleep(5 * time.Second)

	// Install server plugin (CSDM CLI should do this too, but ensure it)
	a.ensureServerPlugin()

	// Normalize demo path to forward slashes (CSDM convention)
	demoPathSlash := filepath.ToSlash(demoPath)
	recordingWidth, recordingHeight := effectiveRecordingResolution(a.config.Width, a.config.Height)
	recordingSpeed := normalizeRecordingSpeed(a.config.Speed)

	if recordingWidth != a.config.Width || recordingHeight != a.config.Height {
		a.emitLog(fmt.Sprintf(
			"CSDM 录制阶段使用兼容分辨率 %dx%d，导出阶段仍缩放回 %dx%d",
			recordingWidth,
			recordingHeight,
			a.config.Width,
			a.config.Height,
		))
	}
	a.emitLog(fmt.Sprintf("录制速度通过 cfg 注入 demo_timescale=%d（当前安装版 CSDM 不支持 --speed）", recordingSpeed))
	a.emitLog("FFmpeg 输出使用 yuv420p + faststart，提升 Windows 播放器兼容性")

	// Build CSDM CLI command - same format as cli-generate-hlae-video.mjs
	cliArgs := []string{
		"video",
		demoPathSlash,
		fmt.Sprintf("%d", startTick),
		fmt.Sprintf("%d", endTick),
		"--recording-system", "HLAE",
		"--recording-output", "video",
		"--encoder-software", "FFmpeg",
		"--framerate", fmt.Sprintf("%d", a.config.Framerate),
		"--width", fmt.Sprintf("%d", recordingWidth),
		"--height", fmt.Sprintf("%d", recordingHeight),
		"--ffmpeg-video-codec", "libx264",
		"--ffmpeg-crf", "23",
		"--ffmpeg-video-container", "mp4",
		"--ffmpeg-output-parameters", "-pix_fmt yuv420p -movflags +faststart",
		"--output", outputDir,
		"--focus-player", fmt.Sprintf("%d", playerSteamID),
		"--close-game-after-recording",
		"--no-concatenate-sequences",
		"--cfg", fmt.Sprintf("sv_cheats 1; cl_draw_only_deathnotices 0; demo_timescale %d", recordingSpeed),
	}
	cmdArgs := append(append([]string{}, csdmCLI.ArgsPrefix...), cliArgs...)

	a.emitLog(fmt.Sprintf("调用 CSDM CLI 录制: %s", csdmCLI.Display))
	a.emitLog(fmt.Sprintf("命令: %s %s", csdmCLI.Command, strings.Join(cmdArgs, " ")))

	cmd := exec.CommandContext(ctx, csdmCLI.Command, cmdArgs...)
	cmd.Dir = csdmCLI.WorkingDir
	cmd.Env = csdmCLI.Env

	// Capture output in real-time
	stdout, _ := cmd.StdoutPipe()
	stderr, _ := cmd.StderrPipe()

	if err := cmd.Start(); err != nil {
		return fmt.Errorf("启动 CSDM CLI 失败: %w", err)
	}
	a.emitLog(fmt.Sprintf("CSDM CLI PID: %d", cmd.Process.Pid))

	// Stream stdout
	go func() {
		buf := make([]byte, 4096)
		for {
			n, err := stdout.Read(buf)
			if n > 0 {
				lines := strings.Split(strings.TrimSpace(string(buf[:n])), "\n")
				for _, line := range lines {
					line = strings.TrimSpace(line)
					if line != "" {
						a.emitLog(fmt.Sprintf("[CSDM] %s", line))
					}
				}
			}
			if err != nil {
				return
			}
		}
	}()

	// Stream stderr
	go func() {
		buf := make([]byte, 4096)
		for {
			n, err := stderr.Read(buf)
			if n > 0 {
				lines := strings.Split(strings.TrimSpace(string(buf[:n])), "\n")
				for _, line := range lines {
					line = strings.TrimSpace(line)
					if line != "" {
						a.emitLog(fmt.Sprintf("[CSDM-ERR] %s", line))
					}
				}
			}
			if err != nil {
				return
			}
		}
	}()

	// Wait for CSDM CLI to finish (it handles everything including CS2 exit)
	a.emitLog("等待 CSDM CLI 录制完成...")
	if err := cmd.Wait(); err != nil {
		a.emitLog(fmt.Sprintf("CSDM CLI 退出错误: %v", err))
		// Don't return error immediately - check if video was generated anyway
	} else {
		a.emitLog("CSDM CLI 录制完成")
	}

	// Find the generated video file
	// CSDM outputs video to its own output directory, we need to find and copy it
	time.Sleep(2 * time.Second)

	// Check if video exists at outputPath (direct output)
	if info, err := os.Stat(outputPath); err == nil && info.Size() > 0 {
		a.emitLog(fmt.Sprintf("录制成功！文件大小: %.1f MB", float64(info.Size())/1024/1024))
		return nil
	}

	// Search for video in output directory and common CSDM output locations
	searchDirs := []string{
		outputDir,
		filepath.Join(os.Getenv("USERPROFILE"), ".csdm", "output"),
		filepath.Join(os.Getenv("USERPROFILE"), ".csdm-dev", "output"),
	}

	var foundVideo string
	var newestTime time.Time

	for _, dir := range searchDirs {
		entries, err := os.ReadDir(dir)
		if err != nil {
			continue
		}
		for _, e := range entries {
			fullPath := filepath.Join(dir, e.Name())
			if e.IsDir() {
				// Search one level deep
				subEntries, err := os.ReadDir(fullPath)
				if err != nil {
					continue
				}
				for _, se := range subEntries {
					if !se.IsDir() && (strings.HasSuffix(se.Name(), ".mp4") || strings.HasSuffix(se.Name(), ".avi")) {
						subPath := filepath.Join(fullPath, se.Name())
						if info, err := os.Stat(subPath); err == nil {
							if time.Since(info.ModTime()) < 10*time.Minute && info.ModTime().After(newestTime) {
								newestTime = info.ModTime()
								foundVideo = subPath
							}
						}
					}
				}
			} else if strings.HasSuffix(e.Name(), ".mp4") || strings.HasSuffix(e.Name(), ".avi") {
				if info, err := os.Stat(fullPath); err == nil {
					if time.Since(info.ModTime()) < 10*time.Minute && info.ModTime().After(newestTime) {
						newestTime = info.ModTime()
						foundVideo = fullPath
					}
				}
			}
		}
	}

	if foundVideo != "" {
		a.emitLog(fmt.Sprintf("找到视频: %s", foundVideo))
		// Copy to expected output path
		if foundVideo != outputPath {
			src, err := os.Open(foundVideo)
			if err != nil {
				return fmt.Errorf("打开视频文件失败: %w", err)
			}
			defer src.Close()
			dst, err := os.Create(outputPath)
			if err != nil {
				return fmt.Errorf("创建输出文件失败: %w", err)
			}
			defer dst.Close()
			written, err := io.Copy(dst, src)
			if err != nil {
				return fmt.Errorf("复制视频文件失败: %w", err)
			}
			a.emitLog(fmt.Sprintf("视频已复制到: %s (%.1f MB)", outputPath, float64(written)/1024/1024))
		}
		return nil
	}

	a.emitLog("警告: 未找到录制视频文件")
	// List output directory contents for debugging
	if entries, err := os.ReadDir(outputDir); err == nil {
		for _, e := range entries {
			a.emitLog(fmt.Sprintf("  输出目录文件: %s", e.Name()))
		}
	}
	return fmt.Errorf("CSDM CLI 录制完成但未找到视频文件")
}

// ensureServerPlugin installs the CS2 server plugin EVERY TIME before recording.
// CSDM uninstalls the plugin after each recording, so we must reinstall it every time.
// Steps: 1) Copy server.dll to csgo/csdm/bin/ 2) Modify gameinfo.gi to register plugin
func (a *App) ensureServerPlugin() {
	// CS2 path: .../game/bin/win64/cs2.exe -> .../game
	gameDir := filepath.Dir(filepath.Dir(filepath.Dir(a.config.CS2Path)))
	pluginDir := filepath.Join(gameDir, "csgo", "csdm", "bin")
	pluginPath := filepath.Join(pluginDir, "server.dll")

	// Step 1: Always copy server.dll (it may have been deleted by CSDM uninstall)
	a.emitLog("安装 CS2 服务器插件...")

	// Find server.dll source from multiple locations
	exePath, _ := os.Executable()
	exeDir := filepath.Dir(exePath)
	homeDir, _ := os.UserHomeDir()

	serverDllSources := []string{
		filepath.Join(exeDir, "static", "cs2", "server.dll"),
		filepath.Join(homeDir, ".csdm", "cs2", "server.dll"),
	}

	// Walk up from exe dir to find static/cs2/server.dll
	dir := exeDir
	for i := 0; i < 5; i++ {
		candidate := filepath.Join(dir, "static", "cs2", "server.dll")
		serverDllSources = append(serverDllSources, candidate)
		dir = filepath.Dir(dir)
	}

	var copied bool
	for _, src := range serverDllSources {
		if _, err := os.Stat(src); err == nil {
			os.MkdirAll(pluginDir, 0755)
			srcData, err := os.ReadFile(src)
			if err != nil {
				continue
			}
			if err := os.WriteFile(pluginPath, srcData, 0644); err != nil {
				a.emitLog(fmt.Sprintf("复制 server.dll 失败: %v", err))
				continue
			}
			a.emitLog(fmt.Sprintf("已安装 server.dll (来源: %s)", src))
			copied = true
			break
		}
	}

	if !copied {
		a.emitLog("错误: 找不到 server.dll，插件无法安装!")
		a.emitLog("请将 server.dll 放到: " + filepath.Join(exeDir, "static", "cs2", "server.dll"))
	}

	// Step 2: Ensure gameinfo.gi has csgo/csdm registered
	gameInfoPath := filepath.Join(gameDir, "csgo", "gameinfo.gi")
	if data, err := os.ReadFile(gameInfoPath); err == nil {
		content := string(data)
		if !strings.Contains(content, "csgo/csdm") {
			a.emitLog("注册插件到 gameinfo.gi...")
			newContent := strings.Replace(content, "Game\tcsgo", "Game\tcsgo/csdm\n\t\t\tGame\tcsgo", 1)
			os.WriteFile(gameInfoPath+".backup", data, 0644)
			os.WriteFile(gameInfoPath, []byte(newContent), 0644)
			a.emitLog("gameinfo.gi 已更新")
		}
	}
}

// registerFFmpegForHLAE writes ffmpeg.ini so HLAE can find FFmpeg
func (a *App) registerFFmpegForHLAE() {
	if a.config.FFmpegPath == "" {
		return
	}
	hlaeDir := filepath.Dir(a.config.HLAEPath)
	ffmpegDir := filepath.Join(hlaeDir, "ffmpeg")
	os.MkdirAll(ffmpegDir, 0755)
	iniPath := filepath.Join(ffmpegDir, "ffmpeg.ini")
	iniContent := fmt.Sprintf("[Ffmpeg]\nPath=%s", a.config.FFmpegPath)
	os.WriteFile(iniPath, []byte(iniContent), 0644)
}

// generateJSONActions creates JSON actions file for the CS2 server plugin.
// This replaces VDM files. The server plugin reads demo.dem.json and executes
// commands at specified ticks.
func (a *App) generateJSONActions(playerSteamID uint64, startTick, endTick int, escOutputDir string, outputPath string) string {
	escOutputPath := strings.ReplaceAll(outputPath, "\\", "/")
	tickrate := 64 // CS2 default
	setupTick := startTick - tickrate
	if setupTick < 64 {
		setupTick = 64
	}

	type Action struct {
		Tick int    `json:"tick"`
		Cmd  string `json:"cmd"`
	}
	type Sequence struct {
		Actions []Action `json:"actions"`
	}

	var actions []Action
	addCmd := func(tick int, cmd string) {
		if tick < 64 {
			tick = 64
		}
		actions = append(actions, Action{Tick: tick, Cmd: cmd})
	}

	// === Mandatory commands at tick 64 (minimum valid tick) ===
	addCmd(64, "sv_cheats 1")
	addCmd(64, "volume 1")
	addCmd(64, "cl_hud_telemetry_frametime_show 0")
	addCmd(64, "cl_hud_telemetry_net_misdelivery_show 0")
	addCmd(64, "cl_hud_telemetry_ping_show 0")
	addCmd(64, "cl_hud_telemetry_serverrecvmargin_graph_show 0")
	addCmd(64, "cl_trueview_show_status 0")
	addCmd(64, "r_show_build_info 0")
	addCmd(64, "mirv_streams record screen enabled 1")
	addCmd(64, "cl_draw_only_deathnotices 0")

	// Speed setting at tick 64 (only demo_timescale; host_timescale would compound)
	addCmd(64, fmt.Sprintf("demo_timescale %d", a.config.Speed))

	// === Stream setup at setupTick ===
	addCmd(setupTick, "mirv_streams record startMovieWav 0")
	addCmd(setupTick, fmt.Sprintf("mirv_streams record name \"%s\"", escOutputDir))
	addCmd(setupTick, "mirv_deathmsg clear")

	// FFmpeg preset
	presetName := "csdmPreset1"
	presetParams := fmt.Sprintf("-c:v libx264 -preset ultrafast -crf 23 {QUOTE}%s{QUOTE}", escOutputPath)
	addCmd(setupTick, fmt.Sprintf("mirv_streams settings add ffmpeg %s \"%s\"", presetName, presetParams))
	addCmd(setupTick, fmt.Sprintf("mirv_streams record screen settings %s", presetName))

	// Framerate
	addCmd(setupTick, fmt.Sprintf("mirv_streams record fps %d", a.config.Framerate))

	// === Pause playback before recording for mirv_streams sync (CSDM standard) ===
	addCmd(startTick-4, "pause_playback")

	// === SkipAhead at tick 68 to setupTick-1 ===
	skipToTick := setupTick - 1
	if skipToTick < 64 {
		skipToTick = 64
	}
	addCmd(68, fmt.Sprintf("demo_gototick %d 1", skipToTick))

	// === Spec player (spec_mode first, then spec_player after a few ticks) ===
	addCmd(startTick, "spec_mode 1")
	addCmd(startTick+4, fmt.Sprintf("spec_player x%d", playerSteamID))

	// === Recording start/stop ===
	addCmd(startTick, "mirv_streams record start")
	addCmd(endTick, "mirv_streams record end")

	// === Dump console for debugging (before quit) ===
	addCmd(endTick+32, fmt.Sprintf("condump %s/hlae_console_log", escOutputDir))

	// === Quit ===
	addCmd(endTick+64, "quit")

	seq := Sequence{Actions: actions}
	data, _ := json.MarshalIndent([]Sequence{seq}, "", "  ")
	return string(data)
}

func (a *App) extractFrames(ctx context.Context, videoPath, framesDir string) (int, error) {
	os.MkdirAll(framesDir, 0755)

	// Check if FFmpeg exists
	if _, err := os.Stat(a.config.FFmpegPath); os.IsNotExist(err) {
		return 0, fmt.Errorf("FFmpeg 不存在: %s", a.config.FFmpegPath)
	}

	args := []string{
		"-y",
		"-i", videoPath,
		"-vf", fmt.Sprintf("fps=%d,scale=%d:%d", a.config.Framerate, a.config.Width, a.config.Height),
		"-q:v", "2",
		filepath.Join(framesDir, "frame_%06d.jpg"),
	}

	cmd := exec.CommandContext(ctx, a.config.FFmpegPath, args...)
	output, err := cmd.CombinedOutput()
	if err != nil {
		a.emitLog(fmt.Sprintf("FFmpeg 输出: %s", string(output)))
		return 0, err
	}

	// Count frames
	files, _ := filepath.Glob(filepath.Join(framesDir, "*.jpg"))
	return len(files), nil
}

func (a *App) generateDataJSON(outputDir string, demo *DemoRecord, playerSteamID uint64, playerName string, roundNumber, startTick, endTick, frameCount int) error {
	// Get player positions from parser
	a.emitLog("提取玩家位置数据...")
	p := parser.NewParser(demo.FilePath)
	playerStates, err := p.GetPlayerStatesAtTick(startTick, endTick, playerSteamID)
	if err != nil {
		a.emitLog(fmt.Sprintf("警告: 无法获取玩家位置: %v", err))
		playerStates = nil
	} else {
		a.emitLog(fmt.Sprintf("提取了 %d 个 tick 的位置数据", len(playerStates)))
	}

	// Convert player states to simple format for JSON
	var positions []map[string]interface{}
	for _, state := range playerStates {
		pos := map[string]interface{}{
			"tick":          state.Tick,
			"pos_x":         state.PosX,
			"pos_y":         state.PosY,
			"pos_z":         state.PosZ,
			"yaw":           state.Yaw,
			"pitch":         state.Pitch,
			"velocity_x":    state.VelocityX,
			"velocity_y":    state.VelocityY,
			"velocity_z":    state.VelocityZ,
			"health":        state.Health,
			"armor":         state.Armor,
			"active_weapon": state.ActiveWeapon,
			"is_ducking":    state.IsDucking,
			"is_scoped":     state.IsScoped,
			"is_walking":    state.IsWalking,
			"is_in_air":     state.IsInAir,
			"key_forward":   state.KeyForward,
			"key_back":      state.KeyBack,
			"key_left":      state.KeyLeft,
			"key_right":     state.KeyRight,
			"key_jump":      state.KeyJump,
			"key_duck":      state.KeyDuck,
			"key_attack":    state.KeyAttack,
			"key_attack2":   state.KeyAttack2,
			"key_reload":    state.KeyReload,
		}
		positions = append(positions, pos)
	}

	data := map[string]interface{}{
		"demo_checksum":    demo.Checksum,
		"demo_file":        demo.FileName,
		"map_name":         demo.MapName,
		"tick_rate":        demo.TickRate,
		"player_steam_id":  playerSteamID,
		"player_name":      playerName,
		"round_number":     roundNumber,
		"start_tick":       startTick,
		"end_tick":         endTick,
		"total_frames":     frameCount,
		"framerate":        a.config.Framerate,
		"width":            a.config.Width,
		"height":           a.config.Height,
		"generated_at":     time.Now().Format(time.RFC3339),
		"player_positions": positions,
	}

	jsonData, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		return err
	}

	return os.WriteFile(filepath.Join(outputDir, "data.json"), jsonData, 0644)
}

// ============================================================
// Visualization
// ============================================================

// LaunchVisualizer launches the Python visualization tool for a recording
func (a *App) LaunchVisualizer(folderPath string) error {
	if folderPath == "" {
		return fmt.Errorf("未指定文件夹路径")
	}

	// Check if folder exists
	if _, err := os.Stat(folderPath); os.IsNotExist(err) {
		return fmt.Errorf("文件夹不存在: %s", folderPath)
	}

	// Check if data.json exists
	dataJsonPath := filepath.Join(folderPath, "data.json")
	if _, err := os.Stat(dataJsonPath); os.IsNotExist(err) {
		return fmt.Errorf("data.json 不存在: %s", dataJsonPath)
	}

	// Find visualizer script
	exePath, _ := os.Executable()
	exeDir := filepath.Dir(exePath)

	// Try multiple possible locations
	visualizerPaths := []string{
		filepath.Join(exeDir, "scripts", "visualize_playback_pygame.py"),
		filepath.Join(exeDir, "visualize_playback_pygame.py"),
		"F:/cs/csdata/win-unpacked/win-unpacked/resources/app/scripts/visualize_playback_pygame.py",
	}

	var visualizerPath string
	for _, p := range visualizerPaths {
		if _, err := os.Stat(p); err == nil {
			visualizerPath = p
			break
		}
	}

	if visualizerPath == "" {
		return fmt.Errorf("找不到可视化脚本 visualize_playback_pygame.py")
	}

	a.emitLog(fmt.Sprintf("启动可视化: %s", folderPath))

	// Launch Python script
	cmd := exec.Command("python", visualizerPath, folderPath)
	cmd.Dir = filepath.Dir(visualizerPath)

	err := cmd.Start()
	if err != nil {
		return fmt.Errorf("启动可视化失败: %w", err)
	}

	return nil
}

// GetRecordingOutputs returns all recording output folders for a demo
func (a *App) GetRecordingOutputs(demoID int64) ([]string, error) {
	demo, err := a.GetDemo(demoID)
	if err != nil {
		return nil, err
	}

	demoBaseName := strings.TrimSuffix(demo.FileName, ".dem")
	outputDir := filepath.Join(a.config.OutputFolder, demoBaseName)

	if _, err := os.Stat(outputDir); os.IsNotExist(err) {
		return nil, nil // No outputs yet
	}

	var outputs []string
	entries, err := os.ReadDir(outputDir)
	if err != nil {
		return nil, err
	}

	for _, entry := range entries {
		if entry.IsDir() {
			// Check if it has data.json (is a valid recording)
			dataPath := filepath.Join(outputDir, entry.Name(), "data.json")
			if _, err := os.Stat(dataPath); err == nil {
				outputs = append(outputs, filepath.Join(outputDir, entry.Name()))
			}
		}
	}

	return outputs, nil
}

// ============================================================
// Event Emitting
// ============================================================

func (a *App) emitLog(text string) {
	runtime.EventsEmit(a.ctx, "recording:log", map[string]interface{}{
		"text": fmt.Sprintf("[%s] %s", time.Now().Format("15:04:05"), text),
	})
}

func (a *App) emitProgress(percent float64, message string) {
	runtime.EventsEmit(a.ctx, "recording:progress", map[string]interface{}{
		"percent": percent,
		"message": message,
	})
}

func (a *App) emitError(err error) {
	a.emitLog(fmt.Sprintf("错误: %v", err))
	runtime.EventsEmit(a.ctx, "recording:error", map[string]interface{}{
		"error": err.Error(),
	})
}

// Helper function to convert bool to int for SQLite
func boolToInt(b bool) int {
	if b {
		return 1
	}
	return 0
}
