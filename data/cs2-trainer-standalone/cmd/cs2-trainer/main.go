package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"syscall"
	"time"

	"cs2-trainer/internal/config"
	"cs2-trainer/internal/extractor"
	"cs2-trainer/internal/generator"
	"cs2-trainer/internal/hlae"
	"cs2-trainer/internal/parser"
	"cs2-trainer/internal/wininject"
)

var version = "1.3.0"

// demoCount tracks how many demos have produced actual recordings (success > 0).
// Used to trigger periodic DWM restart every N demos with real work.
var demoCount int

func main() {
	configPath := flag.String("config", "config/settings.json", "Path to config file")
	demoPath := flag.String("demo", "", "Path to demo file (required unless -demo-folder)")
	demoFolder := flag.String("demo-folder", "", "Path to folder containing .dem files (batch mode)")
	outputDir := flag.String("output", "", "Output directory (optional)")
	parseOnly := flag.Bool("parse-only", false, "Only parse demo, don't record")
	maxKills := flag.Int("max-kills", 0, "Maximum kills to process (0 = all)")
	skipRecord := flag.Bool("skip-record", false, "Skip HLAE recording (process existing frames)")
	videoOnly := flag.Bool("video-only", false, "Output video only, skip frame extraction and training data")
	showVersion := flag.Bool("version", false, "Show version")

	roundMode := flag.Bool("round-mode", false, "Export training data per round (CSDM-compatible format)")
	playerID := flag.String("player", "", "Target player Steam ID (64-bit) for round mode")
	roundNumbers := flag.String("rounds", "", "Comma-separated round numbers to process (e.g., 1,2,3)")

	flag.Parse()

	if *showVersion {
		fmt.Printf("CS2 Training Data Recorder v%s\n", version)
		return
	}

	if *demoPath == "" && *demoFolder == "" {
		printUsage()
		os.Exit(1)
	}

	ctx, cancel := context.WithCancel(context.Background())
	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)
	go func() {
		<-sigCh
		fmt.Println("\nInterrupted, cleaning up...")
		cancel()
	}()

	cfg := loadConfig(*configPath)

	if *outputDir != "" {
		cfg.OutputFolder = *outputDir
	}

	printBanner()

	// Batch folder mode
	if *demoFolder != "" {
		if err := processDemoFolder(ctx, cfg, *demoFolder, *playerID, *roundNumbers, *parseOnly, *videoOnly, *maxKills, *skipRecord, *roundMode); err != nil {
			fmt.Printf("\nError: %v\n", err)
			os.Exit(1)
		}
		return
	}

	// Single demo mode
	absDemo, _ := filepath.Abs(*demoPath)
	if _, err := os.Stat(absDemo); os.IsNotExist(err) {
		fmt.Printf("Error: Demo file not found: %s\n", absDemo)
		os.Exit(1)
	}

	fmt.Printf("Demo: %s\n", absDemo)
	fmt.Printf("Output: %s\n", cfg.OutputFolder)
	if *videoOnly {
		fmt.Println("Mode: Video Only - alive POV only")
	}
	fmt.Println()

	var err error
	if *roundMode {
		err = runRoundMode(ctx, cfg, absDemo, *playerID, *roundNumbers, *parseOnly, *videoOnly)
	} else {
		err = runKillMode(ctx, cfg, absDemo, *parseOnly, *skipRecord, *videoOnly, *maxKills)
	}

	if err != nil {
		fmt.Printf("\nError: %v\n", err)
		os.Exit(1)
	}
}

func printUsage() {
	fmt.Println("CS2 Training Data Recorder - Standalone Edition")
	fmt.Println()
	fmt.Println("Usage:")
	fmt.Println("  cs2-trainer -demo <demo_file.dem> [options]")
	fmt.Println("  cs2-trainer -demo-folder <folder> [options]  (batch mode)")
	fmt.Println()
	fmt.Println("Modes:")
	fmt.Println("  Kill Mode (default): Extract training data around kills")
	fmt.Println("  Round Mode (-round-mode): Record per-player per-round (alive-only with -video-only)")
	fmt.Println()
	flag.PrintDefaults()
	fmt.Println()
	fmt.Println("Examples:")
	fmt.Println("  # Single demo - video only (all players, alive POV, all rounds)")
	fmt.Println("  cs2-trainer -demo match.dem -round-mode -video-only")
	fmt.Println()
	fmt.Println("  # Folder batch - video only for all demos")
	fmt.Println("  cs2-trainer -demo-folder E:\\demos\\ -round-mode -video-only")
	fmt.Println()
	fmt.Println("  # Round mode - specific player and rounds")
	fmt.Println("  cs2-trainer -demo match.dem -round-mode -player 76561198123456789 -rounds 1,2,3")
	fmt.Println()
	fmt.Println("  # Kill mode - highlight video (first 20 kills)")
	fmt.Println("  cs2-trainer -demo match.dem -video-only -max-kills 20")
	fmt.Println()
	fmt.Println("  # Parse only - analyze demo without recording")
	fmt.Println("  cs2-trainer -demo match.dem -parse-only")
}

func loadConfig(path string) *config.Config {
	cfg, err := config.Load(path)
	if err == nil {
		return cfg
	}

	exePath, _ := os.Executable()
	exeDir := filepath.Dir(exePath)
	cfg, err = config.Load(filepath.Join(exeDir, path))
	if err == nil {
		return cfg
	}

	fmt.Printf("Warning: Could not load config, using defaults\n")

	return &config.Config{
		CS2Path:      `F:\Program Files (x86)\Steam\steamapps\common\Counter-Strike Global Offensive\game\bin\win64\cs2.exe`,
		HLAEPath:     filepath.Join(exeDir, "deps", "hlae", "HLAE.exe"),
		FFmpegPath:   filepath.Join(exeDir, "deps", "ffmpeg", "ffmpeg.exe"),
		OutputFolder: filepath.Join(exeDir, "output"),
		Recording: config.Recording{
			Framerate:         10,
			Width:             640,
			Height:            480,
			BeforeKillSeconds: 5,
			AfterKillSeconds:  2,
		},
	}
}

func printBanner() {
	fmt.Println("╔════════════════════════════════════════════════════════╗")
	fmt.Println("║   CS2 Training Data Recorder - Standalone Edition      ║")
	fmt.Printf("║   Version %s                                          ║\n", version)
	fmt.Println("╚════════════════════════════════════════════════════════╝")
	fmt.Println()
}

// ============================================================
// Batch Folder Processing
// ============================================================

func processDemoFolder(ctx context.Context, cfg *config.Config, folderPath, playerID, roundNumbers string, parseOnly, videoOnly bool, maxKills int, skipRecord, roundMode bool) error {
	// Find all .dem and .dem.zst files
	entries, err := os.ReadDir(folderPath)
	if err != nil {
		return fmt.Errorf("failed to read folder: %w", err)
	}

	var demoFiles []string
	for _, e := range entries {
		if e.IsDir() {
			continue
		}
		name := strings.ToLower(e.Name())
		if strings.HasSuffix(name, ".dem") || strings.HasSuffix(name, ".dem.zst") {
			demoFiles = append(demoFiles, e.Name())
		}
	}

	if len(demoFiles) == 0 {
		return fmt.Errorf("no .dem files found in %s", folderPath)
	}

	sort.Strings(demoFiles)
	fmt.Printf("Found %d demo files in: %s\n", len(demoFiles), folderPath)
	fmt.Println()

	var tempFiles []string // track temp decompressed files for cleanup

	for i, demoFile := range demoFiles {
		fmt.Printf("════════════════════════ [%d/%d] %s ════════════════════════\n", i+1, len(demoFiles), demoFile)
		fmt.Println()

		demoFullPath := filepath.Join(folderPath, demoFile)

		// Decompress .zst if needed
		if strings.HasSuffix(strings.ToLower(demoFile), ".zst") {
			decompressed, err := decompressZstd(demoFullPath)
			if err != nil {
				fmt.Printf("  ERROR: Failed to decompress: %v\n", err)
				continue
	}
			tempFiles = append(tempFiles, decompressed)
			demoFullPath = decompressed
			fmt.Printf("  Decompressed: %s\n", demoFullPath)
		}

		absDemo, _ := filepath.Abs(demoFullPath)

		var err error
		if roundMode {
			err = runRoundMode(ctx, cfg, absDemo, playerID, roundNumbers, parseOnly, videoOnly)
		} else {
			err = runKillMode(ctx, cfg, absDemo, parseOnly, skipRecord, videoOnly, maxKills)
		}

		if err != nil {
			fmt.Printf("  ERROR: %v\n", err)
		}


	fmt.Println()
	}

	// Cleanup temp files
	for _, tf := range tempFiles {
		os.Remove(tf)
	}
	if len(tempFiles) > 0 {
		fmt.Printf("Cleaned up %d temporary decompressed files.\n", len(tempFiles))
	}

	fmt.Println("════════════════════════ All demos processed ════════════════════════")
	return nil
}

// decompressZstd decompresses a .dem.zst file to a temp .dem file.
func decompressZstd(zstPath string) (string, error) {
	tmpFile := strings.TrimSuffix(zstPath, ".zst")
	if !strings.HasSuffix(strings.ToLower(tmpFile), ".dem") {
		tmpFile = zstPath + ".decompressed.dem"
	}

	// If already decompressed, skip
	if _, err := os.Stat(tmpFile); err == nil {
		return tmpFile, nil
	}

	cmd := exec.Command("zstd", "-d", "-o", tmpFile, zstPath, "-f")
	output, err := cmd.CombinedOutput()
	if err != nil {
		return "", fmt.Errorf("zstd decompress failed: %w\n%s", err, string(output))
	}

	return tmpFile, nil
}

// ============================================================
// Round Mode - Alive-only POV recording
// ============================================================

func runRoundMode(ctx context.Context, cfg *config.Config, demoPath, playerIDStr, roundNumbersStr string, parseOnly, videoOnly bool) error {
	demoName := strings.TrimSuffix(filepath.Base(demoPath), ".dem")
	outputDir := filepath.Join(cfg.OutputFolder, demoName)

	// Step 1: Parse demo
	fmt.Println("[1/3] Parsing demo file...")
	p := parser.NewParser(demoPath)
	demoData, err := p.Parse()
	if err != nil {
		return fmt.Errorf("failed to parse demo: %w", err)
	}

	fmt.Printf("  Map: %s\n", demoData.MapName)
	fmt.Printf("  TickRate: %.1f\n", demoData.TickRate)
	fmt.Printf("  Players: %d\n", len(demoData.Players))
	fmt.Printf("  Rounds: %d\n", len(demoData.Rounds))
	fmt.Printf("  Kills: %d\n", len(demoData.Kills))

	os.MkdirAll(outputDir, 0755)

	if parseOnly {
		parsedPath := filepath.Join(outputDir, "demo_data.json")
		jsonData, _ := json.MarshalIndent(demoData, "", "  ")
		os.WriteFile(parsedPath, jsonData, 0644)
		fmt.Printf("  Saved: %s\n", parsedPath)
		fmt.Println("\n[parse-only] Done!")
		return nil
	}

	// Determine target players
	var targetPlayers []parser.PlayerInfo
	if playerIDStr != "" {
		playerID, err := strconv.ParseUint(playerIDStr, 10, 64)
		if err != nil {
			return fmt.Errorf("invalid player ID: %w", err)
		}
		for _, player := range demoData.Players {
			if player.SteamID == playerID {
				targetPlayers = append(targetPlayers, player)
				break
	}
		}
		if len(targetPlayers) == 0 {
			return fmt.Errorf("player %d not found in demo", playerID)
		}
	} else {
		targetPlayers = demoData.Players
	}

	// Determine target rounds
	var targetRounds []parser.RoundInfo
	if roundNumbersStr != "" {
		for _, numStr := range strings.Split(roundNumbersStr, ",") {
			num, err := strconv.Atoi(strings.TrimSpace(numStr))
			if err != nil {
				continue
	}
			for _, round := range demoData.Rounds {
				if round.RoundNumber == num {
					targetRounds = append(targetRounds, round)
					break
				}
	}
		}
	} else {
		targetRounds = demoData.Rounds
	}

	if len(targetRounds) == 0 {
		return fmt.Errorf("no valid rounds to process")
	}

	tickRate := demoData.TickRate
	if tickRate == 0 {
		tickRate = 64.0
	}

	fmt.Printf("\n  Processing %d players x %d rounds\n", len(targetPlayers), len(targetRounds))

	// Step 2: Record per (player, round) — alive-only
	if videoOnly {
		fmt.Println("\n[2/3] Recording alive-only POV videos...")
	} else {
		fmt.Println("\n[2/3] Recording and generating training data...")
	}

	dataGen := generator.NewDataGenerator(tickRate, cfg.Recording.Framerate)
	success, skipped, failed := 0, 0, 0

	for _, player := range targetPlayers {
		fmt.Printf("\n  Player: %s (%d)\n", player.Name, player.SteamID)
		accountID := uint32(player.SteamID & 0xFFFFFFFF)

		for _, round := range targetRounds {
			select {
			case <-ctx.Done():
				return ctx.Err()
			default:
	}

			// Skip warmup/knife round (round 1 in standard CS2 match format)
				if round.RoundNumber <= 1 {
					fmt.Printf("    Round %d: warmup/knife, skipping\n", round.RoundNumber)
					skipped++
					continue
				}

				// Determine end tick: death tick if player died, otherwise round end
			aliveEndTick := round.EndTick
			deathTick := getPlayerDeathTick(demoData.Kills, round.RoundNumber, player.SteamID)
			if deathTick > 0 && deathTick < aliveEndTick {
				aliveEndTick = deathTick
				fmt.Printf("    Round %d: player died at tick %d (round ends at %d)\n",
					round.RoundNumber, deathTick, round.EndTick)
	}

			// Skip if alive duration is too short (< 3 seconds of gameplay)
			aliveSeconds := float64(aliveEndTick-round.StartTick) / tickRate
			if aliveSeconds < 3.0 {
				fmt.Printf("    Round %d: alive duration too short (%.1fs), skipping\n", round.RoundNumber, aliveSeconds)
				skipped++
				continue
	}

			roundDirName := fmt.Sprintf("%s_%d_round%d", player.Name, player.SteamID, round.RoundNumber)
			roundDir := filepath.Join(outputDir, roundDirName)
			framesDir := filepath.Join(roundDir, "frames")
			dataJsonPath := filepath.Join(roundDir, "data.json")

			// Skip if already complete
			if !videoOnly && roundIsComplete(framesDir, dataJsonPath) {
				fmt.Printf("    Round %d: already complete, skipping\n", round.RoundNumber)
				skipped++
				continue
	}

			videoPath := filepath.Join(roundDir, "full_round.mp4")
			if videoOnly {
				if info, err := os.Stat(videoPath); err == nil && info.Size() > 0 {
					fmt.Printf("    Round %d: video already exists, skipping\n", round.RoundNumber)
					skipped++
					continue
				}
	}

			os.MkdirAll(roundDir, 0755)

			// Record with HLAE — use aliveEndTick instead of round.EndTick
			if err := recordRoundWithFfmpeg(ctx, cfg, demoPath, roundDir, videoPath, accountID, round.StartTick, aliveEndTick); err != nil {
				fmt.Printf("    Round %d: recording failed: %v\n", round.RoundNumber, err)
				failed++
				continue
	}

			// Video-only mode: keep the video, skip everything else
			if videoOnly {
				if info, err := os.Stat(videoPath); err == nil && info.Size() > 0 {
					durationSec := float64(aliveEndTick-round.StartTick) / tickRate
					fmt.Printf("    Round %d: video saved (%.1fs alive POV) -> %s\n",
						round.RoundNumber, durationSec, videoPath)
					success++
					fmt.Println("    Cooling down 15s...")
					time.Sleep(15 * time.Second)
					continue
				} else {
					fmt.Printf("    Round %d: video not found at %s\n", round.RoundNumber, videoPath)
					failed++
					continue
				}
				success++
				continue
	}

			// Extract frames from video
			frameCount, err := extractor.ExtractFromVideo(cfg.FFmpegPath, videoPath, framesDir, cfg.Recording.Width, cfg.Recording.Height)
			if err != nil {
				fmt.Printf("    Round %d: frame extraction failed: %v\n", round.RoundNumber, err)
				failed++
				continue
	}
			os.Remove(videoPath)
			fmt.Printf("    Round %d: extracted %d frames\n", round.RoundNumber, frameCount)

			// Get player states for this round (re-parse demo)
			states, err := p.GetPlayerStatesForRound(round, player.SteamID)
			if err != nil || len(states) == 0 {
				fmt.Printf("    Round %d: no player states found\n", round.RoundNumber)
				failed++
				continue
	}

			roundData, err := dataGen.GenerateRoundTrainingData(
				demoPath, demoData, round,
				player.SteamID, player.Name, states,
				roundDir, round.StartTick,
			)
			if err != nil {
				fmt.Printf("    Round %d: data generation failed: %v\n", round.RoundNumber, err)
				failed++
				continue
	}

			if err := dataGen.WriteRoundTrainingData(roundData, dataJsonPath); err != nil {
				fmt.Printf("    Round %d: write failed: %v\n", round.RoundNumber, err)
				failed++
				continue
	}

			fmt.Printf("    Round %d: done (%d windows, %d frames)\n",
				round.RoundNumber, roundData.TotalWindows, frameCount)
			success++
		}
	}


	// Only trigger resource cleanup when actual recordings happened.
	// Avoids repeatedly killing Steam/DWM when a demo is already complete.
	if success > 0 {
		hlae.KillSteamWebHelper()
		demoCount++
		if demoCount%3 == 0 {
			hlae.RestartDWM()
		}
	}

	// Step 3: Summary
	fmt.Println("\n[3/3] Complete!")
	fmt.Println()
	if videoOnly {
		fmt.Println("╔════════════════════════════════════════════════════════╗")
		fmt.Println("║           Alive-Only POV Recording Complete!           ║")
		fmt.Println("╚════════════════════════════════════════════════════════╝")
	} else {
		fmt.Println("╔════════════════════════════════════════════════════════╗")
		fmt.Println("║           Training Data Export Complete!               ║")
		fmt.Println("╚════════════════════════════════════════════════════════╝")
	}
	fmt.Printf("Output:   %s\n", outputDir)
	fmt.Printf("Success:  %d\n", success)
	fmt.Printf("Skipped:  %d\n", skipped)
	fmt.Printf("Failed:   %d\n", failed)

	return nil
}

// getPlayerDeathTick returns the tick when a player died in a given round.
// Returns 0 if the player survived the round.
func getPlayerDeathTick(kills []parser.KillEvent, roundNumber int, playerSteamID uint64) int {
	for _, kill := range kills {
		if kill.Round == roundNumber && kill.VictimSteamID == playerSteamID {
			return kill.Tick
		}
	}
	return 0
}

// recordRound launches HLAE to record from startTick to endTick for a specific player.
func recordRound(ctx context.Context, cfg *config.Config, demoPath, roundDir string, playerAccountID uint32, startTick, endTick int) error {
	hlaeCtrl := hlae.NewController(hlae.Config{
		HLAEPath:  cfg.HLAEPath,
		CS2Path:   cfg.CS2Path,
		DemoPath:  demoPath,
		OutputDir: roundDir,
		Width:     cfg.Recording.Width,
		Height:    cfg.Recording.Height,
		Framerate: cfg.Recording.Framerate,
	})

	if err := hlaeCtrl.InstallPlugin(); err != nil {
		fmt.Printf("    [warn] plugin install: %v\n", err)
	}

	vdmGen := hlae.GenerateRoundRecordingVDM(playerAccountID, startTick, endTick)
	vdmContent := vdmGen.Generate()
	if _, err := hlaeCtrl.CopyVDM(vdmContent); err != nil {
		return fmt.Errorf("VDM write failed: %w", err)
	}

	streamOutputPath := filepath.Join(roundDir, "full_round")
	cfgName, err := hlaeCtrl.GenerateCFGForRound(streamOutputPath, startTick-96, playerAccountID, startTick, endTick)
	if err != nil {
		return fmt.Errorf("CFG write failed: %w", err)
	}

	watchdogCfg := hlae.DefaultWatchdogConfig(roundDir)
	watchdogCfg.StuckThreshold = 36

	recordErr := hlaeCtrl.RecordWithRetry(ctx, cfgName, vdmContent, watchdogCfg, 3)

	hlaeCtrl.CleanupVDM()
	hlaeCtrl.CleanupCFG()

	return recordErr
}

func roundIsComplete(framesDir, dataJsonPath string) bool {
	info, err := os.Stat(dataJsonPath)
	if err != nil || info.Size() == 0 {
		return false
	}
	entries, err := os.ReadDir(framesDir)
	if err != nil {
		return false
	}
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(e.Name(), ".jpg") {
			return true
		}
	}
	return false
}

// ============================================================
// Kill Mode - Original per-kill training data extraction
// ============================================================

func runKillMode(ctx context.Context, cfg *config.Config, demoPath string, parseOnly, skipRecord, videoOnly bool, maxKills int) error {
	demoName := strings.TrimSuffix(filepath.Base(demoPath), ".dem")
	outputDir := filepath.Join(cfg.OutputFolder, demoName)

	fmt.Println("[1/5] Parsing demo file...")
	p := parser.NewParser(demoPath)
	demoData, err := p.Parse()
	if err != nil {
		return fmt.Errorf("failed to parse demo: %w", err)
	}

	fmt.Printf("  Map: %s\n", demoData.MapName)
	fmt.Printf("  Total Kills: %d\n", len(demoData.Kills))
	fmt.Printf("  Total Rounds: %d\n", len(demoData.Rounds))

	validKills := filterValidKills(demoData.Kills)
	fmt.Printf("  Valid Kills: %d\n", len(validKills))

	if maxKills > 0 && len(validKills) > maxKills {
		validKills = validKills[:maxKills]
		fmt.Printf("  Processing first %d kills\n", maxKills)
	}

	os.MkdirAll(outputDir, 0755)
	parsedPath := filepath.Join(outputDir, "demo_data.json")
	jsonData, _ := json.MarshalIndent(demoData, "", "  ")
	os.WriteFile(parsedPath, jsonData, 0644)
	fmt.Printf("  Saved parsed data to: %s\n", parsedPath)

	if parseOnly {
		fmt.Println("\n[parse-only] Done!")
		return nil
	}

	tickRate := demoData.TickRate
	if tickRate == 0 {
		tickRate = 64.0
	}

	fmt.Println("\n[2/5] Generating recording sequences...")
	sequences := generateRecordSequences(validKills, cfg.Recording, tickRate)
	fmt.Printf("  Generated %d sequences\n", len(sequences))

	if len(sequences) == 0 {
		return fmt.Errorf("no valid sequences to record")
	}

	vdmGen := hlae.GenerateRecordingVDM(sequences, outputDir, tickRate)
	vdmContent := vdmGen.Generate()

	if !skipRecord {
		fmt.Println("\n[3/5] Recording with HLAE (watchdog enabled)...")

		hlaeCtrl := hlae.NewController(hlae.Config{
			HLAEPath:  cfg.HLAEPath,
			CS2Path:   cfg.CS2Path,
			DemoPath:  demoPath,
			OutputDir: outputDir,
			Width:     cfg.Recording.Width,
			Height:    cfg.Recording.Height,
			Framerate: cfg.Recording.Framerate,
		})

		if err := hlaeCtrl.InstallPlugin(); err != nil {
			fmt.Printf("  Warning: %v\n", err)
		}

		cfgName, err := hlaeCtrl.GenerateCFG(outputDir)
		if err != nil {
			return fmt.Errorf("failed to generate cfg: %w", err)
		}

		if _, err := hlaeCtrl.CopyVDM(vdmContent); err != nil {
			return fmt.Errorf("failed to copy VDM: %w", err)
		}

		framesDir := filepath.Join(outputDir, "frames")
		os.MkdirAll(framesDir, 0755)
		watchdogCfg := hlae.DefaultWatchdogConfig(framesDir)

		maxRetries := 3
		fmt.Printf("  [watchdog] Frame monitoring enabled (stuck threshold: %v)\n",
			time.Duration(watchdogCfg.StuckThreshold)*watchdogCfg.CheckInterval)
		fmt.Printf("  [retry] Max retries: %d\n", maxRetries)

		if err := hlaeCtrl.RecordWithRetry(ctx, cfgName, vdmContent, watchdogCfg, maxRetries); err != nil {
			hlaeCtrl.KillCS2()
			hlaeCtrl.CleanupVDM()
			hlaeCtrl.CleanupCFG()
			return fmt.Errorf("recording failed: %w", err)
		}

		hlaeCtrl.CleanupVDM()
		hlaeCtrl.CleanupCFG()
	} else {
		fmt.Println("\n[3/5] Skipping recording (--skip-record)")
	}

	if videoOnly {
		fmt.Println("\n[4/5] Combining video segments into highlight reel...")
		highlightPath := filepath.Join(outputDir, "highlight.mp4")
		if err := concatVideoSegments(cfg.FFmpegPath, outputDir, highlightPath); err != nil {
			fmt.Printf("  Warning: Failed to combine videos: %v\n", err)
			fmt.Printf("  Individual video segments are in: %s\n", outputDir)
		} else {
			fmt.Printf("  Highlight video saved to: %s\n", highlightPath)
		}

		fmt.Println()
		fmt.Println("╔════════════════════════════════════════════════════════╗")
		fmt.Println("║              Video Recording Complete!                  ║")
		fmt.Println("╚════════════════════════════════════════════════════════╝")
		fmt.Printf("Output: %s\n", outputDir)
		fmt.Printf("Sequences: %d\n", len(sequences))
		return nil
	}

	fmt.Println("\n[4/5] Processing frames...")
	framesInputDir := filepath.Join(outputDir, "frames")
	framesOutputDir := filepath.Join(outputDir, "processed_frames")

	frameExtractor := extractor.NewExtractor(extractor.Config{
		FFmpegPath: cfg.FFmpegPath,
		InputDir:   framesInputDir,
		OutputDir:  framesOutputDir,
		Width:      cfg.Recording.Width,
		Height:     cfg.Recording.Height,
		Quality:    85,
	})

	frameCount, err := frameExtractor.GetFrameCount()
	if err != nil || frameCount == 0 {
		frameCount, err = frameExtractor.ProcessFrames()
		if err != nil {
			fmt.Printf("  Warning: Frame processing error: %v\n", err)
		}
	}
	fmt.Printf("  Processed %d frames\n", frameCount)

	fmt.Println("\n[5/5] Generating training data...")
	dataGen := generator.NewDataGenerator(tickRate, cfg.Recording.Framerate)

	for i, seq := range sequences {
		states, err := p.GetPlayerStatesAtTick(seq.StartTick, seq.EndTick, uint64(seq.PlayerAccountID))
		if err != nil {
			fmt.Printf("  Warning: Could not get states for sequence %d: %v\n", i+1, err)
			continue
		}

		labels := dataGen.GenerateFromStates(states)

		var kill parser.KillEvent
		for _, k := range validKills {
			if k.Tick == seq.KillTick {
				kill = k
				break
	}
		}

		seqData := dataGen.CreateSequenceData(
			seq.SequenceName,
			demoPath,
			demoData.MapName,
			kill,
			seq.StartTick,
			seq.EndTick,
			labels,
		)

		seqDir := filepath.Join(outputDir, fmt.Sprintf("sequence_%03d", i+1))
		os.MkdirAll(seqDir, 0755)
		dataPath := filepath.Join(seqDir, "data.json")
		if err := dataGen.WriteSequenceData(seqData, dataPath); err != nil {
			fmt.Printf("  Warning: Could not write sequence %d: %v\n", i+1, err)
		}
	}

	fmt.Println()
	fmt.Println("╔════════════════════════════════════════════════════════╗")
	fmt.Println("║                   Recording Complete!                   ║")
	fmt.Println("╚════════════════════════════════════════════════════════╝")
	fmt.Printf("Output: %s\n", outputDir)
	fmt.Printf("Sequences: %d\n", len(sequences))
	fmt.Printf("Frames: %d\n", frameCount)

	return nil
}

// concatVideoSegments finds all .mp4 files in dir and concatenates them into a single video.
func concatVideoSegments(ffmpegPath, dir, outputPath string) error {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return fmt.Errorf("failed to read directory: %w", err)
	}

	var mp4Files []string
	for _, e := range entries {
		if !e.IsDir() && strings.HasSuffix(strings.ToLower(e.Name()), ".mp4") {
			mp4Files = append(mp4Files, filepath.Join(dir, e.Name()))
		}
	}

	if len(mp4Files) == 0 {
		return concatFramesToVideo(ffmpegPath, dir, outputPath)
	}

	sort.Strings(mp4Files)

	concatListPath := filepath.Join(dir, "concat_list.txt")
	var sb strings.Builder
	for _, f := range mp4Files {
		sb.WriteString(fmt.Sprintf("file '%s'\n", strings.ReplaceAll(f, "'", "'\\''")))
	}
	if err := os.WriteFile(concatListPath, []byte(sb.String()), 0644); err != nil {
		return fmt.Errorf("failed to write concat list: %w", err)
	}
	defer os.Remove(concatListPath)

	args := []string{
		"-y", "-f", "concat", "-safe", "0",
		"-i", concatListPath,
		"-c", "copy",
		outputPath,
	}
	cmd := exec.Command(ffmpegPath, args...)
	output, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("ffmpeg concat failed: %w\n%s", err, string(output))
	}

	fmt.Printf("  Combined %d video segments\n", len(mp4Files))
	return nil
}

func concatFramesToVideo(ffmpegPath, dir, outputPath string) error {
	framesDir := filepath.Join(dir, "frames")
	if _, err := os.Stat(framesDir); os.IsNotExist(err) {
		framesDir = dir
	}

	entries, err := os.ReadDir(framesDir)
	if err != nil {
		return fmt.Errorf("failed to read frames dir: %w", err)
	}

	var hasTGA, hasPNG bool
	for _, e := range entries {
		ext := strings.ToLower(filepath.Ext(e.Name()))
		if ext == ".tga" {
			hasTGA = true
		}
		if ext == ".png" {
			hasPNG = true
		}
	}

	if !hasTGA && !hasPNG {
		return fmt.Errorf("no video files or raw frames found in %s", dir)
	}

	var inputPattern string
	if hasTGA {
		inputPattern = filepath.Join(framesDir, "*.tga")
	} else {
		inputPattern = filepath.Join(framesDir, "*.png")
	}

	args := []string{
		"-y", "-framerate", "25",
		"-pattern_type", "glob",
		"-i", inputPattern,
		"-c:v", "libx264",
		"-pix_fmt", "yuv420p",
		outputPath,
	}
	cmd := exec.Command(ffmpegPath, args...)
	output, err := cmd.CombinedOutput()
	if err != nil {
		return fmt.Errorf("ffmpeg frame-to-video failed: %w\n%s", err, string(output))
	}

	return nil
}

func filterValidKills(kills []parser.KillEvent) []parser.KillEvent {
	valid := make([]parser.KillEvent, 0)
	for _, kill := range kills {
		if kill.KillerSteamID == kill.VictimSteamID {
			continue
		}
		if kill.KillerSteamID == 0 {
			continue
		}
		if kill.KillerTeam == kill.VictimTeam {
			continue
		}
		valid = append(valid, kill)
	}
	return valid
}

func generateRecordSequences(kills []parser.KillEvent, cfg config.Recording, tickRate float64) []hlae.RecordSequence {
	sequences := make([]hlae.RecordSequence, 0, len(kills))

	ticksBefore := int(float64(cfg.BeforeKillSeconds) * tickRate)
	ticksAfter := int(float64(cfg.AfterKillSeconds) * tickRate)

	for i, kill := range kills {
		accountID := uint32(kill.KillerSteamID & 0xFFFFFFFF)

		seq := hlae.RecordSequence{
			StartTick:       max(1, kill.Tick-ticksBefore),
			EndTick:         kill.Tick + ticksAfter,
			KillTick:        kill.Tick,
			PlayerAccountID: accountID,
			PlayerName:      kill.KillerName,
			SequenceName:    fmt.Sprintf("kill_%03d_%s", i+1, sanitizeWeaponName(kill.Weapon)),
		}
		sequences = append(sequences, seq)
	}

	return sequences
}

func sanitizeWeaponName(weapon string) string {
	weapon = strings.ReplaceAll(weapon, " ", "_")
	weapon = strings.ReplaceAll(weapon, "/", "_")
	return weapon
}

func isWindowVisible(title string) bool {
	cmd := exec.Command("powershell", "-Command",
		fmt.Sprintf("Get-Process | Where-Object {$_.MainWindowTitle -eq '%s'}", title))
	output, err := cmd.Output()
	if err != nil {
		return false
	}
	return strings.TrimSpace(string(output)) != ""
}

func max(a, b int) int {
	if a > b {
		return a
	}
	return b
}

func recordRoundWithFfmpeg(ctx context.Context, cfg *config.Config, demoPath, roundDir, videoPath string, playerAccountID uint32, startTick, endTick int) error {
	hlaeCtrl := hlae.NewController(hlae.Config{
		HLAEPath:    cfg.HLAEPath,
		CS2Path:     cfg.CS2Path,
		DemoPath:    demoPath,
		OutputDir:   roundDir,
		Width:       cfg.Recording.Width,
		Height:      cfg.Recording.Height,
		Framerate:   cfg.Recording.Framerate,
		ExtraParams: "-condebug",
	})

	if err := hlaeCtrl.InstallPlugin(); err != nil {
		fmt.Printf("    [warn] plugin install: %v\n", err)
	}
	if err := hlaeCtrl.InstallServerPlugin(); err != nil {
		fmt.Printf("    [warn] server plugin: %v\n", err)
	}

	jsonPath, err := hlae.GenerateJSONActions(demoPath, playerAccountID, startTick, endTick)
	if err != nil {
		return fmt.Errorf("JSON actions failed: %w", err)
	}
	defer hlae.CleanupJSONActions(demoPath)

	cfgName, err := hlaeCtrl.GenerateCFGForRound(roundDir, startTick-96, playerAccountID, startTick, endTick)
	if err != nil {
		return fmt.Errorf("CFG failed: %w", err)
	}
	defer hlaeCtrl.CleanupCFG()

	hlaeCtrl.KillCS2()
	exec.Command("taskkill", "/F", "/IM", "ffmpeg.exe").Run()
	time.Sleep(2 * time.Second)

	csgoDir := filepath.Join(filepath.Dir(filepath.Dir(filepath.Dir(cfg.CS2Path))), "csgo")
	conLogPath := filepath.Join(csgoDir, "csdm", "console.log")
	os.Remove(conLogPath)

	fmt.Println("  [wgc] Launching CS2 via HLAE...")
	if err := hlaeCtrl.Launch(ctx, cfgName); err != nil {
		hlae.CleanupJSONActions(demoPath)
		hlaeCtrl.CleanupCFG()
		return fmt.Errorf("HLAE launch failed: %w", err)
	}

	readyCh := make(chan struct{})
	go func() {
		for {
			data, err := os.ReadFile(conLogPath)
			if err == nil && strings.Contains(string(data), "Host activate: Playing Demo") {
				fmt.Println("  [wgc] Demo fully loaded, starting capture...")
				close(readyCh)
				return
	}
			select {
			case <-readyCh:
				return
			case <-time.After(500 * time.Millisecond):
	}
		}
	}()

	fmt.Println("  [wgc] Waiting for CS2 window + demo load...")
	var wgcCmd *exec.Cmd
	var ffmpegCmd *exec.Cmd
	for i := 0; i < 60; i++ {
		time.Sleep(2 * time.Second)
		winVisible := isWindowVisible("Counter-Strike 2")
		ready := false
		select {
		case <-readyCh:
			ready = true
		default:
		}
		if winVisible && ready {
			exePath, _ := os.Executable()
			wgcPath := filepath.Join(filepath.Dir(exePath), "deps", "wgc", "WgcCapture.exe")
			durationSec := float64(endTick+16-startTick+96)/64.0 + 3.5
				wgcCmd, ffmpegCmd, err = startWgcPipeline(wgcPath, cfg.FFmpegPath, "Counter-Strike 2", cfg.Recording.Framerate, videoPath, durationSec)
			if err != nil {
				hlaeCtrl.KillCS2()
				hlae.CleanupJSONActions(demoPath)
				hlaeCtrl.CleanupCFG()
				return fmt.Errorf("WGC capture start failed: %w", err)
	}
			fmt.Println("  [wgc] Capture started, recording demo...")
			// Inject console commands via Win32 SendInput/PostMessage (most reliable)
			go func() {
				time.Sleep(1 * time.Second)
				if err := wininject.HideDemoUI(); err != nil {
					fmt.Printf("  [winject] %v\n", err)
				} else {
					fmt.Println("  [winject] demoui false, cl_drawhud 0 injected via console")
				}
			}()
			// Backup kill: ensure CS2 dies even if mirv_cmd quit fails
			go func() {
				aliveMax := float64(endTick-startTick)/64.0 + 1.5
				time.Sleep(time.Duration(aliveMax) * time.Second)
				if ffmpegCmd != nil && ffmpegCmd.Process != nil {
					ffmpegCmd.Process.Kill()
				}
				time.Sleep(500 * time.Millisecond)
				hlaeCtrl.KillCS2()
			}()
			break
		}
		if !hlaeCtrl.IsCS2Running() {
			hlaeCtrl.CleanupCFG()
			return fmt.Errorf("CS2 exited before demo loaded")
		}
	}
	if wgcCmd == nil {
		hlaeCtrl.KillCS2()
		hlaeCtrl.CleanupCFG()
		return fmt.Errorf("CS2 window did not appear within 2 minutes")
	}

	waitCtx, waitCancel := context.WithTimeout(ctx, 10*time.Minute)
	defer waitCancel()

	cs2Exited := make(chan struct{})
	go func() {
		for {
			if !hlaeCtrl.IsCS2Running() {
				close(cs2Exited)
				return
	}
			select {
			case <-waitCtx.Done():
				return
			case <-time.After(3 * time.Second):
	}
		}
	}()

	quitDetected := make(chan struct{})
	go func() {
		defer close(quitDetected)
		for {
			data, err := os.ReadFile(conLogPath)
			if err == nil && strings.Contains(string(data), "Quitting") {
				fmt.Println("  [wgc] CS2 quitting, stopping capture now...")
				return
	}
			select {
			case <-waitCtx.Done():
				return
			case <-time.After(1 * time.Second):
	}
		}
	}()

	select {
	case <-cs2Exited:
		fmt.Println("  [wgc] CS2 exited, stopping capture...")
	case <-quitDetected:
		fmt.Println("  [wgc] Quit detected, stopping capture...")
	case <-waitCtx.Done():
		fmt.Println("  [wgc] Timeout, stopping capture...")
	}

	stopWgcPipeline(wgcCmd, ffmpegCmd)
	hlaeCtrl.KillCS2()
	hlaeCtrl.CleanupCFG()
	_ = jsonPath

	return nil
}
