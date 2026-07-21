package main

import (
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"cs2-trainer/internal/parser"
)

func main() {
	mode := flag.String("mode", "single", "Mode: single, batch, summary")
	demoPath := flag.String("demo", "", "Path to demo file (single mode)")
	demoDir := flag.String("dir", "", "Directory containing demo files (batch mode)")
	outputDir := flag.String("output", "output", "Output directory")

	flag.Parse()

	switch *mode {
	case "single":
		if *demoPath == "" {
			fmt.Println("Usage: demo-test -mode single -demo <file.dem>")
			os.Exit(1)
		}
		parseSingle(*demoPath, *outputDir)

	case "batch":
		if *demoDir == "" {
			fmt.Println("Usage: demo-test -mode batch -dir <demo_directory>")
			os.Exit(1)
		}
		parseBatch(*demoDir, *outputDir)

	case "summary":
		if *demoDir == "" {
			fmt.Println("Usage: demo-test -mode summary -dir <demo_directory>")
			os.Exit(1)
		}
		summarizeBatch(*demoDir)

	default:
		fmt.Printf("Unknown mode: %s\n", *mode)
		os.Exit(1)
	}
}

func parseSingle(demoPath, outputDir string) {
	if _, err := os.Stat(demoPath); os.IsNotExist(err) {
		fmt.Printf("Error: Demo file not found: %s\n", demoPath)
		os.Exit(1)
	}

	fmt.Printf("Parsing demo: %s\n", demoPath)
	fmt.Println("----------------------------------------")

	p := parser.NewParser(demoPath)
	data, err := p.Parse()
	if err != nil {
		fmt.Printf("Error parsing demo: %v\n", err)
		os.Exit(1)
	}

	printDemoInfo(data)

	// Save to JSON
	os.MkdirAll(outputDir, 0755)
	outputPath := filepath.Join(outputDir, "demo_parsed.json")
	jsonData, _ := json.MarshalIndent(data, "", "  ")
	os.WriteFile(outputPath, jsonData, 0644)
	fmt.Printf("\nParsed data saved to: %s\n", outputPath)
}

func parseBatch(demoDir, outputDir string) {
	files, err := filepath.Glob(filepath.Join(demoDir, "*.dem"))
	if err != nil || len(files) == 0 {
		fmt.Println("No .dem files found in", demoDir)
		os.Exit(1)
	}

	fmt.Printf("Found %d demo files\n\n", len(files))

	totalKills := 0
	totalRounds := 0

	for i, f := range files {
		fmt.Printf("[%d/%d] %s\n", i+1, len(files), filepath.Base(f))

		p := parser.NewParser(f)
		data, err := p.Parse()
		if err != nil {
			fmt.Printf("  Error: %v\n", err)
			continue
		}

		validKills := 0
		for _, kill := range data.Kills {
			if kill.KillerSteamID != 0 && kill.KillerSteamID != kill.VictimSteamID {
				validKills++
			}
		}

		fmt.Printf("  Map: %s | Kills: %d (valid: %d) | Rounds: %d\n",
			data.MapName, len(data.Kills), validKills, len(data.Rounds))

		totalKills += validKills
		totalRounds += len(data.Rounds)

		// Save individual JSON
		demoName := strings.TrimSuffix(filepath.Base(f), ".dem")
		outPath := filepath.Join(outputDir, demoName+".json")
		os.MkdirAll(outputDir, 0755)
		jsonData, _ := json.MarshalIndent(data, "", "  ")
		os.WriteFile(outPath, jsonData, 0644)
	}

	fmt.Printf("\n========================================\n")
	fmt.Printf("Total: %d demos, %d kills, %d rounds\n", len(files), totalKills, totalRounds)
}

func summarizeBatch(demoDir string) {
	files, err := filepath.Glob(filepath.Join(demoDir, "*.dem"))
	if err != nil || len(files) == 0 {
		fmt.Println("No .dem files found")
		os.Exit(1)
	}

	fmt.Printf("%-40s %-10s %-8s %-8s\n", "Demo", "Map", "Kills", "Rounds")
	fmt.Println(strings.Repeat("-", 70))

	for _, f := range files {
		p := parser.NewParser(f)
		data, err := p.Parse()
		if err != nil {
			fmt.Printf("%-40s ERROR: %v\n", filepath.Base(f), err)
			continue
		}

		fmt.Printf("%-40s %-10s %-8d %-8d\n",
			truncate(filepath.Base(f), 40),
			data.MapName,
			len(data.Kills),
			len(data.Rounds))
	}
}

func printDemoInfo(data *parser.DemoData) {
	fmt.Printf("Map: %s\n", data.MapName)
	fmt.Printf("Tick Rate: %.0f\n", data.TickRate)
	fmt.Printf("Duration: %.1f seconds (%.1f minutes)\n", data.Duration, data.Duration/60)
	fmt.Printf("Total Ticks: %d\n", data.TotalTicks)
	fmt.Printf("Total Kills: %d\n", len(data.Kills))
	fmt.Printf("Total Rounds: %d\n", len(data.Rounds))
	fmt.Println("----------------------------------------")

	// Print first 5 kills
	fmt.Println("\nFirst 5 Kills:")
	for i, kill := range data.Kills {
		if i >= 5 {
			break
		}
		hs := ""
		if kill.IsHeadshot {
			hs = " (HS)"
		}
		fmt.Printf("  [R%d T%d] %s killed %s with %s%s\n",
			kill.Round, kill.Tick, kill.KillerName, kill.VictimName, kill.Weapon, hs)
	}

	// Print rounds
	fmt.Println("\nRounds:")
	for _, round := range data.Rounds {
		fmt.Printf("  R%d: %s wins (%s) - Score: CT %d : %d T\n",
			round.RoundNumber, round.WinnerTeam, round.WinReason,
			round.CTScore, round.TScore)
	}
}

func truncate(s string, maxLen int) string {
	if len(s) <= maxLen {
		return s
	}
	return s[:maxLen-3] + "..."
}
