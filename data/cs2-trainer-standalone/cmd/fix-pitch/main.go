package main

import (
	"database/sql"
	"errors"
	"fmt"
	"os"
	"strings"

	dem "github.com/markus-wa/demoinfocs-golang/v4/pkg/demoinfocs"
	"github.com/markus-wa/demoinfocs-golang/v4/pkg/demoinfocs/events"

	_ "github.com/lib/pq"
)

// parsePitchAllPlayers parses a demo file ONCE and returns steamID -> tick -> pitch
func parsePitchAllPlayers(demoPath string) (map[uint64]map[int]float32, error) {
	f, err := os.Open(demoPath)
	if err != nil {
		return nil, fmt.Errorf("failed to open demo: %w", err)
	}
	defer f.Close()

	parser := dem.NewParser(f)
	defer parser.Close()

	// steamID -> tick -> pitch
	result := make(map[uint64]map[int]float32)

	parser.RegisterEventHandler(func(e events.FrameDone) {
		gs := parser.GameState()
		tick := gs.IngameTick()
		for _, player := range gs.Participants().Playing() {
			if player.SteamID64 == 0 {
				continue
			}
			if result[player.SteamID64] == nil {
				result[player.SteamID64] = make(map[int]float32)
			}
			result[player.SteamID64][tick] = player.ViewDirectionY()
		}
	})

	if _, err := parser.ParseHeader(); err != nil {
		return nil, fmt.Errorf("failed to parse header: %w", err)
	}

	if err := parser.ParseToEnd(); err != nil {
		// ErrUnexpectedEndOfDemo: demo is truncated but partial data is still usable
		if !isEOFError(err) {
			return nil, fmt.Errorf("failed to parse demo: %w", err)
		}
		fmt.Printf("  ⚠ demo 截断（使用已解析的部分数据）\n")
	}

	return result, nil
}

func isEOFError(err error) bool {
	if err == nil {
		return false
	}
	msg := err.Error()
	return strings.Contains(msg, "ErrUnexpectedEndOfDemo") ||
		strings.Contains(msg, "unexpected EOF") ||
		errors.Is(err, dem.ErrUnexpectedEndOfDemo)
}

func lookupPitch(pitchMap map[int]float32, tick int) (float32, bool) {
	if p, ok := pitchMap[tick]; ok {
		return p, true
	}
	for delta := 1; delta <= 5; delta++ {
		if p, ok := pitchMap[tick-delta]; ok {
			return p, true
		}
		if p, ok := pitchMap[tick+delta]; ok {
			return p, true
		}
	}
	return 0, false
}

func main() {
	dbHost := "127.0.0.1"
	dbPort := "5432"
	dbUser := "postgres"
	dbPass := os.Getenv("CSDM_PG_PASSWORD")
	dbName := "csdm"

	connStr := fmt.Sprintf("host=%s port=%s user=%s password=%s dbname=%s sslmode=disable",
		dbHost, dbPort, dbUser, dbPass, dbName)

	db, err := sql.Open("postgres", connStr)
	if err != nil {
		fmt.Printf("连接数据库失败: %v\n", err)
		os.Exit(1)
	}
	defer db.Close()

	// 查询需要修复的 demo（按 demo 分组，一次处理一个 demo 的所有玩家）
	rows, err := db.Query(`
		SELECT tw.match_checksum, tw.player_steam_id, m.demo_path
		FROM training_windows tw
		JOIN matches m ON m.checksum = tw.match_checksum
		WHERE tw.view_pitch = 0
		GROUP BY tw.match_checksum, tw.player_steam_id, m.demo_path
		ORDER BY m.demo_path, tw.player_steam_id
	`)
	if err != nil {
		fmt.Printf("查询失败: %v\n", err)
		os.Exit(1)
	}

	// 按 demoPath 分组
	type PlayerEntry struct {
		checksum string
		steamID  string
	}
	demoMap := make(map[string][]PlayerEntry) // demoPath -> players
	demoOrder := []string{}

	for rows.Next() {
		var checksum, steamID, demoPath string
		if err := rows.Scan(&checksum, &steamID, &demoPath); err != nil {
			continue
		}
		if _, exists := demoMap[demoPath]; !exists {
			demoOrder = append(demoOrder, demoPath)
		}
		demoMap[demoPath] = append(demoMap[demoPath], PlayerEntry{checksum, steamID})
	}
	rows.Close()

	totalPlayers := 0
	for _, players := range demoMap {
		totalPlayers += len(players)
	}
	fmt.Printf("找到 %d 个 demo，%d 个 (demo, player) 组合需要修复\n\n", len(demoOrder), totalPlayers)

	totalUpdated := 0
	demoFailed := 0
	demoIdx := 0

	for _, demoPath := range demoOrder {
		players := demoMap[demoPath]
		demoIdx++
		fmt.Printf("[demo %d/%d] %s\n", demoIdx, len(demoOrder), demoPath)

		if _, err := os.Stat(demoPath); err != nil {
			fmt.Printf("  ✗ demo 文件不存在，跳过 %d 个玩家\n", len(players))
			demoFailed++
			continue
		}

		// 解析 demo 一次，提取所有玩家的 pitch
		allPitches, err := parsePitchAllPlayers(demoPath)
		if err != nil {
			fmt.Printf("  ✗ 解析失败: %v（跳过 %d 个玩家）\n", err, len(players))
			demoFailed++
			continue
		}

		// 为每个玩家更新 training_windows
		for _, pe := range players {
			var steamID64 uint64
			fmt.Sscanf(pe.steamID, "%d", &steamID64)

			pitchMap, hasPitch := allPitches[steamID64]
			if !hasPitch || len(pitchMap) == 0 {
				fmt.Printf("  ⚠ player=%s 在 demo 中无数据，跳过\n", pe.steamID)
				continue
			}

			// 查询该玩家在该 demo 的所有 training_windows
			winRows, err := db.Query(`
				SELECT id, start_tick FROM training_windows
				WHERE match_checksum = $1 AND player_steam_id = $2
			`, pe.checksum, pe.steamID)
			if err != nil {
				fmt.Printf("  ✗ player=%s 查询 windows 失败: %v\n", pe.steamID, err)
				continue
			}

			type Window struct {
				id        int64
				startTick int
			}
			var windows []Window
			for winRows.Next() {
				var w Window
				winRows.Scan(&w.id, &w.startTick)
				windows = append(windows, w)
			}
			winRows.Close()

			// 批量更新（事务）
			tx, err := db.Begin()
			if err != nil {
				fmt.Printf("  ✗ player=%s 开启事务失败: %v\n", pe.steamID, err)
				continue
			}

			stmt, err := tx.Prepare(`UPDATE training_windows SET view_pitch = $1 WHERE id = $2`)
			if err != nil {
				tx.Rollback()
				fmt.Printf("  ✗ player=%s prepare 失败: %v\n", pe.steamID, err)
				continue
			}

			updated := 0
			for _, w := range windows {
				pitch, ok := lookupPitch(pitchMap, w.startTick)
				if !ok {
					continue
				}
				if _, err := stmt.Exec(pitch, w.id); err == nil {
					updated++
				}
			}
			stmt.Close()
			tx.Commit()

			fmt.Printf("  ✓ player=%s  更新 %d / %d 个窗口\n", pe.steamID, updated, len(windows))
			totalUpdated += updated
		}
	}

	fmt.Printf("\n完成：共更新 %d 个窗口，%d 个 demo 失败\n", totalUpdated, demoFailed)
}
