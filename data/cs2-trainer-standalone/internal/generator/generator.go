package generator

import (
	"crypto/md5"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strconv"

	"cs2-trainer/internal/parser"
)

// FrameLabel represents the label data for a single frame (legacy format)
type FrameLabel struct {
	FrameIndex   int     `json:"frame_index"`
	Tick         int     `json:"tick"`
	TimeSeconds  float64 `json:"time_seconds"`

	// Player state
	Health       int     `json:"health"`
	Armor        int     `json:"armor"`
	ActiveWeapon string  `json:"active_weapon"`

	// Position and view
	PosX         float64 `json:"pos_x"`
	PosY         float64 `json:"pos_y"`
	PosZ         float64 `json:"pos_z"`
	Yaw          float32 `json:"yaw"`
	Pitch        float32 `json:"pitch"`

	// Velocity
	VelocityX    float64 `json:"velocity_x"`
	VelocityY    float64 `json:"velocity_y"`
	VelocityZ    float64 `json:"velocity_z"`

	// Player state flags
	IsDucking    bool    `json:"is_ducking"`
	IsScoped     bool    `json:"is_scoped"`
	IsWalking    bool    `json:"is_walking"`
	IsInAir      bool    `json:"is_in_air"`

	// Key inputs (target for training)
	KeyForward   bool    `json:"key_forward"`
	KeyBack      bool    `json:"key_back"`
	KeyLeft      bool    `json:"key_left"`
	KeyRight     bool    `json:"key_right"`
	KeyJump      bool    `json:"key_jump"`
	KeyDuck      bool    `json:"key_duck"`
	KeyAttack    bool    `json:"key_attack"`
	KeyAttack2   bool    `json:"key_attack2"`
	KeyReload    bool    `json:"key_reload"`

	// Delta yaw/pitch (for aim training)
	DeltaYaw     float32 `json:"delta_yaw"`
	DeltaPitch   float32 `json:"delta_pitch"`
}

// SequenceData represents data for one recording sequence (legacy format)
type SequenceData struct {
	SequenceName    string        `json:"sequence_name"`
	DemoPath        string        `json:"demo_path"`
	MapName         string        `json:"map_name"`
	PlayerName      string        `json:"player_name"`
	PlayerSteamID   uint64        `json:"player_steam_id"`
	KillTick        int           `json:"kill_tick"`
	StartTick       int           `json:"start_tick"`
	EndTick         int           `json:"end_tick"`
	TickRate        float64       `json:"tick_rate"`
	Framerate       int           `json:"framerate"`
	TotalFrames     int           `json:"total_frames"`
	Frames          []FrameLabel  `json:"frames"`
}

// DataGenerator generates training data JSON files
type DataGenerator struct {
	tickRate  float64
	framerate int
}

// NewDataGenerator creates a new data generator
func NewDataGenerator(tickRate float64, framerate int) *DataGenerator {
	return &DataGenerator{
		tickRate:  tickRate,
		framerate: framerate,
	}
}

// GenerateFromStates creates frame labels from player states (legacy)
func (g *DataGenerator) GenerateFromStates(states []parser.PlayerState) []FrameLabel {
	labels := make([]FrameLabel, 0, len(states))

	var prevYaw, prevPitch float32
	for i, state := range states {
		label := FrameLabel{
			FrameIndex:   i + 1,
			Tick:         state.Tick,
			TimeSeconds:  float64(state.Tick) / g.tickRate,
			Health:       state.Health,
			Armor:        state.Armor,
			ActiveWeapon: state.ActiveWeapon,
			PosX:         state.PosX,
			PosY:         state.PosY,
			PosZ:         state.PosZ,
			Yaw:          state.Yaw,
			Pitch:        state.Pitch,
			VelocityX:    state.VelocityX,
			VelocityY:    state.VelocityY,
			VelocityZ:    state.VelocityZ,
			IsDucking:    state.IsDucking,
			IsScoped:     state.IsScoped,
			IsWalking:    state.IsWalking,
			IsInAir:      state.IsInAir,
			KeyForward:   state.KeyForward,
			KeyBack:      state.KeyBack,
			KeyLeft:      state.KeyLeft,
			KeyRight:     state.KeyRight,
			KeyJump:      state.KeyJump,
			KeyDuck:      state.KeyDuck,
			KeyAttack:    state.KeyAttack,
			KeyAttack2:   state.KeyAttack2,
			KeyReload:    state.KeyReload,
		}

		if i > 0 {
			label.DeltaYaw = normalizeAngle(state.Yaw - prevYaw)
			label.DeltaPitch = state.Pitch - prevPitch
		}
		prevYaw = state.Yaw
		prevPitch = state.Pitch

		labels = append(labels, label)
	}

	return labels
}

// CreateSequenceData creates a complete sequence data structure (legacy)
func (g *DataGenerator) CreateSequenceData(
	name string,
	demoPath string,
	mapName string,
	kill parser.KillEvent,
	startTick, endTick int,
	labels []FrameLabel,
) *SequenceData {
	return &SequenceData{
		SequenceName:  name,
		DemoPath:      demoPath,
		MapName:       mapName,
		PlayerName:    kill.KillerName,
		PlayerSteamID: kill.KillerSteamID,
		KillTick:      kill.Tick,
		StartTick:     startTick,
		EndTick:       endTick,
		TickRate:      g.tickRate,
		Framerate:     g.framerate,
		TotalFrames:   len(labels),
		Frames:        labels,
	}
}

// WriteSequenceData writes sequence data to a JSON file (legacy)
func (g *DataGenerator) WriteSequenceData(data *SequenceData, outputPath string) error {
	dir := filepath.Dir(outputPath)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("failed to create directory: %w", err)
	}

	jsonData, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		return fmt.Errorf("failed to marshal JSON: %w", err)
	}

	if err := os.WriteFile(outputPath, jsonData, 0644); err != nil {
		return fmt.Errorf("failed to write file: %w", err)
	}

	return nil
}

// ============================================================
// CSDM-compatible data.json generation (new format)
// ============================================================

// GenerateRoundTrainingData generates CSDM-compatible training data for a round.
// recordingStartTick is the tick at which HLAE started recording (= round.StartTick).
func (g *DataGenerator) GenerateRoundTrainingData(
	demoPath string,
	demoData *parser.DemoData,
	round parser.RoundInfo,
	playerSteamID uint64,
	playerName string,
	states map[int]*parser.PlayerState,
	outputDir string,
	recordingStartTick int,
) (*RoundTrainingData, error) {
	// Convert parser states to window states
	windowStates := make(map[int]*WindowPlayerState)
	for tick, state := range states {
		windowStates[tick] = parserStateToWindowState(state)
	}

	// Filter events for this round
	roundKills := filterKillsByRound(demoData.Kills, round.RoundNumber)
	roundDamages := filterDamagesByRound(demoData.Damages, round.RoundNumber)
	roundBlinds := filterBlindsByRound(demoData.Blinds, round.RoundNumber)
	roundShots := filterShotsByRound(demoData.Shots, round.RoundNumber)

	// Create window generator
	winCfg := NewWindowConfig(g.tickRate)
	winCfg.FramesPerWindow = g.framerate
	if winCfg.FramesPerWindow <= 0 {
		winCfg.FramesPerWindow = DefaultFramesPerWindow
	}
	winGen := NewWindowGenerator(winCfg)

	// Round output directory name
	roundDirName := filepath.Base(outputDir)

	// Generate windows
	windows := winGen.GenerateWindows(
		windowStates,
		roundKills,
		roundDamages,
		roundBlinds,
		roundShots,
		round.StartTick,
		round.EndTick,
		recordingStartTick,
		playerSteamID,
		roundDirName,
		0,
	)

	// Calculate total frames
	totalFrames := len(windows) * winCfg.FramesPerWindow

	// Generate checksum from demo path
	checksum := fmt.Sprintf("%x", md5.Sum([]byte(demoPath)))

	data := &RoundTrainingData{
		DemoChecksum:  checksum,
		PlayerName:    playerName,
		PlayerSteamID: strconv.FormatUint(playerSteamID, 10),
		RoundNumber:   round.RoundNumber,
		TickRate:      g.tickRate,
		TotalWindows:  len(windows),
		TotalFrames:   totalFrames,
		Windows:       windows,
	}

	return data, nil
}

// WriteRoundTrainingData writes CSDM-compatible data.json to file
func (g *DataGenerator) WriteRoundTrainingData(data *RoundTrainingData, outputPath string) error {
	dir := filepath.Dir(outputPath)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("failed to create directory: %w", err)
	}

	jsonData, err := json.MarshalIndent(data, "", "  ")
	if err != nil {
		return fmt.Errorf("failed to marshal JSON: %w", err)
	}

	if err := os.WriteFile(outputPath, jsonData, 0644); err != nil {
		return fmt.Errorf("failed to write file: %w", err)
	}

	return nil
}

// ============================================================
// Helper functions
// ============================================================

func parserStateToWindowState(state *parser.PlayerState) *WindowPlayerState {
	return &WindowPlayerState{
		Tick: state.Tick,
		Position: Position{
			X: state.PosX,
			Y: state.PosY,
			Z: state.PosZ,
		},
		ViewAngles: ViewAngles{
			Pitch: float64(state.Pitch),
			Yaw:   float64(state.Yaw),
		},
		Health:      state.Health,
		Armor:       state.Armor,
		Weapon:      WeaponToCN(state.ActiveWeapon),
		IsAlive:     state.Health > 0,
		IsScoped:    state.IsScoped,
		IsCrouching: state.IsDucking,
		Team:        state.Team,
		VelocityX:   state.VelocityX,
		VelocityY:   state.VelocityY,
		VelocityZ:   state.VelocityZ,
	}
}

func filterKillsByRound(kills []parser.KillEvent, round int) []parser.KillEvent {
	filtered := make([]parser.KillEvent, 0)
	for _, k := range kills {
		if k.Round == round {
			filtered = append(filtered, k)
		}
	}
	return filtered
}

func filterDamagesByRound(damages []parser.DamageEvent, round int) []parser.DamageEvent {
	filtered := make([]parser.DamageEvent, 0)
	for _, d := range damages {
		if d.Round == round {
			filtered = append(filtered, d)
		}
	}
	return filtered
}

func filterBlindsByRound(blinds []parser.BlindEvent, round int) []parser.BlindEvent {
	filtered := make([]parser.BlindEvent, 0)
	for _, b := range blinds {
		if b.Round == round {
			filtered = append(filtered, b)
		}
	}
	return filtered
}

func filterShotsByRound(shots []parser.ShotEvent, round int) []parser.ShotEvent {
	filtered := make([]parser.ShotEvent, 0)
	for _, s := range shots {
		if s.Round == round {
			filtered = append(filtered, s)
		}
	}
	return filtered
}

// normalizeAngle normalizes an angle to [-180, 180]
func normalizeAngle(angle float32) float32 {
	for angle > 180 {
		angle -= 360
	}
	for angle < -180 {
		angle += 360
	}
	return angle
}
