package generator

import (
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"strings"

	"cs2-trainer/internal/parser"
)

// Window configuration constants matching CSDM project
const (
	DefaultWindowMS        = 400 // 400ms time window
	DefaultFramesPerWindow = 10  // 10 frames per window at 25fps
	DefaultVideoFPS        = 25  // Default recording framerate
)

// WindowConfig holds window generation configuration
type WindowConfig struct {
	WindowMS        int     // Window duration in milliseconds
	FramesPerWindow int     // Frames per window
	TickRate        float64 // Demo tick rate
	VideoFPS        int     // Recording frame rate
}

// NewWindowConfig creates a default window configuration
func NewWindowConfig(tickRate float64) *WindowConfig {
	return &WindowConfig{
		WindowMS:        DefaultWindowMS,
		FramesPerWindow: DefaultFramesPerWindow,
		TickRate:        tickRate,
		VideoFPS:        DefaultVideoFPS,
	}
}

// TicksPerWindow calculates the number of ticks per window
func (c *WindowConfig) TicksPerWindow() int {
	return int(math.Ceil(float64(c.WindowMS) * c.TickRate / 1000))
}

// WindowPlayerState represents player state at a tick for window generation
type WindowPlayerState struct {
	Tick          int
	Position      Position
	ViewAngles    ViewAngles
	Health        int
	Armor         int
	Weapon        string
	IsAlive       bool
	IsScoped      bool
	IsCrouching   bool
	IsDefusing    bool
	IsPlanting    bool
	FlashDuration float64
	Team          string
	Money         int
	VelocityX     float64
	VelocityY     float64
	VelocityZ     float64
}

// Position represents 3D coordinates
type Position struct {
	X float64 `json:"x"`
	Y float64 `json:"y"`
	Z float64 `json:"z"`
}

// ViewAngles represents view direction
type ViewAngles struct {
	Pitch float64 `json:"pitch"`
	Yaw   float64 `json:"yaw"`
}

// TrainingWindow represents a 400ms training window with N frames
type TrainingWindow struct {
	WindowIndex int    `json:"window_index"`
	StartTick   int    `json:"start_tick"`
	EndTick     int    `json:"end_tick"`
	TimeMS      int    `json:"time_ms"`

	// Frame paths
	StartFrame   string   `json:"start_frame"`
	MiddleFrames []string `json:"middle_frames"`
	EndFrame     string   `json:"end_frame"`

	// Situation description with sequences
	Situation string `json:"situation"`

	// Events JSON
	Events string `json:"events"`

	// Player state at window start
	PlayerState TrainingWindowPlayerState `json:"player_state"`
}

// TrainingWindowPlayerState represents player state in data.json format
type TrainingWindowPlayerState struct {
	Position        Position   `json:"position"`
	ViewAngles      ViewAngles `json:"view_angles"`
	Health          int        `json:"health"`
	Armor           int        `json:"armor"`
	Weapon          string     `json:"weapon"`
	IsMoving        bool       `json:"is_moving"`
	MoveDirection   string     `json:"move_direction"`
	MoveSpeed       float64    `json:"move_speed"`
	LinearVelocity  float64    `json:"linear_velocity"`
	AngularVelocity float64    `json:"angular_velocity"`
}

// RoundTrainingData represents training data for one round (CSDM-compatible format)
type RoundTrainingData struct {
	DemoChecksum  string           `json:"demo_checksum"`
	PlayerName    string           `json:"player_name"`
	PlayerSteamID string           `json:"player_steam_id"`
	RoundNumber   int              `json:"round_number"`
	TickRate      float64          `json:"tickrate"`
	TotalWindows  int              `json:"total_windows"`
	TotalFrames   int              `json:"total_frames"`
	Windows       []TrainingWindow `json:"windows"`
}

// WindowGenerator handles training window generation
type WindowGenerator struct {
	config *WindowConfig
}

// NewWindowGenerator creates a new window generator
func NewWindowGenerator(config *WindowConfig) *WindowGenerator {
	return &WindowGenerator{config: config}
}

// GenerateWindows creates training windows from player states and events.
// recordingStartTick is the tick at which HLAE started recording (used for
// frame path offset calculation). It should be round.StartTick.
func (g *WindowGenerator) GenerateWindows(
	states map[int]*WindowPlayerState,
	kills []parser.KillEvent,
	damages []parser.DamageEvent,
	blinds []parser.BlindEvent,
	shots []parser.ShotEvent,
	startTick, endTick int,
	recordingStartTick int,
	playerSteamID uint64,
	roundOutputDir string,
	startWindowIdx int,
) []TrainingWindow {
	windows := make([]TrainingWindow, 0)
	ticksPerWindow := g.config.TicksPerWindow()

	// Build event index by tick
	eventsByTick := g.buildEventIndex(kills, damages, blinds, shots, playerSteamID)

	windowIdx := startWindowIdx
	currentTick := startTick

	for currentTick < endTick {
		windowEndTick := minInt(currentTick+ticksPerWindow, endTick)

		// Get state at window start
		state := g.getStateAtTick(states, currentTick)
		prevState := g.getStateAtTick(states, currentTick-1)

		// Calculate movement info
		var movement MovementInfo
		if prevState != nil && state != nil {
			vx := (state.Position.X - prevState.Position.X) * g.config.TickRate
			vy := (state.Position.Y - prevState.Position.Y) * g.config.TickRate
			movement = InferMovement(vx, vy, state.ViewAngles.Yaw)
		} else {
			movement = MovementInfo{Moving: false, Direction: "静止", Speed: 0}
		}

		// Collect events in this window
		windowEvents := g.collectWindowEvents(eventsByTick, currentTick, windowEndTick, states)

		// Build sequences
		weaponSeq, actionSeq, speedSeq := g.buildSequences(states, currentTick, windowEndTick)

		// Generate frame paths based on tick offset from recording start
		startFrame, middleFrames, endFrame := g.generateFramePaths(currentTick, recordingStartTick, roundOutputDir)

		// Build situation text
		situation := BuildSituationText(
			state.Health,
			state.Armor,
			weaponSeq,
			actionSeq,
			nil,
		)

		// Serialize events to JSON
		eventsJSON, _ := json.Marshal(windowEvents)

		window := TrainingWindow{
			WindowIndex:  windowIdx,
			StartTick:    currentTick,
			EndTick:      windowEndTick,
			TimeMS:       windowIdx * g.config.WindowMS,
			StartFrame:   startFrame,
			MiddleFrames: middleFrames,
			EndFrame:     endFrame,
			Situation:    situation,
			Events:       string(eventsJSON),
			PlayerState: TrainingWindowPlayerState{
				Position:        state.Position,
				ViewAngles:      state.ViewAngles,
				Health:          state.Health,
				Armor:           state.Armor,
				Weapon:          state.Weapon,
				IsMoving:        movement.Moving,
				MoveDirection:   movement.Direction,
				MoveSpeed:       movement.Speed,
				LinearVelocity:  parseFirstSpeed(speedSeq),
				AngularVelocity: 0,
			},
		}

		windows = append(windows, window)
		windowIdx++
		currentTick = windowEndTick
	}

	return windows
}

// buildEventIndex creates a map of tick -> events
func (g *WindowGenerator) buildEventIndex(
	kills []parser.KillEvent,
	damages []parser.DamageEvent,
	blinds []parser.BlindEvent,
	shots []parser.ShotEvent,
	playerSteamID uint64,
) map[int][]EventInfo {
	eventsByTick := make(map[int][]EventInfo)

	for _, k := range kills {
		if k.KillerSteamID == playerSteamID || k.VictimSteamID == playerSteamID {
			event := CreateKillEvent(
				k.Tick, k.KillerSteamID, k.VictimSteamID,
				k.KillerName, k.VictimName, k.Weapon,
				k.IsHeadshot, k.IsWallbang, playerSteamID,
			)
			eventsByTick[k.Tick] = append(eventsByTick[k.Tick], *event)
		}
	}

	for _, d := range damages {
		if d.AttackerSteamID == playerSteamID || d.VictimSteamID == playerSteamID {
			event := CreateDamageEvent(
				d.Tick, d.AttackerSteamID, d.VictimSteamID,
				d.AttackerName, d.VictimName, d.Weapon,
				d.HealthDamage, d.ArmorDamage, playerSteamID,
			)
			if event != nil {
				eventsByTick[d.Tick] = append(eventsByTick[d.Tick], *event)
			}
		}
	}

	for _, b := range blinds {
		if b.FlasherSteamID == playerSteamID || b.FlashedSteamID == playerSteamID {
			event := CreateBlindEvent(
				b.Tick, b.FlasherSteamID, b.FlashedSteamID,
				b.FlasherName, b.FlashedName, b.Duration, playerSteamID,
			)
			eventsByTick[b.Tick] = append(eventsByTick[b.Tick], *event)
		}
	}

	for _, s := range shots {
		if s.PlayerSteamID == playerSteamID {
			event := CreateShotEvent(s.Tick, s.PlayerName, s.WeaponName)
			eventsByTick[s.Tick] = append(eventsByTick[s.Tick], *event)
		}
	}

	return eventsByTick
}

// collectWindowEvents collects events within a window and adds end state
func (g *WindowGenerator) collectWindowEvents(
	eventsByTick map[int][]EventInfo,
	startTick, endTick int,
	states map[int]*WindowPlayerState,
) []EventInfo {
	events := make([]EventInfo, 0)

	for t := startTick; t < endTick; t++ {
		if tickEvents, ok := eventsByTick[t]; ok {
			events = append(events, tickEvents...)
		}
	}

	// Add end state event
	endTickState := g.getStateAtTick(states, endTick-1)
	if endTickState != nil {
		endEvent := CreateEndStateEvent(
			endTick-1,
			endTickState.Health,
			endTickState.Armor,
			endTickState.Weapon,
			endTickState.Position.X,
			endTickState.Position.Y,
			endTickState.Position.Z,
			endTickState.IsCrouching,
			false,
			endTickState.IsScoped,
			endTickState.IsDefusing,
			endTickState.IsPlanting,
			endTickState.FlashDuration,
		)
		events = append(events, *endEvent)
	}

	return events
}

// buildSequences creates weapon, action, and speed sequences
func (g *WindowGenerator) buildSequences(states map[int]*WindowPlayerState, startTick, endTick int) (weaponSeq, actionSeq, speedSeq string) {
	weapons := make([]string, 0)
	actions := make([]string, 0)
	speeds := make([]string, 0)

	lastWeapon := ""
	lastAction := ""

	for t := startTick; t < endTick; t++ {
		state := g.getStateAtTick(states, t)
		if state == nil {
			continue
		}

		// Weapon sequence (only on change)
		if state.Weapon != lastWeapon && state.Weapon != "" {
			weapons = append(weapons, state.Weapon)
			lastWeapon = state.Weapon
		}

		// Action sequence
		prevState := g.getStateAtTick(states, t-1)
		var vx, vy float64
		if prevState != nil {
			vx = (state.Position.X - prevState.Position.X) * g.config.TickRate
			vy = (state.Position.Y - prevState.Position.Y) * g.config.TickRate
		}

		action := InferAction(
			state.IsCrouching,
			state.IsScoped,
			state.IsDefusing,
			state.IsPlanting,
			vx, vy,
			state.ViewAngles.Yaw,
		)

		if action != lastAction {
			actions = append(actions, action)
			lastAction = action
		}

		// Speed sequence
		speed := math.Sqrt(vx*vx + vy*vy)
		speeds = append(speeds, fmt.Sprintf("%.1f", math.Round(speed*10)/10))
	}

	return strings.Join(weapons, ","), strings.Join(actions, ","), strings.Join(speeds, ",")
}

// generateFramePaths generates frame paths for a window using tick-based offset.
// windowStartTick: the tick at which this window begins.
// recordingStartTick: the tick at which HLAE started recording (= round.StartTick).
// Frame index 1 on disk corresponds to recordingStartTick.
func (g *WindowGenerator) generateFramePaths(windowStartTick, recordingStartTick int, outputFolder string) (startFrame string, middleFrames []string, endFrame string) {
	// Compute time offset in seconds from recording start to this window
	timeOffsetSecs := float64(windowStartTick-recordingStartTick) / g.config.TickRate
	// Convert to frame index (0-based), then shift to 1-based for file names
	baseFrameIdx := int(math.Floor(timeOffsetSecs * float64(g.config.VideoFPS)))

	formatFramePath := func(idx int) string {
		return filepath.Join(outputFolder, "frames", fmt.Sprintf("frame_%04d.jpg", idx+1))
	}

	startFrame = formatFramePath(baseFrameIdx)
	endFrame = formatFramePath(baseFrameIdx + g.config.FramesPerWindow - 1)

	middleFrames = make([]string, 0, g.config.FramesPerWindow-2)
	for i := 1; i < g.config.FramesPerWindow-1; i++ {
		middleFrames = append(middleFrames, formatFramePath(baseFrameIdx+i))
	}

	return
}

// getStateAtTick retrieves player state at a tick, with fallback
func (g *WindowGenerator) getStateAtTick(states map[int]*WindowPlayerState, tick int) *WindowPlayerState {
	if state, ok := states[tick]; ok {
		return state
	}
	for delta := 1; delta <= 5; delta++ {
		if state, ok := states[tick-delta]; ok {
			return state
		}
		if state, ok := states[tick+delta]; ok {
			return state
		}
	}
	return &WindowPlayerState{
		Health: 100,
		Weapon: "",
	}
}

// parseFirstSpeed extracts the first speed value from a comma-separated string
func parseFirstSpeed(speedSeq string) float64 {
	if speedSeq == "" {
		return 0
	}
	parts := strings.Split(speedSeq, ",")
	if len(parts) == 0 {
		return 0
	}
	var speed float64
	fmt.Sscanf(parts[0], "%f", &speed)
	return speed
}

func minInt(a, b int) int {
	if a < b {
		return a
	}
	return b
}
