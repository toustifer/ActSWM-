package hlae

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
)

// VDMAction represents a single action in the VDM file
type VDMAction struct {
	Factory        string
	Name           string
	StartTick      int
	StartCommand   string
	EndTick        int
	EndCommand     string
}

// VDMGenerator generates VDM files for HLAE recording
type VDMGenerator struct {
	actions []VDMAction
}

// NewVDMGenerator creates a new VDM generator
func NewVDMGenerator() *VDMGenerator {
	return &VDMGenerator{
		actions: make([]VDMAction, 0),
	}
}

// AddPlayCommands adds play commands (spec player, start recording, etc.)
func (g *VDMGenerator) AddPlayCommands(name string, startTick int, commands string) {
	g.actions = append(g.actions, VDMAction{
		Factory:      "PlayCommands",
		Name:         name,
		StartTick:    startTick,
		StartCommand: commands,
	})
}

// AddSkipAhead adds a skip action
func (g *VDMGenerator) AddSkipAhead(name string, startTick, skipToTick int) {
	g.actions = append(g.actions, VDMAction{
		Factory:   "SkipAhead",
		Name:      name,
		StartTick: startTick,
		EndTick:   skipToTick,
	})
}

// AddScreenFadeStart adds a screen fade start action
func (g *VDMGenerator) AddScreenFadeStart(name string, startTick int, duration float64) {
	g.actions = append(g.actions, VDMAction{
		Factory:      "ScreenFadeStart",
		Name:         name,
		StartTick:    startTick,
		StartCommand: fmt.Sprintf("%.2f", duration),
	})
}

// Generate creates the VDM file content
func (g *VDMGenerator) Generate() string {
	var sb strings.Builder
	sb.WriteString("demoactions\n{\n")

	for i, action := range g.actions {
		sb.WriteString(fmt.Sprintf("\t\"%d\"\n\t{\n", i+1))
		sb.WriteString(fmt.Sprintf("\t\tfactory \"%s\"\n", action.Factory))
		sb.WriteString(fmt.Sprintf("\t\tname \"%s\"\n", action.Name))
		sb.WriteString(fmt.Sprintf("\t\tstarttick \"%d\"\n", action.StartTick))

		switch action.Factory {
		case "PlayCommands":
			sb.WriteString(fmt.Sprintf("\t\tcommands \"%s\"\n", action.StartCommand))
		case "SkipAhead":
			sb.WriteString(fmt.Sprintf("\t\tskiptotick \"%d\"\n", action.EndTick))
		}

		sb.WriteString("\t}\n")
	}

	sb.WriteString("}\n")
	return sb.String()
}

// WriteToFile writes the VDM content to a file
func (g *VDMGenerator) WriteToFile(path string) error {
	dir := filepath.Dir(path)
	if err := os.MkdirAll(dir, 0755); err != nil {
		return fmt.Errorf("failed to create directory: %w", err)
	}

	content := g.Generate()
	if err := os.WriteFile(path, []byte(content), 0644); err != nil {
		return fmt.Errorf("failed to write VDM file: %w", err)
	}

	return nil
}

// GenerateRecordingVDM creates a VDM for recording kill sequences
func GenerateRecordingVDM(sequences []RecordSequence, outputDir string, tickRate float64) *VDMGenerator {
	gen := NewVDMGenerator()
	actionIndex := 0

	for i, seq := range sequences {
		// Skip to start of sequence (if not first)
		if i == 0 {
			// First sequence - skip to start
			if seq.StartTick > 100 {
				gen.AddSkipAhead(
					fmt.Sprintf("skip_to_seq_%d", i),
					1,
					seq.StartTick-10,
				)
				actionIndex++
			}
		} else {
			// Skip from end of previous to start of this sequence
			gen.AddSkipAhead(
				fmt.Sprintf("skip_to_seq_%d", i),
				sequences[i-1].EndTick+1,
				seq.StartTick-10,
			)
			actionIndex++
		}

		// Spec the player
		gen.AddPlayCommands(
			fmt.Sprintf("spec_player_%d", i),
			seq.StartTick-5,
			fmt.Sprintf("spec_player_by_accountid %d; spec_mode 4", seq.PlayerAccountID),
		)
		actionIndex++

		// Start recording
		gen.AddPlayCommands(
			fmt.Sprintf("start_record_%d", i),
			seq.StartTick,
			fmt.Sprintf("mirv_streams record start"),
		)
		actionIndex++

		// Stop recording
		gen.AddPlayCommands(
			fmt.Sprintf("stop_record_%d", i),
			seq.EndTick,
			"mirv_streams record end",
		)
		actionIndex++
	}

	// Quit at the end
	if len(sequences) > 0 {
		lastSeq := sequences[len(sequences)-1]
		gen.AddPlayCommands(
			"quit_game",
			lastSeq.EndTick+10,
			"quit",
		)
	}

	return gen
}

// GenerateRoundRecordingVDM creates a VDM for recording a single round for a specific player.
// Uses HLAE mirv_cmd for reliable tick-based command scheduling (CS2-compatible).
// startTick = round start, endTick = death tick (or round end if survived).
func GenerateRoundRecordingVDM(playerAccountID uint32, startTick, endTick int) *VDMGenerator {
	gen := NewVDMGenerator()

	// CS2 requires tick >= 96 after demo_gototick
	skipToTick := startTick - 100
	if skipToTick < 96 {
		skipToTick = 96
	}
	specTick := skipToTick + 30
	quitTick := endTick
	if quitTick <= specTick {
		quitTick = specTick + 30
	}

	// Step 1: Jump immediately via PlayCommands (fires at tick 1)
	gen.AddPlayCommands("jump_to_round", 1,
		fmt.Sprintf("demo_gototick %d", skipToTick),
	)

	// Step 2: Schedule spec and disconnect at specific ticks via mirv_cmd
	gen.AddPlayCommands("schedule_spec", int(skipToTick+5),
		fmt.Sprintf("mirv_cmd addAtTick %d \"spec_mode 1; spec_player_by_accountid %d\"", specTick, playerAccountID),
	)

	gen.AddPlayCommands("schedule_quit", int(skipToTick+10),
		fmt.Sprintf("mirv_cmd addAtTick %d \"disconnect\"", quitTick),
	)

	return gen
}

// RecordSequence represents a recording sequence
type RecordSequence struct {
	StartTick       int
	EndTick         int
	KillTick        int
	PlayerAccountID uint32
	PlayerName      string
	SequenceName    string
}
