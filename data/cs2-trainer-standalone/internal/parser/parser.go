package parser

import (
	"fmt"
	"os"

	dem "github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs"
	"github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/common"
	events "github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/events"
	msg "github.com/markus-wa/demoinfocs-golang/v5/pkg/demoinfocs/msg"
)

// Parser handles CS2 demo parsing
type Parser struct {
	demoPath string
}

// NewParser creates a new demo parser
func NewParser(demoPath string) *Parser {
	return &Parser{demoPath: demoPath}
}

// Parse parses the demo file and extracts all relevant data
func (p *Parser) Parse() (*DemoData, error) {
	f, err := os.Open(p.demoPath)
	if err != nil {
		return nil, fmt.Errorf("failed to open demo: %w", err)
	}
	defer f.Close()

	parser := dem.NewParser(f)
	defer parser.Close()

	data := &DemoData{
		DemoPath: p.demoPath,
		Players:  make([]PlayerInfo, 0),
		Kills:    make([]KillEvent, 0),
		Damages:  make([]DamageEvent, 0),
		Blinds:   make([]BlindEvent, 0),
		Shots:    make([]ShotEvent, 0),
		Rounds:   make([]RoundInfo, 0),
	}

	var currentRound int = 0
	var roundStartTick int = 0
	seenPlayers := make(map[uint64]bool)

	// Get map name and tick rate from ServerInfo
	parser.RegisterNetMessageHandler(func(m *msg.CSVCMsg_ServerInfo) {
		if data.MapName == "" {
			data.MapName = m.GetMapName()
		}
	})

	// Kill events
	parser.RegisterEventHandler(func(e events.Kill) {
		tick := parser.GameState().IngameTick()
		kill := KillEvent{
			Tick:        tick,
			TimeSeconds: parser.CurrentTime().Seconds(),
			Round:       currentRound,
			IsHeadshot:  e.IsHeadshot,
			IsWallbang:  e.PenetratedObjects > 0,
			IsNoScope:   e.NoScope,
		}

		if e.Killer != nil {
			kill.KillerSteamID = e.Killer.SteamID64
			kill.KillerName = e.Killer.Name
			kill.KillerTeam = teamToString(e.Killer.Team)
			pos := e.Killer.Position()
			kill.KillerPosX = pos.X
			kill.KillerPosY = pos.Y
			kill.KillerPosZ = pos.Z
			kill.KillerYaw = e.Killer.ViewDirectionX()
			kill.KillerPitch = e.Killer.ViewDirectionY()
			kill.IsFlashed = e.Killer.IsBlinded()
		}

		if e.Victim != nil {
			kill.VictimSteamID = e.Victim.SteamID64
			kill.VictimName = e.Victim.Name
			kill.VictimTeam = teamToString(e.Victim.Team)
			pos := e.Victim.Position()
			kill.VictimPosX = pos.X
			kill.VictimPosY = pos.Y
			kill.VictimPosZ = pos.Z
		}

		if e.Weapon != nil {
			kill.Weapon = e.Weapon.String()
		}

		kill.IsSmoke = e.ThroughSmoke

		if e.Assister != nil {
			kill.AssisterName = e.Assister.Name
			kill.AssisterSteamID = e.Assister.SteamID64
		}

		data.Kills = append(data.Kills, kill)
	})

	// Damage events
	parser.RegisterEventHandler(func(e events.PlayerHurt) {
		dmg := DamageEvent{
			Tick:         parser.GameState().IngameTick(),
			Round:        currentRound,
			HealthDamage: e.HealthDamage,
			ArmorDamage:  e.ArmorDamage,
		}

		if e.Attacker != nil {
			dmg.AttackerSteamID = e.Attacker.SteamID64
			dmg.AttackerName = e.Attacker.Name
		}

		if e.Player != nil {
			dmg.VictimSteamID = e.Player.SteamID64
			dmg.VictimName = e.Player.Name
		}

		if e.Weapon != nil {
			dmg.Weapon = e.Weapon.String()
		}

		dmg.HitGroup = hitGroupToString(e.HitGroup)

		data.Damages = append(data.Damages, dmg)
	})

	// Blind events
	parser.RegisterEventHandler(func(e events.PlayerFlashed) {
		blind := BlindEvent{
			Tick:     parser.GameState().IngameTick(),
			Round:    currentRound,
			Duration: e.FlashDuration().Seconds(),
		}

		if e.Attacker != nil {
			blind.FlasherSteamID = e.Attacker.SteamID64
			blind.FlasherName = e.Attacker.Name
		}

		if e.Player != nil {
			blind.FlashedSteamID = e.Player.SteamID64
			blind.FlashedName = e.Player.Name
		}

		data.Blinds = append(data.Blinds, blind)
	})

	// Weapon fire events
	parser.RegisterEventHandler(func(e events.WeaponFire) {
		shot := ShotEvent{
			Tick:  parser.GameState().IngameTick(),
			Round: currentRound,
		}

		if e.Shooter != nil {
			shot.PlayerSteamID = e.Shooter.SteamID64
			shot.PlayerName = e.Shooter.Name
		}

		if e.Weapon != nil {
			shot.WeaponName = e.Weapon.String()
		}

		data.Shots = append(data.Shots, shot)
	})

	// Round start
	parser.RegisterEventHandler(func(e events.RoundStart) {
		currentRound++
		roundStartTick = parser.GameState().IngameTick()
	})

	// Round end
	parser.RegisterEventHandler(func(e events.RoundEnd) {
		gs := parser.GameState()
		round := RoundInfo{
			RoundNumber: currentRound,
			StartTick:   roundStartTick,
			EndTick:     gs.IngameTick(),
			WinnerTeam:  teamToString(e.Winner),
			WinReason:   roundEndReasonToString(e.Reason),
			CTScore:     gs.TeamCounterTerrorists().Score(),
			TScore:      gs.TeamTerrorists().Score(),
		}
		data.Rounds = append(data.Rounds, round)
	})

	// Track players
	parser.RegisterEventHandler(func(e events.FrameDone) {
		for _, player := range parser.GameState().Participants().Playing() {
			if player.SteamID64 != 0 && !seenPlayers[player.SteamID64] {
				seenPlayers[player.SteamID64] = true
				data.Players = append(data.Players, PlayerInfo{
					SteamID: player.SteamID64,
					Name:    player.Name,
					Team:    teamToString(player.Team),
				})
			}
		}
	})

	// v5: ParseToEnd auto-parses header
	err = parser.ParseToEnd()
	if err != nil {
		return nil, fmt.Errorf("failed to parse demo: %w", err)
	}

	data.TotalTicks = parser.GameState().IngameTick()
	data.TickRate = parser.TickRate()
	data.Duration = parser.CurrentTime().Seconds()

	return data, nil
}

// GetPlayerStatesForRound extracts player states for a specific round and player
func (p *Parser) GetPlayerStatesForRound(round RoundInfo, targetSteamID uint64) (map[int]*PlayerState, error) {
	f, err := os.Open(p.demoPath)
	if err != nil {
		return nil, fmt.Errorf("failed to open demo: %w", err)
	}
	defer f.Close()

	parser := dem.NewParser(f)
	defer parser.Close()

	states := make(map[int]*PlayerState)

	parser.RegisterEventHandler(func(e events.FrameDone) {
		gs := parser.GameState()
		tick := gs.IngameTick()

		if tick < round.StartTick || tick > round.EndTick {
			return
		}

		for _, player := range gs.Participants().Playing() {
			if player.SteamID64 != targetSteamID {
				continue
			}

			pos := player.Position()

			state := &PlayerState{
				Tick:         tick,
				SteamID:      player.SteamID64,
				Name:         player.Name,
				Team:         teamToString(player.Team),
				Health:       player.Health(),
				Armor:        player.Armor(),
				HasHelmet:    player.HasHelmet(),
				PosX:         pos.X,
				PosY:         pos.Y,
				PosZ:         pos.Z,
				Yaw:          player.ViewDirectionX(),
				Pitch:        player.ViewDirectionY(),
				VelocityX:    0, // v5: Velocity removed, use zero
				VelocityY:    0,
				VelocityZ:    0,
				IsDucking:    player.IsDucking(),
				IsWalking:    player.IsWalking(),
				IsInAir:      player.IsAirborne(),
				IsScoped:     player.IsScoped(),
			}

			if player.ActiveWeapon() != nil {
				state.ActiveWeapon = player.ActiveWeapon().String()
			}

			states[tick] = state
		}
	})

	err = parser.ParseToEnd()
	if err != nil {
		return nil, fmt.Errorf("failed to parse demo: %w", err)
	}

	return states, nil
}

// GetPlayerStatesAtTick extracts player states at a specific tick range (legacy)
func (p *Parser) GetPlayerStatesAtTick(startTick, endTick int, targetSteamID uint64) ([]PlayerState, error) {
	f, err := os.Open(p.demoPath)
	if err != nil {
		return nil, fmt.Errorf("failed to open demo: %w", err)
	}
	defer f.Close()

	parser := dem.NewParser(f)
	defer parser.Close()

	states := make([]PlayerState, 0)

	parser.RegisterEventHandler(func(e events.FrameDone) {
		gs := parser.GameState()
		tick := gs.IngameTick()

		if tick < startTick || tick > endTick {
			return
		}

		for _, player := range gs.Participants().Playing() {
			if targetSteamID != 0 && player.SteamID64 != targetSteamID {
				continue
			}

			pos := player.Position()

			state := PlayerState{
				Tick:         tick,
				SteamID:      player.SteamID64,
				Name:         player.Name,
				Team:         teamToString(player.Team),
				Health:       player.Health(),
				Armor:        player.Armor(),
				HasHelmet:    player.HasHelmet(),
				PosX:         pos.X,
				PosY:         pos.Y,
				PosZ:         pos.Z,
				Yaw:          player.ViewDirectionX(),
				Pitch:        player.ViewDirectionY(),
				VelocityX:    0,
				VelocityY:    0,
				VelocityZ:    0,
				IsDucking:    player.IsDucking(),
				IsWalking:    player.IsWalking(),
				IsInAir:      player.IsAirborne(),
				IsScoped:     player.IsScoped(),
			}

			if player.ActiveWeapon() != nil {
				state.ActiveWeapon = player.ActiveWeapon().String()
			}

			states = append(states, state)
		}
	})

	err = parser.ParseToEnd()
	if err != nil {
		return nil, fmt.Errorf("failed to parse demo: %w", err)
	}

	return states, nil
}

func teamToString(team common.Team) string {
	switch team {
	case common.TeamTerrorists:
		return "T"
	case common.TeamCounterTerrorists:
		return "CT"
	case common.TeamSpectators:
		return "SPEC"
	default:
		return "UNASSIGNED"
	}
}

func roundEndReasonToString(reason events.RoundEndReason) string {
	switch reason {
	case events.RoundEndReasonTargetBombed:
		return "BombExploded"
	case events.RoundEndReasonBombDefused:
		return "BombDefused"
	case events.RoundEndReasonCTWin:
		return "CTWin"
	case events.RoundEndReasonTerroristsWin:
		return "TWin"
	case events.RoundEndReasonTargetSaved:
		return "TargetSaved"
	default:
		return "Unknown"
	}
}

func hitGroupToString(hg events.HitGroup) string {
	switch hg {
	case events.HitGroupHead:
		return "Head"
	case events.HitGroupChest:
		return "Chest"
	case events.HitGroupStomach:
		return "Stomach"
	case events.HitGroupLeftArm:
		return "LeftArm"
	case events.HitGroupRightArm:
		return "RightArm"
	case events.HitGroupLeftLeg:
		return "LeftLeg"
	case events.HitGroupRightLeg:
		return "RightLeg"
	default:
		return "Generic"
	}
}
