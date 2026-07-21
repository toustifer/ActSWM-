package generator

import (
	"fmt"
	"strings"
)

// EventType represents the type of game event
type EventType string

const (
	EventKill        EventType = "kill"
	EventDeath       EventType = "death"
	EventDamageDealt EventType = "damage_dealt"
	EventDamageTaken EventType = "damage_taken"
	EventFlashEnemy  EventType = "flash_enemy"
	EventFlashed     EventType = "flashed"
	EventShot        EventType = "shot"
	EventEndState    EventType = "end_state"
)

// EventInfo represents a game event within a training window
type EventInfo struct {
	Tick        int                    `json:"tick"`
	Type        EventType              `json:"type"`
	Description string                 `json:"description"`
	Raw         map[string]interface{} `json:"raw,omitempty"`
}

// KillEventRaw contains detailed kill information
type KillEventRaw struct {
	KillerName   string `json:"killer_name"`
	VictimName   string `json:"victim_name"`
	Weapon       string `json:"weapon"`
	IsHeadshot   bool   `json:"is_headshot"`
	IsWallbang   bool   `json:"is_wallbang"`
	PenetratedObjects int `json:"penetrated_objects,omitempty"`
}

// DamageEventRaw contains detailed damage information
type DamageEventRaw struct {
	AttackerName string `json:"attacker_name"`
	VictimName   string `json:"victim_name"`
	Weapon       string `json:"weapon"`
	HealthDamage int    `json:"health_damage"`
	ArmorDamage  int    `json:"armor_damage"`
	HitGroup     string `json:"hit_group,omitempty"`
}

// BlindEventRaw contains detailed blind information
type BlindEventRaw struct {
	FlasherName string  `json:"flasher_name"`
	FlashedName string  `json:"flashed_name"`
	Duration    float64 `json:"duration"`
}

// ShotEventRaw contains detailed shot information
type ShotEventRaw struct {
	PlayerName string `json:"player_name"`
	WeaponName string `json:"weapon_name"`
}

// EndStateRaw contains player state at window end
type EndStateRaw struct {
	Health       int                    `json:"health"`
	Armor        int                    `json:"armor"`
	Weapon       string                 `json:"weapon"`
	Position     map[string]float64     `json:"position"`
	IsCrouching  bool                   `json:"is_crouching"`
	IsWalking    bool                   `json:"is_walking"`
	IsScoped     bool                   `json:"is_scoped"`
	IsDefusing   bool                   `json:"is_defusing"`
	IsPlanting   bool                   `json:"is_planting"`
	FlashDuration float64               `json:"flash_duration"`
}

// CreateKillEvent creates a kill event from the perspective of the player
func CreateKillEvent(tick int, killerSteamID, victimSteamID uint64, killerName, victimName, weapon string, isHeadshot, isWallbang bool, playerSteamID uint64) *EventInfo {
	isKiller := killerSteamID == playerSteamID

	var eventType EventType
	var description string

	if isKiller {
		eventType = EventKill
		description = fmt.Sprintf("击杀 %s", victimName)
	} else {
		eventType = EventDeath
		description = fmt.Sprintf("被 %s 击杀", killerName)
	}

	raw := map[string]interface{}{
		"killer_name": killerName,
		"victim_name": victimName,
		"weapon":      WeaponToCN(weapon),
		"is_headshot": isHeadshot,
		"is_wallbang": isWallbang,
	}

	return &EventInfo{
		Tick:        tick,
		Type:        eventType,
		Description: description,
		Raw:         raw,
	}
}

// CreateDamageEvent creates a damage event from the perspective of the player
func CreateDamageEvent(tick int, attackerSteamID, victimSteamID uint64, attackerName, victimName, weapon string, healthDamage, armorDamage int, playerSteamID uint64) *EventInfo {
	if healthDamage <= 0 {
		return nil
	}

	isAttacker := attackerSteamID == playerSteamID

	var eventType EventType
	var description string

	if isAttacker {
		eventType = EventDamageDealt
		description = fmt.Sprintf("击中敌人 (-%dHP)", healthDamage)
	} else {
		eventType = EventDamageTaken
		description = fmt.Sprintf("被击中 (-%dHP)", healthDamage)
	}

	raw := map[string]interface{}{
		"attacker_name": attackerName,
		"victim_name":   victimName,
		"weapon":        WeaponToCN(weapon),
		"health_damage": healthDamage,
		"armor_damage":  armorDamage,
	}

	return &EventInfo{
		Tick:        tick,
		Type:        eventType,
		Description: description,
		Raw:         raw,
	}
}

// CreateBlindEvent creates a blind event from the perspective of the player
func CreateBlindEvent(tick int, flasherSteamID, flashedSteamID uint64, flasherName, flashedName string, duration float64, playerSteamID uint64) *EventInfo {
	isFlasher := flasherSteamID == playerSteamID

	var eventType EventType
	var description string

	if isFlasher {
		eventType = EventFlashEnemy
		description = fmt.Sprintf("闪盲 %s (%.1fs)", flashedName, duration)
	} else {
		eventType = EventFlashed
		description = fmt.Sprintf("被 %s 闪盲 (%.1fs)", flasherName, duration)
	}

	raw := map[string]interface{}{
		"flasher_name": flasherName,
		"flashed_name": flashedName,
		"duration":     duration,
	}

	return &EventInfo{
		Tick:        tick,
		Type:        eventType,
		Description: description,
		Raw:         raw,
	}
}

// CreateShotEvent creates a shot event
func CreateShotEvent(tick int, playerName, weaponName string) *EventInfo {
	return &EventInfo{
		Tick:        tick,
		Type:        EventShot,
		Description: fmt.Sprintf("开火 (%s)", WeaponToCN(weaponName)),
		Raw: map[string]interface{}{
			"player_name": playerName,
			"weapon_name": WeaponToCN(weaponName),
		},
	}
}

// CreateEndStateEvent creates an end state event for a training window
func CreateEndStateEvent(tick int, health, armor int, weapon string, posX, posY, posZ float64, isCrouching, isWalking, isScoped, isDefusing, isPlanting bool, flashDuration float64) *EventInfo {
	return &EventInfo{
		Tick:        tick,
		Type:        EventEndState,
		Description: "窗口结束状态",
		Raw: map[string]interface{}{
			"health": health,
			"armor":  armor,
			"weapon": WeaponToCN(weapon),
			"position": map[string]float64{
				"x": posX,
				"y": posY,
				"z": posZ,
			},
			"is_crouching":   isCrouching,
			"is_walking":     isWalking,
			"is_scoped":      isScoped,
			"is_defusing":    isDefusing,
			"is_planting":    isPlanting,
			"flash_duration": flashDuration,
		},
	}
}

// EventsToZH converts a list of events to a Chinese description string
func EventsToZH(events []EventInfo) string {
	if len(events) == 0 {
		return ""
	}

	parts := make([]string, 0, len(events))
	for _, e := range events {
		if e.Type != EventEndState {
			parts = append(parts, fmt.Sprintf("[%d] %s", e.Tick, e.Description))
		}
	}
	return strings.Join(parts, "; ")
}
