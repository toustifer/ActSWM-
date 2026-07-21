package parser

// KillEvent represents a kill in the demo
type KillEvent struct {
	Tick           int     `json:"tick"`
	TimeSeconds    float64 `json:"time_seconds"`
	Round          int     `json:"round"`
	KillerSteamID  uint64  `json:"killer_steam_id"`
	KillerName     string  `json:"killer_name"`
	KillerTeam     string  `json:"killer_team"`
	KillerPosX     float64 `json:"killer_pos_x"`
	KillerPosY     float64 `json:"killer_pos_y"`
	KillerPosZ     float64 `json:"killer_pos_z"`
	KillerYaw      float32 `json:"killer_yaw"`
	KillerPitch    float32 `json:"killer_pitch"`
	VictimSteamID  uint64  `json:"victim_steam_id"`
	VictimName     string  `json:"victim_name"`
	VictimTeam     string  `json:"victim_team"`
	VictimPosX     float64 `json:"victim_pos_x"`
	VictimPosY     float64 `json:"victim_pos_y"`
	VictimPosZ     float64 `json:"victim_pos_z"`
	Weapon         string  `json:"weapon"`
	IsHeadshot     bool    `json:"is_headshot"`
	IsWallbang     bool    `json:"is_wallbang"`
	IsSmoke        bool    `json:"is_smoke"`
	IsFlashed      bool    `json:"is_flashed"`
	IsNoScope      bool    `json:"is_noscope"`
	AssisterName   string  `json:"assister_name,omitempty"`
	AssisterSteamID uint64 `json:"assister_steam_id,omitempty"`
}

// PlayerState represents player state at a specific tick
type PlayerState struct {
	Tick        int     `json:"tick"`
	SteamID     uint64  `json:"steam_id"`
	Name        string  `json:"name"`
	Team        string  `json:"team"`
	Health      int     `json:"health"`
	Armor       int     `json:"armor"`
	HasHelmet   bool    `json:"has_helmet"`
	PosX        float64 `json:"pos_x"`
	PosY        float64 `json:"pos_y"`
	PosZ        float64 `json:"pos_z"`
	Yaw         float32 `json:"yaw"`
	Pitch       float32 `json:"pitch"`
	VelocityX   float64 `json:"velocity_x"`
	VelocityY   float64 `json:"velocity_y"`
	VelocityZ   float64 `json:"velocity_z"`
	ActiveWeapon string `json:"active_weapon"`
	IsDucking   bool    `json:"is_ducking"`
	IsScoped    bool    `json:"is_scoped"`
	IsWalking   bool    `json:"is_walking"`
	IsInAir     bool    `json:"is_in_air"`
	// Key presses
	KeyForward  bool    `json:"key_forward"`
	KeyBack     bool    `json:"key_back"`
	KeyLeft     bool    `json:"key_left"`
	KeyRight    bool    `json:"key_right"`
	KeyJump     bool    `json:"key_jump"`
	KeyDuck     bool    `json:"key_duck"`
	KeyAttack   bool    `json:"key_attack"`
	KeyAttack2  bool    `json:"key_attack2"`
	KeyReload   bool    `json:"key_reload"`
}

// RoundInfo represents round data
type RoundInfo struct {
	RoundNumber  int    `json:"round_number"`
	StartTick    int    `json:"start_tick"`
	EndTick      int    `json:"end_tick"`
	WinnerTeam   string `json:"winner_team"`
	WinReason    string `json:"win_reason"`
	CTScore      int    `json:"ct_score"`
	TScore       int    `json:"t_score"`
}

// DamageEvent represents damage dealt in the demo
type DamageEvent struct {
	Tick            int     `json:"tick"`
	Round           int     `json:"round"`
	AttackerSteamID uint64  `json:"attacker_steam_id"`
	AttackerName    string  `json:"attacker_name"`
	VictimSteamID   uint64  `json:"victim_steam_id"`
	VictimName      string  `json:"victim_name"`
	Weapon          string  `json:"weapon"`
	HealthDamage    int     `json:"health_damage"`
	ArmorDamage     int     `json:"armor_damage"`
	HitGroup        string  `json:"hit_group,omitempty"`
}

// BlindEvent represents a player being blinded
type BlindEvent struct {
	Tick           int     `json:"tick"`
	Round          int     `json:"round"`
	FlasherSteamID uint64  `json:"flasher_steam_id"`
	FlasherName    string  `json:"flasher_name"`
	FlashedSteamID uint64  `json:"flashed_steam_id"`
	FlashedName    string  `json:"flashed_name"`
	Duration       float64 `json:"duration"`
}

// ShotEvent represents a weapon being fired
type ShotEvent struct {
	Tick          int    `json:"tick"`
	Round         int    `json:"round"`
	PlayerSteamID uint64 `json:"player_steam_id"`
	PlayerName    string `json:"player_name"`
	WeaponName    string `json:"weapon_name"`
}

// PlayerInfo contains basic player information
type PlayerInfo struct {
	SteamID uint64 `json:"steam_id"`
	Name    string `json:"name"`
	Team    string `json:"team"`
}

// DemoData contains all parsed data from a demo
type DemoData struct {
	DemoPath     string        `json:"demo_path"`
	MapName      string        `json:"map_name"`
	TickRate     float64       `json:"tick_rate"`
	TotalTicks   int           `json:"total_ticks"`
	Duration     float64       `json:"duration_seconds"`
	Players      []PlayerInfo  `json:"players"`
	Kills        []KillEvent   `json:"kills"`
	Damages      []DamageEvent `json:"damages"`
	Blinds       []BlindEvent  `json:"blinds"`
	Shots        []ShotEvent   `json:"shots"`
	Rounds       []RoundInfo   `json:"rounds"`
}
