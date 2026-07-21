package config

import (
	"encoding/json"
	"os"
	"path/filepath"
)

type Recording struct {
	Framerate         int `json:"framerate"`
	Width             int `json:"width"`
	Height            int `json:"height"`
	BeforeKillSeconds int `json:"before_kill_seconds"`
	AfterKillSeconds  int `json:"after_kill_seconds"`
}

type Config struct {
	CS2Path      string    `json:"cs2_path"`
	HLAEPath     string    `json:"hlae_path"`
	FFmpegPath   string    `json:"ffmpeg_path"`
	DemoFolder   string    `json:"demo_folder"`
	OutputFolder string    `json:"output_folder"`
	Recording    Recording `json:"recording"`
}

func Load(path string) (*Config, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var cfg Config
	if err := json.Unmarshal(data, &cfg); err != nil {
		return nil, err
	}
	// Resolve relative paths against executable directory (not config file
	// directory), since deps/ lives next to the binary.
	exePath, _ := os.Executable()
	baseDir := filepath.Dir(exePath)
	cfg.HLAEPath = resolvePath(baseDir, cfg.HLAEPath)
	cfg.FFmpegPath = resolvePath(baseDir, cfg.FFmpegPath)
	cfg.OutputFolder = resolvePath(baseDir, cfg.OutputFolder)
	return &cfg, nil
}

func resolvePath(base, p string) string {
	if filepath.IsAbs(p) {
		return p
	}
	return filepath.Join(base, p)
}
