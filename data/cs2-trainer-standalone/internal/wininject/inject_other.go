//go:build !windows

package wininject

import "fmt"

// FindCS2Window is a stub for non-Windows platforms.
func FindCS2Window() uintptr { return 0 }

// OpenConsolePress is a stub for non-Windows platforms.
func OpenConsolePress(hwnd uintptr) {}

// CloseConsolePress is a stub for non-Windows platforms.
func CloseConsolePress(hwnd uintptr) {}

// InjectConsoleCommands is a stub for non-Windows platforms.
func InjectConsoleCommands(hwnd uintptr, commands []string) {}

// HideDemoUI is a stub for non-Windows platforms.
func HideDemoUI() error {
	return fmt.Errorf("wininject not supported on this platform")
}
