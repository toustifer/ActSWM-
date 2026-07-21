//go:build windows

package wininject

import (
	"fmt"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

var (
	user32           = syscall.NewLazyDLL("user32.dll")
	procFindWindowW  = user32.NewProc("FindWindowW")
	procSetForeground = user32.NewProc("SetForegroundWindow")
	procShowWindow   = user32.NewProc("ShowWindow")
	procIsWindow     = user32.NewProc("IsWindow")
	procPostMessage  = user32.NewProc("PostMessageW")
	procGetForegroundWindow = user32.NewProc("GetForegroundWindow")
	procSetForegroundWindow = user32.NewProc("SetForegroundWindow")
)

const (
	SW_RESTORE = 9
	SW_SHOW    = 5
	WM_KEYDOWN = 0x0100
	WM_KEYUP   = 0x0101
	WM_CHAR    = 0x0102
	VK_RETURN  = 0x0D
	VK_OEM_3   = 0xC0
	VK_F10     = 0x79
)

// FindCS2Window returns the HWND of the Counter-Strike 2 window, or 0 if not found.
func FindCS2Window() uintptr {
	// CS2 window class is "SDL_app" but the title is "Counter-Strike 2"
	hwnd, _, _ := procFindWindowW.Call(0, uintptr(unsafe.Pointer(syscall.StringToUTF16Ptr("Counter-Strike 2"))))
	return hwnd
}

// focusWindow brings the window to the foreground.
func focusWindow(hwnd uintptr) bool {
	if hwnd == 0 {
		return false
	}
	// SW_RESTORE if minimized
	procShowWindow.Call(hwnd, SW_RESTORE)
	// SetForegroundWindow
	procSetForegroundWindow.Call(hwnd)
	time.Sleep(200 * time.Millisecond)
	return true
}

// sendChar posts a single character to the target window using PostMessage WM_CHAR.
func sendChar(hwnd uintptr, ch rune) {
	procPostMessage.Call(hwnd, WM_CHAR, uintptr(ch), 0)
	time.Sleep(10 * time.Millisecond)
}

// sendKey posts a virtual key down/up to the target window.
func sendKey(hwnd uintptr, vk uintptr) {
	procPostMessage.Call(hwnd, WM_KEYDOWN, vk, 0)
	time.Sleep(30 * time.Millisecond)
	procPostMessage.Call(hwnd, WM_KEYUP, vk, 0)
	time.Sleep(30 * time.Millisecond)
}

// sendString posts each character of a string.
func sendString(hwnd uintptr, s string) {
	for _, ch := range s {
		// WM_CHAR takes the char in wParam
		procPostMessage.Call(hwnd, WM_CHAR, uintptr(ch), 0)
		time.Sleep(8 * time.Millisecond)
	}
}

// OpenConsolePress presses the console toggle key (`) on the target window.
func OpenConsolePress(hwnd uintptr) {
	sendKey(hwnd, VK_OEM_3)
	time.Sleep(300 * time.Millisecond)
}

// CloseConsolePress presses the console toggle key again to close the console.
func CloseConsolePress(hwnd uintptr) {
	sendKey(hwnd, VK_OEM_3)
	time.Sleep(200 * time.Millisecond)
}

// InjectConsoleCommands types each command line and presses Enter to submit.
// Assumes the console is already open. Sends a blank line after to clear the input.
func InjectConsoleCommands(hwnd uintptr, commands []string) {
	for i, cmd := range commands {
		cmd = strings.TrimSpace(cmd)
		if cmd == "" {
			continue
		}
		_ = i
		sendString(hwnd, cmd)
		// Press Enter
		sendKey(hwnd, VK_RETURN)
		time.Sleep(120 * time.Millisecond)
	}
}

// HideDemoUI is a convenience function that:
//  1. Finds the CS2 window
//  2. Focuses it
//  3. Opens the console
//  4. Injects: sv_cheats 1; demoui false; cl_drawhud 0; cl_draw_only_deathnotices 1
//  5. Closes the console
func HideDemoUI() error {
	hwnd := FindCS2Window()
	if hwnd == 0 {
		return fmt.Errorf("CS2 window not found")
	}
	if !focusWindow(hwnd) {
		return fmt.Errorf("failed to focus CS2 window")
	}
	OpenConsolePress(hwnd)
	time.Sleep(400 * time.Millisecond)
	cmds := []string{
		"sv_cheats 1",
		"demoui false",
		"cl_drawhud 0",
		"cl_draw_only_deathnotices 1",
	}
	InjectConsoleCommands(hwnd, cmds)
	time.Sleep(200 * time.Millisecond)
	CloseConsolePress(hwnd)
	return nil
}
