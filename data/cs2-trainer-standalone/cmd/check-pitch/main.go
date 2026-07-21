package main

import (
    "fmt"
    "os"

    "cs2-trainer/internal/parser"
)

func main() {
    demoPath := `F:\cs\csdata\cs_raw_data\cs\demoall\1-7a016a1d-4b6a-4bfe-8f2d-77a361b4ad56-1-1.dem`
    if len(os.Args) > 1 {
        demoPath = os.Args[1]
    }

    fmt.Printf("Parsing: %s\n", demoPath)

    p := parser.NewParser(demoPath)
    result, err := p.Parse()
    if err != nil {
        fmt.Printf("Parse failed: %v\n", err)
        os.Exit(1)
    }

    fmt.Printf("Players: %d\n", len(result.Players))
    fmt.Printf("Total ticks: %d\n", result.TotalTicks)

    if len(result.Players) == 0 {
        fmt.Println("No players found")
        return
    }

    target := result.Players[0].SteamID
    fmt.Printf("Target SteamID: %d\n", target)

    states, err := p.GetPlayerStatesAtTick(0, result.TotalTicks, target)
    if err != nil {
        fmt.Printf("GetPlayerStatesAtTick failed: %v\n", err)
        os.Exit(1)
    }

    total := 0
    nonZero := 0
    pitchMin := float32(0)
    pitchMax := float32(0)

    for _, st := range states {
        total++
        if st.Pitch != 0 {
            nonZero++
        }
        if st.Pitch < pitchMin {
            pitchMin = st.Pitch
        }
        if st.Pitch > pitchMax {
            pitchMax = st.Pitch
        }
    }

    fmt.Printf("\nPitch stats (total %d):\n", total)
    if total > 0 {
        fmt.Printf("  Non-zero: %d (%.1f%%)\n", nonZero, float64(nonZero)/float64(total)*100)
    } else {
        fmt.Printf("  Non-zero: %d (0.0%%)\n", nonZero)
    }
    fmt.Printf("  Range: %.2f ~ %.2f\n", pitchMin, pitchMax)

    fmt.Println("\nFirst 10 non-zero pitch samples:")
    count := 0
    for _, st := range states {
        if st.Pitch != 0 {
            fmt.Printf("  tick=%d player=%d pitch=%.3f yaw=%.3f\n",
                st.Tick, st.SteamID, st.Pitch, st.Yaw)
            count++
            if count >= 10 {
                break
            }
        }
    }
}
