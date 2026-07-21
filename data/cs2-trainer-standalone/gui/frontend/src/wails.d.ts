// Wails JS bindings type declarations

interface AppConfig {
  cs2_path: string
  hlae_path: string
  ffmpeg_path: string
  demo_folder: string
  output_folder: string
  framerate: number
  width: number
  height: number
  speed: number
}

interface DemoFile {
  filePath: string
  fileName: string
  fileSize: number
  modTime: string
  isParsed: boolean
  databaseId: number
  mapName: string
  roundCount: number
}

interface DemoRecord {
  id: number
  checksum: string
  filePath: string
  fileName: string
  mapName: string
  tickRate: number
  duration: number
  totalTicks: number
  parsedAt: string
}

interface PlayerRecord {
  id: number
  demoId: number
  steamId: string
  name: string
  team: string
}

interface RoundRecord {
  id: number
  demoId: number
  roundNumber: number
  startTick: number
  endTick: number
  winnerTeam: string
  winReason: string
}

declare module '../wailsjs/go/main/App' {
  // Configuration
  export function GetConfig(): Promise<AppConfig>
  export function SaveConfig(cfg: AppConfig): Promise<void>

  // File Selection
  export function SelectDemoFolder(): Promise<string>
  export function SelectOutputDir(): Promise<string>
  export function SelectCS2Path(): Promise<string>
  export function SelectHLAEPath(): Promise<string>

  // Demo Folder Management
  export function GetDemoFolder(): Promise<string>
  export function ScanDemoFolder(): Promise<DemoFile[]>

  // Demo Management
  export function ImportDemo(demoPath: string): Promise<DemoRecord>
  export function GetDemoPlayers(demoID: number): Promise<PlayerRecord[]>
  export function GetDemoRounds(demoID: number): Promise<RoundRecord[]>

  // Recording
  export function StartRecording(demoID: number, playerSteamID: string, roundNumber: number): Promise<void>
  export function StartBatchRecording(demoID: number, playerSteamID: string, roundNumbers: number[]): Promise<void>
  export function StopRecording(): Promise<void>
  export function IsRecording(): Promise<boolean>
  export function OpenOutputFolder(): Promise<void>
}

declare module '../../wailsjs/go/main/App' {
  // Configuration
  export function GetConfig(): Promise<AppConfig>
  export function SaveConfig(cfg: AppConfig): Promise<void>

  // File Selection
  export function SelectDemoFolder(): Promise<string>
  export function SelectOutputDir(): Promise<string>
  export function SelectCS2Path(): Promise<string>
  export function SelectHLAEPath(): Promise<string>

  // Demo Folder Management
  export function GetDemoFolder(): Promise<string>
  export function ScanDemoFolder(): Promise<DemoFile[]>

  // Demo Management
  export function ImportDemo(demoPath: string): Promise<DemoRecord>
  export function GetDemoPlayers(demoID: number): Promise<PlayerRecord[]>
  export function GetDemoRounds(demoID: number): Promise<RoundRecord[]>

  // Recording
  export function StartRecording(demoID: number, playerSteamID: string, roundNumber: number): Promise<void>
  export function StartBatchRecording(demoID: number, playerSteamID: string, roundNumbers: number[]): Promise<void>
  export function StopRecording(): Promise<void>
  export function IsRecording(): Promise<boolean>
  export function OpenOutputFolder(): Promise<void>
}

declare module '../wailsjs/runtime/runtime' {
  export function EventsOn(eventName: string, callback: (...args: any[]) => void): void
  export function EventsOff(eventName: string): void
  export function EventsOnce(eventName: string, callback: (...args: any[]) => void): void
  export function EventsEmit(eventName: string, ...args: any[]): void
}

declare module '../../wailsjs/runtime/runtime' {
  export function EventsOn(eventName: string, callback: (...args: any[]) => void): void
  export function EventsOff(eventName: string): void
  export function EventsOnce(eventName: string, callback: (...args: any[]) => void): void
  export function EventsEmit(eventName: string, ...args: any[]): void
}
