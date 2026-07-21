# CS2 Training Data Recorder

自动录制 CS2 demo 回放中每个玩家每回合的存活 POV 视频。

## 快速开始

```bash
# 单文件
cs2-trainer.exe -demo match.dem -round-mode -video-only

# 批量处理文件夹
cs2-trainer.exe -demo-folder "E:\demos\" -round-mode -video-only
```

## 录制模式

### Round Mode（推荐）— 每玩家每回合 POV
```
cs2-trainer.exe -demo match.dem -round-mode -video-only
```
- 解析 demo 获取所有玩家和回合
- 跳转到每回合开始，切换到玩家视角
- 录制玩家存活期间的画面
- 输出：`output/<demo>/<player>_<steamid>_roundN/full_round.mp4`

### Kill Mode — 击杀时刻片段
```
cs2-trainer.exe -demo match.dem -video-only -max-kills 20
```
- 录制每次击杀前后 N 秒的片段
- 合并为 `highlight.mp4`

## 命令选项

| 参数 | 说明 |
|------|------|
| `-demo <path>` | 单个 demo 文件路径 |
| `-demo-folder <path>` | 批量处理文件夹内所有 .dem |
| `-round-mode` | 开启 Round Mode |
| `-video-only` | 仅输出视频（跳过训练数据） |
| `-rounds N` | 指定要处理的回合号（逗号分隔） |
| `-player <steamid>` | 指定目标玩家 |
| `-max-kills N` | Kill Mode 最大击杀数 |
| `-config <path>` | 配置文件路径（默认 config/settings.json） |

## 配置文件

`config/settings.json`:
```json
{
  "cs2_path": "D:\\...\\cs2.exe",
  "hlae_path": "deps\\hlae\\HLAE.exe",
  "ffmpeg_path": "deps\\ffmpeg\\ffmpeg.exe",
  "demo_folder": "E:\\demos\\",
  "output_folder": "output",
  "recording": {
    "framerate": 25,
    "width": 640,
    "height": 480
  }
}
```

## 采集架构

### WGC (Windows.Graphics.Capture) — v3.0.0+

```
CS2 (直接启动) → WgcCapture.exe → stdout (BGRA) → os.Pipe → ffmpeg → MP4
                             ↓
                        stderr → Go 解析 SIZE/FRAMES
```

- 从 GPU 合成器捕获窗口内容，**不依赖桌面坐标**
- 窗口被遮挡也能正常录制
- CS2 直接启动（无需 HLAE），CSDM server plugin 处理 tick 控制

### gdigrab（旧版，已废弃）

旧版使用 `ffmpeg gdigrab` 捕获桌面区域。需要 CS2 窗口可见且未被遮挡。v3.0 已移除。

## 依赖

- **CS2**: `D:\...\Counter-Strike Global Offensive\game\bin\win64\cs2.exe`
- **CSDM Server Plugin**: `server.dll` → `csgo/csdm/bin/`（自动安装）
- **WgcCapture.exe**: `deps/wgc/`（v3.0 新增，WGC 窗口采集工具）
- **ffmpeg**: `deps/ffmpeg/`（H.264 编码）
- **HLAE**: `deps/hlae/`（仅 Kill Mode 使用；Round Mode 无需 HLAE）

## 构建

```bash
# 构建 WGC 工具
cd WgcCapture && dotnet publish -c Release -o ../deps/wgc

# 构建 Go 主程序
cd cmd/cs2-trainer && go build -o ../../cs2-trainer.exe .
```

## 关键技术细节

### WGC 窗口采集

- 使用 `Windows.Graphics.Capture` API 从 DWM 合成器捕获
- `CreateDirect3D11DeviceFromDXGIDevice` (d3d11.dll) 桥接 D3D11 和 WinRT
- CsWinRT `MarshalInspectable<T>.FromAbi` 封装 WinRT 对象
- 输出 BGRA (B8G8R8A8) 原始帧，每帧 `W*H*4` 字节

### Tick 控制

CSDM server plugin 通过 JSON 文件控制 demo 回放：
```json
[{"actions": [
  {"tick": 96, "cmd": "demo_gototick N"},
  {"tick": T1, "cmd": "spec_player_by_accountid ID"},
  {"tick": T2, "cmd": "quit"}
]}]
```

### 已知问题

- HLAE 的 AfxHookSource2.dll 会阻止 WGC 捕获 → video-only 模式直接启动 CS2
- `Task.Run + ReadByte` 会破坏 WGC FrameArrived → 使用进程 kill 停止捕获
- WGC 仅在窗口内容变化时推送帧（静态画面无帧输出）
