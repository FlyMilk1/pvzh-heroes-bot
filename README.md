# PvZ Heroes Ranked Bot

Autonomous & local CV/OCR/Solver bot for playing **Plants vs. Zombies Heroes** ranked online matches on **BlueStacks 5 (Pie 64-bit)** via ADB (or Windows desktop capture).

## Features

- **Two Play Modes**:
  - **Local CV + RapidOCR + Expectimax Mode (`pvzh-bot local` / `.\scripts\run_local.ps1`)**: Zero-API-key local engine using OpenCV, `RapidOCR`, a Plant & Zombie card/trick knowledge base, and a left-to-right combat simulator. Supports both **Plants** and **Zombies** across all 4 turn phases (*Zombie Play → Plant Play → Zombie Tricks → Combat*), plus landscape ad `✕` dismissal.
  - **Autonomous Gemini 4 Hydrogen Mode (`pvzh-bot run` / `.\scripts\run_ranked.ps1`)**: Uses the `google-genai` Interactions API (`gemini-4-hydrogen`, `thinking_level: "medium"`) with structured JSON output (`response_format`) and match-scoped memory.
- **60fps `PvzhTouch` DEX Injector**: Bundles `pvzh_touch.jar` (`InputManager.injectInputEvent`) for smooth, reliable Unity card drag-and-drop on BlueStacks 5 (`Pie 64-bit`), with `draganddrop` and `swipe` fallbacks.
- **0–1000 Coordinate Grid Vision**: Normalizes all coordinates to `0–1000` so taps, drags, and lane targets work across any display resolution.
- **Two Device Backends**:
  - `adb` (default): Auto-discovers BlueStacks 5 (`bluestacks.conf`, `HD-Adb.exe`, `127.0.0.1:5555`) and Android phones/emulators.
  - `window`: Captures any visible Windows game/emulator window (`mss` + `pywin32`) and sends smooth mouse clicks & drags.
- **Repeatable Operations & Telemetry**: Every run creates `runs/<timestamp>/` containing `events.jsonl`, `summary.json`, and annotated action screenshots (`frames/`).
- **Safety Guardrails**: Dry-run mode, closed-loop drag verification, and strict rules prohibiting shop/pack purchases or conceding.

---

## Project Layout

```text
pvzh-heroes-bot/
├── config/
│   └── bot.yaml               # Default model, device, gameplay, vision & logging settings
├── scripts/
│   ├── setup.ps1              # Idempotent venv + dependency + .env setup
│   ├── check_setup.ps1        # Doctor + device discovery (+ optional model ping / capture)
│   ├── run_dry_run.ps1        # Safe observe-only launcher (no taps/drags sent)
│   └── run_ranked.ps1         # Repeatable live ranked launcher
├── src/pvzh_bot/
│   ├── agent.py               # Gemini 4 Hydrogen (Medium) Interactions API client
│   ├── cli.py                 # `pvzh-bot` CLI commands
│   ├── config.py              # YAML + .env + CLI config loader
│   ├── prompts.py             # PvZ Heroes ranked strategy & navigation prompts
│   ├── runner.py              # Continuous match loop, telemetry & recovery
│   ├── schemas.py             # Pydantic structured output schemas
│   ├── vision.py              # Resizing, 0-1000 grid overlay, diffing & frame annotations
│   └── device/
│       ├── adb.py             # Android ADB capture & touch/swipe controller
│       ├── base.py            # Shared DeviceController interface
│       └── window.py          # Windows desktop window capture & mouse drag controller
├── tests/                     # Unit & integration tests (pytest)
├── .env.example               # Template for GEMINI_API_KEY & local overrides
└── pyproject.toml
```

---

## Quick Start (Windows)

### 1. Run Setup

```powershell
.\scripts\setup.ps1
```

This creates `.venv`, installs `pvzh-heroes-bot` and all dependencies, copies `.env.example` to `.env` if needed, and runs `pvzh-bot doctor`.

### 2. Add Your Gemini API Key

Edit `.env` and set your real key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

### 3. Connect Plants vs. Zombies Heroes

Pick **either** ADB (recommended) or Windows desktop mode:

#### Option A: BlueStacks 5 (Recommended for Windows)

1. **Download & Install**: Download **BlueStacks 5 (App Player)** from the official BlueStacks website (do **not** use BlueStacks X cloud-only or BlueStacks Air).
2. **Create/Use a Pie 64-bit Instance**: In BlueStacks Multi-Instance Manager, use **Pie 64-bit** (Android 9) — it is the most stable for PvZ Heroes.
3. **Display Settings**: Open BlueStacks **Settings -> Display**:
   - Orientation: **Landscape**
   - Resolution: **1280 x 720** or **1600 x 900** (16:9)
   - DPI: **240 DPI**
4. **Enable ADB (Required)**: Open BlueStacks **Settings -> Advanced** -> turn **ON** **Android Debug Bridge (ADB)** -> Save changes.
5. **Install & Sign In**: Open Google Play Store inside BlueStacks, install **Plants vs. Zombies Heroes**, launch it, complete/skip the tutorial, and sign in to your EA / Google account so your Ranked progress is saved.
6. **Verify Connection**: The bot auto-discovers BlueStacks 5 (`bluestacks.conf` / `127.0.0.1:5555`). Run:

```powershell
.\scripts\check_setup.ps1 -CaptureTest
```

*(If you also want to run the standalone `pvzh-bot run` autonomous loop, add `GEMINI_API_KEY` to `.env` and pass `-PingModel`. If you want Antigravity itself to play directly in chat via `.agents/skills/play-pvzh-ranked`, no `GEMINI_API_KEY` is needed!)*

Open `runs\calibration_capture.png` to verify the screenshot and `0–1000` grid look crisp.

#### Option B: Windows Desktop Window

If running PvZ Heroes inside Google Play Games on PC, scrcpy, or an emulator window without ADB:

```powershell
.\scripts\run_ranked.ps1 -Backend window -WindowTitle "Plants vs. Zombies"
```

*(Note: Keep the game window visible and unminimized while the bot runs.)*

### 4. Test Safely Before Playing Live

Run a single dry-run step (captures screen, asks Gemini 4 Hydrogen Medium, saves annotated frame, does **not** click):

```powershell
.\.venv\Scripts\pvzh-bot.exe step --dry-run
```

Or run the continuous dry-run loop:

```powershell
.\scripts\run_dry_run.ps1
```

### 5. Play Ranked Online Repeatedly

Run indefinitely (until `Ctrl+C`):

```powershell
.\scripts\run_ranked.ps1
```

Common repeatable invocations:

```powershell
# Play exactly 5 ranked matches as Plants
.\scripts\run_ranked.ps1 -MaxMatches 5 -Side plants

# Play ranked on BlueStacks/LDPlayer over ADB TCP
.\scripts\run_ranked.ps1 -Connect 127.0.0.1:5555 -MaxMatches 10

# Override thinking level if desired (default is medium)
.\scripts\run_ranked.ps1 -ThinkingLevel medium

# View aggregate W/L record and token usage across all past runs
.\.venv\Scripts\pvzh-bot.exe stats
```

---

## Configuration Reference

Settings are resolved in order: **defaults < `config/bot.yaml` < `.env` / environment variables < CLI flags**.

Key `config/bot.yaml` options:

| Section | Key | Default | Description |
| --- | --- | --- | --- |
| `model` | `name` | `"gemini-4-hydrogen"` | Gemini 4 Hydrogen model ID |
| `model` | `thinking_level` | `"medium"` | Reasoning level (`low`, `medium`, `high`, `xhigh`) |
| `model` | `image_resolution` | `"high"` | Vision input resolution (`low`, `medium`, `high`, `ultra_high`) |
| `model` | `max_context_turns` | `14` | Max chained turns before refreshing `previous_interaction_id` |
| `device` | `backend` | `"adb"` | `"adb"` or `"window"` |
| `device` | `adb_connect_address` | `null` | Optional `host:port` to auto-`adb connect` on startup |
| `device` | `auto_launch_game` | `true` | Auto-launch `com.ea.gp.pvzheroes` when using ADB |
| `gameplay` | `preferred_side` | `"auto"` | `"auto"`, `"plants"`, or `"zombies"` |
| `gameplay` | `max_matches` | `0` | Stop after N completed matches (`0` = unlimited) |
| `gameplay` | `dry_run` | `false` | Analyze and log actions without sending inputs |
| `vision` | `overlay_grid` | `true` | Draw 0–1000 coordinate grid for accurate drags & taps |
| `vision` | `save_screenshots` | `true` | Save annotated frames to `runs/<session>/frames/` |

---

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe
```
