# AGENTS.md — PvZ Heroes Ranked Bot

Autonomous & agent-controlled bot for playing **Plants vs. Zombies Heroes** ranked online matches on **BlueStacks 5 (Pie 64-bit)** via ADB (or Windows desktop capture).

## Project Overview
- **Goal**: Queue Ranked Online matches in PvZ Heroes (`com.ea.gp.pvzheroes`), play optimally, and rank up the account.
- **Coordinate System**: All screenshots use a normalized `0–1000` grid (`x`: 0 left → 1000 right, `y`: 0 top → 1000 bottom).
- **Source Layout**:
  - `src/pvzh_bot/cli.py` — `pvzh-bot` CLI (`doctor`, `devices`, `capture`, `tap`, `drag`, `back`, `launch`, `step`, `run`, `local`, `stats`).
  - `src/pvzh_bot/device/bluestacks.py` — BlueStacks 5 discovery (`bluestacks.conf`, `HD-Player.exe`) and launcher.
  - `src/pvzh_bot/device/adb.py` — ADB capture (`screencap`), `/dev/input/eventX` multi-touch 4-phase drag driver (with `draganddrop` / `swipe` fallback).
  - `src/pvzh_bot/engine/` — Heavyweight local engine (no API key):
    - `cards.py` — PvZ Heroes Plant & Superpower knowledge base, tooltip OCR parser, and `CardArtCache` (`runs/card_cache.json`).
    - `perception.py` — `RapidOCR` + OpenCV HSV/contour screen, HUD, 5-lane board, and dynamic hand scanner.
    - `solver.py` — Left-to-right combat simulator & tactical turn/mulligan planner.
  - `src/pvzh_bot/local_bot.py` — Closed-loop `LocalPvzhBot` runner with verification & CV debug telemetry.
  - `src/pvzh_bot/agent.py` & `runner.py` — Autonomous Gemini 4 Hydrogen (`medium`) Interactions API loop.
  - `.agents/skills/play-pvzh-ranked/SKILL.md` — Agent runbook for playing ranked matches.

## Quick Commands
- Check BlueStacks, ADB, and API key: `.\.venv\Scripts\pvzh-bot.exe doctor`
- Launch BlueStacks 5: `.\.venv\Scripts\pvzh-bot.exe launch --emulator`
- Launch PvZ Heroes on ADB: `.\.venv\Scripts\pvzh-bot.exe launch`
- Capture gridded screenshot: `.\.venv\Scripts\pvzh-bot.exe capture --out runs\live.png`
- Direct input (0–1000 coords): `.\.venv\Scripts\pvzh-bot.exe tap <x> <y>` / `drag <x1> <y1> <x2> <y2>` / `back`
- Local CV + OCR + Expectimax bot (no API key): `.\scripts\run_local.ps1 -Side plants -Deck PMC`
- Autonomous Gemini loop (requires `GEMINI_API_KEY` in `.env`): `.\scripts\run_ranked.ps1`
- Run tests: `.\.venv\Scripts\python.exe -m pytest -v`
