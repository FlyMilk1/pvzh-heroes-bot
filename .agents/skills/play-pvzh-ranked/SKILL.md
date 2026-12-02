---
name: play-pvzh-ranked
description: >-
  Play Plants vs. Zombies Heroes ranked online matches on BlueStacks 5 to rank up the user's account.
  Activate whenever the user asks Antigravity to play PvZ Heroes, queue ranked matches, or test/control the BlueStacks game instance.
---

# Play Plants vs. Zombies Heroes Ranked (BlueStacks 5)

Use this skill when the user asks you to play **Plants vs. Zombies Heroes** ranked matches on BlueStacks 5 and rank up their account.

## 1. Check Readiness First

Run the doctor check in `c:\Users\User\Projects\pvzh-heroes-bot`:

```powershell
.\.venv\Scripts\pvzh-bot.exe doctor
```

- If **BlueStacks 5** is installed but not running:
  ```powershell
  .\.venv\Scripts\pvzh-bot.exe launch --emulator
  ```
  Wait ~15–20 seconds for BlueStacks to boot, then re-run `doctor`.
- If **BlueStacks 5** shows `ADB OFF`: tell the user to open BlueStacks **Settings -> Advanced -> enable Android Debug Bridge (ADB)**.
- If **PvZ Heroes App** is `INSTALLED` and not in the foreground:
  ```powershell
  .\.venv\Scripts\pvzh-bot.exe launch
  ```

## 2. Choose How to Play

### Option A: Autonomous Bot (`pvzh-bot run`) — When `GEMINI_API_KEY` is OK
If `doctor` shows `GEMINI_API_KEY | OK`, you can run the autonomous Gemini 4 Hydrogen (Medium) loop directly:

```powershell
# Play N ranked matches (or omit -MaxMatches to run until stopped)
.\scripts\run_ranked.ps1 -MaxMatches 5
```

Monitor progress via `runs/<session_id>/summary.json` and `runs/<session_id>/session.log`.

### Option B: Direct Antigravity Play (No `GEMINI_API_KEY` Required)
If `GEMINI_API_KEY` is missing or the user specifically wants **you** to play directly:

1. Capture the current BlueStacks screen with the `0–1000` coordinate grid:
   ```powershell
   .\.venv\Scripts\pvzh-bot.exe capture --out runs\live.png
   ```
2. Inspect `c:\Users\User\Projects\pvzh-heroes-bot\runs\live.png` using `read_file`.
3. Read the `0–1000` grid (`x`: 0 left -> 1000 right, `y`: 0 top -> 1000 bottom) and execute inputs:
   - Tap button/card:
     ```powershell
     .\.venv\Scripts\pvzh-bot.exe tap <x> <y>
     ```
   - Drag card from hand `(x1, y1)` to lane/target `(x2, y2)`:
     ```powershell
     .\.venv\Scripts\pvzh-bot.exe drag <x1> <y1> <x2> <y2> --duration-ms 550
     ```
   - Dismiss popup with Android Back:
     ```powershell
     .\.venv\Scripts\pvzh-bot.exe back
     ```
4. Wait 2–4 seconds during animations/opponent turns before capturing `runs\live.png` again.

## 3. Ranked Gameplay & Safety Rules

- **Navigation**: Home -> **Multiplayer** -> **Ranked** (NOT Casual / Friend Battle) -> **Battle / Play**.
- **Lanes (left to right)**: Lane 1 = **Heights**, Lanes 2–4 = **Ground**, Lane 5 = **Water** (Amphibious only).
- **Turn Order**: Zombie Play -> Plant Play -> Zombie Tricks -> Combat (left-to-right).
- **Mulligan**: Replace 4+ cost bricks to curve out turns 1–3, then tap **Confirm / Ready**.
- **Strict Safety**:
  - NEVER open the Shop, buy Packs/Gems, or spend real money.
  - NEVER tap Settings or **Concede**.
  - Dismiss unwanted promo popups with `X` / `No Thanks` / `back`.
