---
name: apex-clipper
description: >-
  Scan full-match Apex Legends VOD recordings, build a searchable highlight library,
  archive categorized clips, and export JianYing (CapCut) drafts or FFmpeg montages
  with BGM beat-sync. Supports both Mode A (standalone Gemini API with selectable
  presets/Flex tier) and Mode B (Antigravity zero-API parallel subagent workflow).
---

# Apex Clipper Skill

Use this skill when the user wants to scan, organize, or edit local Apex Legends
(or FPS) gameplay recordings using the `apex-clipper` project.

## Step 1: Let the User Choose Analysis Mode & Inference Options

If the user has not already specified a mode, briefly confirm which analysis mode they prefer:

1. **Mode A — Standalone Gemini API (`apex-clipper scan`)**
   - Best for unattended batch scanning of many matches; logs exact token usage and USD/CNY cost.
   - Selectable presets (`--preset`):
     - `balanced` *(recommended)*: Flash-Lite 1.5fps coarse + Hydrogen 3fps low thinking + `--service-tier flex` (50% off, ~\$0.11–\$0.18 per 20-min match)
     - `quality`: Flash-Lite 1.5fps coarse + Hydrogen 6fps medium thinking + `standard` (highest precision, ~\$0.53–\$0.68 per match)
     - `budget`: Flash-Lite for both stages + 3fps + `flex` (~\$0.03–\$0.06 per match)
   - Individual overrides are also supported: `--service-tier standard|flex|priority`, `--coarse-model`, `--fine-model`, `--coarse-thinking`, `--fine-thinking`, `--coarse-fps`, `--fine-fps`, `--coarse-strategy cloud|hybrid`, `--stage all|coarse|fine`, `--windows`, `--agentic`, `--min-score`.

2. **Mode B — Antigravity Zero-API Parallel Subagent Workflow (`workflows/antigravity_scan.py`)**
   - Uses **\$0 Gemini API billing** by fanning out isolated subagents via `run_workflow`.
   - Each subagent inspects only a single timecode-stamped proxy clip via `read_file` and returns compact JSON, preventing main-conversation context bloat.
   - Selectable workflow `Args`:
     - `input_path`: video file or folder path
     - `coarse_model`: `"flash_lite"` (default) | `"flash"` | `"inherit"` | `"pro"`
     - `fine_model`: `"flash"` (default) | `"flash_lite"` | `"inherit"` | `"pro"`
     - `fine_fps`: `6.0` (default)
     - `max_parallel`: `4` (default)
     - `min_score`: `5.5` (default)
     - `archive`: `true` (default)
     - `export_jy` / `export_mp4` / `bgm` / `aspect` / `draft_name`

## Step 2: Execute the Chosen Mode

### Mode A (Gemini API CLI)
```powershell
apex-clipper scan "<video_or_folder>" --preset balanced --archive
```

### Mode B (Antigravity Zero-API Workflow)
Invoke `run_workflow` with:
- `ScriptPath`: `<repo_root>/workflows/antigravity_scan.py`
- `Cwd`: `<repo_root>`
- `Description`: `"Zero-API parallel subagent scan of Apex Legends VODs"`
- `Args`: `{ "input_path": "<video_or_folder>", "coarse_model": "flash_lite", "fine_model": "flash", "archive": true }`

## Step 3: Post-Scan Browsing & Dual Export

Both modes write into the exact same SQLite database (`data/highlights.db`), categorized archive folder (`output/library/`), and HTML dashboard (`output/index.html`).

- Inspect library & costs: `apex-clipper stats` and `apex-clipper list`
- Open local review desk (indexed paging, cut lists, in-player bad-case annotations): `apex-clipper review`
- Export & replay annotated bad cases / A-B evaluate coarse strategies:
  - `apex-clipper export-cases -o data/bad_cases.json --include-clips`
  - `apex-clipper replay-cases data/bad_cases.json --mode rules|api|bridge`
  - `apex-clipper eval-coarse data/bad_cases.json --run-fine`
- Open local dashboard: `apex-clipper dashboard --open`
- Export JianYing draft (lossless HD source refs + beat-sync + volume ducking keyframes + captions):
  `apex-clipper export-jy --min-score 7.5 --bgm "<bgm_path>" --name "Apex高燃集锦"` (or `--cut-list <id>`)
- Export FFmpeg MP4 (NVENC/AMF/QSV accelerated, 16:9 or 9:16):
  `apex-clipper export-mp4 --min-score 7.5 --bgm "<bgm_path>" --aspect 16:9 --flash` (or `--cut-list <id>`)
