---
name: apex-clipper
description: >-
  Scan full-match Apex Legends VOD recordings, curate clips in the local review desk,
  annotate and replay bad cases, benchmark coarse strategies, archive categorized clips,
  and export JianYing (CapCut) drafts or FFmpeg montages with BGM beat-sync. Supports
  both Mode A (standalone Gemini API with selectable presets/Flex tier) and Mode B
  (Antigravity zero-API parallel subagent workflow).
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

## Step 3: Post-Scan Review, Curation & Dual Export

Both modes write into the exact same SQLite database (`data/highlights.db`), categorized archive folder (`output/library/`), and static HTML snapshot (`output/index.html`).

- Inspect library, costs & upload traffic: `apex-clipper stats` and `apex-clipper list`
- **Interactive Review Desk (primary UI)**: `apex-clipper review` (or `apex-clipper review "<video>"` to register a VOD manually without model calls)
  - Supports SQLite-backed paging/filtering, confirming `uncertain` attribution conflicts, trimming `I`/`P`/`O` bounds, building cross-match cut lists, and in-player bad-case annotations (`M`).
- **Static Offline Snapshot Dashboard (read-only)**: `apex-clipper dashboard --open` (generates single-file `output/index.html` for quick offline previewing without starting a local server).
- Export JianYing draft (lossless HD source refs + beat-sync + volume ducking keyframes + captions):
  `apex-clipper export-jy --min-score 7.5 --bgm "<bgm_path>" --name "Apex高燃集锦"` (or `--cut-list <id>`)
- Export FFmpeg MP4 (NVENC/AMF/QSV accelerated, 16:9 or 9:16):
  `apex-clipper export-mp4 --min-score 7.5 --bgm "<bgm_path>" --aspect 16:9 --flash` (or `--cut-list <id>`)
- Clean intermediate proxy/workflow/replay/temp caches without touching `highlights.db` or `output/library/`:
  `apex-clipper clean --dry-run` then `apex-clipper clean` (add `--keep-pending` to preserve unfinished scans)

## Step 4: Bad-Case Annotation, Targeted Replay & Coarse A/B Evaluation

Use this loop whenever improving HUD attribution rules (`attribution.py`), fine-scan prompts (`prompts.py`), or evaluating experimental hybrid coarse scanning (`--coarse-strategy hybrid`):

1. **Annotate in-player**: Run `apex-clipper review`, locate misattributed teammate kills, false positives, wrong weapons/timings, or missed kills at any timestamp, press `M` to save an annotation (snapshots raw model output, rule output, and versions with full revision history).
2. **Export dataset** (add `--include-clips` to cut verified offline clips for portable replay):
   ```powershell
   apex-clipper export-cases -o data/bad_cases.json --include-clips
   ```
3. **Targeted replay** (compares old vs new results and reports `fixed`, `regressed`, `manual_review`, and `uncertain_remaining` cases):
   - Zero-cost rule-only replay after editing `attribution.py`:
     `apex-clipper replay-cases data/bad_cases.json --mode rules`
   - Re-run only affected intervals via Gemini API after editing prompts/model:
     `apex-clipper replay-cases data/bad_cases.json --mode api`
   - Export zero-API subagent replay manifest (`replay_fine_manifest.json`):
     `apex-clipper replay-cases data/bad_cases.json --mode bridge`
4. **Compare cloud vs hybrid coarse strategy**:
   - Offline window coverage comparison: `apex-clipper eval-coarse data/bad_cases.json`
   - End-to-end A/B evaluation with independent fine scans: `apex-clipper eval-coarse data/bad_cases.json --run-fine`
   - Experimental hybrid coarse scan on a VOD (default remains `cloud`):
     `apex-clipper scan "<video>" --coarse-strategy hybrid --stage coarse`
