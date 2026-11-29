"""
Antigravity Zero-API Parallel Subagent Workflow for Apex Clipper.

Usage (invoked via Antigravity `run_workflow` tool):
    ScriptPath: "<repo>/workflows/antigravity_scan.py"
    Cwd: "<repo>"
    Args: {
        "input_path": "/path/to/apex_vod_or_folder",
        "coarse_model": "flash_lite",   # flash_lite | flash | inherit | pro
        "fine_model": "flash",          # flash_lite | flash | inherit | pro
        "coarse_fps": 1.5,
        "fine_fps": 6.0,
        "min_score": 5.5,
        "max_parallel": 4,
        "force": false,
        "archive": true,
        "export_jy": false,
        "export_mp4": false,
        "bgm": "",
        "aspect": "16:9",
        "draft_name": ""
    }

Zero Gemini API billing: every video chunk is inspected by an isolated subagent
via `read_file`, returning only compact JSON timestamps so the main conversation
context never bloats.
"""

import json
import os
import shutil
import subprocess
import sys
from uuid import uuid4
from pathlib import Path


def _find_cli(project_dir: Path) -> list[str]:
    win_cli = project_dir / ".venv" / "Scripts" / "apex-clipper.exe"
    if win_cli.exists():
        return [str(win_cli)]
    posix_cli = project_dir / ".venv" / "bin" / "apex-clipper"
    if posix_cli.exists():
        return [str(posix_cli)]
    win_py = project_dir / ".venv" / "Scripts" / "python.exe"
    if win_py.exists():
        return [str(win_py), "-m", "apex_clipper.cli"]
    posix_py = project_dir / ".venv" / "bin" / "python"
    if posix_py.exists():
        return [str(posix_py), "-m", "apex_clipper.cli"]
    found = shutil.which("apex-clipper")
    if found:
        return [found]
    return [sys.executable, "-m", "apex_clipper.cli"]


def _run_cli(project_dir: Path, cli_args: list[str]) -> str:
    cmd = [*_find_cli(project_dir), *cli_args]
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONIOENCODING": "utf-8"}
    proc = subprocess.run(
        cmd,
        cwd=str(project_dir),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"CLI 命令执行失败 ({' '.join(cmd)}):\n{proc.stdout}\n{proc.stderr}"
        )
    return proc.stdout.strip()


def _batched(items: list, batch_size: int) -> list[list]:
    size = max(1, int(batch_size))
    return [items[i : i + size] for i in range(0, len(items), size)]


# Read workflow Args with sensible defaults (supports input_path or input_paths list)
project_dir = Path(os.getcwd()).resolve()
raw_paths = args.get("input_paths")
if raw_paths:
    input_paths = [str(p) for p in raw_paths] if isinstance(raw_paths, list) else [str(raw_paths)]
else:
    single = args.get("input_path")
    if not single:
        raise ValueError("请在 Args 中提供 input_path 或 input_paths（Apex 录像文件或文件夹路径）。")
    input_paths = [str(single)]

coarse_model = str(args.get("coarse_model", "flash_lite"))
fine_model = str(args.get("fine_model", "flash"))
coarse_fps = float(args.get("coarse_fps", 1.5))
fine_fps = float(args.get("fine_fps", 6.0))
min_score = float(args.get("min_score", 5.5))
max_parallel = int(args.get("max_parallel", 4))
force = bool(args.get("force", False))
do_archive = bool(args.get("archive", True))
do_export_jy = bool(args.get("export_jy", False))
do_export_mp4 = bool(args.get("export_mp4", False))
bgm_path = str(args.get("bgm", "") or "").strip()
aspect = str(args.get("aspect", "16:9"))
draft_name = str(args.get("draft_name", "") or "").strip()

work_dir = project_dir / "data" / "cache" / "antigravity_runs" / uuid4().hex
work_dir.mkdir(parents=True, exist_ok=True)
coarse_manifest_path = work_dir / "coarse_manifest.json"
coarse_results_path = work_dir / "coarse_results.json"
fine_manifest_path = work_dir / "fine_manifest.json"
fine_results_path = work_dir / "fine_results.json"

# ============================================================================
# Phase 1: Local FFmpeg Timecode Proxy Chunking (0 tokens)
# ============================================================================
phase("Stage 1 · 本地生成带时间码的低清代理块")
prepare_coarse_args = [
    "prepare-coarse",
    *input_paths,
    "--coarse-fps",
    str(coarse_fps),
    "--output",
    str(coarse_manifest_path),
]
if force:
    prepare_coarse_args.append("--force")

log(_run_cli(project_dir, prepare_coarse_args))
coarse_manifest = json.loads(coarse_manifest_path.read_text(encoding="utf-8"))
videos = coarse_manifest.get("videos", [])

if not videos:
    log("所有录像均已扫描过（如需重扫请传 force=true）。")
else:
    coarse_sys = coarse_manifest["system_prompt"]
    coarse_schema = coarse_manifest["schema"]

    # Flatten (video_idx, chunk) tasks for bounded parallel subagent fan-out
    coarse_tasks = []
    for v_idx, v in enumerate(videos):
        for ch in v["chunks"]:
            coarse_tasks.append((v_idx, v["video_name"], ch))

    # ========================================================================
    # Phase 2: Parallel Isolated Subagents — Stage 1 Coarse Scan
    # ========================================================================
    phase(f"Stage 1 · 并行 Subagent 粗扫 ({len(coarse_tasks)} 块, model={coarse_model})")
    log(f"准备调度 {len(coarse_tasks)} 个隔离上下文子 Agent（每批最多 {max_parallel} 个并行）...")

    async def _run_coarse_task(task):
        _, v_name, ch = task
        prompt = (
            f"{coarse_sys}\n\n"
            f"请调用 `read_file` 工具观看本地视频文件：\n"
            f"`{ch['proxy_path']}`\n\n"
            f"{ch['user_prompt']}\n"
            f"不要执行任何其他命令或修改文件；看完视频后立即通过 `finish` 返回符合 schema 的结构化结果。"
        )
        res = await agent(
            prompt,
            schema=coarse_schema,
            role=f"粗扫 {v_name} 块#{ch['chunk_index'] + 1}",
            model=coarse_model,
        )
        return res

    coarse_outputs = []
    for batch in _batched(coarse_tasks, max_parallel):
        batch_res = await parallel(batch, _run_coarse_task)
        coarse_outputs.extend(batch_res)

    # Assemble Stage 1 results JSON
    coarse_results = {"videos": []}
    for v in videos:
        coarse_results["videos"].append(
            {
                "source_video": v["source_video"],
                "video_name": v["video_name"],
                "file_hash": v["file_hash"],
                "chunks": [],
            }
        )
    for (v_idx, _, ch), res in zip(coarse_tasks, coarse_outputs):
        coarse_results["videos"][v_idx]["chunks"].append(
            {
                "chunk_index": ch["chunk_index"],
                "source_start_sec": ch["source_start_sec"],
                "duration_sec": ch["duration_sec"],
                "is_gameplay": res.get("is_gameplay", True),
                "candidates": res.get("candidates", []),
            }
        )
    coarse_results_path.write_text(
        json.dumps(coarse_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ========================================================================
    # Phase 3: Merge Candidates & Cut High-FPS Fine Proxies Locally
    # ========================================================================
    phase("Stage 2 · 合并区间并切出高帧率候选团战")
    log(
        _run_cli(
            project_dir,
            [
                "prepare-fine",
                str(coarse_results_path),
                "--fine-fps",
                str(fine_fps),
                "--output",
                str(fine_manifest_path),
            ],
        )
    )
    fine_manifest = json.loads(fine_manifest_path.read_text(encoding="utf-8"))
    fine_sys = fine_manifest["system_prompt"]
    fine_schema = fine_manifest["schema"]

    fine_tasks = []
    for v_idx, v in enumerate(fine_manifest.get("videos", [])):
        for iv in v["intervals"]:
            fine_tasks.append((v_idx, v["video_name"], iv))

    # ========================================================================
    # Phase 4: Parallel Isolated Subagents — Stage 2 Fine Analysis
    # ========================================================================
    phase(f"Stage 2 · 并行 Subagent 精析打分 ({len(fine_tasks)} 段团战, model={fine_model})")
    log(f"开始对 {len(fine_tasks)} 个候选团战进行隔离精析（每批最多 {max_parallel} 个并行）...")

    async def _run_fine_task(task):
        _, v_name, iv = task
        prompt = (
            f"{fine_sys}\n\n"
            f"请调用 `read_file` 工具仔细观看本地高帧率候选片段：\n"
            f"`{iv['proxy_path']}`\n\n"
            f"{iv['user_prompt']}\n"
            f"不要执行任何其他命令或修改文件；看完视频后立即通过 `finish` 返回符合 schema 的结构化结果。"
        )
        res = await agent(
            prompt,
            schema=fine_schema,
            role=f"精析 {v_name} #{iv['interval_index'] + 1}",
            model=fine_model,
        )
        return res

    fine_outputs = []
    for batch in _batched(fine_tasks, max_parallel):
        batch_res = await parallel(batch, _run_fine_task)
        fine_outputs.extend(batch_res)

    fine_results = {"videos": []}
    for v in fine_manifest.get("videos", []):
        fine_results["videos"].append(
            {
                "source_video": v["source_video"],
                "video_name": v["video_name"],
                "file_hash": v["file_hash"],
                "intervals": [],
            }
        )
    for (v_idx, _, iv), res in zip(fine_tasks, fine_outputs):
        fine_results["videos"][v_idx]["intervals"].append(
            {
                "interval_index": iv["interval_index"],
                "start_sec": iv["start_sec"],
                "end_sec": iv["end_sec"],
                "hud_check": res.get("hud_check"),
                "highlights": res.get("highlights", []),
                "events": res.get("events"),
            }
        )
    fine_results_path.write_text(
        json.dumps(fine_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # ========================================================================
    # Phase 5: Import Into SQLite, Archive Clips, Refresh Dashboard & Export
    # ========================================================================
    phase("Stage 3 · 入库、无损分类归档与导出")
    import_args = [
        "import-highlights",
        str(fine_results_path),
        "--result-json",
        str(work_dir / "imported.json"),
        "--min-score",
        str(min_score),
    ]
    if force:
        import_args.append("--force")
    if do_archive:
        import_args.append("--archive")
    log(_run_cli(project_dir, import_args))
    log(_run_cli(project_dir, ["stats"]))

    imported = json.loads((work_dir / "imported.json").read_text(encoding="utf-8"))
    eligible = [row for row in imported if row["score"] >= max(min_score, 7.0)]
    eligible.sort(key=lambda row: (-row["score"], -row["knocks"], row["id"]))
    export_ids = ",".join(str(row["id"]) for row in eligible[:12])
    if (do_export_jy or do_export_mp4) and not export_ids:
        log("本批没有达到导出评分的高光，跳过导出。")

    if do_export_jy and export_ids:
        jy_args = ["export-jy", "--ids", export_ids, "--aspect", aspect]
        if bgm_path:
            jy_args.extend(["--bgm", bgm_path])
        if draft_name:
            jy_args.extend(["--name", draft_name])
        log(_run_cli(project_dir, jy_args))

    if do_export_mp4 and export_ids:
        mp4_args = ["export-mp4", "--ids", export_ids, "--aspect", aspect, "--flash"]
        if bgm_path:
            mp4_args.extend(["--bgm", bgm_path])
        log(_run_cli(project_dir, mp4_args))

print("Antigravity 零 API 费并行扫描流程已全部完成！")
