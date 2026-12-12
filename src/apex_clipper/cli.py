"""CLI entry point for Apex Clipper."""

from __future__ import annotations

import json
import shutil
import webbrowser
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .bad_cases import (
    export_bad_cases,
    prepare_replay_manifest,
    replay_bad_cases_rules,
    replay_bad_cases_windows,
)
from .beat_sync import analyze_bgm, plan_timeline
from .bridge import import_fine_results, prepare_coarse_batch, prepare_fine_batch
from .cleaner import PendingStateReadError, clean_intermediate_artifacts
from .config import AppConfig, SCAN_PRESETS, apply_preset, load_config
from .dashboard import generate_dashboard
from .database import HighlightDatabase
from .export_ffmpeg import archive_highlights, export_montage_mp4
from .export_jianying import export_jianying_draft
from .ffmpeg_utils import discover_videos, probe_video, compute_fast_file_hash
from .hybrid_coarse import benchmark_local_hybrid_against_db
from .review import ReviewLibrary
from .review_server import serve
from .scanner import ApexMatchScanner

app = typer.Typer(
    name="apex-clipper",
    help="Apex 英雄自动化高光扫描、分类素材库与双引擎导出工具（支持 Gemini API 模式 + Antigravity 零 API 费并行子 Agent 模式）",
    no_args_is_help=True,
)
console = Console()


def _parse_ids(ids_str: Optional[str]) -> Optional[list[int]]:
    if not ids_str:
        return None
    out: list[int] = []
    for part in ids_str.split(","):
        p = part.strip()
        if p:
            out.append(int(p))
    return out or None


def _fmt_time(sec: float) -> str:
    m = int(sec // 60)
    r = sec % 60
    return f"{m:02d}:{r:04.1f}"


def _fmt_bytes(num_bytes: int) -> str:
    if num_bytes >= 1024 * 1024 * 1024:
        return f"{num_bytes / (1024 * 1024 * 1024):.2f} GB"
    if num_bytes >= 1024 * 1024:
        return f"{num_bytes / (1024 * 1024):.2f} MB"
    if num_bytes >= 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes} B"


def _open_db(cfg: AppConfig) -> HighlightDatabase:
    return HighlightDatabase(cfg.resolve_path(cfg.library.db_path))


@app.command("init")
def cmd_init() -> None:
    """在当前目录初始化 config.yaml 和 .env 模板文件。"""
    cwd = Path.cwd()
    pkg_root = Path(__file__).resolve().parents[2]
    created: list[str] = []

    for src_name, dst_name in [("config.example.yaml", "config.yaml"), (".env.example", ".env")]:
        dst = cwd / dst_name
        src = pkg_root / src_name
        if not dst.exists() and src.exists():
            shutil.copy(src, dst)
            created.append(dst_name)

    if created:
        console.print(f"[green]已创建配置文件：[/green]{', '.join(created)}")
        console.print(
            "· 走独立 API 模式：编辑 [bold].env[/bold] 填入 [cyan]GEMINI_API_KEY[/cyan]\n"
            "· 走 Antigravity 零 API 模式：无需 API Key，直接在 Antigravity 中运行 [cyan]workflows/antigravity_scan.py[/cyan]"
        )
    else:
        console.print("[yellow]config.yaml 和 .env 已存在，未覆盖。[/yellow]")


@app.command("presets")
def cmd_presets() -> None:
    """查看所有可选的扫描模式与 API 推理省钱预设档位。"""
    t = Table(title="Apex Clipper · 扫描模式与预设对比")
    t.add_column("模式 / 预设名", style="bold cyan", no_wrap=True)
    t.add_column("定位", style="magenta")
    t.add_column("配置细节")
    t.add_column("20分钟单局估算成本", style="yellow", no_wrap=True)

    for key, spec in SCAN_PRESETS.items():
        t.add_row(f"--preset {key}", spec["label"], spec["description"], spec["est_cost_per_20m"])

    t.add_row(
        "antigravity (零API)",
        "Antigravity 并行 Subagent 模式",
        "本地 FFmpeg 切时间码代理 → 并行子 Agent 直接看视频 → 入库归档导出（完全隔离上下文）",
        "$0 API 费（走 Antigravity 额度）",
    )
    console.print(t)
    console.print(
        "\n提示：所有参数均可在 [bold]config.yaml[/bold] 配置，或通过 `apex-clipper scan` 的 "
        "`--preset` / `--service-tier` / `--coarse-model` / `--fine-model` / `--fine-fps` / `--fine-thinking` 临时覆盖。"
    )


@app.command("scan")
def cmd_scan(
    input_path: list[Path] = typer.Argument(..., help="一个或多个录像文件、文件夹"),
    stage: str = typer.Option("all", "--stage", help="all / coarse / fine；fine 复用已存区间"),
    windows: Optional[str] = typer.Option(None, "--windows", help="单个录像待精析的区间 ID，以逗号分隔"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="自定义 config.yaml 路径"),
    preset: Optional[str] = typer.Option(None, "--preset", "-p", help="快捷预设档位: quality / balanced / budget"),
    service_tier: Optional[str] = typer.Option(None, "--service-tier", help="API 计费推理层: standard / flex(半价) / priority"),
    coarse_model: Optional[str] = typer.Option(None, "--coarse-model", help="覆盖 Stage 1 粗扫模型"),
    fine_model: Optional[str] = typer.Option(None, "--fine-model", help="覆盖 Stage 2 精析模型"),
    coarse_thinking: Optional[str] = typer.Option(None, "--coarse-thinking", help="Stage 1 思考深度: low / medium / high"),
    fine_thinking: Optional[str] = typer.Option(None, "--fine-thinking", help="Stage 2 思考深度: low / medium / high"),
    coarse_fps: Optional[float] = typer.Option(None, "--coarse-fps", help="Stage 1 粗扫采样帧率 (默认 1.5)"),
    fine_fps: Optional[float] = typer.Option(None, "--fine-fps", help="Stage 2 精析采样帧率 (如 3.0 或 6.0)"),
    coarse_strategy: Optional[str] = typer.Option(None, "--coarse-strategy", help="粗扫策略: cloud (默认云端对照) / hybrid (本地多信号并集试验)"),
    min_score: Optional[float] = typer.Option(None, "--min-score", help="覆盖推荐片段最低评分 (1.0-10.0)"),
    force: bool = typer.Option(False, "--force", "-f", help="强制重新扫描已入库的视频"),
    agentic: bool = typer.Option(False, "--agentic", help="Stage 1 粗扫启用 Gemini Agentic 动态视频导航模式"),
    archive: bool = typer.Option(False, "--archive", "-a", help="扫描完成后自动无损切出分类短片"),
    no_dashboard: bool = typer.Option(False, "--no-dashboard", help="跳过自动生成本地 HTML 看板"),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive", help="是否递归扫描子目录"),
) -> None:
    """【模式 A · 独立 Gemini API】两阶段自动扫描完整录像并记录精确 Token/费用。"""
    cfg = load_config(config)
    if preset:
        apply_preset(cfg, preset)
    if service_tier:
        cfg.gemini.service_tier = service_tier.strip().lower()
    if coarse_model:
        cfg.gemini.coarse_model = coarse_model
    if fine_model:
        cfg.gemini.fine_model = fine_model
    if coarse_thinking:
        cfg.gemini.coarse_thinking_level = coarse_thinking
    if fine_thinking:
        cfg.gemini.fine_thinking_level = fine_thinking
    if coarse_fps is not None:
        cfg.proxy.coarse_fps = coarse_fps
    if fine_fps is not None:
        cfg.proxy.fine_fps = fine_fps
    if coarse_strategy:
        st_clean = coarse_strategy.strip().lower()
        if st_clean not in {"cloud", "hybrid"}:
            raise typer.BadParameter("--coarse-strategy 仅支持 cloud 或 hybrid")
        cfg.proxy.coarse_strategy = st_clean
    if min_score is not None:
        cfg.library.min_score_to_keep = min_score
    if agentic:
        cfg.gemini.coarse_processing = "agentic"

    videos = list(dict.fromkeys(v for path in input_path for v in discover_videos(path, recursive=recursive)))
    if not videos:
        console.print(f"[yellow]未在 {input_path} 下找到视频文件。[/yellow]")
        raise typer.Exit(code=1)

    if stage not in {"all", "coarse", "fine"} or (windows and (stage != "fine" or len(videos) != 1)):
        raise typer.BadParameter("--stage 可选 all/coarse/fine；--windows 仅适用于单局 fine")
    window_ids = set(_parse_ids(windows) or [])
    db = _open_db(cfg)
    scanner = ApexMatchScanner(cfg, db, progress_cb=lambda m: console.print(m))

    preset_tag = f" | 预设: [bold green]{preset}[/bold green]" if preset else ""
    console.print(
        Panel.fit(
            f"待扫描录像: [bold]{len(videos)}[/bold] 个{preset_tag}\n"
            f"计费推理层: [yellow]{cfg.gemini.service_tier}[/yellow] | 推荐门槛: {cfg.library.min_score_to_keep}\n"
            f"Stage 1 粗扫: [cyan]{cfg.gemini.coarse_model}[/cyan] ({cfg.gemini.coarse_processing}, {cfg.proxy.coarse_fps}fps, think={cfg.gemini.coarse_thinking_level})\n"
            f"Stage 2 精析: [magenta]{cfg.gemini.fine_model}[/magenta] ({cfg.proxy.fine_fps}fps, think={cfg.gemini.fine_thinking_level})",
            title="Apex Clipper · Gemini API 扫描",
        )
    )

    total_saved = 0
    total_in_tok = 0
    total_out_tok = 0
    total_usd = 0.0
    total_cny = 0.0
    total_uploaded_bytes = 0
    total_uploads = 0
    total_dup_uploads = 0
    total_reused_chunks = 0
    for idx, vp in enumerate(videos, start=1):
        console.rule(f"[{idx}/{len(videos)}] {vp.name}")
        summary = scanner.scan_video(vp, force=force, stage=stage, window_ids=window_ids)
        total_saved += summary.saved_highlights
        total_in_tok += summary.input_tokens
        total_out_tok += summary.output_tokens
        total_usd += summary.cost_usd
        total_cny += summary.cost_cny
        total_uploaded_bytes += summary.uploaded_bytes
        total_uploads += summary.upload_count
        total_dup_uploads += summary.duplicate_uploads
        total_reused_chunks += summary.reused_chunks

    console.print(
        f"\n[bold green]扫描完成！本次新入库 {total_saved} 条高光。[/bold green]\n"
        f"[cyan]模型费用: in={total_in_tok / 1000:.1f}K / out+think={total_out_tok / 1000:.1f}K | "
        f"估算费用: ${total_usd:.4f} (¥{total_cny:.2f})[/cyan]\n"
        f"[magenta]上传流量: {_fmt_bytes(total_uploaded_bytes)}（上传 {total_uploads} 次，"
        f"重复上传 {total_dup_uploads} 次，复用粗扫块 {total_reused_chunks} 个）[/magenta]"
    )

    if archive and total_saved > 0:
        records = db.query_highlights(sort_by="score")
        archive_highlights(db, records, cfg, lossless=True, progress_cb=lambda m: console.print(m))

    if not no_dashboard:
        dash = generate_dashboard(db, cfg.resolve_path(cfg.library.dashboard_path))
        console.print(f"本地可视化看板已更新：[link={dash.as_uri()}]{dash}[/link]")


@app.command("prepare-coarse")
def cmd_prepare_coarse(
    input_paths: list[Path] = typer.Argument(..., help="一个或多个整局 Apex 录像文件/文件夹路径"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    coarse_fps: Optional[float] = typer.Option(None, "--coarse-fps", help="粗扫代理帧率 (默认 1.5)"),
    force: bool = typer.Option(False, "--force", "-f", help="包含已扫过的录像"),
    recursive: bool = typer.Option(True, "--recursive/--no-recursive"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="输出的 coarse_manifest.json 路径"),
) -> None:
    """【模式 B · 零 API 桥接 1/3】本地 FFmpeg 生成带时间码的低清代理块与任务清单 JSON。"""
    cfg = load_config(config)
    if coarse_fps is not None:
        cfg.proxy.coarse_fps = coarse_fps
    db = _open_db(cfg)
    manifest, out_path = prepare_coarse_batch(
        input_paths,
        cfg,
        db,
        force=force,
        recursive=recursive,
        output_manifest=output,
        progress_cb=lambda m: console.print(m),
    )
    total_chunks = sum(len(v["chunks"]) for v in manifest["videos"])
    console.print(
        f"[green]Stage 1 代理清单已就绪：[/green]{out_path}\n"
        f"待看视频: {len(manifest['videos'])} 个 | 总代理块: {total_chunks} 块 | 跳过已扫: {len(manifest['skipped_videos'])} 个"
    )


@app.command("prepare-fine")
def cmd_prepare_fine(
    coarse_results_json: Path = typer.Argument(..., help="Stage 1 Subagent 汇总输出的粗扫结果 JSON"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    fine_fps: Optional[float] = typer.Option(None, "--fine-fps", help="Stage 2 精析代理帧率 (默认按配置)"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="输出的 fine_manifest.json 路径"),
) -> None:
    """【模式 B · 零 API 桥接 2/3】合并 Stage 1 候选区间并本地切出高帧率精析代理片段。"""
    cfg = load_config(config)
    manifest, out_path = prepare_fine_batch(
        coarse_results_json,
        cfg,
        output_manifest=output,
        fine_fps=fine_fps,
        progress_cb=lambda m: console.print(m),
    )
    total_ivs = sum(len(v["intervals"]) for v in manifest["videos"])
    console.print(
        f"[green]Stage 2 精析清单已就绪：[/green]{out_path}\n"
        f"待精析视频: {len(manifest['videos'])} 个 | 合并后候选团战: {total_ivs} 段"
    )


@app.command("import-highlights")
def cmd_import_highlights(
    fine_results_json: Path = typer.Argument(..., help="Stage 2 Subagent 汇总输出的精析结果 JSON"),
    result_json: Optional[Path] = typer.Option(None, "--result-json", help="写出本次入库的片段 ID 和评分"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    min_score: Optional[float] = typer.Option(None, "--min-score", help="覆盖推荐片段最低评分"),
    force: bool = typer.Option(False, "--force", "-f", help="覆盖同一录像已有的高光记录"),
    archive: bool = typer.Option(False, "--archive", "-a", help="入库后立即按分类无损切出归档短片"),
    no_dashboard: bool = typer.Option(False, "--no-dashboard", help="跳过刷新本地 HTML 看板"),
) -> None:
    """【模式 B · 零 API 桥接 3/3】将外部/Subagent 分析结果导入 SQLite 高光库并归档出看板。"""
    cfg = load_config(config)
    db = _open_db(cfg)
    result = import_fine_results(
        fine_results_json,
        cfg,
        db,
        force=force,
        min_score=min_score,
        progress_cb=lambda m: console.print(m),
    )
    console.print(
        f"[bold green]导入完成！[/bold green]处理录像 {result['videos_processed']} 局，"
        f"新入库 {result['highlights_saved']} 条高光（IDs: {result['highlight_ids']}）。"
    )

    records = db.query_highlights(ids=result["highlight_ids"])
    if result_json:
        result_json.write_text(json.dumps([{"id": r.id, "score": r.score, "knocks": r.knock_count} for r in records]),
                               encoding="utf-8")
    if archive and records:
        archive_highlights(db, records, cfg, lossless=True, progress_cb=lambda m: console.print(m))

    if not no_dashboard:
        dash = generate_dashboard(db, cfg.resolve_path(cfg.library.dashboard_path))
        console.print(f"本地可视化看板已更新：[link={dash.as_uri()}]{dash}[/link]")


@app.command("list")
def cmd_list(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    min_score: Optional[float] = typer.Option(None, "--min-score", help="最低评分筛选 (1-10)"),
    min_knocks: Optional[int] = typer.Option(None, "--min-knocks", help="最低击倒数筛选"),
    category: Optional[str] = typer.Option(None, "--category", help="分类筛选，如 灭队_残局 / 一梭子锁死"),
    wipe: bool = typer.Option(False, "--wipe", help="仅看灭队片段"),
    clutch: bool = typer.Option(False, "--clutch", help="仅看残局/丝血反杀"),
    movement: bool = typer.Option(False, "--movement", help="仅看身法拉枪"),
    weapon: Optional[str] = typer.Option(None, "--weapon", help="武器关键词，如 R-99 / 克雷贝尔"),
    legend: Optional[str] = typer.Option(None, "--legend", help="传奇关键词，如 恶灵 / 地平线"),
    tag: Optional[str] = typer.Option(None, "--tag", help="标签关键词"),
    sort_by: str = typer.Option("score", "--sort", help="排序方式: score / knocks / time / recent"),
    limit: int = typer.Option(30, "--limit", "-n", help="最多展示条数"),
) -> None:
    """按评分/连杀/武器/传奇/标签检索本地高光素材库。"""
    cfg = load_config(config)
    db = _open_db(cfg)
    records = db.query_highlights(
        min_score=min_score,
        min_knocks=min_knocks,
        category=category,
        squad_wipe_only=wipe,
        clutch_only=clutch,
        movement_only=movement,
        weapon=weapon,
        legend=legend,
        tag=tag,
        sort_by=sort_by,
        limit=limit,
    )

    if not records:
        console.print("[yellow]没有符合条件的高光片段。[/yellow]")
        return

    table = Table(title=f"Apex 高光素材库（共匹配 {len(records)} 条）", show_lines=False)
    table.add_column("ID", justify="right", style="cyan", no_wrap=True)
    table.add_column("评级/分", justify="center", style="bold red", no_wrap=True)
    table.add_column("分类", style="magenta", no_wrap=True)
    table.add_column("击倒", justify="center", no_wrap=True)
    table.add_column("传奇 / 武器", style="green")
    table.add_column("高光标题", style="bold white")
    table.add_column("时间区间 (时长)", no_wrap=True)
    table.add_column("源录像", style="dim")

    for r in records:
        wipe_mark = " ★灭队" if r.is_squad_wipe else ""
        wep = "/".join(r.weapons[:2]) if r.weapons else "-"
        table.add_row(
            str(r.id),
            f"{r.tier} {r.score:.1f}",
            r.category,
            f"{r.knock_count}K{wipe_mark}",
            f"{r.legend} · {wep}",
            r.hook_caption or r.reason[:24],
            f"{_fmt_time(r.start_sec)}-{_fmt_time(r.end_sec)} ({r.duration_sec:.1f}s)",
            r.video_name,
        )

    console.print(table)


@app.command("stats")
def cmd_stats(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    export_json: Optional[Path] = typer.Option(None, "--json", help="同时导出完整素材库 JSON"),
) -> None:
    """查看高光素材库与累计 API Token/费用统计。"""
    cfg = load_config(config)
    db = _open_db(cfg)
    st = db.get_stats()

    usage = st.get("usage", {})
    transfer = st.get("transfer", {})
    cost_line = ""
    if usage.get("api_calls", 0) > 0:
        cost_line = (
            f"\n累计模型费用:   [bold cyan]{usage['api_calls']}[/bold cyan] 次调用（响应无效 {usage['invalid_responses']} 次） | "
            f"in={usage['input_tokens'] / 1000:.1f}K / out+think={usage['output_tokens'] / 1000:.1f}K | "
            f"[bold yellow]${usage['cost_usd']:.4f} (¥{usage['cost_cny']:.2f})[/bold yellow]"
        )
    transfer_line = ""
    if transfer.get("upload_count", 0) > 0 or transfer.get("reused_chunks", 0) > 0:
        transfer_line = (
            f"\n累计上传流量:   [bold magenta]{_fmt_bytes(transfer['uploaded_bytes'])}[/bold magenta] | "
            f"上传 {transfer['upload_count']} 次（重复 {transfer['duplicate_uploads']} 次） | "
            f"复用粗扫块 [bold green]{transfer['reused_chunks']}[/bold green] 个"
        )

    summary = (
        f"已扫描完整对局: [bold]{st['video_count']}[/bold] 局（共 {st['total_vod_sec'] / 60:.1f} 分钟）\n"
        f"入库高光总数:   [bold cyan]{st['highlight_count']}[/bold cyan] 条（总时长 {st['total_highlight_sec'] / 60:.1f} 分钟）\n"
        f"S级(9.0+) / A级(8.0+): [bold red]{st['s_tier_count']}[/bold red] / [bold yellow]{st['a_tier_count']}[/bold yellow]\n"
        f"总击倒数 / 灭队次数:    [bold green]{st['total_knocks']}[/bold green] / [bold magenta]{st['squad_wipes']}[/bold magenta]"
        f"{cost_line}{transfer_line}"
    )
    console.print(Panel.fit(summary, title="Apex Clipper · 素材库概览"))

    if st["by_category"]:
        t = Table(title="按高光类型分布")
        t.add_column("分类", style="magenta")
        t.add_column("数量", justify="right")
        t.add_column("平均分", justify="right", style="cyan")
        for row in st["by_category"]:
            t.add_row(str(row["category"]), str(row["cnt"]), f"{row['avg_score']:.2f}")
        console.print(t)

    if usage.get("by_model"):
        mt = Table(title="按模型累计 Token 与费用统计")
        mt.add_column("模型", style="cyan")
        mt.add_column("调用次数", justify="right")
        mt.add_column("输入 Tokens", justify="right")
        mt.add_column("输出+思考 Tokens", justify="right")
        mt.add_column("费用 (USD / CNY)", justify="right", style="yellow")
        for row in usage["by_model"]:
            mt.add_row(
                str(row["model"]),
                str(row["api_calls"]),
                f"{row['input_tokens']:,}",
                f"{row['output_tokens']:,}",
                f"${row['cost_usd']:.4f} (¥{row['cost_cny']:.2f})",
            )
        console.print(mt)

    if transfer.get("by_video"):
        tt = Table(title="按录像代理上传流量与块复用统计（独立于模型费用）")
        tt.add_column("录像", style="cyan")
        tt.add_column("实际上传流量", justify="right", style="magenta")
        tt.add_column("上传次数", justify="right")
        tt.add_column("重复上传", justify="right", style="yellow")
        tt.add_column("复用粗扫块", justify="right", style="green")
        for row in transfer["by_video"]:
            tt.add_row(
                str(row["video_name"]),
                _fmt_bytes(int(row["uploaded_bytes"])),
                str(row["upload_count"]),
                str(row["duplicate_uploads"]),
                str(row["reused_chunks"]),
            )
        console.print(tt)

    if export_json:
        p = db.export_json(export_json)
        console.print(f"[green]已导出 JSON：[/green]{p}")


@app.command("archive")
def cmd_archive(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    ids: Optional[str] = typer.Option(None, "--ids", help="指定高光 ID，逗号分隔，如 1,4,7"),
    min_score: Optional[float] = typer.Option(None, "--min-score", help="最低评分"),
    min_knocks: Optional[int] = typer.Option(None, "--min-knocks", help="最低击倒数"),
    category: Optional[str] = typer.Option(None, "--category", help="只归档指定分类"),
    accurate: bool = typer.Option(False, "--accurate", help="帧级精确重编码（默认使用无损 -c copy 秒切）"),
    overwrite: bool = typer.Option(False, "--overwrite", help="覆盖已存在的归档短片"),
) -> None:
    """按高光分类自动切出独立短片到 output/library/ 并刷新网页预览看板。"""
    cfg = load_config(config)
    db = _open_db(cfg)
    records = db.query_highlights(
        ids=_parse_ids(ids),
        min_score=min_score,
        min_knocks=min_knocks,
        category=category,
        sort_by="score",
    )
    if not records:
        console.print("[yellow]没有符合条件的高光片段可归档。[/yellow]")
        return

    paths = archive_highlights(
        db,
        records,
        cfg,
        lossless=not accurate,
        overwrite=overwrite,
        progress_cb=lambda m: console.print(m),
    )
    dash = generate_dashboard(db, cfg.resolve_path(cfg.library.dashboard_path))
    console.print(f"[bold green]归档完成！共导出 {len(paths)} 个分类短片。[/bold green]")
    console.print(f"打开可视化预览看板：[link={dash.as_uri()}]{dash}[/link]")


@app.command("clean")
def cmd_clean(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="自定义 config.yaml 路径"),
    coarse: bool = typer.Option(False, "--coarse", help="清理 Stage 1 粗扫代理块与旧版候选文件"),
    fine: bool = typer.Option(False, "--fine", help="清理 Stage 2 精析代理片段"),
    runs: bool = typer.Option(False, "--runs", help="清理 Antigravity 工作流运行目录与桥接清单 JSON"),
    eval_cache: bool = typer.Option(False, "--eval", "--replay", help="清理 Bad Case 回放与粗扫评测缓存"),
    temp: bool = typer.Option(False, "--temp", help="清理中断遗留的临时中转文件 (.*.tmp_*)"),
    keep_pending: bool = typer.Option(
        False,
        "--keep-pending",
        help="跳过数据库中尚未完成扫描录像的代理缓存，保留断点续跑现场",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        "-n",
        help="仅预览可清理项与预计释放空间，不实际删除任何文件",
    ),
) -> None:
    """清理中间产物缓存（默认清理全部类别，不影响高光库、归档短片与导出成品）。"""
    cfg = load_config(config)
    selected_scopes: list[str] = []
    if coarse:
        selected_scopes.append("coarse")
    if fine:
        selected_scopes.append("fine")
    if runs:
        selected_scopes.append("runs")
    if eval_cache:
        selected_scopes.append("eval")
    if temp:
        selected_scopes.append("temp")

    try:
        result = clean_intermediate_artifacts(
            cfg,
            scopes=selected_scopes or None,
            dry_run=dry_run,
            keep_pending=keep_pending,
        )
    except PendingStateReadError as exc:
        console.print(f"[bold red]清理已中止：[/bold red]{exc}")
        raise typer.Exit(code=1)

    if result.total_files == 0 and result.total_dirs == 0 and not result.errors:
        if result.skipped_pending_hashes:
            console.print(
                f"[yellow]没有可清理的中间产物（已按 --keep-pending 保留 "
                f"{len(result.skipped_pending_hashes)} 个未完成扫描的录像缓存）。[/yellow]"
            )
        else:
            console.print("[green]缓存目录很干净，没有需要清理的中间产物。[/green]")
        return

    action_word = "预计释放" if dry_run else "已释放"
    title = "Apex Clipper · 中间产物清理预览 (Dry Run)" if dry_run else "Apex Clipper · 中间产物清理结果"
    t = Table(title=title)
    t.add_column("中间产物类别", style="cyan")
    t.add_column("文件数", justify="right")
    t.add_column("目录数", justify="right")
    t.add_column(action_word, justify="right", style="magenta")

    for scope in result.scopes:
        stat = result.by_scope[scope]
        t.add_row(
            stat.label,
            str(stat.files_count),
            str(stat.dirs_count),
            _fmt_bytes(stat.bytes_freed),
        )
    if result.pruned_empty_dirs:
        t.add_row("空录像缓存目录", "0", str(len(result.pruned_empty_dirs)), "0 B")

    console.print(t)
    prefix = "[预览] 预计清理" if dry_run else "清理完成！共清理"
    console.print(
        f"[bold green]{prefix} {result.total_files} 个文件、"
        f"{result.total_dirs} 个目录，{action_word} {_fmt_bytes(result.total_bytes)}。[/bold green]"
    )
    if result.skipped_pending_hashes:
        console.print(
            f"[yellow]已按 --keep-pending 保留 {len(result.skipped_pending_hashes)} 个未完成扫描录像的代理缓存。[/yellow]"
        )
    console.print("[dim]提示：正式高光库 (highlights.db)、分类归档短片 (output/library) 与导出成品均未改动。[/dim]")

    if result.errors:
        err_action = "未能扫描" if dry_run else "未能删除"
        console.print(f"[bold red]有 {len(result.errors)} 个路径{err_action}：[/bold red]")
        for bad_path, msg in result.errors[:10]:
            console.print(f"  [red]- {bad_path}: {msg}[/red]")
        raise typer.Exit(code=1)


@app.command("dashboard")
def cmd_dashboard(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    open_browser: bool = typer.Option(False, "--open", help="生成后直接在默认浏览器打开"),
) -> None:
    """生成静态离线 HTML 快照看板（只读浏览已入库高光，免启服务；交互审片请用 review）。"""
    cfg = load_config(config)
    db = _open_db(cfg)
    dash = generate_dashboard(db, cfg.resolve_path(cfg.library.dashboard_path))
    console.print(f"[green]看板已生成：[/green]{dash}")
    if open_browser:
        webbrowser.open(dash.as_uri())


@app.command("detect-beats")
def cmd_detect_beats(
    bgm: Path = typer.Argument(..., help="BGM 音频文件路径 (mp3/wav/flac/m4a)"),
) -> None:
    """检测 BGM 的 BPM、重鼓点与副歌 Drop 时间点。"""
    grid = analyze_bgm(bgm)
    console.print(
        Panel.fit(
            f"文件: [bold]{grid.bgm_path.name}[/bold]\n"
            f"引擎: [cyan]{grid.engine}[/cyan]\n"
            f"时长: {grid.duration_sec:.2f}s | 估计 BPM: [bold green]{grid.bpm}[/bold green]\n"
            f"检测鼓点数: {len(grid.beats)}（重拍 {len(grid.strong_beats)} 个）\n"
            f"估计副歌 Drop: [bold red]{grid.drop_time_sec:.2f}s[/bold red]",
            title="BGM 节拍分析结果",
        )
    )


@app.command("review")
def cmd_review(sources: Optional[list[Path]] = typer.Argument(None, help="可选：直接登记原片以手工补片"),
               config: Optional[Path] = typer.Option(None, "--config", "-c"),
               port: int = typer.Option(0, min=0, max=65535),
               open_browser: bool = typer.Option(True, "--open/--no-open")) -> None:
    """打开交互式本地审片台（主工作台：逐杀/整波审核、归属复核、bad case 标注与跨局剪辑单）。"""
    cfg = load_config(config)
    db = _open_db(cfg)
    for source in dict.fromkeys(v for p in sources or [] for v in discover_videos(p)):
        meta = probe_video(source)
        db.upsert_video(file_path=source, file_hash=compute_fast_file_hash(source),
                        duration_sec=meta.duration_sec,width=meta.width,height=meta.height,fps=meta.fps)
    serve(ReviewLibrary(db, cfg.library.min_score_to_keep), port, open_browser, config)


@app.command("export-mp4")
def cmd_export_mp4(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    cut_list: Optional[int] = typer.Option(None, "--cut-list", help="按剪辑单顺序和切点导出"),
    ids: Optional[str] = typer.Option(None, "--ids", help="指定高光 ID，逗号分隔，如 3,1,8"),
    min_score: float = typer.Option(7.5, "--min-score", help="最低评分（指定 --ids 时忽略）"),
    min_knocks: Optional[int] = typer.Option(None, "--min-knocks"),
    category: Optional[str] = typer.Option(None, "--category"),
    wipe: bool = typer.Option(False, "--wipe", help="仅导出灭队"),
    limit: int = typer.Option(12, "--limit", "-n", help="最多合成片段数"),
    bgm: Optional[Path] = typer.Option(None, "--bgm", help="可选 BGM 文件路径（自动开启击杀卡点与混音闪避）"),
    align_drop: bool = typer.Option(True, "--align-drop/--no-align-drop", help="开场最炸击杀对齐 BGM Drop 点"),
    aspect: str = typer.Option("16:9", "--aspect", help="画幅比例: 16:9 横屏 或 9:16 竖屏"),
    fps: Optional[int] = typer.Option(None, "--fps", help="输出帧率，默认按配置 (60)"),
    captions: bool = typer.Option(True, "--captions/--no-captions", help="是否烧录高光字幕"),
    flash: bool = typer.Option(False, "--flash", help="在击杀瞬间添加轻微闪白冲击效果"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="输出 MP4 路径"),
) -> None:
    """使用 FFmpeg 一键合成高燃 Apex 集锦 MP4（支持 BGM 自动卡点、闪避混音与横/竖屏）。"""
    cfg = load_config(config)
    db = _open_db(cfg)
    explicit_ids = _parse_ids(ids)

    if cut_list is not None and explicit_ids:
        raise typer.BadParameter("--ids 与 --cut-list 只能选择一个")
    records = ReviewLibrary(db).export_records(cut_list) if cut_list is not None else db.query_highlights(
        ids=explicit_ids,
        min_score=None if explicit_ids else min_score,
        min_knocks=min_knocks,
        category=category,
        squad_wipe_only=wipe,
        sort_by="score",
        limit=None if explicit_ids else limit,
    )
    if not records:
        console.print("[yellow]没有匹配的高光片段可导出。[/yellow]")
        raise typer.Exit(code=1)

    beat_grid = None
    if bgm:
        console.print(f"正在分析 BGM 节拍: [cyan]{bgm.name}[/cyan] ...")
        beat_grid = analyze_bgm(bgm)
        console.print(
            f"  -> BPM={beat_grid.bpm} | 鼓点={len(beat_grid.beats)} | 预计 Drop={beat_grid.drop_time_sec:.2f}s ({beat_grid.engine})"
        )

    planned, bgm_start = plan_timeline(
        records,
        beat_grid=beat_grid,
        align_drop=align_drop,
        preserve_order=bool(explicit_ids) or cut_list is not None,
        lock_bounds=cut_list is not None,
    )

    out_path = output or (
        cfg.resolve_path(cfg.export.ffmpeg_output_dir)
        / f"apex_montage_{aspect.replace(':', 'x')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.mp4"
    )
    rendered = export_montage_mp4(
        planned,
        out_path,
        cfg,
        bgm_path=bgm,
        bgm_start_sec=bgm_start,
        aspect=aspect,
        fps=fps,
        add_captions=captions,
        flash_on_peak=flash,
        progress_cb=lambda m: console.print(m),
    )
    console.print(f"\n[bold green]MP4 集锦已导出：[/bold green]{rendered}")


@app.command("export-jy")
def cmd_export_jy(
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    cut_list: Optional[int] = typer.Option(None, "--cut-list", help="按剪辑单顺序和切点导出"),
    ids: Optional[str] = typer.Option(None, "--ids", help="指定高光 ID，逗号分隔，如 3,1,8"),
    min_score: float = typer.Option(7.5, "--min-score", help="最低评分（指定 --ids 时忽略）"),
    min_knocks: Optional[int] = typer.Option(None, "--min-knocks"),
    category: Optional[str] = typer.Option(None, "--category"),
    wipe: bool = typer.Option(False, "--wipe", help="仅导出灭队"),
    limit: int = typer.Option(12, "--limit", "-n", help="最多合成片段数"),
    bgm: Optional[Path] = typer.Option(None, "--bgm", help="可选 BGM（自动卡点对齐 + 自动写入闪避音量关键帧）"),
    align_drop: bool = typer.Option(True, "--align-drop/--no-align-drop", help="开场最炸击杀对齐 BGM Drop 点"),
    aspect: str = typer.Option("16:9", "--aspect", help="草稿画幅: 16:9 或 9:16"),
    fps: Optional[int] = typer.Option(None, "--fps", help="草稿帧率，默认 60"),
    captions: bool = typer.Option(True, "--captions/--no-captions", help="是否自动生成字幕轨"),
    name: Optional[str] = typer.Option(None, "--name", help="剪映草稿名称"),
    overwrite: bool = typer.Option(False, "--overwrite", help="成功生成新草稿后替换同名旧稿"),
    draft_root: Optional[Path] = typer.Option(None, "--draft-root", help="自定义剪映草稿根目录"),
) -> None:
    """使用 pyJianYingDraft 一键生成原生剪映草稿（无损引用高清原片 + 自动卡点 + 音量关键帧 + 字幕）。"""
    cfg = load_config(config)
    db = _open_db(cfg)
    explicit_ids = _parse_ids(ids)

    if cut_list is not None and explicit_ids:
        raise typer.BadParameter("--ids 与 --cut-list 只能选择一个")
    records = ReviewLibrary(db).export_records(cut_list) if cut_list is not None else db.query_highlights(
        ids=explicit_ids,
        min_score=None if explicit_ids else min_score,
        min_knocks=min_knocks,
        category=category,
        squad_wipe_only=wipe,
        sort_by="score",
        limit=None if explicit_ids else limit,
    )
    if not records:
        console.print("[yellow]没有匹配的高光片段可导出。[/yellow]")
        raise typer.Exit(code=1)

    beat_grid = None
    if bgm:
        console.print(f"正在分析 BGM 节拍: [cyan]{bgm.name}[/cyan] ...")
        beat_grid = analyze_bgm(bgm)
        console.print(
            f"  -> BPM={beat_grid.bpm} | 鼓点={len(beat_grid.beats)} | 预计 Drop={beat_grid.drop_time_sec:.2f}s ({beat_grid.engine})"
        )

    planned, bgm_start = plan_timeline(
        records,
        beat_grid=beat_grid,
        align_drop=align_drop,
        preserve_order=bool(explicit_ids) or cut_list is not None,
        lock_bounds=cut_list is not None,
    )

    draft_dir = export_jianying_draft(
        planned,
        cfg,
        draft_name=name,
        allow_replace=overwrite,
        draft_root=draft_root,
        bgm_path=bgm,
        bgm_start_sec=bgm_start,
        aspect=aspect,
        fps=fps,
        add_captions=captions,
        progress_cb=lambda m: console.print(m),
    )
    console.print(f"\n[bold green]剪映草稿已生成：[/bold green]{draft_dir}")
    console.print("打开剪映客户端即可在草稿列表看到该项目，可直接补充转场/震屏/调色并导出。")


@app.command("export-cases")
def cmd_export_cases(
    output: Path = typer.Option(Path("data/bad_cases.json"), "--output", "-o", help="导出的 bad case JSON 路径"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    include_inactive: bool = typer.Option(False, "--include-inactive", help="包含已撤销的标注及其修订历史"),
    include_clips: bool = typer.Option(False, "--include-clips", help="同时切出受影响区间的离线精析短片"),
) -> None:
    """导出审片台人工纠错与漏检 bad case 数据集（保留原始模型输出、规则结果与修订历史）。"""
    cfg = load_config(config)
    db = _open_db(cfg)
    bundle = export_bad_cases(
        db,
        output,
        include_inactive=include_inactive,
        include_clips=include_clips,
        config=cfg,
    )
    console.print(
        f"[bold green]已导出 {bundle['case_count']} 条标注案例：[/bold green]{output.resolve()}"
    )


@app.command("replay-cases")
def cmd_replay_cases(
    cases_json: Path = typer.Argument(..., help="export-cases 导出的 bad case JSON 路径"),
    mode: str = typer.Option("rules", "--mode", help="回放模式: rules (零费用规则快回放) / api (仅重跑受影响区间) / bridge (导出定向回放清单)"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="保存回放报告或清单 JSON 的路径"),
    tolerance: float = typer.Option(2.0, "--tolerance", help="事件时间匹配容差（秒）"),
) -> None:
    """改规则/提示词/模型后，定向回放 bad case 并对比旧结果、新结果与人工期望，报告修复与回退案例。"""
    cfg = load_config(config)
    db = _open_db(cfg)
    mode_clean = mode.strip().lower()
    if mode_clean == "bridge":
        out_path = output or (cases_json.parent / "replay_fine_manifest.json")
        manifest = prepare_replay_manifest(cases_json, cfg, out_path, db=db)
        skipped_note = (
            f"（跳过缺失/指纹不符样本 {len(manifest.get('skipped_cases', []))} 条）"
            if manifest.get("skipped_cases")
            else ""
        )
        console.print(
            f"[green]已生成定向回放清单（{len(manifest['tasks'])} 个受影响区间）{skipped_note}：[/green]{out_path.resolve()}"
        )
        return
    if mode_clean == "rules":
        report = replay_bad_cases_rules(cases_json, time_tolerance_sec=tolerance)
    elif mode_clean == "api":
        report = replay_bad_cases_windows(
            cases_json,
            cfg,
            db=db,
            time_tolerance_sec=tolerance,
            progress_cb=lambda m: console.print(m),
        )
    else:
        raise typer.BadParameter("--mode 仅支持 rules / api / bridge")

    s = report["summary"]
    uncertain_rem = sum(1 for r in report.get("results", []) if r.get("uncertain_remaining"))
    manual_notes: list[str] = []
    if uncertain_rem:
        manual_notes.append(f"{uncertain_rem} 条仍保留待确认 (uncertain) 候选事件")
    if s.get("manual_review", 0):
        manual_notes.append(f"{s['manual_review']} 条无自动约束需人工复核")
    extra_note = f"\n[dim]注：{'；'.join(manual_notes)}。[/dim]" if manual_notes else ""
    console.print(
        Panel.fit(
            f"回放模式: [cyan]{report['mode']}[/cyan]\n"
            f"修复 (fixed): [bold green]{s['fixed']}[/bold green] | "
            f"回退 (regressed): [bold red]{s['regressed']}[/bold red] | "
            f"保持通过: {s['still_passing']} | 仍未通过: [yellow]{s['still_failing']}[/yellow] | "
            f"人工待判: [magenta]{s.get('manual_review', 0)}[/magenta] | 跳过: {s['skipped']}"
            f"{extra_note}",
            title="Bad Case 定向回放报告",
        )
    )
    if output:
        output.resolve().write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        console.print(f"[green]详细回放报告已保存：[/green]{output.resolve()}")


@app.command("eval-coarse")
def cmd_eval_coarse(
    cases_json: Path = typer.Argument(..., help="人工标注案例 JSON（用于对照云端粗扫与混合粗扫）"),
    run_fine: bool = typer.Option(False, "--run-fine", help="对云端与混合两组窗口分别运行多模态精析，以衡量最终单杀找回率与误归率"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="保存对照评测 JSON"),
) -> None:
    """在人工标注录像上对比整局云端粗扫与本地混合粗扫（默认离线比较窗口覆盖率，--run-fine 跑完整精析对照）。"""
    cfg = load_config(config)
    db = _open_db(cfg)
    comp = benchmark_local_hybrid_against_db(
        db,
        cases_json,
        run_fine=run_fine,
        config=cfg,
        progress_cb=lambda m: console.print(m),
    )

    c, h = comp["cloud"], comp["hybrid"]
    cb = c.get("upload_breakdown") or {}
    hb = h.get("upload_breakdown") or {}

    def _fmt_mb(val: Optional[float]) -> str:
        return f"{val:.2f} MB" if val is not None else "-"

    if comp["evaluation_mode"] == "window_coverage_offline":
        t = Table(title="粗扫策略离线窗口覆盖率对照（未运行独立精析）")
        t.add_column("指标", style="cyan")
        t.add_column("云端粗扫 (cloud)", justify="right")
        t.add_column("混合粗扫 (hybrid)", justify="right", style="magenta")
        t.add_row("玩家事件窗口覆盖率", f"{c['window_coverage_rate'] * 100:.1f}%", f"{h['window_coverage_rate'] * 100:.1f}%")
        t.add_row("候选窗口总数", str(c["candidate_windows"]), str(h["candidate_windows"]))
        t.add_row("每局候选总时长", f"{c['window_minutes_per_match']:.2f} min", f"{h['window_minutes_per_match']:.2f} min")
        t.add_row("粗扫实测上传", _fmt_mb(cb.get("coarse_measured_mb")), _fmt_mb(hb.get("coarse_measured_mb")))
        t.add_row("精析实测上传", _fmt_mb(cb.get("fine_measured_mb")), _fmt_mb(hb.get("fine_measured_mb")))
        t.add_row("待精析估算上传", _fmt_mb(cb.get("pending_fine_estimated_mb")), _fmt_mb(hb.get("pending_fine_estimated_mb")))
        t.add_row(
            "折合每小时总上传",
            f"{c['upload_mb_per_hour']:.1f} MB/h ({c['upload_source']})",
            f"{h['upload_mb_per_hour']:.1f} MB/h ({h['upload_source']})",
        )
        console.print(t)
    else:
        t = Table(title="粗扫策略端到端精析对照（Cloud Baseline vs Hybrid Local）")
        t.add_column("指标", style="cyan")
        t.add_column("云端粗扫 (cloud)", justify="right")
        t.add_column("混合粗扫 (hybrid)", justify="right", style="magenta")
        t.add_row("普通单杀找回率", f"{c['single_kill_recall'] * 100:.1f}%", f"{h['single_kill_recall'] * 100:.1f}%")
        t.add_row("队友击倒误归率", f"{c['teammate_misattribution_rate'] * 100:.1f}%", f"{h['teammate_misattribution_rate'] * 100:.1f}%")
        t.add_row("粗扫实测上传", _fmt_mb(cb.get("coarse_measured_mb")), _fmt_mb(hb.get("coarse_measured_mb")))
        t.add_row("精析实测上传", _fmt_mb(cb.get("fine_measured_mb")), _fmt_mb(hb.get("fine_measured_mb")))
        t.add_row(
            "每小时录像总上传",
            f"{c['upload_mb_per_hour']:.1f} MB/h ({c['upload_source']})",
            f"{h['upload_mb_per_hour']:.1f} MB/h ({h['upload_source']})",
        )
        t.add_row("每局估算人工审核", f"{c['est_review_minutes_per_match']:.2f} min", f"{h['est_review_minutes_per_match']:.2f} min")
        console.print(t)
    console.print(f"默认模式结论：[bold]{comp['recommended_default']}[/bold] — {comp['rationale']}")
    if comp.get("skipped_cases") or comp.get("missing_sources"):
        console.print(
            f"[yellow]已跳过样本: {len(comp.get('skipped_cases', []))} 条"
            f"（缺失/指纹不符原片 {len(comp.get('missing_sources', []))} 个），"
            f"有效参与评测: {comp.get('evaluated_videos', 0)} 局 / {comp.get('evaluated_cases', 0)} 条[/yellow]"
        )
    for warn in comp.get("baseline_warnings") or []:
        console.print(f"[dim]提示：{warn}[/dim]")
    if output:
        output.resolve().write_text(json.dumps(comp, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    app()
