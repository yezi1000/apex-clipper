# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- **审片台直接触发导出与实时进度（Roadmap #2）**：
  - 新增 `export_jobs.py` 统一 CLI 与审片台导出编排，提供单工 FIFO 后台任务队列（`ExportJobManager`）与持久化 `data/bgm/` 托管音乐存储（清理 `data/cache/` 不影响剪映草稿音频引用）。
  - 为 `export_ffmpeg.py`（`-progress pipe:1` 实时渲染进度解析 + 安全终止 FFmpeg 子进程与暂存清理）与 `export_jianying.py` 增加结构化进度回调与取消检查点。
  - 审片台服务端（`review_server.py`）新增 `/api/exports*`、`/api/bgm-upload`、`/api/bgm-analyze`、`/api/exports/<id>/media`（Range 流式预览）与 `/api/exports/<id>/reveal`（定位输出目录），保持严格的 `Host`/`Origin` 与受控输出目录安全边界。
  - 审片台前端（`review.html` / `review.js`）升级为直接导出参数面板与实时进度任务卡片（支持取消、重试、页内播放成品 MP4 与等效 CLI 命令实时联动）；静态看板（`dashboard.py`）保持纯离线定位并补充引导提示。
- **分块续跑与上传复用**：拆分代理上传、推理与结构化解析，自动复用有效远端 Files API URI；新增 `coarse_chunks` 与 `scan_uploads` 表记录每局上传字节数、重复上传与复用块数。
- **事件发现与 HUD 归属解耦**：移除 `FineScanResult` 原地破坏性修改，新增 `attribution.py`（`hud_rule_v2`）独立产出规则判定与 `window_events` 明细；画面反馈与 HUD 计数冲突时保留前后帧定位并转入人工待确认队列。
- **试验性混合粗扫与 A/B 对照评测**：新增 `hybrid_coarse.py`（本地音频 + 原生 HUD ROI + 低清动态并集，`scan --coarse-strategy hybrid`）及 `eval-coarse` 对照评测命令（默认仍保持 `cloud`）。
- **索引化本地审片台与播放器内标注**：新增 `review_assets` / `asset_weapons` / `review_annotations` / `annotation_revisions` 表，支持 SQLite 服务端分页筛选、单条增量更新、跨局剪辑单编排与任意时间点 bad case 标注（含版本历史与撤销恢复）。
- **Bad Case 导出与定向回放**：新增 `export-cases` 与 `replay-cases`（`--mode rules|api|bridge`），支持零费用规则快回放、受影响区间重跑及零 API 桥接清单导出，并区分 `fixed` / `regressed` / `manual_review` / `uncertain_remaining`。
- **中间产物安全清理（`apex-clipper clean`）**：新增 `cleaner.py` 与 `apex-clipper clean` 子命令，支持按类别（`--coarse`、`--fine`、`--runs`、`--eval`/`--replay`、`--temp`）或全量清理 `data/cache/` 代理视频、工作流运行清单、回放评测缓存及中断残留的 `.*.tmp_*` 临时文件，并提供 `--dry-run` 预览与 `--keep-pending`（跳过未完成扫描录像缓存）保护，不影响高光数据库、分类归档短片与成品导出。
- **工程与文档补全（Issue #2）**：
  - 抽取 `schema.py`（统一 DDL 与列/资产迁移）与 `intervals.py`（消除 `scanner` ↔ `hybrid_coarse` 循环依赖）。
  - 拆出审片台前端脚本 `review.js`（由 `review_server.py` 提供 `/review.js` 路由并纳入 `node --check` 校验）。
  - 整理 `tests/conftest.py` 共享测试工具与 `@pytest.mark.slow` 快慢测试分层。
  - 新增 `py.typed`、`.gitattributes`、PEP 639 许可证声明、ruff/mypy 配置及 GitHub Actions CI 工作流。
  - 新增 `docs/architecture.md` 与 `docs/database.md`，补全 README CLI、配置、目录与开发测试指南。

### Fixed
- 修复归档中断后重试会复用残缺 MP4 的问题（Issue #3）：`cut_clip` 与 `export_montage_mp4` 改为同目录临时文件写入、校验后原子替换；`archive_highlights` 复用已有文件前校验可读性、码流完整性（含 `+faststart` 尾部截断）与合理片长，失败时绝不登记残缺文件也不破坏原有归档。
- 补齐审片台分页排序唯一 tiebreaker（`a.key ASC`）、前端列表/视频上下文请求代际防抖、标注修订可选乐观锁（`expected_revision`）以及服务端 `OverflowError`/`sqlite3.OperationalError` JSON 兜底。
- 同步 `apex_clipper.__version__` 为 `0.2.0`，与 `pyproject.toml` 保持一致。
- 坏录像迁移隔离（`SAVEPOINT` + `review_assets_v2_failed_videos`）、上传轮询失败及时清理远端文件并准确记账、0 候选扫描默认保留既有高光并打印提示日志。
- `replay-cases --mode rules` 按原片时长钳制重放窗口，bad case 判定纳入 `highlights` 与 `wrong_timing` 校验，agentic 后台任务失败仍记录 `on_invalid_usage`。

## [0.2.0] - 2026-11-30

### Added
- 本地审片台初始版本（原片流式播放、兼容转码预览、入点/爆点/出点裁剪与跨录像剪辑单）。
- 审片台内标注规范、工程 Backlog 与云端扫描网络流量说明。
- `scan --stage coarse|fine --windows` 分阶段扫描与按区间精析。

## [0.1.0] - 2026-11-26

### Added
- 初始版本：两阶段漏斗扫描（Gemini Interactions API + Flex 半价预设 & Antigravity 零 API 费并行 Subagent 工作流）。
- SQLite 高光素材库、无损分类归档、本地静态预览看板（`output/index.html`）、BGM 节拍/Drop 卡点引擎，以及 FFmpeg MP4 / pyJianYingDraft 原生剪映草稿双引擎导出。
