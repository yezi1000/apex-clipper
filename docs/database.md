# SQLite 数据库结构与迁移说明

Apex Clipper 的所有扫描状态、素材索引、费用/流量账本、审片编辑、剪辑单与坏例标注均持久化在单个本地 SQLite 文件中（默认 `data/highlights.db`，可在 `config.yaml` 中通过 `library.db_path` 配置）。

DDL 与列级/资产迁移逻辑集中定义于 [src/apex_clipper/schema.py](../src/apex_clipper/schema.py)，连接管理与核心 CRUD 位于 [src/apex_clipper/database.py](../src/apex_clipper/database.py)。

---

## 1. 运行时特性

- **日志模式**：初始化时开启 `PRAGMA journal_mode = WAL;`，支持审片台浏览器读操作与后台扫描写操作并发。
- **锁等待与外键**：每次连接均设置 `PRAGMA foreign_keys = ON;` 与 `PRAGMA busy_timeout = 5000;`（连接超时 15s），退出上下文时显式关闭连接。
- **单向表结构**：所有核心表通过 `source_videos(id)` 关联；录屏软件覆写同一文件路径时，旧 `file_hash` 对应的 `file_path` 置空（保留历史记录与标注快照），不会误删数据。

---

## 2. 全部数据表一览（共 15 张表）

### 2.1 核心录像、传统高光与计量账本

| 表名 | 作用 | 关键字段 / 索引 |
| :--- | :--- | :--- |
| **`source_videos`** | 已登记或已扫描的原片清单 | `file_path (UNIQUE, nullable)`, `file_hash`, `duration_sec`, `width/height/fps`, `highlight_count`, `scan_complete` |
| **`highlights`** | 传统高光汇总表（供 `list`、`archive`、`dashboard` 与默认自动导出使用） | `video_id (FK CASCADE)`, `start_sec`, `end_sec`, `peak_moment_sec`, `score`, `category`, `kills_json`, `archive_path`；索引按 `score`、`category`、`video_id` |
| **`scan_usage`** | Gemini API 模型 Token 与 USD/CNY 花费账本 | `video_id`, `stage`, `model`, `input/cached/tool_use/output/thought/total_tokens`, `cost_usd`, `cost_cny`, `response_status` |
| **`scan_uploads`** | Files API 代理上传流量账本（与模型费用分开统计） | `video_id`, `file_hash`, `stage`, `proxy_key`, `bytes_uploaded`, `is_duplicate`, `reason`, `scan_run_id`；索引 `idx_scan_uploads_run` |

### 2.2 粗扫断点缓存与精析区间

| 表名 | 作用 | 关键字段 / 索引 |
| :--- | :--- | :--- |
| **`coarse_runs`** | 记录哪些录像已完成过至少一次粗扫（区分“未粗扫”与“粗扫 0 候选”） | `video_id (PK)` |
| **`coarse_chunks`** | Stage 1 逐块断点缓存（含静音跳过块），中断续跑直接复用 | `UNIQUE(file_hash, start_sec, end_sec, coarse_signature)`，校验 `proxy_signature` / `model` / `prompt_version` / `schema_version` |
| **`coarse_scan_batches`** | 每次粗扫批次快照（供 `eval-coarse` 严格对齐 `cloud` vs `hybrid` 基准） | `run_id (PK)`, `file_hash`, `strategy`, `params_json`, `windows_json`（含单窗口 `fine_done` 状态） |
| **`review_windows`** | 待精析/已精析候选区间（含手动补片区间） | `UNIQUE(video_id, start, end)`, `pending`, `manual`, `source_strategy`, `coarse_run_id`, `raw_result`, `rule_result`, `result`, `model/prompt_version/schema_version/rule_version` |
| **`window_events`** | 精析区间内经 `hud_rule_v2` 评估后的逐事件明细 | `window_id (FK CASCADE)`, `event_time_sec`, `event_type`, `raw_attribution`, `attribution`, `conflict`, `rule_action`, `before_frame_sec`, `after_frame_sec`, `evidence_json` |

### 2.3 索引化审片台与剪辑单

| 表名 | 作用 | 关键字段 / 索引 |
| :--- | :--- | :--- |
| **`review_assets`** | 审片台统一索引素材表（聚合逐杀 `kill`、整波 `scene`、手动 `manual`） | `key (PK)`, `video_id`, `kind`, `window_id`, `score`, `recommended`, `uncertain`, `confirmed`, `needs_match`, `status`, `conflict`, `record_json`；含筛选/时间/评分/窗口/`needs_match=1` 局部索引 |
| **`asset_weapons`** | 素材与武器的规范化多对多映射（支撑按武器秒级筛选） | `PRIMARY KEY(asset_key, weapon)`，索引 `idx_asset_weapons_weapon` |
| **`review_edits`** | 用户在审片台的人工编辑持久化（收藏、误识别、自定义切点、确认归属、手动素材），重扫后自动按锚点重新关联 | `key (PK)`, `payload (JSON)` |
| **`cut_lists`** | 跨录像剪辑单快照（锁定条目顺序与人工入/爆/出点，导出不依赖重扫） | `id (PK)`, `name (UNIQUE)`, `items (JSON)`, `revision` |

### 2.4 坏例标注与 Schema 元数据

| 表名 | 作用 | 关键字段 / 索引 |
| :--- | :--- | :--- |
| **`review_annotations`** | 播放器内人工纠错/漏检标注（快照模型原始输出、规则输出与版本号，供 `export-cases` / `replay-cases` 使用） | `video_hash`, `asset_key`, `window_id`, `source_time_sec`, `start/peak/end_sec`, `case_type`, `is_missed`, `expected_*`, `active`, `revision` |
| **`annotation_revisions`** | 每次新建、修改、撤销、恢复或自动修复的不可变历史快照 | `annotation_id (FK CASCADE)`, `revision`, `action`, `snapshot_json` |
| **`schema_meta`** | 幂等迁移版本与状态标记 | `key (PK)`, `value` |

---

## 3. 自动升级、迁移与坏数据隔离

打开 `HighlightDatabase(db_path)` 时会自动按以下顺序执行幂等迁移：

1. **DDL 与列级补全（`apply_schema_and_column_migrations`）**：
   - 自动建表、建索引；
   - 若旧库 `source_videos` 缺少 `scan_complete` 列，会在事务内安全重建该表（将 `file_path` 转为可空，并以 `highlight_count > 0` 初始化完成标记）；
   - 自动按需为 `scan_usage`、`review_windows`、`scan_uploads`、`review_annotations` 追加新列。
2. **审片素材索引回填（`migrate_review_assets_with_sync`）**：
   - 使用 `schema_meta` 跟踪进度：`review_assets_v1`（首次构建索引）、`review_assets_v2`（补全逐杀 `event_type`）、`scene_conflict_v1`（同步场景冲突标记）。
   - **坏录像隔离**：迁移按视频逐一包裹在 SQLite `SAVEPOINT` 内。若某条旧录像包含损坏的 JSON，系统会回滚该视频的 SAVEPOINT、跳过它并继续完成其余全部健康录像的迁移，随后：
     - 将 `schema_meta['review_assets_v2']` 置为 `'partial'`；
     - 在 `schema_meta['review_assets_v2_failed_videos']` 中记录失败的 `video_id` 与错误详情；
     - 发出 `RuntimeWarning` 并在 `db.migration_failures` 暴露列表，**绝不会导致整个数据库无法打开**。
3. **旧漏检标注证据修复（`migrate_missed_annotations`）**：
   - 一次性修复早期版本中修订为 `missed_*` 后残留旧窗口/旧素材绑定的标注，并写入 `schema_meta['missed_annotation_evidence_v1'] = '1'` 与一条 `action='repair'` 修订快照。

---

## 4. 备份、排查与重建指南

- **升级前备份**：建议在跨大版本升级前直接复制 `data/highlights.db`（WAL 模式下请先退出正在运行的 `apex-clipper review`，或连同 `-wal` / `-shm` 一并备份）。
- **排查迁移警告**：如果打开库时看到 `review_assets 迁移跳过 N 个异常录像` 警告，可执行：
  ```bash
  python -c "import sqlite3; c=sqlite3.connect('data/highlights.db'); print(c.execute(\"SELECT value FROM schema_meta WHERE key='review_assets_v2_failed_videos'\").fetchone())"
  ```
  定位损坏录像后，使用 `apex-clipper scan "<原片路径>" --force` 重新精析该录像，或清理异常的 `review_windows` 行；下次打开库时系统会自动重跑失败列表并将状态收敛为 `'1'`。
- **清理临时缓存（不影响数据库）**：`data/cache/` 下仅存放带时间码的临时代理视频、工作流运行清单与回放评测缓存，扫描完成后可执行 `apex-clipper clean`（或加 `--keep-pending` 保留未完成扫描录像的缓存、`--dry-run` 预览）安全删除释放磁盘空间。
