# 事件发现、HUD 归属与 Bad Case 判定模型

本文档说明 Apex Clipper 在 Stage 2 精析之后的数据模型设计、确定性 HUD 归属核验规则（`hud_rule_v2`），以及审片台标注与 Bad Case 定向回放的自动判定口径。

---

## 1. 三态分离：`raw` / `rule` / `resolved`

为保证改规则、改提示词或升级模型后可以**零费用回放历史样本**并精确定位问题环节，每个精析区间（`review_windows`）严格保留三层结果：

| 状态 | 存储位置 | 含义与约束 |
| :--- | :--- | :--- |
| **`raw`（原始模型输出）** | `review_windows.raw_result` | 多模态模型直接返回的 `FineScanResult` JSON，**永不原地破坏性修改**。保留原始 `hud_check`、原始 `events` 与原始 `highlights`。 |
| **`rule`（确定性规则审计）** | `review_windows.rule_result` + `window_events` | 纯函数 `evaluate_fine_result()`（[attribution.py](../src/apex_clipper/attribution.py)，版本 `hud_rule_v2`）对 `raw` 做深拷贝评估后产出的结构化决策，含 `has_conflict`、`hud_summary`、`events`（逐事件归属决策）与 `highlight_decisions`（逐片段放行/拦截/冲突标记）。 |
| **`resolved`（最终展示与归档结果）** | `review_windows.result` → 同步至 `review_assets` / `highlights` | 供本地审片台浏览与传统高光库导出的生效视图；冲突事件不会被删除，而是带证据标记进入审片台“待确认”队列。 |

---

## 2. 事件发现与归属核验（`window_events` & `uncertain`）

在 Apex 实战录像中，“发现了击倒/淘汰时刻”与“该淘汰是否真的属于玩家本人（而非队友偷杀或观战）”是两个独立问题。

### 2.1 `window_events` 关键字段

每次精析完成后，`materials.save_analysis()` 会把规则评估后的每个事件拆行写入 `window_events`：

- **`event_time_sec` / `rel_time_sec`**：事件在原片中的绝对秒数与当前窗口内相对秒数。
- **`event_type`**：`knock`（击倒）或 `elimination`（直接淘汰/补人）。
- **`raw_attribution` vs `attribution`**：
  - `raw_attribution`：模型原始判定（`player` / `uncertain`）。
  - `attribution`：经 `hud_rule_v2` 核验后的生效归属（`player` / `uncertain`）。
- **`conflict` / `rule_action` / `rule_reason`**：记录是否与 HUD 计数冲突、`kept` 还是 `downgraded_to_uncertain`，以及人类可读的中文规则说明。
- **`before_frame_sec` / `after_frame_sec`**：用于人工核对右上角 HUD 计数变化的锚点时间，默认取 `[max(window_start, event_time - 3.5), min(window_end, event_time + 2.0)]`，在审片台直接展示。
- **`evidence_json`**：原样保存 `HudCheck` 证据（`kills_before/after`、`damage_before/after`、`player_dealt_damage`）。

### 2.2 `uncertain` 与场景冲突的语义

`hud_rule_v2` 遵循两条核心原则：

1. **宁可转人工，不静默误删事件**：
   - 当 `confirmed_no_player_hit`（HUD 确认玩家 0 伤害且 0 击杀增长）、`visual_vs_hud_conflict`（画面显示命中但 HUD 计数无增长）或 `hud_says_hit_visual_no`（HUD 增长但画面反馈为否）触发时，模型发现的事件**不会被删除**，而是设置 `conflict=1` 并降级为 `attribution="uncertain"`，进入审片台“待确认”筛选视图。
2. **保护自动推荐与传统导出不被队友误报污染**：
   - 若 `confirmed_no_player_hit` 成立，非 `搞笑下饭` 类别的 `FineHighlight` 会被 `blocked_zero_damage`（置 `is_valid_highlight=False`，分数压至 `<= 4.5`）。
   - 若 `visual_vs_hud_conflict` 成立，高光片段标记为 `flagged_conflict`：在审片台显示为待确认（`uncertain=1`），**不会进入默认推荐列表、不会自动进入 `highlights` 归档表**；人工点击“确认归属”后才恢复推荐状态。

---

## 3. Bad Case 标注与定向回放判定口径

### 3.1 支持的标注类型（`case_type`）

在审片台播放器内按 `M` 可对当前候选或任意原片时刻进行标注，并自动快照 `video_hash`、原片区间、`raw_model_output`、`rule_output` 及模型/提示词/规则版本号：

| `case_type` | 适用场景 | 典型人工期望 |
| :--- | :--- | :--- |
| `teammate_kill` | 把队友击倒/收割误判成玩家 | `attribution="teammate"` |
| `false_positive` | 非击杀误报（无真实击倒/误报高光） | `attribution="none"`, `event_type="none"` |
| `missed_player_kill` | 漏检玩家击倒（可在任意时间点新建） | `is_missed=True`, `attribution="player"`, `event_type="knock"` |
| `missed_player_elim` | 漏检玩家直接淘汰 | `is_missed=True`, `attribution="player"`, `event_type="elimination"` |
| `rule_over_rejected` | 模型识别正确但被后处理规则误降级/误拦截 | `attribution="player"` |
| `wrong_weapon` | 归属正确但识别武器错误 | `attribution="player"`, `weapon="<真实武器>"` |
| `wrong_timing` | 爆点或高光起止切点时间偏移超出容差 | 提供人工修正后的 `start_sec` / `peak_sec` / `end_sec` |
| `confirm_correct` | 确认当前模型输出正确（作为防回退守卫样本；也支持无击杀高光 `event_type="none"`） | 继承当前候选归属/类型/武器 |
| `other` | 其他主观或无硬约束备注 | 无自动判定约束，回放时归入 `manual_review` |

### 3.2 问题环节自动诊断（`diagnose_case_stage`）

导出或回放时，系统自动对比 `raw_model_output` 与 `rule_output`：

- `coarse_or_missing_window`：缺少 `raw_model_output`（粗扫漏掉或尚未精析该区间）。
- `rule_postprocess`：`raw` 已通过期望校验，但经过规则层后失败（规则误杀/误降级）。
- `model_recognition`：`raw` 阶段即未通过（需调整提示词、帧率或模型）。
- `already_passing`：旧结果已通过，作为防回退（regression）守卫。
- `manual_review`：缺少自动判定约束（如 `other` 或未填期望武器的 `wrong_weapon`）。

### 3.3 自动判定规则（`check_events_against_expected`）

时间匹配默认容差为 `±2.0s`（可通过 `replay-cases --tolerance` 调整），判定同时综合 **`events` 与有效 `highlights`**：

1. **`false_positive` / `attribution == "none"`**：
   - 容差内若**仍存在任何事件**（**包括 `attribution="uncertain"` 的事件**），即判 **`passed=False`**（并标注 `uncertain_remaining=True`、`awaiting_manual=True`），因为该假候选仍会污染审片队列。
   - 即使 `events` 为空，容差内若仍覆盖 `is_valid_highlight=True` 的假高光，同样判 **`passed=False`**。
2. **`teammate`（队友操作）**：
   - 容差内不能出现 `attribution="player"` 的事件；
   - 且不能产出非 `搞笑下饭` 的有效战斗高光。若降级为 `uncertain` 且拦截了战斗高光，则判通过。
3. **`player`（玩家事件）**：
   - 容差内必须命中 `attribution="player"` 的事件，且当期望指定了 `knock` / `elimination` 时类型必须匹配；
   - `wrong_weapon` 还会使用武器别名表归一化比对（空值/“未知”一律判失败；未填写期望武器时归入 `manual_review`）。
4. **无击杀高光确认（`confirm_correct` + `attribution="player"` + `event_type="none"`）**：
   - 容差内不能出现玩家击杀事件，且须命中 `knock_count == 0` 的有效高光片段。
5. **`wrong_timing`**：
   - 有覆盖高光时，校验 `peak_moment_sec` 以及人工期望的 `start_sec` / `end_sec` 均在容差内；无覆盖高光时回退校验附近事件爆点是否在容差内。
6. **未知或无约束类型**：
   - **绝不静默通过**，返回 `passed=None, manual_review=True, awaiting_manual=True`，在回放汇总里单独计入“人工待判”。

### 3.4 三种回放模式（`replay-cases --mode`）

| 模式 | 适用场景 | 成本 | 说明 |
| :--- | :--- | :---: | :--- |
| `--mode rules` | 仅改了 `attribution.py` 规则 | **\$0 / 毫秒级** | 直接复用案例里保存的 `raw_model_output` 重跑规则函数；窗口自动按 `video_duration_sec` 钳制，与 `api`/`bridge` 保持一致。 |
| `--mode api` | 改了精析提示词、帧率或模型 | 仅受影响区间 | 校验 `clip_hash` / `video_hash` 后，仅重切并调用受影响的短区间（共享同区间的多条样本自动去重合并一次调用）。 |
| `--mode bridge` | Antigravity 零 API 模式回放 | **\$0 API 费** | 导出 `replay_fine_manifest.json`，同一受影响区间聚合 `case_ids` 供子 Agent 离线精析。 |
