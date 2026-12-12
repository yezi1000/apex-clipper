# Apex Clipper

> **把几十分钟的整局《Apex 英雄》完整录像，自动变成结构化高光素材库、原生剪映草稿与 BGM 卡点高燃集锦。**

[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Gemini Interactions API](https://img.shields.io/badge/Gemini-Interactions%20API-red.svg)](https://ai.google.dev/)
[![JianYing Draft](https://img.shields.io/badge/Export-JianYing%20%2B%20FFmpeg-orange.svg)](https://github.com/GuanYixuan/pyJianYingDraft)

---

## 项目背景：为什么做 Apex Clipper？

每个爱剪游戏集锦的 FPS / Apex 玩家，大概率都遇到过这些痛点：

1. **找素材比剪辑还累**：一局完整吃鸡录像动辄 20 分钟、6~10 GB，其中 70% 是跳伞、搜物资、跑毒和架枪，真正的高光（一梭子锁死、战斗换甲 1v3、克雷贝尔爆头、身法拉枪、决赛圈吃鸡）可能只有 1 分钟。
2. **传统 CV / OpenCV 检测太脆弱**：依赖写死右上角 Kill Feed 坐标和模板匹配的脚本，一换分辨率、换语言或游戏 UI 更新就会大面积失效，而且完全看不懂「地平线 Q 升空克雷贝尔 280 爆头」「打大电换紫甲补金盾反杀」这种战术含金量。
3. **直接把长视频喂给大模型容易翻车**：一是成本高、上传慢；二是长视频时间戳极易出现“分钟/秒数混淆”导致切点漂移。
4. **纯代码直出视频不方便二次精修**：用脚本硬渲 MP4 一旦错半秒就得重渲，而玩家往往只想让 AI 帮自己干完 80% 粗剪、选片、卡点、打字幕的脏活，最后在**剪映**里花两分钟补上特效和调色。

**Apex Clipper** 用一套经过实盘整局录像验证的工程架构解决了上述全部问题：

* **时间码压印 + 两阶段漏斗扫描**：本地 FFmpeg 先在临时低清代理片顶部中央压印毫秒级黄字时间码（绝不修改高清原片）→ Stage 1 低帧率粗扫定位交火 → Stage 2 仅对候选团战做高帧率精析、读准伤害数字/武器/传奇/身法并输出 0.1 秒级 `peak_moment`（爆点卡点帧）。
* **双模式自由切换（用户自选推理方式与成本）**：
  * **模式 A（独立 Gemini API 命令行）**：支持 `quality` / `balanced` / `budget` 三档预设与官方 **Flex 半价推理**，自动记录每次调用的真实 Token 与美元/人民币花费，适合离线挂机批处理几十上百局录像。
  * **模式 B（Antigravity 零 API 费并行 Subagent 模式）**：内置项目级 Antigravity Skill 与 Workflow 脚本，通过并行子 Agent 隔离上下文直接观看代理视频，**不消耗 1 分钱额外 API 余额**，无缝写入同一个高光库。
* **沉淀可复用高光素材库 + 双引擎导出**：一次扫描永久入库 SQLite，自动无损分类归档短片、生成本地网页预览看板，随时一键导出**原生剪映草稿（无损引用高清原片 + 自动 BGM 踩点 + 击杀音量闪避关键帧）**或 **FFmpeg 显卡硬编 MP4（16:9 横屏 / 9:16 竖屏）**。

---

## 核心架构

```mermaid
flowchart TD
    VOD["整局高清录像 (20min+, 1080p/2K 60fps)"] --> P1["Stage 1: FFmpeg 切重叠低清代理块<br/>(480p @ 1.5fps + 音频 + 顶部黄字时间码)"]
    P1 --> M{"用户自选推理模式"}
    M -->|"模式 A: Gemini API"| A1["Gemini Flash-Lite 粗扫<br/>(支持 standard / flex 半价 / agentic)"]
    M -->|"模式 B: Antigravity 零 API 费"| B1["并行 Subagent 粗扫<br/>(隔离上下文，每块独立 read_file)"]
    A1 --> MG["合并/去重候选团战区间<br/>FFmpeg 切 720p 高帧率精析代理"]
    B1 --> MG
    MG --> F{"Stage 2 帧级精析与打分"}
    F -->|"模式 A"| A2["Gemini Hydrogen / Flash-Lite<br/>精准裁剪点 + peak_moment + 传奇/武器/身法"]
    F -->|"模式 B"| B2["并行 Subagent 精析<br/>输出强约束 JSON Schema"]
    A2 --> DB[("SQLite 高光素材库<br/>highlights.db + Token 费用账本")]
    B2 --> DB
    DB --> ARCH["FFmpeg -c copy 分类无损归档<br/>output/library/01_灭队与极限残局/..."]
    DB --> DASH["本地暗黑可视化筛选看板<br/>output/index.html"]
    DB --> BEAT["BGM 鼓点 & Drop 自动卡点引擎<br/>(peak_moment 对齐重鼓点)"]
    BEAT --> JY["导出原生剪映草稿<br/>(pyJianYingDraft · 含音量闪避关键帧)"]
    BEAT --> MP4["导出成品 MP4<br/>(FFmpeg NVENC/AMF/QSV · 16:9 / 9:16)"]
```

---

## 批量分析、审片与跨局剪辑

本地审片台使用同一个 SQLite 库。一次分析可用于多份剪辑单。
已识别的逐杀事件、归属待确认的事件和整波建议都可审核。评分用于推荐与传统自动导出。

> **网络流量提示**：批量扫描长录像可能消耗大量上行流量。Gemini 粗扫会分块上传低清代理视频，精析还会上传候选区间的高帧率代理。强制重扫或请求失败后重试，都可能重复上传。使用手机热点或按流量计费的网络时，建议先扫一局，再用 `--stage fine --windows` 只精析选中的区间。
>
> Antigravity 模式使用在线模型时也可能产生网络流量。安装好依赖后，使用本地录像和音乐进行手动审片、编排剪辑单、导出 MP4 或剪映草稿，均可离线完成。

```powershell
# 可传多个文件或目录。分开执行时，粗扫会显示区间 ID
apex-clipper scan "D:/Apex/第一局.mp4" "D:/Apex/第二局.mp4" --stage coarse
# 试验本地混合粗扫（0 云端粗扫上传，默认策略仍为 cloud）
apex-clipper scan "D:/Apex/第一局.mp4" --coarse-strategy hybrid --stage coarse
apex-clipper review
# 也可以另开终端，在原配置目录执行。--windows 使用审片台显示的区间 ID
apex-clipper scan "D:/Apex/第一局.mp4" --stage fine --windows 1,3
apex-clipper scan "D:/Apex" --stage fine

# 导出审片台人工纠错/漏检 bad case（--include-clips 可附带离线校验短片）
apex-clipper export-cases -o data/bad_cases.json --include-clips
# 改规则/提示词/模型后定向回放：rules（零费用规则快回放）| api（仅重跑受影响区间）| bridge（导出零 API 回放清单）
apex-clipper replay-cases data/bad_cases.json --mode rules
apex-clipper replay-cases data/bad_cases.json --mode api -o data/replay_report.json
apex-clipper replay-cases data/bad_cases.json --mode bridge -o data/replay_fine_manifest.json
# 对比云端粗扫 (cloud) 与本地混合粗扫 (hybrid)：默认离线比覆盖率，加 --run-fine 跑完整精析对照
apex-clipper eval-coarse data/bad_cases.json
apex-clipper eval-coarse data/bad_cases.json --run-fine -o data/eval_coarse.json
```

> **审片台 (`review`) vs 静态看板 (`dashboard`) 的定位区分**：
> - **`apex-clipper review`**（主工作台，由 `review_server.py` + `review.html`/`review.js` 提供）：实时读写 SQLite，支持服务端分页筛选、归属冲突人工确认、入/爆/出点微调、跨局剪辑单编排、**一键触发剪映草稿 / MP4 导出（含实时进度条、BGM 上传与节拍检测、取消/重试及成品页内预览）**，以及播放器内 bad case 标注（按 `M` 键）。
> - **`apex-clipper dashboard`**（静态离线快照，由 `dashboard.py` 生成单文件 `output/index.html`）：无需启动本地服务，适合离线只读浏览已入库高光、归档短片预览与快速复制导出命令。

- **素材库**支持逐杀、整波、手动素材和跨录像搜索。普通击倒可以入选；归属不清的淘汰单列待确认。旧库首次打开时从已有高光及击倒记录生成列表。历史漏检需要补标或重扫。
- **原片审片**从爆点前约 3 秒定位。用 I / P / O 将当前播放位置设为入点、爆点、出点，点击“保存切点”。K 收藏，X 看下一条，Z 撤销上一次审核。浏览器无法解码原片时使用“兼容预览”转码附近 30 秒；上方切点以原片秒数为准。
- 纯手动剪辑可以用 `apex-clipper review "D:/Apex/第一局.mp4"` 登记原片，无需模型调用。
- **补片**时先选录像，设好时间后保存手动素材，或加入待精析区间。单个粗扫区间可稍后用 `--stage fine --windows ID` 分析。桥接模式继续支持 prepare-coarse、prepare-fine 与 import-highlights。
- **剪辑单**可新建空单，也可从推荐前 12 条开始。用“加入当前剪辑单”跨局选片，箭头调整顺序。点击单内条目后保存切点，只影响这一份剪辑单。素材重扫后，唯一匹配的编辑自动恢复，有歧义的编辑留在“待确认”供人工关联。
- **导出**可直接在审片台右侧剪辑单面板配置画幅（16:9 / 9:16）、帧率、字幕、闪白与 BGM（支持网页选本地音乐持久化存入 `data/bgm/` 或粘贴路径，并可先点「检测节拍」），点击「直接导出剪映草稿」或「直接导出 MP4」在后台队列执行并实时查看百分比进度、日志或中途取消；完成后支持页内预览 MP4、打开所在目录，也保留折叠的等效 CLI 命令复制（如 `apex-clipper export-mp4 --cut-list 1 --bgm music.mp3`）。导出按快照中的顺序、入点、爆点、出点执行，添加 BGM 后保留人工边界，重新导出无需重新识别。
- `scan --stage all`（默认）连续运行两阶段。审片前无需切出归档短片。精析结果逐区间保存；默认续跑跳过已完成区间，使用 `--force` 可重新分析。仅完成部分区间时，已分析的素材可在审片台使用，传统高光库在该局所有区间完成后更新。

## 两种扫描模式与预设对比（自由选择）

你可以随时在 [config.example.yaml](config.example.yaml) 或命令行参数中切换模式、模型、帧率、思考深度与计费层（运行 `apex-clipper presets` 可随时查看）：

| 模式 / 预设 | 适用场景 | 核心配置 | 20 分钟整局参考成本 |
| :--- | :--- | :--- | :--- |
| **`--preset quality`** | 单局精剪、追求最高打点精度 | 粗扫 Flash-Lite `1.5fps` + 精析 Hydrogen `6fps` `medium`思考 (`standard`) | ~\$0.53 – \$0.68 (约 ¥3.8–5.0) |
| **`--preset balanced`** *(推荐)* | 日常批量扫库、最佳性价比 | 粗扫 Flash-Lite `1.5fps` + 精析 Hydrogen `3fps` `low`思考 (`flex` 5 折) | ~\$0.11 – \$0.18 (约 ¥0.8–1.3) |
| **`--preset budget`** | 几十上百局海量初筛 | 全程 Flash-Lite `3fps` `low`思考 (`flex` 5 折) | ~\$0.03 – \$0.06 (约 ¥0.2–0.4) |
| **Antigravity 零 API 模式** | 使用 Antigravity，不想额外花 API 费 | 本地 FFmpeg 切代理 + 并行隔离 Subagent 直接看视频 (`flash_lite` / `flash` 可选) | **\$0 API 费**（走 Antigravity 额度） |

---

## 实测效果示例

在一段真实 **18.9 分钟、1080p 60fps（6.98 GB）** 的 Apex 地平线吃鸡录像上全自动扫描的结果（节选）：

| 评级 / 评分 | 分类 | 识别战绩与武器 | 精准区间（爆点） | AI 自动生成的标题与战术摘要 |
| :---: | :--- | :--- | :--- | :--- |
| **A · 8.8** | 灭队_残局 | 3K ★灭队 · 辅助手枪 | `09:03.5 - 09:16.0` (`09:13.5`) | **小帮手三连爆头 7 秒瞬灭冠军队** — 连续三记 86 爆头 7 秒团灭冠军小队 |
| **A · 8.6** | 灭队_残局 | 2K ★灭队/残局/换甲 · CAR / R-301 | `14:42.2 - 15:01.9` (`15:01.7`) | **队友全倒极限换甲一穿二灭队** — 冷静打大电、换紫甲、补金盾后 CAR 锁死反杀 |
| **A · 8.2** | 连倒多杀 | 2K ★灭队 · 电能 / 辅助手枪 | `06:16.0 - 06:40.0` (`06:36.5`) | **街头破甲绕后 楼道灭队夺击杀王** — 穿楼绕后红楼梯收割灭队并登顶击杀王 |
| **A · 8.2** | 吃鸡决赛圈 | 1K ★灭队 · 克雷贝尔 / CAR | `18:35.5 - 18:43.2` (`18:40.7`) | **克雷贝尔破甲切 CAR 吃鸡** — 决赛圈高点跃下破甲切枪拿下最终吃鸡 |
| **B · 7.8** | 狙击_高爆 | 1K / 身法 · 克雷贝尔 | `17:32.5 - 17:43.5` (`17:41.1`) | **电梯升空克雷贝尔 280 爆头** — 140 破甲后丢 Q 升空 280 爆头一枪秒杀 |

---

## 快速开始

### 前置依赖
* **Python 3.11+**（已实测兼容至 Python 3.14）
* **FFmpeg & FFprobe**（需加入系统 `PATH`；Windows 可执行 `winget install Gyan.FFmpeg` 或 `winget install yt-dlp.FFmpeg`）
* （可选）**剪映专业版 / CapCut**（用于打开生成的原生草稿）

### 1. 克隆并安装

```bash
git clone https://github.com/yezi1000/apex-clipper.git
cd apex-clipper

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -e .
# 初始化 config.yaml 和 .env 模板
apex-clipper init
```

> 可选：如需启用 `librosa` 节拍引擎，可执行 `pip install -e ".[beats]"`；不装也能直接用内置的纯 `numpy/scipy` 频谱通量卡点引擎（零编译依赖，完美兼容 Python 3.14）。

---

### 2A. 模式 A：使用独立 Gemini API 扫描

1. 编辑 `.env` 填入你的 `GEMINI_API_KEY`（前往 [Google AI Studio](https://aistudio.google.com/apikey) 获取）。
2. 按需选择预设或自定义推理参数开跑：

```bash
# 推荐：均衡甜点档（Flex 半价 + 3fps + 自动无损归档分类短片 + 刷新网页看板）
apex-clipper scan "/path/to/ApexVideos" --preset balanced --archive

# 追求极致精度（6fps + medium 思考）
apex-clipper scan "/path/to/match.mp4" --preset quality --archive

# 极致省钱大批量扫库（全程 Flash-Lite + Flex 半价）
apex-clipper scan "/path/to/ApexVideos" --preset budget --archive

# 完全自定义组合（如启用 Agentic 粗扫、指定帧率、思考深度与推荐门槛）
apex-clipper scan "/path/to/match.mp4" \
  --service-tier flex \
  --coarse-model gemini-3.5-flash-lite \
  --fine-model gemini-4-hydrogen \
  --fine-fps 4.0 \
  --fine-thinking low \
  --min-score 6.5 \
  --archive
```

重扫过程中会保留上一版高光，整局分析成功后再统一替换。扫描中断后可重新运行原命令；已完成的粗扫结果和匹配当前编码设置的代理可复用。升级旧库时，已有高光的录像保留完成状态，零高光的旧记录将在下次扫描时重新确认一次。录屏软件覆盖同一路径时，旧指纹的记录会保留在数据库中，并从可用素材列表移出；重新扫描原文件可恢复关联。

已扫描过的录像会自动记录文件指纹，重复扫描整个文件夹时自动跳过（加 `--force` 可重扫）；每次扫描都会实时打印并累计保存精确 Token 与美元/人民币花费。

---

### 2B. 模式 B：使用 Antigravity 零 API 费并行 Subagent 扫描

本仓库内置了项目级 Skill（[.agents/skills/apex-clipper/SKILL.md](.agents/skills/apex-clipper/SKILL.md)）和动态工作流脚本（[workflows/antigravity_scan.py](workflows/antigravity_scan.py)）。

1. 用 **Antigravity** 打开本项目文件夹（无需配置 `GEMINI_API_KEY`）。
2. 直接在对话里告诉 Antigravity：
   > “帮我用零 API 模式扫描 `D:\Videos\Apex`，粗扫用 `flash_lite`，精析用 `flash`，扫完自动归档并导出剪映草稿。”
3. Antigravity 会自动执行 `workflows/antigravity_scan.py`：
   * 本地 FFmpeg 切好带时间码代理块 → 并发调度多个**上下文完全隔离的 Subagent** 各自读取 1 个代理块 → 本地合并区间切精析代理 → 并发子 Agent 精析打分 → 写入同一个 `data/highlights.db` 并自动归档与出看板。

* **实测规模验证**：已实测在 3 局共 60 分钟（22.63 GB）1080p 60fps Apex 录像上一次并发调度 44 个隔离 Subagent，零 API 费精准抽出 20 条高光并自动归档。
* 如果想手动集成到其他 Agent 框架，也可直接调用三个零 API 桥接命令（`prepare-coarse` 支持传多个路径）：
```bash
apex-clipper prepare-coarse "/path/to/match1.mp4" "/path/to/match2.mp4"  # 1. 生成代理块与 coarse_manifest.json
apex-clipper prepare-fine coarse_results.json                             # 2. 合并区间并生成 fine_manifest.json
apex-clipper import-highlights fine_results.json --archive                # 3. 校验导入 SQLite 并归档出看板
```

---

Antigravity 的自动导出仅使用本批入库且达到导出评分的高光，最多 12 条。本批没有合格片段时会跳过导出。

### 3. 检索素材库、打开看板与双模式导出

同名剪映草稿默认保留。需要替换时，使用 `export-jy --name "草稿名" --overwrite`，新草稿成功生成后才会替换旧稿。

无论走模式 A 还是模式 B，所有高光都会统一沉淀在 `data/highlights.db` 中，后续全流程完全通用：

```bash
# 查看库概览、分类统计与累计 API Token/费用账单
apex-clipper stats

# 多维度检索素材库
apex-clipper list --min-score 8.0 --wipe
apex-clipper list --weapon 克雷贝尔
apex-clipper list --legend 地平线 --movement

# 生成并用浏览器打开本地可视化筛选看板（支持直接播放预览 & 勾选复制导出命令）
apex-clipper dashboard --open

# 检测 BGM 节拍与 Drop 点
apex-clipper detect-beats "D:/Music/phonk.mp3"

# 导出 1：一键生成原生剪映草稿（无损引用高清原片 + BGM 鼓点对齐 + 击杀闪避关键帧 + 字幕）
apex-clipper export-jy --min-score 7.5 --bgm "D:/Music/phonk.mp3" --name "Apex高燃集锦"

# 按看板勾选的指定 ID 顺序导出 9:16 竖屏剪映草稿
apex-clipper export-jy --ids 6,7,9,8 --aspect 9:16 --bgm "D:/Music/phonk.mp3"

# 导出 2：FFmpeg 显卡硬编直出成品 MP4（自动检测 NVENC/AMF/QSV + 击杀闪白 + BGM 闪避混音）
apex-clipper export-mp4 --min-score 7.5 --bgm "D:/Music/phonk.mp3" --flash

# 直出 9:16 抖音/B站竖屏集锦（自动居中裁切准星区）
apex-clipper export-mp4 --min-score 8.0 --aspect 9:16 --bgm "D:/Music/phonk.mp3" --flash
```

---

### 常用命令速查

| 命令 | 用途 | 常用参数 |
| :--- | :--- | :--- |
| `apex-clipper init` | 初始化 `config.yaml` 与 `.env` 模板 | `--force` |
| `apex-clipper presets` | 查看 `quality` / `balanced` / `budget` 预设与参考费用 | — |
| `apex-clipper scan <路径...>` | 模式 A 扫描（粗扫/精析/全流程） | `--preset`、`--stage all\|coarse\|fine`、`--windows 1,3`、`--coarse-strategy cloud\|hybrid`、`--service-tier flex`、`--force`、`--archive` |
| `apex-clipper review [路径...]` | 启动交互式本地审片台（主工作台） | `--port`、`--no-open` |
| `apex-clipper dashboard` | 生成静态离线只读 HTML 快照（`output/index.html`） | `--open` |
| `apex-clipper export-cases` | 导出审片台标注的 bad case 数据集（含修订历史） | `-o data/bad_cases.json`、`--include-clips`、`--include-inactive` |
| `apex-clipper replay-cases <json>` | 定向回放 bad case，报告修复/回退/人工待判 | `--mode rules\|api\|bridge`、`--tolerance 2.0`、`-o` |
| `apex-clipper eval-coarse <json>` | 对照 `cloud` 与 `hybrid` 粗扫覆盖率、召回与流量 | `--run-fine`、`-o` |
| `apex-clipper stats` / `list` | 查看库概览、Token 费用、上传流量与多维检索 | `--min-score`、`--weapon`、`--legend`、`--wipe`、`--movement` |
| `apex-clipper archive` | 无损分类归档短片到 `output/library/` | `--min-score`、`--accurate`、`--overwrite` |
| `apex-clipper clean` | 清理 `data/cache/` 代理切片、工作流清单、回放缓存与残留临时文件 | `--dry-run`、`--keep-pending`、`--coarse`、`--fine`、`--runs`、`--eval`、`--temp` |
| `apex-clipper export-jy` / `export-mp4` | 导出剪映草稿或显卡硬编 MP4 | `--cut-list <id>`、`--ids`、`--bgm`、`--aspect 16:9\|9:16`、`--overwrite`、`--flash` |
| `apex-clipper prepare-coarse` / `prepare-fine` / `import-highlights` | 模式 B 零 API 桥接清单与结果导入 | `--archive`、`--force` |

---

## 核心配置说明（`config.yaml`）

运行 `apex-clipper init` 会从 [config.example.yaml](config.example.yaml) 复制配置模板（不创建也可直接用内置默认值运行）。CLI 显式参数优先级高于配置文件：

| 配置段 | 关键字段 | 默认值 | 说明与推荐值 |
| :--- | :--- | :---: | :--- |
| **顶层** | `mode` | `"api"` | `"api"`（独立 Gemini API 命令行）或 `"antigravity"`（零 API 费并行 Subagent） |
| **`gemini`** | `coarse_model` / `fine_model` | `gemini-3.5-flash-lite` / `gemini-4-hydrogen` | Stage 1 粗扫与 Stage 2 精析模型；`budget` 预设两阶段均用 Flash-Lite |
| **`gemini`** | `service_tier` | `"standard"` | `"standard"`（实时）、`"flex"`（官方半价，**日常批扫推荐**）、`"priority"`（高优 1.8x） |
| **`gemini`** | `coarse_processing` | `"static"` | `"static"`（均匀抽帧最稳）或 `"agentic"`（动态时间轴导航，超长片省 Token） |
| **`gemini`** | `delete_uploaded_files` / `max_retries` | `true` / `3` | 分析结束自动删除 Files API 远端代理文件；失败重试默认复用有效 URI 不重复上传 |
| **`antigravity`** | `coarse_model_tier` / `fine_model_tier` / `fine_fps` | `flash_lite` / `flash` / `6.0` | 模式 B 子 Agent 档位与精析帧率 |
| **`proxy`** | **`coarse_strategy`** | **`"cloud"`** | **`"cloud"`（默认稳妥基准，整局云端粗扫）** 或 **`"hybrid"`（试验性本地音频 + 原生 HUD ROI + 低清动态并集，0 粗扫上传，建议先用 `eval-coarse --run-fine` 实测再决定是否切换）** |
| **`proxy`** | `chunk_duration_sec` / `chunk_overlap_sec` | `480` / `20` | 粗扫分块长度与重叠秒数，避免团战跨块被截断 |
| **`proxy`** | `coarse_height` / `coarse_fps` | `480` / `1.5` | 粗扫代理清晰度与帧率 |
| **`proxy`** | `fine_height` / `fine_fps` / `fine_crf` | `1080` / `6.0` / `26` | 精析代理参数；追求性价比可设为 `fine_fps: 3.0`（可省约一半精析 Token） |
| **`proxy`** | `fine_pad_before_sec` / `fine_pad_after_sec` / `merge_gap_sec` | `5.0` / `4.0` / `10.0` | 候选区间前后扩边与相邻团战合并阈值（秒） |
| **`proxy`** | `min_audio_rms_db` | `null` | 静音跳过阈值（dB），设为 `null` 关闭以保留静音/低音量单杀 |
| **`library`** | `db_path` / `cache_dir` / `archive_dir` / `dashboard_path` | `data/highlights.db` 等 | 本地 SQLite 库、临时代理缓存、归档短片与静态看板输出路径 |
| **`library`** | `min_score_to_keep` | `5.5` | 自动推荐与传统归档分数门槛（1.0–10.0）；审片台仍会保留已识别的普通击倒与待确认事件 |
| **`export`** | `video_encoder` / `default_fps` / `crf` | `"auto"` / `60` / `18` | `auto` 自动探测 NVENC / AMF / QSV 硬编，不可用时回退 `libx264` |
| **`export`** | `bgm_volume` / `duck_bgm_on_peak` / `duck_bgm_factor` | `0.45` / `true` / `0.45` | 混剪音量与击杀爆点 BGM 闪避（ducking）参数 |
| **`export`** | `jianying_draft_root` | `""` | 留空自动探测 Windows 剪映默认草稿目录，未安装时输出至 `output/jianying_drafts` |

---

## 数据架构与事件归属模型

- **事件发现、HUD 归属与 Bad Case 判定**：详见 [docs/architecture.md](docs/architecture.md)。
  - 每个精析区间严格分离 **`raw`（不可变原始模型输出） / `rule`（`hud_rule_v2` 确定性规则输出） / `resolved`（生效视图）** 三态；
  - 画面反馈与右上角 HUD 计数冲突时，事件**不会静默删除**，而是写入 `window_events` 并携带 `before_frame_sec` / `after_frame_sec` 锚点转入审片台 **`uncertain`（待确认）** 队列；
  - `replay-cases` 同时校验 `events` 与有效 `highlights`，涵盖 `false_positive`（含 `uncertain_remaining` 标记）、`teammate_kill`、`wrong_weapon`、`wrong_timing`、`confirm_correct`（含无击杀高光）与 `manual_review`（未知/无约束类型不静默通过）。
- **SQLite 数据库与迁移机制**：详见 [docs/database.md](docs/database.md)。
  - 单库（默认 `data/highlights.db`）包含 **15 张表**（覆盖原片/高光、Token 账本、上传流量、分块断点缓存、粗扫批次、事件明细、索引化素材库、武器映射、人工编辑、剪辑单与标注修订历史），默认开启 **WAL** 模式；
  - 旧库升级采用幂等列迁移 + 逐视频 SQLite `SAVEPOINT` 隔离（`schema_meta` 跟踪进度），单条坏数据不会阻断整库打开。

---

## 项目目录结构

```text
apex-clipper/
├── .agents/skills/apex-clipper/
│   └── SKILL.md                  # Antigravity 项目级 Skill（含扫描/审片/标注/回放工作流）
├── .github/workflows/
│   └── ci.yml                    # GitHub Actions CI（ruff、node --check、pytest）
├── docs/
│   ├── architecture.md           # 事件发现、HUD 归属三态与 Bad Case 判定口径
│   └── database.md               # SQLite 15 张表结构、WAL 与 SAVEPOINT 迁移说明
├── workflows/
│   └── antigravity_scan.py       # Antigravity 零 API 费并行 Subagent 工作流
├── src/apex_clipper/
│   ├── __init__.py               # 包元信息与统一版本号
│   ├── py.typed                  # PEP 561 类型标记
│   ├── config.py                 # 配置加载、双模式与 quality/balanced/budget 预设
│   ├── schemas.py                # Apex 专属结构化输出 Schema 与 MM:SS.s 时间码解析
│   ├── schema.py                 # 统一 SQLite DDL、列级迁移与 SAVEPOINT 资产迁移
│   ├── intervals.py              # 候选团战区间扩边、合并与长区间拆分（无循环依赖）
│   ├── prompts.py                # 针对 Apex 碎甲/击倒/灭队/换甲/身法优化的双阶段提示词
│   ├── attribution.py            # 确定性 HUD 归属核验规则（hud_rule_v2，非破坏性）
│   ├── ffmpeg_utils.py           # FFprobe、黄字时间码代理压制、硬编探测与无损切剪
│   ├── gemini_client.py          # Gemini Interactions API + Files API 上传复用封装
│   ├── pricing.py                # 真实 interaction.usage 提取与 USD/CNY 费用计算
│   ├── hybrid_coarse.py          # 试验性本地混合粗扫（音频+HUD ROI+低清动态）与 A/B 评测
│   ├── scanner.py                # 模式 A：两阶段扫描编排、分块断点续跑与流量计量
│   ├── bridge.py                 # 模式 B：零 API 本地代理清单与导入桥接层
│   ├── database.py               # SQLite 连接管理、高光素材库与费用/流量账本
│   ├── materials.py              # 精析区间持久化与索引化审片素材同步
│   ├── review.py                 # 审片素材分页查询、增量编辑、剪辑单与坏例标注服务
│   ├── review_server.py          # 交互式本地审片台 HTTP 服务与受控原片流媒体
│   ├── review.html               # 本地审片台 HTML 结构与样式
│   ├── review.js                 # 本地审片台前端交互脚本（由 /review.js 提供）
│   ├── bad_cases.py              # Bad Case 导出、环节诊断与 rules/api/bridge 定向回放
│   ├── dashboard.py              # 本地静态离线只读 HTML 快照看板（output/index.html）
│   ├── beat_sync.py              # BGM BPM/鼓点/Drop 检测与 peak_moment 自动卡点
│   ├── export_ffmpeg.py          # 分类无损归档 + FFmpeg 16:9 / 9:16 自动混剪引擎（支持实时进度与取消）
│   ├── export_jianying.py        # pyJianYingDraft 原生剪映草稿导出引擎（支持进度与原子替换）
│   ├── export_jobs.py            # CLI 与审片台共享导出编排、后台 FIFO 任务队列与 data/bgm 托管
│   ├── cleaner.py                # 中间产物缓存（代理/清单/回放/临时文件）安全清理
│   └── cli.py                    # Typer + Rich 统一命令行入口
├── tests/
│   ├── conftest.py               # 共享 pytest fixtures、mock API、合成媒体与 JS 辅助
│   └── test_*.py                 # 单元测试、前端 JS 回归测试与真实 FFmpeg/剪映端到端测试
├── CHANGELOG.md                  # 版本变更日志
├── config.example.yaml           # 完整中文注释配置模板
├── .env.example                  # API Key 模板
├── .gitattributes                # 跨平台换行符规范
└── pyproject.toml                # 构建、PEP 639 许可证、pytest/ruff/mypy 配置
```

---

## 开发与测试指南

### 环境依赖
- **Python 3.11+**，安装开发依赖：`pip install -e ".[dev]"`（含 `pytest`、`ruff`、`mypy`）。
- **FFmpeg & FFprobe**（需在 `PATH` 中）：运行端到端媒体合成、代理切分、混合粗扫与导出测试所需。
- **Node.js 18+**（需在 `PATH` 中）：用于校验 `review.js` 语法并执行前端交互回归测试；若本地未安装 Node.js，相关前端用例会自动 `pytest.skip`，不会伪造通过。

### 常用测试与检查命令

```powershell
# 1. 快速回归子集（跳过 FFmpeg 媒体合成用例，约 8 秒完成）
.\.venv\Scripts\python.exe -m pytest -m "not slow" -q

# 2. 运行单个测试文件
.\.venv\Scripts\python.exe -m pytest tests/test_engineering_checks.py -q

# 3. 运行全量测试套件（含真实 FFmpeg / 剪映草稿端到端测试，约 70–90 秒）
.\.venv\Scripts\python.exe -m pytest -q

# 4. 静态检查（Python lint + 前端 JS 语法检查）
ruff check src tests
node --check src/apex_clipper/review.js
```

---

## 常见问题（FAQ）

<details>
<summary><b>1. 调 Gemini API 报 <code>402: Your prepayment credits are depleted</code> 怎么办？</b></summary>

Google AI Studio 的 Prepay 钱包余额为 `$0` 时会拦截请求（即使你的 Google Cloud Billing 里有 Google AI Pro 每月赠送的 \$10 抵扣金）。解决方法：
* 在 [AI Studio 项目页](https://ai.studio/projects) 往 Prepay 钱包充一笔最低预付（通常 \$5）保持余额 > 0，之后会**优先扣赠金**；
* 或改用 **模式 B（Antigravity 零 API 费并行 Subagent 工作流）**。
</details>

<details>
<summary><b>2. 原视频 6~10 GB 太大，会被修改或占双倍硬盘空间吗？</b></summary>

* 原视频**绝不会被修改**；顶部黄字时间码仅烧录在 `data/cache/` 下的临时低清代理片中（扫完可执行 `apex-clipper clean` 一键清理释放空间，建议先加 `--dry-run` 预览）。
* **导出剪映草稿**时直接按时间戳引用你的高清原片，几乎不占额外空间且 0 画质损失。
* 运行 `archive` 时默认用 `FFmpeg -c copy` 仅切出十几秒高光短片，体积很小。
</details>

<details>
<summary><b>3. 能扩展到 CS2 / 瓦罗兰特 / Apex 以外的 FPS 吗？</b></summary>

可以！整套「时间码代理 → 两阶段扫描 → 入库 → 看板 → 卡点 → 剪映/FFmpeg 导出」引擎都是游戏无关的，只需按目标游戏修改 [prompts.py](src/apex_clipper/prompts.py) 中的武器与击杀特征即可。
</details>

---

## Roadmap

### 近期 / 中期（聚焦 Apex 核心体验）
- [ ] **混合粗扫实盘对照与默认模式决策**：在真实人工标注录像（覆盖安静单杀、补人、队友收割及无击杀身法片段）上运行 `eval-coarse --run-fine`，对比普通单杀找回率、队友击倒误归率、每小时录像上传量及每局人工审核耗时，决定是否将混合粗扫切换为默认模式
- [ ] **剪映草稿预设转场 / 震屏特效模板**：为导出草稿提供一键爆点震屏与节奏转场预设
- [ ] **OpenAI 兼容多模态接口**：支持 Qwen-VL / OpenRouter 等 OpenAI 兼容视觉模型接入

### 远期规划
- [ ] **扩展其他 FPS 游戏提示词模板**：支持 Valorant / CS2 / PUBG / 三角洲行动等游戏切换

<details>
<summary><b>近期已完成</b></summary>

- [x] 本地轻量 Web UI 直接触发导出：审片台支持直接配置画幅/帧率/字幕/闪白与 BGM（网页上传持久保存至 `data/bgm/` + 节拍检测），后台 FIFO 队列执行剪映草稿与 MP4 导出，实时显示阶段与渲染百分比进度、支持中途取消/重试、成品 MP4 页内 Range 预览与打开输出目录，并保留等效 CLI 命令联动复制
- [x] 分块续跑与上传复用：拆分代理上传/推理/解析，复用有效远端文件 URI，按块缓存并记录每局上传字节数、重复上传与复用块数
- [x] 事件发现与击倒归属解耦：独立保存事件时间、归属判断及 HUD 证据；画面反馈与 HUD 冲突时保留前后帧定位并进入人工待确认队列；落地混合粗扫候选生成与 `eval-coarse` 对照评测框架
- [x] 审片台按需查询与增量更新：SQLite 索引化逐杀/整波素材库，支持服务端分页筛选、单条收藏增量更新与剪辑单局部刷新
- [x] 审片播放器内直接标注与 bad case 回放：支持任意原片位置标注纠错/漏检、保留修订历史、导出带校验的案例包及规则/区间定向回放

</details>

---

## License

本项目基于 [MIT License](LICENSE) 开源。欢迎提交 Issue 与 PR！
