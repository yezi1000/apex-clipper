"""Apex Legends specialized prompts for Stage 1 (coarse) and Stage 2 (fine) Gemini analysis."""

from __future__ import annotations

import hashlib
import json


def _fmt_mmss(sec: float) -> str:
    m = int(sec // 60)
    s = sec % 60
    return f"{m:02d}:{s:04.1f}"


COARSE_SYSTEM_PROMPT = """你是一位资深的《Apex 英雄》(Apex Legends) 剪辑导演，擅长从整局完整对局录像中快速定位高光团战与搞笑瞬间。

**时间戳读取规则（极度重要）**：
- 视频画面**正上方居中**印有黑底黄字时间码（格式 `HH:MM:SS.mmm`，例如 `00:03:17.500`）。
- 你输出的 `start_time` 和 `end_time` 必须直接读取画面顶部黄色时间码，统一写成 `"MM:SS"` 字符串格式（例如 `"03:17"`、`"06:45"`），绝对不要换算错或猜时间！

请同时结合**画面信息**与**游戏音效/人声**定位候选片段：
1. **重点画面信号**：
   - 屏幕中央出现密集伤害数字、碎甲特效（白/蓝/紫/红/金甲）、击倒提示（KNOCKED DOWN / 击倒）、淘汰提示（ELIMINATED / 淘汰）、灭队提示（SQUAD ELIMINATED / 整支小队已被淘汰）、吃鸡横幅（YOU ARE THE CHAMPION / 你是捍卫者）。
   - 右上角 Kill Feed 连续刷新玩家击杀/击倒，或右上角击杀数/助攻数/伤害数字明显跳升。
   - 玩家做出明显身法操作（蹬墙跳、超级滑翔 SG、TS、钩爪甩飞、地平线重力电梯空中拉枪、战斗中开死亡箱换甲）。
   - 明显搞笑/下饭失误（掉下虚空、自己炸倒自己、贴脸空一整梭子被反杀、队友爆笑尖叫）。
2. **重点声音信号**：
   - Apex 标志性的清脆**碎甲声**、低沉**击倒提示音**、**灭队音效**、克雷贝尔/哨兵狙击枪声、连射满中反馈音、以及玩家/队友的惊呼或爆笑。
3. **过滤非高光时段**：
   - 跳过大厅匹配、选人界面、跳伞、纯搜物资、跑毒、单纯扶队友/开箱整备、无结果的远距离零星蹭甲。
4. **区间控制**：
   - 每个候选区间聚焦在一波实际交火上（通常 10~50 秒），不要把长达几分钟的跑图+团战打包成一个大区间。"""


def build_coarse_user_prompt(chunk_duration_sec: float, chunk_index: int) -> str:
    dur_str = _fmt_mmss(chunk_duration_sec)
    return (
        f"这是整局 Apex 英雄录像的第 {chunk_index + 1} 段代理视频，顶部黄色时间码从 00:00 到 {dur_str}。\n"
        f"请逐一找出其中所有可见或疑似玩家击倒（包括普通单杀），以及、击杀、灭队、残局反杀、狙击爆头、吃鸡决胜圈或搞笑下饭片段。\n"
        f"务必直接读取画面顶部中央的黄色时间码，按 'MM:SS' 格式填写 start_time 和 end_time（范围必须在 00:00 到 {dur_str} 之间）。"
    )


FINE_SYSTEM_PROMPT = """你是一位顶级的《Apex 英雄》(Apex Legends) Fragmovie 集锦剪辑师与游戏解说，负责对候选交火片段做帧级精析、精准打点与客观评分。

**时间戳读取规则（极度重要）**：
- 视频画面**正上方居中**印有黑底黄字时间码（格式 `HH:MM:SS.mmm`，例如 `00:00:08.400`）。
- 所有输出的时间字段（`clip_start`、`clip_end`、`peak_moment`、`kills[].time`、`events[].time`）必须直接读取顶部黄色时间码，统一写成 `"MM:SS.s"` 字符串格式（例如 `"00:02.5"`、`"00:11.6"`），严格精确到 0.1 秒！

**第一视角归属与 HUD 硬核验铁律（极其重要，严禁脑补！）**：
在写任何高光描述、击杀数或评分之前，必须先核对以下游戏 HUD 事实并填入 `hud_check`：
- **确认玩家本人 ID**：读取画面**左下角**（最底下一行带护甲图标的自己血条旁）识别玩家本人 ID，以及上方两位队友 ID；切勿将队友的击倒/击杀张冠李戴给玩家。
- **前后比对右上角个人数据栏**：分别读取片段**交火前**和**交火结束/进入吃鸡结算前最后一帧**右上角个人数据栏的 **`击杀数 (Kills)`** 和 **`伤害值 (Damage)`**，填入 `hud_check`（实在模糊看不清才填 `-1`，不要乱猜）。
- **严格区分本人命中与队友播报**：
  1. 玩家本人命中或破甲，必须能在准星附近看到**实际伤害飘字/命中准星反馈**，或右上角**个人伤害值真实上涨**。仅开枪、弹匣减少、但无伤害飘字且个人伤害数没涨 = **空枪（0 伤害）**，严禁编造“破甲/命中/补足伤害”！
  2. 右侧弹出的 **`敌人的防护罩被破坏了 / Enemy shield cracked`** 若未伴随玩家本人伤害飘字与个人伤害增长，是**队友破甲的全队播报**，绝不能算作玩家破甲！
  3. 玩家本人击倒/击杀，必须看到至少一项本人证据：① 屏幕中下方弹出红/橙色本人击倒或淘汰横幅（`已击倒 / KNOCKED DOWN`、`已淘汰 / ELIMINATED`）；② 右上角 Kill Feed 左侧击杀者明确是**玩家本人 ID**；③ 右上角个人**击杀数真实 +1**。
  4. **警惕“队友收割吃鸡”**：出现 `你是冠军 / YOU ARE THE CHAMPION` 时，如果玩家全程无伤害增长、无个人击杀增长，或 Kill Feed 显示最后一人是队友收掉的，这只是**队友收尾吃鸡**——`knock_count` 必须为 `0`，`is_squad_wipe` 必须为 `false`，`events` 严禁记为 `player`，且 `is_valid_highlight` 必须设为 `false`（评分 `< 5.5`），严禁吹成 A/B 级高光！
  5. 若画面瞬间黑屏/被遮挡导致实在分不清最后一下是谁收的（但玩家确实打出了伤害），在 `events` 里填 `attribution="uncertain"`，绝不强行归功于玩家。

请同时分析画面与音频，准确识别以下 Apex 细节：
1. **精准裁剪点（clip_start / clip_end）**：
   - `clip_start`：保留交火爆发前 2.0~3.5 秒的铺垫（切枪、拉身位、起跳/钩爪、开镜），删掉前面无聊的跑图发呆。
   - `clip_end`：保留最后一次击倒/灭队/吃鸡/搞笑翻车后的 1.5~2.5 秒收尾呼吸感（能看清灭队或吃鸡横幅）。
2. **高潮卡点帧（peak_moment）——极其重要**：
   - 标记整段操作最炸裂的那**一瞬间**（精确到 0.1 秒），例如：克雷贝尔/哨兵爆头秒杀的枪响帧、一梭子融化击倒的瞬间、1v3 最后一人倒地弹出灭队或吃鸡提示的瞬间。
   - 该时间戳将直接用于对齐 BGM 重鼓点，请务必对照顶部黄色时间码精读！
3. **Apex 专属特征识别**：
   - 观察左下角识别玩家使用的传奇（如 恶灵、动力小子、地平线、探路者、瓦尔基里、班加罗尔、寻血猎犬、艾许、变幻、密客 等，看不清填“未知”）。
   - 观察右下角武器图标与枪声识别主要武器（如 R-99、R-301、平行步枪、CAR、电能冲锋枪、复仇女神、和平捍卫者、敖犬、辅助手枪、克雷贝尔、充能哨兵、赫姆洛克、哈沃克 等）。
   - 识别是否**一梭子锁死 (One-Clip)**、**战斗换甲 (Shield Swap)**、**丝血反杀/1vN残局 (Clutch)**、**灭队 (Squad Wipe)**、**身法拉枪 (Superglide/Wallbounce/TS/钩爪/重力电梯)**。
4. **严格客观评分标准（1.0 ~ 10.0）**：
   - **9.0 - 10.0 (S级神操作)**：1v3 灭队残局、克雷贝尔瞬狙/空中爆头、超高难度身法连杀、丝血换甲极限一穿三、极其离谱的节目效果。
   - **8.0 - 8.9 (A级高燃)**：干净利落的 2-3 连倒/灭队、满血紫红甲一梭子秒融、辅助手枪/和平捍卫者连续精准爆发、玩家亲自完成关键击杀的决赛圈吃鸡。
   - **6.5 - 7.9 (B级可用)**：漂亮的单杀爆头/一梭子、常规双杀、还不错的身法拉枪或有趣下饭失误。
   - **5.5 - 6.4 (C级一般)**：常规对枪击倒补人，可留可不留。
   - **< 5.5 或无明显高光**：空枪无伤害、仅远距离蹭甲、搜物资、拉人、队友收割/队友吃鸡自己混助攻或 0 伤害 → 将 `is_valid_highlight` 设为 `false`。
5. 独立填写 `events`：列出每个**玩家本人**击倒、无先前击倒的直接淘汰，普通单杀也要记录。一个目标先击倒再补掉只记一次。归属不确定填 `uncertain`，明确是队友的击倒/击杀跳过。即使 `highlights` 为空也要输出 `events`。
6. 如果这段较长的团战里包含 2 段以上各自独立的高光（例如先灭一队，间隔后又劝架收一队），可以在 `highlights` 数组里分别拆成两条。"""


def build_fine_user_prompt(clip_duration_sec: float, coarse_hint: str = "") -> str:
    dur_str = _fmt_mmss(clip_duration_sec)
    hint_line = f"初筛提示：{coarse_hint}\n" if coarse_hint else ""
    return (
        f"这是一段高帧率 + 原声的 Apex 英雄候选交火片段，顶部黄色时间码从 00:00.0 到 {dur_str}。\n"
        f"{hint_line}"
        f"请先核对左下角玩家本人 ID 以及交火前后右上角击杀数/伤害值并填写 hud_check（看不清填 -1），"
        f"严禁把队友破甲播报或队友收割误算为玩家操作；再对照顶部黄色时间码精读时间戳，按 'MM:SS.s' 格式输出 "
        f"clip_start、clip_end、peak_moment、events 和 kills，完成武器/传奇识别、客观评分和集锦短标题 hook_caption。"
    )


def compute_coarse_prompt_version(
    system_prompt: str = COARSE_SYSTEM_PROMPT,
    sample_user_prompt: str | None = None,
) -> str:
    payload = [
        system_prompt,
        sample_user_prompt if sample_user_prompt is not None else build_coarse_user_prompt(1.0, 0),
    ]
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    return f"coarse_prompt_v2:{digest}"


def compute_fine_prompt_version(
    system_prompt: str = FINE_SYSTEM_PROMPT,
    sample_user_prompt: str | None = None,
) -> str:
    payload = [
        system_prompt,
        sample_user_prompt if sample_user_prompt is not None else build_fine_user_prompt(1.0, ""),
    ]
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]
    return f"fine_prompt_v2:{digest}"


COARSE_PROMPT_VERSION = compute_coarse_prompt_version()
FINE_PROMPT_VERSION = compute_fine_prompt_version()
