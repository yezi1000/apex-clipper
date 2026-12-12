"""Generates a standalone read-only offline HTML snapshot dashboard (output/index.html).

Positioning vs ``review_server.py`` (``apex-clipper review``):
- ``dashboard.py`` renders a single static HTML snapshot for zero-server offline
  browsing, archiving previews, and copy-paste export commands.
- ``review_server.py`` + ``review.html``/``review.js`` is the primary interactive
  SQLite review desk for curation, attribution confirmation, bad-case annotation,
  and cut-list editing.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .database import HighlightDatabase


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Apex Clipper · 本地高光素材库</title>
<style>
  :root {
    --bg: #0c0e14;
    --card: #151924;
    --card-hover: #1b2130;
    --border: #262e42;
    --accent: #ef4444;
    --accent-soft: rgba(239, 68, 68, 0.16);
    --gold: #f59e0b;
    --cyan: #06b6d4;
    --green: #22c55e;
    --text: #eef2ff;
    --muted: #94a3b8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--text); line-height: 1.5;
  }
  header {
    padding: 24px 32px; border-bottom: 1px solid var(--border);
    background: linear-gradient(135deg, #161019 0%, #0c0e14 60%);
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 16px;
  }
  h1 { margin: 0; font-size: 24px; letter-spacing: 0.5px; }
  h1 span { color: var(--accent); }
  .stats { display: flex; flex-wrap: wrap; gap: 12px; }
  .stat-pill {
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 8px 14px; min-width: 110px;
  }
  .stat-pill .label { font-size: 11px; color: var(--muted); }
  .stat-pill .val { font-size: 18px; font-weight: 700; color: var(--text); }
  .toolbar {
    padding: 16px 32px; display: flex; flex-wrap: wrap; gap: 12px; align-items: center;
    border-bottom: 1px solid var(--border); background: #10131c; position: sticky; top: 0; z-index: 10;
  }
  input, select, button {
    background: var(--card); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 12px; font-size: 13px;
  }
  input:focus, select:focus { outline: none; border-color: var(--accent); }
  button { cursor: pointer; transition: 0.15s; font-weight: 600; }
  button:hover { background: var(--card-hover); border-color: #475569; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.primary:hover { background: #dc2626; }
  .selection-bar {
    margin: 0 32px; margin-top: 14px; padding: 12px 16px; border-radius: 10px;
    background: #171e2e; border: 1px solid #334155; display: none;
    align-items: center; justify-content: space-between; gap: 12px; flex-wrap: wrap;
  }
  .selection-bar.show { display: flex; }
  .cmd-box {
    font-family: Consolas, monospace; font-size: 12px; color: #38bdf8;
    background: #0b0f17; padding: 6px 10px; border-radius: 6px; overflow-x: auto; max-width: 680px;
  }
  main { padding: 24px 32px 60px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(360px, 1fr)); gap: 18px; }
  .card {
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    overflow: hidden; display: flex; flex-direction: column; transition: border-color 0.15s;
  }
  .card.selected { border-color: var(--accent); box-shadow: 0 0 0 1px var(--accent); }
  .media-box { background: #000; position: relative; aspect-ratio: 16 / 9; display: flex; align-items: center; justify-content: center; }
  .media-box video { width: 100%; height: 100%; object-fit: contain; }
  .no-video { color: var(--muted); font-size: 12px; text-align: center; padding: 16px; }
  .tier-badge {
    position: absolute; top: 10px; left: 10px; padding: 3px 9px; border-radius: 6px;
    font-weight: 800; font-size: 12px; letter-spacing: 0.5px;
  }
  .tier-S { background: #dc2626; color: #fff; }
  .tier-A { background: #d97706; color: #fff; }
  .tier-B { background: #0284c7; color: #fff; }
  .tier-C { background: #475569; color: #fff; }
  .body { padding: 14px 16px; display: flex; flex-direction: column; gap: 8px; flex: 1; }
  .top-row { display: flex; justify-content: space-between; align-items: flex-start; gap: 10px; }
  .title { font-size: 15px; font-weight: 700; margin: 0; }
  .meta { font-size: 12px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 8px; }
  .reason { font-size: 13px; color: #cbd5e1; margin: 0; }
  .tags { display: flex; flex-wrap: wrap; gap: 6px; margin-top: auto; padding-top: 6px; }
  .tag { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: #1e293b; color: #cbd5e1; }
  .tag.cat { background: var(--accent-soft); color: #fca5a5; }
  .tag.feat { background: rgba(6, 182, 212, 0.16); color: #67e8f9; }
  .card-footer {
    padding: 10px 16px; border-top: 1px solid var(--border);
    display: flex; justify-content: space-between; align-items: center; font-size: 12px; color: var(--muted);
  }
  .check-label { display: flex; align-items: center; gap: 6px; cursor: pointer; color: var(--text); font-weight: 600; }
</style>
</head>
<body>
<header>
  <div>
    <h1>APEX <span>CLIPPER</span> · 高光素材库</h1>
    <div style="font-size:12px;color:var(--muted);margin-top:4px;">离线只读快照 · 勾选片段可复制导出命令；如需在网页中直接一键导出并实时查看进度，请运行 <code>apex-clipper review</code></div>
  </div>
  <div class="stats" id="stats"></div>
</header>

<div class="toolbar">
  <input id="q" type="text" placeholder="搜索标题 / 武器 / 传奇 / 标签 / 原文件名..." style="min-width:260px;" />
  <select id="category">
    <option value="">全部分类</option>
  </select>
  <select id="tier">
    <option value="">全部评级</option>
    <option value="S">S 级 (9.0+)</option>
    <option value="A">A 级 (8.0-8.9)</option>
    <option value="B">B 级 (6.8-7.9)</option>
    <option value="C">C 级 (&lt;6.8)</option>
  </select>
  <select id="minKnocks">
    <option value="0">击倒数不限</option>
    <option value="2">2 倒以上</option>
    <option value="3">3 倒以上</option>
  </select>
  <label style="font-size:13px;display:flex;align-items:center;gap:5px;cursor:pointer;">
    <input id="wipeOnly" type="checkbox" /> 仅看灭队
  </label>
  <select id="sortBy">
    <option value="score">按评分排序</option>
    <option value="knocks">按击倒数排序</option>
    <option value="time">按对局时间排序</option>
  </select>
  <button onclick="selectVisible()">全选当前</button>
  <button onclick="clearSelected()">清空勾选</button>
</div>

<div class="selection-bar" id="selectionBar">
  <div>已勾选 <strong id="selCount">0</strong> 条高光</div>
  <div class="cmd-box" id="cmdPreview"></div>
  <div style="display:flex;gap:8px;">
    <button class="primary" onclick="copyCmd('jy')">复制导出剪映命令</button>
    <button onclick="copyCmd('mp4')">复制导出 MP4 命令</button>
  </div>
</div>

<main>
  <div class="grid" id="grid"></div>
</main>

<script>
const DATA = __PAYLOAD_JSON__;
const selectedIds = new Set();

function fmtSec(s) {
  const m = Math.floor(s / 60);
  const r = (s % 60).toFixed(1).padStart(4, "0");
  return `${m}:${r}`;
}

function getTier(score) {
  if (score >= 9.0) return "S";
  if (score >= 8.0) return "A";
  if (score >= 6.8) return "B";
  return "C";
}

function renderStats() {
  const st = DATA.stats;
  const items = [
    ["已扫录像", `${st.video_count} 局 (${(st.total_vod_sec / 60).toFixed(0)} min)`],
    ["入库高光", `${st.highlight_count} 条`],
    ["S 级神操作", `${st.s_tier_count} 条`],
    ["灭队次数", `${st.squad_wipes} 次`],
    ["总击倒数", `${st.total_knocks}`],
  ];
  document.getElementById("stats").innerHTML = items.map(([k, v]) =>
    `<div class="stat-pill"><div class="label">${k}</div><div class="val">${v}</div></div>`
  ).join("");

  const cats = [...new Set(DATA.highlights.map(h => h.category))];
  const sel = document.getElementById("category");
  cats.forEach(c => {
    const opt = document.createElement("option");
    opt.value = c; opt.textContent = c;
    sel.appendChild(opt);
  });
}

function getFiltered() {
  const q = document.getElementById("q").value.trim().toLowerCase();
  const cat = document.getElementById("category").value;
  const tier = document.getElementById("tier").value;
  const minK = Number(document.getElementById("minKnocks").value);
  const wipeOnly = document.getElementById("wipeOnly").checked;
  const sortBy = document.getElementById("sortBy").value;

  let list = DATA.highlights.filter(h => {
    if (cat && h.category !== cat) return false;
    if (tier && getTier(h.score) !== tier) return false;
    if (h.knock_count < minK) return false;
    if (wipeOnly && !h.is_squad_wipe) return false;
    if (q) {
      const hay = [h.hook_caption, h.reason, h.legend, h.video_name, ...(h.weapons||[]), ...(h.tags||[])]
        .join(" ").toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });

  if (sortBy === "score") list.sort((a, b) => b.score - a.score || b.knock_count - a.knock_count);
  else if (sortBy === "knocks") list.sort((a, b) => b.knock_count - a.knock_count || b.score - a.score);
  else list.sort((a, b) => a.video_name.localeCompare(b.video_name) || a.start_sec - b.start_sec);

  return list;
}

function updateSelectionBar() {
  const bar = document.getElementById("selectionBar");
  const ids = [...selectedIds];
  if (!ids.length) { bar.classList.remove("show"); return; }
  bar.classList.add("show");
  document.getElementById("selCount").textContent = ids.length;
  document.getElementById("cmdPreview").textContent =
    `apex-clipper export-jy --ids ${ids.join(",")} --bgm path/to/bgm.mp3`;
}

function copyCmd(mode) {
  const ids = [...selectedIds].join(",");
  const cmd = mode === "jy"
    ? `apex-clipper export-jy --ids ${ids} --bgm path/to/bgm.mp3`
    : `apex-clipper export-mp4 --ids ${ids} --bgm path/to/bgm.mp3`;
  navigator.clipboard.writeText(cmd).then(() => alert("已复制命令：\n" + cmd));
}

function toggleSelect(id) {
  if (selectedIds.has(id)) selectedIds.delete(id);
  else selectedIds.add(id);
  renderGrid();
  updateSelectionBar();
}

function selectVisible() {
  getFiltered().forEach(h => selectedIds.add(h.id));
  renderGrid();
  updateSelectionBar();
}

function clearSelected() {
  selectedIds.clear();
  renderGrid();
  updateSelectionBar();
}

function renderGrid() {
  const list = getFiltered();
  const grid = document.getElementById("grid");
  if (!list.length) {
    grid.innerHTML = `<div style="color:var(--muted);padding:40px 0;">没有匹配的高光片段。</div>`;
    return;
  }
  grid.innerHTML = list.map(h => {
    const t = getTier(h.score);
    const checked = selectedIds.has(h.id);
    const mediaHtml = h.preview_src
      ? `<video controls preload="metadata" src="${h.preview_src}"></video>`
      : `<div class="no-video">尚未切出预览短片<br/>运行 <code>apex-clipper archive</code> 后即可在此直接播放</div>`;
    const feats = [];
    if (h.is_squad_wipe) feats.push("灭队");
    if (h.is_clutch) feats.push("残局反杀");
    if (h.is_shield_swap) feats.push("战斗换甲");
    if (h.has_movement_tech) feats.push("身法");
    return `
      <div class="card ${checked ? "selected" : ""}">
        <div class="media-box">
          ${mediaHtml}
          <div class="tier-badge tier-${t}">${t} · ${h.score.toFixed(1)}</div>
        </div>
        <div class="body">
          <div class="top-row">
            <h3 class="title">#${h.id} ${h.hook_caption || h.category}</h3>
          </div>
          <div class="meta">
            <span>🎮 ${h.legend}</span>
            <span>🔫 ${(h.weapons || []).join(" / ") || "未知"}</span>
            <span>💀 ${h.knock_count} 倒</span>
            <span>⏱ ${fmtSec(h.start_sec)} - ${fmtSec(h.end_sec)} (${h.duration_sec.toFixed(1)}s)</span>
          </div>
          <p class="reason">${h.reason}</p>
          <div class="tags">
            <span class="tag cat">${h.category}</span>
            ${feats.map(f => `<span class="tag feat">${f}</span>`).join("")}
            ${(h.tags || []).map(tg => `<span class="tag">${tg}</span>`).join("")}
          </div>
        </div>
        <div class="card-footer">
          <label class="check-label">
            <input type="checkbox" ${checked ? "checked" : ""} onchange="toggleSelect(${h.id})" />
            加入导出清单
          </label>
          <span title="${h.source_video}">${h.video_name}</span>
        </div>
      </div>
    `;
  }).join("");
}

["q", "category", "tier", "minKnocks", "wipeOnly", "sortBy"].forEach(id => {
  document.getElementById(id).addEventListener("input", renderGrid);
  document.getElementById(id).addEventListener("change", renderGrid);
});

renderStats();
renderGrid();
</script>
</body>
</html>
"""


def generate_dashboard(db: HighlightDatabase, output_html_path: str | Path) -> Path:
    """Generate a self-contained static HTML dashboard for browsing & selecting highlights."""
    out = Path(output_html_path).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)

    records = db.query_highlights(sort_by="score")
    items: list[dict] = []
    for rec in records:
        d = rec.model_dump()
        preview_src = ""
        if rec.archive_path:
            ap = Path(rec.archive_path)
            if ap.exists():
                try:
                    rel = os.path.relpath(ap, out.parent)
                    preview_src = rel.replace("\\", "/")
                except ValueError:
                    preview_src = ap.as_uri()
        d["preview_src"] = preview_src
        items.append(d)

    payload = {"stats": db.get_stats(), "highlights": items}
    html = HTML_TEMPLATE.replace("__PAYLOAD_JSON__", json.dumps(payload, ensure_ascii=False))
    out.write_text(html, encoding="utf-8")
    return out
