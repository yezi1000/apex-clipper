"use strict";
const el = (id) => document.getElementById(id),
  player = el("player");

const PAGE_SIZE = 50;
let boot = { videos: [], lists: [], weapons: [], config: null },
  pageData = { items: [], page: 1, page_size: PAGE_SIZE, total: 0, filtered: 0, uncertain: 0, has_more: false },
  visible = [],
  windows = [],
  annotations = [],
  selected = null,
  activeVideo = null,
  projectId = null,
  editing = null,
  editingAnnId = null,
  editingAnnRev = null,
  annDraft = null,
  annDraftSeq = 0,
  assetsReqSeq = 0,
  videoCtxReqSeq = 0,
  offset = 0,
  last = null,
  seekTo = 0,
  autoPlayPending = false,
  busy = false,
  searchTimer = 0;

const names = { kill: "逐杀", scene: "整波", manual: "手动" };
const caseLabels = {
  teammate_kill: "队友击倒",
  missed_player_kill: "漏检·玩家击倒",
  missed_player_elim: "漏检·玩家淘汰",
  false_positive: "非击杀误报",
  rule_over_rejected: "规则误删",
  wrong_weapon: "武器错误",
  wrong_timing: "时间偏差",
  confirm_correct: "确认正确",
  other: "其他纠正",
};

function scoreTier(s) {
  if (s >= 9.0) return "S";
  if (s >= 8.0) return "A";
  if (s >= 6.8) return "B";
  return "C";
}
function scoreBadge(score) {
  const n = Number(score || 0);
  if (!(n > 0)) return null;
  const tier = scoreTier(n);
  const b = node("span", tier + " " + n.toFixed(1));
  b.className = "score score-" + tier;
  return b;
}
function recordMeta(r, asset = null) {
  if (!r) return "";
  const parts = [];
  if (Number(r.score || 0) > 0)
    parts.push(scoreTier(r.score) + " 级 · " + Number(r.score).toFixed(1) + " 分");
  if (r.category) parts.push(r.category);
  if (r.legend && r.legend !== "未知") parts.push(r.legend);
  if (r.weapons?.length) parts.push(r.weapons.join(" / "));
  if (r.knock_count) parts.push(r.knock_count + " 倒" + (r.is_squad_wipe ? " ★灭队" : ""));
  if (asset?.conflict) parts.push("⚠ 归属冲突");
  if (asset?.rule_reason) parts.push(asset.rule_reason);
  if (asset?.before_frame_sec != null && asset?.after_frame_sec != null)
    parts.push("核验帧 " + sec(asset.before_frame_sec) + "s / " + sec(asset.after_frame_sec) + "s");
  if (r.reason) parts.push(r.reason);
  return parts.join(" · ");
}
function msg(s) {
  el("note").textContent = s;
}
function node(tag, text) {
  const n = document.createElement(tag);
  n.textContent = text;
  return n;
}
function btn(text, run, cls = "") {
  const b = node("button", text);
  if (cls) b.className = cls;
  b.onclick = () => safe(run);
  return b;
}
async function safe(fn) {
  try {
    await fn();
  } catch (e) {
    msg(e.message);
  }
}
function options(sel, pairs, value) {
  sel.replaceChildren(...pairs.map(([v, s]) => new Option(s, v)));
  if (pairs.some(([v]) => String(v) === String(value))) sel.value = value;
}
function proj() {
  return boot.lists.find((p) => p.id === projectId);
}
function current() {
  return visible.find((a) => a.key === selected) || null;
}
function videoById(id) {
  return boot.videos.find((v) => v.id === Number(id));
}
function videoName(id) {
  return videoById(id)?.file_name || "原片不可用";
}
function sec(v) {
  return Number(v).toFixed(2);
}
function bounds() {
  return Object.fromEntries(
    ["start", "peak", "end"].map((k) => [k, Number(el(k).value)]),
  );
}

async function apiGet(path) {
  const r = await fetch(path);
  const data = await r.json();
  if (!r.ok) throw Error(data.error || "请求失败");
  return data;
}
async function apiPost(op, payload) {
  if (busy) throw Error("正在保存");
  busy = true;
  try {
    const r = await fetch("/api/" + op, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await r.json();
    if (!r.ok) throw Error(data.error || "保存失败");
    return data;
  } finally {
    busy = false;
  }
}

async function loadBootstrap() {
  boot = await apiGet("/api/bootstrap");
  const sourceVal = el("source").value || "all";
  options(
    el("source"),
    [["all", "所有录像"], ...boot.videos.map((v) => [v.id, v.file_name])],
    sourceVal,
  );
  const wepVal = el("weapon").value || "";
  options(
    el("weapon"),
    [["", "全部武器"], ...boot.weapons.map((w) => [w, w])],
    wepVal,
  );
  if (!proj()) projectId = boot.lists[0]?.id ?? null;
  renderProjectsSelect();
  renderCutList();
}

function renderProjectsSelect() {
  options(
    el("project"),
    boot.lists.map((p) => [p.id, p.name]),
    projectId ?? "",
  );
}

async function loadAssets(page = 1, { autoSelect = false } = {}) {
  const reqId = ++assetsReqSeq;
  const params = new URLSearchParams({
    video_id: el("source").value || "all",
    filter: el("filter").value || "all",
    kind: el("kind").value || "",
    weapon: el("weapon").value || "",
    sort: el("sort").value || "time",
    q: el("search").value || "",
    page: String(page),
    page_size: String(PAGE_SIZE),
  });
  const data = await apiGet("/api/assets?" + params.toString());
  if (reqId !== assetsReqSeq) return;
  pageData = data;
  visible = pageData.items;
  renderQueue();
  if (autoSelect) {
    if (visible.length) {
      await select(visible[0], false);
    } else {
      selected = null;
      editing = null;
      if (el("source").value !== "all") {
        await openFullVideoBrowse(Number(el("source").value));
      } else {
        renderButtons();
      }
    }
  } else if (selected && !visible.some((a) => a.key === selected)) {
    selected = null;
    if (annDraft && annDraft.assetKey) closeAnnotatePanel();
    renderButtons();
  }
}

async function loadVideoContext(videoId) {
  const reqId = ++videoCtxReqSeq;
  windows = [];
  annotations = [];
  renderWindows();
  renderAnnotations();
  renderVodTimeline();
  if (!videoId) return;
  const [winRes, annRes] = await Promise.all([
    apiGet("/api/windows?video_id=" + videoId),
    apiGet("/api/annotations?video_id=" + videoId),
  ]);
  if (reqId !== videoCtxReqSeq) return;
  windows = winRes.windows || [];
  annotations = annRes.annotations || [];
  renderWindows();
  renderAnnotations();
  renderVodTimeline();
}

async function syncVideoContext(videoId, prevVideo) {
  if (prevVideo !== videoId) {
    await loadVideoContext(videoId);
  } else {
    renderVodTimeline();
  }
}

async function openFullVideoBrowse(videoId) {
  const v = videoById(videoId);
  if (!v) return;
  if (annDraft) closeAnnotatePanel();
  selected = null;
  editing = null;
  el("loopBounds").checked = false;
  focusRecord(
    {
      start_sec: 0,
      peak_moment_sec: 0,
      end_sec: Math.max(0.5, v.duration_sec),
    },
    videoId,
    v.file_name + " · 全片浏览（可随时点「标注此处」补标漏检）",
    false,
  );
  await loadVideoContext(videoId);
  renderQueue();
  renderButtons();
}

function view(id, t, compat = false, autoplay = false) {
  if (!id) return;
  const file = "/media/" + id;
  autoPlayPending = Boolean(autoplay);
  if (compat) {
    offset = Math.floor(Math.max(0, t));
    seekTo = t - offset;
    player.src = "/preview/" + id + "?start=" + offset;
  } else if (
    activeVideo !== id ||
    !player.getAttribute("src") ||
    player.getAttribute("src") !== file
  ) {
    offset = 0;
    seekTo = t;
    player.src = file;
  } else if (player.readyState) {
    player.currentTime = t;
    updatePlayhead();
    if (autoPlayPending) {
      autoPlayPending = false;
      player.play().catch(() => {});
    }
  } else seekTo = t;
  activeVideo = id;
}

player.onloadedmetadata = () => {
  player.currentTime = Math.min(seekTo, player.duration || seekTo);
  updatePlayhead();
  if (autoPlayPending) {
    autoPlayPending = false;
    player.play().catch(() => {});
  }
};
player.onerror = () => msg("浏览器无法播放原片，可切换到兼容预览");

let playheadEl = null,
  progressEl = null,
  vodPlayheadEl = null,
  rafId = 0,
  regionStart = 0,
  regionEnd = 1;

function updatePlayhead() {
  const t = (player.currentTime || 0) + offset;
  el("clock").textContent = sec(t) + " 秒 · 原片时间";
  const v = videoById(activeVideo);
  if (vodPlayheadEl && v && v.duration_sec > 0) {
    const pct = Math.max(0, Math.min(100, (100 * t) / v.duration_sec));
    vodPlayheadEl.style.left = pct + "%";
  }
  if (!playheadEl) return;
  const span = Math.max(0.001, regionEnd - regionStart);
  const rawPct = (100 * (t - regionStart)) / span;
  const clamped = Math.max(0, Math.min(100, rawPct));
  playheadEl.style.left = clamped + "%";
  playheadEl.classList.toggle("out", rawPct < 0 || rawPct > 100);
  if (progressEl) {
    const startPct = Math.max(
      0,
      Math.min(100, (100 * (bounds().start - regionStart)) / span),
    );
    const left = Math.min(startPct, clamped);
    progressEl.style.left = left + "%";
    progressEl.style.width = Math.max(0, clamped - left) + "%";
  }
}
function tickPlayhead() {
  updatePlayhead();
  if (!player.paused && !player.ended) {
    const t = (player.currentTime || 0) + offset;
    if (el("loopBounds").checked && t >= Number(el("end").value)) {
      player.pause();
      rafId = 0;
      return;
    }
    rafId = requestAnimationFrame(tickPlayhead);
  } else {
    rafId = 0;
  }
}
player.onplay = () => {
  if (!rafId) rafId = requestAnimationFrame(tickPlayhead);
};
player.onpause = () => {
  if (rafId) {
    cancelAnimationFrame(rafId);
    rafId = 0;
  }
  updatePlayhead();
};
player.onseeked = updatePlayhead;
player.ontimeupdate = () => {
  updatePlayhead();
  const t = player.currentTime + offset;
  if (
    !player.paused &&
    el("loopBounds").checked &&
    t >= Number(el("end").value)
  )
    player.pause();
};

function annPinClass(ann) {
  if (ann.is_missed) return "missed";
  if (ann.case_type === "confirm_correct") return "confirm";
  if (ann.case_type === "teammate_kill" || ann.case_type === "false_positive")
    return "teammate";
  return "other";
}

function renderVodTimeline() {
  const bar = el("vodTimeline");
  bar.replaceChildren();
  const v = videoById(activeVideo);
  if (!v || !(v.duration_sec > 0)) {
    vodPlayheadEl = null;
    return;
  }
  const dur = v.duration_sec;
  for (const w of windows) {
    const seg = node("div", "");
    seg.className = "vod-win";
    seg.style.left = (100 * w.start) / dur + "%";
    seg.style.width = Math.max(0.4, (100 * (w.end - w.start)) / dur) + "%";
    bar.append(seg);
  }
  for (const ann of annotations) {
    const pin = node("button", "");
    pin.className =
      "vod-pin " + annPinClass(ann) + (editingAnnId === ann.id ? " active" : "");
    pin.style.left = (100 * ann.peak_sec) / dur + "%";
    pin.title =
      sec(ann.peak_sec) +
      "s · " +
      (caseLabels[ann.case_type] || ann.case_type) +
      (ann.note ? " · " + ann.note : "");
    pin.onclick = (e) => {
      e.stopPropagation();
      jumpToAnnotation(ann);
    };
    bar.append(pin);
  }
  vodPlayheadEl = node("div", "");
  vodPlayheadEl.className = "vod-playhead";
  bar.append(vodPlayheadEl);
  updatePlayhead();
}

el("vodTimeline").onclick = (e) => {
  const v = videoById(activeVideo);
  if (!v || !(v.duration_sec > 0)) return;
  const box = el("vodTimeline").getBoundingClientRect();
  const t = Math.max(
    0,
    Math.min(v.duration_sec, (v.duration_sec * (e.clientX - box.left)) / box.width),
  );
  el("loopBounds").checked = false;
  view(activeVideo, t, player.src.includes("/preview/"), false);
};

function timeline() {
  const bar = el("timeline");
  bar.replaceChildren();
  const b = bounds();
  regionStart = Math.max(0, b.start - 2);
  regionEnd = Math.max(regionStart + 0.5, b.end + 2);
  const span = regionEnd - regionStart;
  const range = node("div", "");
  range.className = "tl-range";
  const sPct = Math.max(0, Math.min(100, (100 * (b.start - regionStart)) / span));
  const ePct = Math.max(sPct, Math.min(100, (100 * (b.end - regionStart)) / span));
  range.style.left = sPct + "%";
  range.style.width = ePct - sPct + "%";
  progressEl = node("div", "");
  progressEl.className = "tl-progress";
  playheadEl = node("div", "");
  playheadEl.className = "playhead";
  bar.append(range, progressEl);
  for (const [k, t] of [
    ["入", b.start],
    ["爆", b.peak],
    ["出", b.end],
  ]) {
    const mark = node("span", k);
    mark.className = "mark";
    mark.style.left = (100 * (t - regionStart)) / span + "%";
    bar.append(mark);
  }
  bar.append(playheadEl);
  updatePlayhead();
}

el("timeline").onclick = (e) => {
  if (!activeVideo) return;
  const box = el("timeline").getBoundingClientRect();
  const t =
    regionStart +
    ((regionEnd - regionStart) * (e.clientX - box.left)) / box.width;
  view(activeVideo, t, player.src.includes("/preview/"));
};

function focusRecord(record, id, title, autoplay = false, asset = null) {
  player.pause();
  el("title").textContent = title;
  el("meta").textContent = recordMeta(record, asset);
  for (const [k, f] of [
    ["start", "start_sec"],
    ["peak", "peak_moment_sec"],
    ["end", "end_sec"],
  ])
    el(k).value = sec(record[f]);
  timeline();
  view(id, record.start_sec, false, autoplay);
}

async function select(m, autoplay = true) {
  if (!m) return;
  if (annDraft && (annDraft.videoId !== m.video_id || annDraft.assetKey !== m.key)) {
    closeAnnotatePanel();
  }
  const prevVideo = activeVideo;
  editing = null;
  selected = m.key;
  el("loopBounds").checked = true;
  focusRecord(
    m.record,
    m.video_id,
    m.record.hook_caption || m.record.category,
    autoplay,
    m,
  );
  msg("");
  renderQueue();
  renderButtons();
  await syncVideoContext(m.video_id, prevVideo);
}

function renderQueue() {
  el("counts").textContent =
    "匹配 " +
    pageData.filtered +
    " / " +
    pageData.total +
    " 条 · 待确认 " +
    pageData.uncertain;
  const totalPages = Math.max(1, Math.ceil(pageData.filtered / pageData.page_size));
  el("pageInfo").textContent = "第 " + pageData.page + " / " + totalPages + " 页";
  el("prevPage").disabled = pageData.page <= 1;
  el("nextPage").disabled = !pageData.has_more;

  el("queue").replaceChildren(
    ...visible.map((m) => {
      const b = btn("", () => select(m, true));
      b.className = "card";
      b.setAttribute("aria-current", !editing && selected === m.key);
      const head = node("div", "");
      head.className = "card-head";
      head.append(node("span", m.record.hook_caption || m.record.category));
      const badge = scoreBadge(m.record.score);
      if (badge) head.append(badge);
      b.append(
        head,
        node(
          "small",
          names[m.kind] +
            " · " +
            videoName(m.video_id) +
            " · " +
            sec(m.record.start_sec) +
            "-" +
            sec(m.record.end_sec) +
            "s" +
            (m.status === "star" ? " ★" : "") +
            (m.status === "seen" ? " · 已看" : "") +
            (m.uncertain ? " · 待确认" : "") +
            (m.conflict ? " ⚠冲突" : ""),
        ),
      );
      return b;
    }),
  );
  if (!visible.length) {
    el("queue").append(
      node(
        "small",
        boot.videos.length
          ? "此筛选没有素材。可选择具体录像全片浏览，并点击「标注此处」补标漏检或手动补片。"
          : "先扫描录像，或用 review 加原片路径开始手工选片。",
      ),
    );
  }
}

function renderWindows() {
  el("windows").replaceChildren(
    ...windows.map((w) =>
      btn(
        "#" +
          w.id +
          " " +
          (w.pending ? "待精析" : "已精析") +
          " · " +
          sec(w.start) +
          "-" +
          sec(w.end) +
          "s · " +
          w.hint,
        async () => {
          if (annDraft) closeAnnotatePanel();
          const prevVideo = activeVideo;
          selected = null;
          editing = null;
          el("loopBounds").checked = true;
          focusRecord(
            {
              start_sec: w.start,
              end_sec: w.end,
              peak_moment_sec: (w.start + w.end) / 2,
            },
            w.video_id,
            "区间 #" + w.id,
            true,
          );
          renderQueue();
          renderButtons();
          await syncVideoContext(w.video_id, prevVideo);
        },
      ),
    ),
  );
}

function renderCutList() {
  const p = proj();
  el("items").replaceChildren(
    ...(p?.items || []).map((it, i) => {
      const d = node("div", "");
      const t = btn(
        i + 1 + ". " + (it.record.hook_caption || it.record.category),
        async () => {
          if (annDraft) closeAnnotatePanel();
          const prevVideo = activeVideo;
          editing = { index: i, revision: p.revision };
          selected = null;
          el("loopBounds").checked = true;
          focusRecord(
            it.record,
            it.video_id,
            "剪辑单 · " + it.record.hook_caption,
            true,
          );
          renderQueue();
          renderButtons();
          await syncVideoContext(it.video_id, prevVideo);
        },
      );
      const itemScore =
        Number(it.record.score || 0) > 0
          ? scoreTier(it.record.score) + " " + Number(it.record.score).toFixed(1) + " · "
          : "";
      d.append(
        t,
        node(
          "small",
          itemScore +
            videoName(it.video_id) +
            " · " +
            sec(it.record.duration_sec) +
            "s",
        ),
      );
      const action = async (op, extra) => {
        const res = await apiPost(op, {
          list_id: p.id,
          revision: p.revision,
          index: i,
          ...extra,
        });
        updateLocalCutList(res.list);
        editing = null;
        renderCutList();
        renderButtons();
      };
      if (i) d.append(btn("↑", () => action("move", { to: i - 1 })));
      if (i < p.items.length - 1)
        d.append(btn("↓", () => action("move", { to: i + 1 })));
      d.append(btn("移出", () => action("remove", {})));
      return d;
    }),
  );
  el("export").replaceChildren();
  if (p?.items.length) {
    for (const cmd of ["export-jy", "export-mp4"]) {
      const config = boot.config
        ? " --config '" + boot.config.replaceAll("'", "''") + "'"
        : "";
      const line = "apex-clipper " + cmd + " --cut-list " + p.id + config;
      el("export").append(
        btn(
          "复制 " + (cmd === "export-jy" ? "剪映" : "MP4") + " 导出命令",
          async () => {
            await navigator.clipboard.writeText(line);
            msg(line);
          },
        ),
        node("code", line),
      );
    }
  }
}

function updateLocalCutList(updatedList) {
  if (!updatedList) return;
  const idx = boot.lists.findIndex((p) => p.id === updatedList.id);
  if (idx >= 0) boot.lists[idx] = updatedList;
  else boot.lists.push(updatedList);
  projectId = updatedList.id;
  renderProjectsSelect();
}

function renderButtons() {
  const m = current(),
    p = proj();
  el("relink").replaceChildren();
  if (m?.needs_match) {
    const targets = visible.filter(
      (t) =>
        t.video_id === m.video_id &&
        t.kind === m.kind &&
        t.key !== selected &&
        !t.needs_match,
    );
    if (targets.length) {
      const choices = node("select", "");
      options(
        choices,
        targets.map((t) => [
          t.key,
          sec(t.record.peak_moment_sec) + "s " + t.record.hook_caption,
        ]),
        targets[0].key,
      );
      el("relink").append(
        choices,
        btn("关联重扫结果", async () => {
          const res = await apiPost("relink", {
            key: selected,
            target: choices.value,
          });
          await loadAssets(pageData.page);
          const found = visible.find((x) => x.key === res.value);
          if (found) await select(found, false);
        }),
      );
    }
  }
  for (const k of ["star", "next", "reject", "confirm", "add"])
    el(k).disabled = !m || (k === "add" && !p);
  el("save").disabled = !m && !editing;
  el("undo").disabled = !last;
  el("annotateBtn").disabled = !activeVideo;
  el("confirm").hidden = !m?.uncertain || m?.needs_match;
  el("star").textContent =
    m?.status === "star" ? "取消收藏 K" : "收藏 ★ K";
}

// ---------- In-player Annotation Panel (TODO #4) ----------

function inferCandidateModelSpec(m) {
  if (!m) return { multi: false, attr: "player", eventType: "knock", weapon: "", peakSec: null };
  const attr = m.uncertain ? "uncertain" : "player";
  if (m.kind === "kill") {
    const evType =
      m.event_type === "elimination" || m.event_type === "knock"
        ? m.event_type
        : m.record?.knock_count > 0
          ? "knock"
          : "elimination";
    return {
      multi: false,
      attr,
      eventType: evType,
      weapon: m.record?.weapons?.[0] || "",
      peakSec: m.record?.peak_moment_sec ?? null,
    };
  }
  const kills = (m.record?.kills || []).filter(
    (k) => k.event_type === "knock" || k.event_type === "elimination",
  );
  if (kills.length === 1) {
    return {
      multi: false,
      attr,
      eventType: kills[0].event_type,
      weapon: kills[0].weapon || m.record?.weapons?.[0] || "",
      peakSec: kills[0].time_sec ?? m.record?.peak_moment_sec ?? null,
    };
  }
  if (kills.length > 1) {
    return {
      multi: true,
      attr,
      events: kills,
      eventType: kills[0].event_type,
      weapon: kills[0].weapon || m.record?.weapons?.[0] || "",
      peakSec: kills[0].time_sec ?? m.record?.peak_moment_sec ?? null,
    };
  }
  return {
    multi: false,
    attr,
    eventType: m.record?.knock_count > 0 ? "knock" : "none",
    weapon: m.record?.weapons?.[0] || "",
    peakSec: m.record?.peak_moment_sec ?? null,
  };
}

function makeAnnDraft(videoId, assetKey = "", isMissed = false) {
  return {
    token: ++annDraftSeq,
    videoId,
    assetKey: assetKey || "",
    isMissed: Boolean(isMissed),
  };
}

function reconcileAnnotationSaveResponse(state, submitted, savedAnn) {
  const sameVideo = savedAnn && Number(savedAnn.video_id) === Number(state.activeVideo);
  if (sameVideo) {
    const idx = state.annotations.findIndex((a) => a.id === savedAnn.id);
    if (idx >= 0) state.annotations[idx] = savedAnn;
    else state.annotations.push(savedAnn);
    state.annotations.sort((a, b) => a.peak_sec - b.peak_sec || a.id - b.id);
  }
  const sameDraft = Boolean(
    state.annDraft &&
      submitted.draftToken != null &&
      state.annDraft.token === submitted.draftToken,
  );
  if (sameDraft && savedAnn) {
    state.editingAnnId = savedAnn.id;
    state.annDraft = {
      token: submitted.draftToken,
      videoId: savedAnn.video_id,
      assetKey: savedAnn.asset_key || "",
      isMissed: Boolean(savedAnn.is_missed),
    };
  }
  return { sameDraft, sameVideo };
}

function closeAnnotatePanel() {
  el("annotatePanel").hidden = true;
  editingAnnId = null;
  editingAnnRev = null;
  annDraft = null;
  renderVodTimeline();
  renderAnnotations();
}

function buildAnnotationPayload(draft, form, currentTimeSec, forceMissed = null) {
  const videoId = draft?.videoId ?? null;
  if (!videoId) throw Error("请先选择录像");
  const caseType = String(form.caseType || "");
  const draftAssetKey = draft?.assetKey || "";
  const isMissed =
    forceMissed !== null
      ? Boolean(forceMissed)
      : caseType.startsWith("missed_") || !draftAssetKey;
  return {
    video_id: videoId,
    asset_key: isMissed ? "" : draftAssetKey,
    source_time: Number(currentTimeSec || 0),
    start: Number(form.start),
    peak: Number(form.peak),
    end: Number(form.end),
    case_type: caseType,
    is_missed: isMissed,
    expected_attribution: String(form.attr || ""),
    expected_event_type: String(form.eventType || ""),
    expected_weapon: String(form.weapon || "").trim(),
    note: String(form.note || "").trim(),
  };
}

function openAnnotatePanel(existingAnn = null) {
  if (!activeVideo) throw Error("请先选择录像");
  player.pause();
  const v = videoById(activeVideo);
  const dur = v?.duration_sec || 3600;
  const nowT = Math.max(0, Math.min(dur, (player.currentTime || 0) + offset));
  const m = current();

  el("annotatePanel").hidden = false;
  el("annQuick").replaceChildren();

  if (existingAnn) {
    editingAnnId = existingAnn.id;
    editingAnnRev = existingAnn.revision ?? null;
    annDraft = makeAnnDraft(
      existingAnn.video_id || activeVideo,
      existingAnn.asset_key || "",
      Boolean(existingAnn.is_missed),
    );
    el("annTitle").textContent =
      "编辑标注 #" + existingAnn.id + "（第 " + existingAnn.revision + " 版）";
    el("annContext").textContent =
      "原片时间 " +
      sec(existingAnn.peak_sec) +
      "s" +
      (existingAnn.is_missed
        ? " · 漏检补标"
        : " · 模型原判: " +
          (existingAnn.model_judgment?.hook_caption ||
            existingAnn.model_judgment?.attribution ||
            "已有候选"));
    el("annCaseType").value = existingAnn.case_type;
    el("annAttr").value = existingAnn.expected_attribution || "player";
    el("annEvent").value = existingAnn.expected_event_type || "knock";
    el("annWeapon").value = existingAnn.expected_weapon || "";
    el("annStart").value = sec(existingAnn.start_sec);
    el("annPeak").value = sec(existingAnn.peak_sec);
    el("annEnd").value = sec(existingAnn.end_sec);
    el("annNote").value = existingAnn.note || "";
    el("annUndo").hidden = false;
  } else {
    editingAnnId = null;
    editingAnnRev = null;
    const onCandidate = Boolean(m && m.video_id === activeVideo);
    annDraft = makeAnnDraft(activeVideo, onCandidate ? m.key : "", !onCandidate);
    el("annTitle").textContent = onCandidate
      ? "标注此处 · 纠错当前候选"
      : "标注此处 · 补标漏检";
    el("annContext").textContent = onCandidate
      ? "模型判断：" +
        (m.record.hook_caption || m.record.category) +
        " · 归属=" +
        (m.uncertain ? "待确认" : "玩家") +
        (m.record.weapons?.length ? " · 武器=" + m.record.weapons.join("/") : "") +
        (m.rule_reason ? " · " + m.rule_reason : "")
      : "当前暂停于原片 " + sec(nowT) + "s（整局任意位置均可直接标注漏检）";

    const spec = onCandidate ? inferCandidateModelSpec(m) : null;
    const peakDef = onCandidate
      ? (!spec.multi && spec.peakSec != null ? spec.peakSec : m.record.peak_moment_sec)
      : nowT;
    const startDef = onCandidate
      ? Math.min(m.record.start_sec, peakDef)
      : Math.max(0, nowT - 3.5);
    const endDef = onCandidate
      ? Math.max(m.record.end_sec, peakDef)
      : Math.min(dur, nowT + 2.0);
    el("annStart").value = sec(startDef);
    el("annPeak").value = sec(peakDef);
    el("annEnd").value = sec(endDef);
    el("annWeapon").value = onCandidate ? spec.weapon || m.record.weapons?.[0] || "" : "";
    el("annNote").value = "";
    el("annUndo").hidden = true;

    if (onCandidate) {
      const inheritedEv =
        spec.eventType === "elimination" || spec.eventType === "knock"
          ? spec.eventType
          : "knock";
      el("annCaseType").value = "teammate_kill";
      el("annAttr").value = "teammate";
      el("annEvent").value = inheritedEv;
      el("annQuick").append(
        btn(
          "这次是队友击倒",
          () => quickSaveAnnotation("teammate_kill", "teammate", inheritedEv, false),
          "accent",
        ),
        btn("非击杀误报", () =>
          quickSaveAnnotation("false_positive", "none", "none", false),
        ),
        btn("规则误删(应归玩家)", () =>
          quickSaveAnnotation("rule_over_rejected", "player", inheritedEv, false),
        ),
        btn("确认模型正确", async () => {
          const applyPeakWithSafeBounds = (peakVal) => {
            if (peakVal == null || !Number.isFinite(Number(peakVal))) return;
            const p = Math.max(0, Math.min(dur, Number(peakVal)));
            el("annPeak").value = sec(p);
            if (Number(el("annStart").value) > p)
              el("annStart").value = sec(Math.max(0, p - 3.5));
            if (Number(el("annEnd").value) < p)
              el("annEnd").value = sec(Math.min(dur, p + 2.0));
          };
          if (spec.multi) {
            el("annCaseType").value = "confirm_correct";
            el("annAttr").value = spec.attr;
            el("annEvent").value = spec.eventType;
            if (spec.weapon) el("annWeapon").value = spec.weapon;
            const picker = node("select", "");
            options(
              picker,
              spec.events.map((ev, idx) => [
                String(idx),
                sec(ev.time_sec) +
                  "s · " +
                  (ev.event_type === "elimination" ? "直接淘汰" : "击倒") +
                  (ev.weapon ? " · " + ev.weapon : ""),
              ]),
              "0",
            );
            const applyPicked = () => {
              const chosen = spec.events[Number(picker.value)];
              if (!chosen) return;
              el("annEvent").value = chosen.event_type;
              applyPeakWithSafeBounds(chosen.time_sec);
              if (chosen.weapon) el("annWeapon").value = chosen.weapon;
            };
            picker.onchange = applyPicked;
            applyPicked();
            el("annQuick").replaceChildren(
              node("small", "该候选含多个事件，请先选择要确认的事件再点「保存标注」："),
              picker,
            );
            msg("该候选包含多个事件，请在面板中选择目标事件后点击「保存标注」");
            return;
          }
          applyPeakWithSafeBounds(spec.peakSec);
          if (spec.weapon) el("annWeapon").value = spec.weapon;
          await quickSaveAnnotation(
            "confirm_correct",
            spec.attr,
            spec.eventType,
            false,
          );
        }),
        btn("在此处标漏检·玩家击倒", () => {
          annDraft = makeAnnDraft(annDraft?.videoId ?? activeVideo, "", true);
          el("annCaseType").value = "missed_player_kill";
          el("annAttr").value = "player";
          el("annEvent").value = "knock";
          el("annStart").value = sec(Math.max(0, nowT - 3.5));
          el("annPeak").value = sec(nowT);
          el("annEnd").value = sec(Math.min(dur, nowT + 2.0));
        }),
      );
    } else {
      el("annCaseType").value = "missed_player_kill";
      el("annAttr").value = "player";
      el("annEvent").value = "knock";
      el("annQuick").append(
        btn(
          "漏检 → 玩家击倒",
          () => quickSaveAnnotation("missed_player_kill", "player", "knock", true),
          "primary",
        ),
        btn("漏检 → 玩家淘汰", () =>
          quickSaveAnnotation("missed_player_elim", "player", "elimination", true),
        ),
      );
    }
  }
  renderVodTimeline();
  renderAnnotations();
}

async function quickSaveAnnotation(caseType, attr, evType, isMissed) {
  el("annCaseType").value = caseType;
  el("annAttr").value = attr;
  el("annEvent").value = evType;
  await saveAnnotation(isMissed);
}

async function saveAnnotation(forceMissed = null) {
  const boundDraft = annDraft || makeAnnDraft(activeVideo, "", true);
  const submitted = {
    draftToken: boundDraft.token,
    editingAnnId,
    editingAnnRev,
  };
  const payload = buildAnnotationPayload(
    boundDraft,
    {
      caseType: el("annCaseType").value,
      attr: el("annAttr").value,
      eventType: el("annEvent").value,
      weapon: el("annWeapon").value,
      start: el("annStart").value,
      peak: el("annPeak").value,
      end: el("annEnd").value,
      note: el("annNote").value,
    },
    (player.currentTime || 0) + offset,
    forceMissed,
  );
  const isRevise = submitted.editingAnnId != null;
  const reviseBody = { id: submitted.editingAnnId, ...payload };
  if (submitted.editingAnnRev != null) reviseBody.expected_revision = submitted.editingAnnRev;
  const res = isRevise
    ? await apiPost("annotate-revise", reviseBody)
    : await apiPost("annotate", payload);

  const state = { activeVideo, annotations, editingAnnId, annDraft };
  const { sameDraft } = reconcileAnnotationSaveResponse(state, submitted, res.annotation);
  editingAnnId = state.editingAnnId;
  annDraft = state.annDraft;

  if (sameDraft) {
    editingAnnRev = res.annotation?.revision ?? editingAnnRev;
    el("annUndo").hidden = false;
    msg(
      isRevise
        ? "已修订标注 #" + res.annotation.id
        : "已保存标注 #" + res.annotation.id + "，可继续播放或点击时间轴标记回看",
    );
  } else {
    msg("标注 #" + res.annotation.id + " 已在后台保存");
  }
  renderVodTimeline();
  renderAnnotations();
}

function jumpToAnnotation(ann) {
  el("loopBounds").checked = false;
  view(ann.video_id || activeVideo, ann.peak_sec, false, false);
  openAnnotatePanel(ann);
}

function renderAnnotations() {
  el("annCount").textContent = String(annotations.length);
  if (!annotations.length) {
    el("annList").replaceChildren(
      node("small", "本局暂无标注。暂停在任意位置点击「标注此处 M」即可记录纠错或漏检。"),
    );
    return;
  }
  el("annList").replaceChildren(
    ...annotations.map((ann) => {
      const box = node("div", "");
      box.className = "ann-card" + (editingAnnId === ann.id ? " selected" : "");
      const title =
        sec(ann.peak_sec) +
        "s · " +
        (caseLabels[ann.case_type] || ann.case_type) +
        (ann.expected_weapon ? " · " + ann.expected_weapon : "");
      box.append(
        btn(title, () => jumpToAnnotation(ann)),
        node(
          "small",
          "期望: " +
            ann.expected_attribution +
            (ann.expected_event_type ? "/" + ann.expected_event_type : "") +
            " · 区间 " +
            sec(ann.start_sec) +
            "-" +
            sec(ann.end_sec) +
            "s" +
            (ann.note ? " · " + ann.note : ""),
        ),
      );
      return box;
    }),
  );
}

// ---------- Controls & Incremental Asset Updates ----------

for (const [id, label, key] of [
  ["start", "入点", "I"],
  ["peak", "爆点", "P"],
  ["end", "出点", "O"],
]) {
  const input = node("input", "");
  input.type = "number";
  input.id = id;
  input.step = ".01";
  input.value = id === "end" ? 5 : 0;
  input.oninput = timeline;
  const l = node("label", label + " ");
  l.append(input);
  el("cuts").append(
    l,
    btn("取当前帧 " + key, () => {
      input.value = sec(player.currentTime + offset);
      timeline();
    }),
  );
}
function click(id, fn) {
  el(id).onclick = () => safe(fn);
}

for (const id of ["filter", "kind", "weapon", "sort"]) {
  el(id).onchange = () => safe(() => loadAssets(1, { autoSelect: true }));
}
el("search").oninput = () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(
    () => safe(() => loadAssets(1, { autoSelect: true })),
    180,
  );
};
el("source").onchange = () =>
  safe(async () => {
    selected = null;
    editing = null;
    closeAnnotatePanel();
    await loadAssets(1, { autoSelect: true });
  });
el("project").onchange = () => {
  projectId = Number(el("project").value);
  editing = null;
  renderCutList();
  renderButtons();
};
click("prevPage", () => loadAssets(Math.max(1, pageData.page - 1), { autoSelect: true }));
click("nextPage", () => loadAssets(pageData.page + 1, { autoSelect: true }));

for (const [id, top] of [
  ["create", false],
  ["top", true],
])
  click(id, async () => {
    const res = await apiPost("list", { name: el("name").value, top });
    el("name").value = "";
    updateLocalCutList(res.list);
    renderCutList();
    renderButtons();
  });

click("replay", () => {
  view(
    activeVideo,
    bounds().start,
    offset !== 0 || player.src.includes("/preview/"),
    true,
  );
});
click("replayPeak", () => {
  view(
    activeVideo,
    Math.max(bounds().start, bounds().peak - 3),
    offset !== 0 || player.src.includes("/preview/"),
    true,
  );
});
click("compat", () => view(activeVideo, bounds().start, true, true));

function applySingleAssetUpdate(updatedAsset) {
  if (!updatedAsset) return;
  const idx = visible.findIndex((a) => a.key === updatedAsset.key);
  if (idx >= 0) visible[idx] = updatedAsset;
  renderQueue();
  renderButtons();
}

click("save", async () => {
  if (editing) {
    const res = await apiPost("trim", {
      list_id: projectId,
      index: editing.index,
      revision: editing.revision,
      ...bounds(),
    });
    updateLocalCutList(res.list);
    editing.revision = res.list.revision;
    renderCutList();
  } else {
    const res = await apiPost("edit", { key: selected, ...bounds() });
    applySingleAssetUpdate(res.asset);
  }
  msg("已保存切点");
});

function assetMatchesCurrentFilter(asset) {
  const f = el("filter").value;
  if (f === "rejected") return asset.status === "rejected";
  if (asset.status === "rejected") return false;
  if (f === "star") return asset.status === "star";
  if (f === "uncertain") return Boolean(asset.uncertain);
  if (f === "rec") return Boolean(asset.recommended);
  return true;
}

async function refillAfterRemoval(index, autoplay) {
  const lastPage = Math.max(1, Math.ceil((pageData.filtered - 1) / pageData.page_size));
  const page = Math.min(pageData.page, lastPage);
  await loadAssets(page);
  const next = visible[Math.min(index, visible.length - 1)];
  if (next) await select(next, autoplay);
  else {
    selected = null;
    renderButtons();
  }
}

async function setStatus(value, advance) {
  const m = current();
  if (!m) return;
  const idx = visible.findIndex((a) => a.key === selected);
  const prev = { key: m.key, status: m.status };
  const wasUncertain = Boolean(m.uncertain && m.status !== "rejected");
  const res = await apiPost("edit", { key: m.key, status: value });
  const updated = res.asset;
  const isUncertain = Boolean(updated.uncertain && updated.status !== "rejected");
  if (wasUncertain !== isUncertain) {
    pageData.uncertain += isUncertain ? 1 : -1;
  }
  last = prev;

  if (!assetMatchesCurrentFilter(updated)) {
    await refillAfterRemoval(idx, advance);
    return;
  }
  applySingleAssetUpdate(updated);
  if (advance) {
    if (visible[idx + 1]) await select(visible[idx + 1], true);
    else if (pageData.has_more) await loadAssets(pageData.page + 1, { autoSelect: true });
    else msg("已到队列末尾");
  }
}

click("star", () =>
  setStatus(current().status === "star" ? "new" : "star", false),
);
click("next", () =>
  setStatus(current().status === "star" ? "star" : "seen", true),
);
click("reject", () => setStatus("rejected", true));
click("confirm", async () => {
  const m = current();
  const wasUnc = Boolean(m?.uncertain && m?.status !== "rejected");
  const res = await apiPost("edit", { key: selected, confirm: true });
  if (wasUnc) pageData.uncertain = Math.max(0, pageData.uncertain - 1);
  if (assetMatchesCurrentFilter(res.asset)) {
    applySingleAssetUpdate(res.asset);
  } else {
    const idx = visible.findIndex((a) => a.key === res.asset.key);
    await refillAfterRemoval(idx, false);
  }
  msg("已确认归属");
});
click("undo", async () => {
  const prev = last;
  const res = await apiPost("edit", prev);
  last = null;
  const idx = visible.findIndex((a) => a.key === res.asset.key);
  if (idx >= 0) {
    visible[idx] = res.asset;
    await select(res.asset, false);
  } else {
    await loadAssets(pageData.page);
    const found = visible.find((a) => a.key === res.asset.key);
    if (found) await select(found, false);
  }
});
click("add", async () => {
  const p = proj();
  const res = await apiPost("append", {
    list_id: p.id,
    revision: p.revision,
    key: selected,
  });
  updateLocalCutList(res.list);
  renderCutList();
  msg("已加入剪辑单");
});

for (const [id, op] of [
  ["manual", "manual"],
  ["windowBtn", "window"],
])
  click(id, async () => {
    if (!activeVideo) throw Error("请先选择录像");
    const res = await apiPost(op, {
      video_id: activeVideo,
      title: el("caption").value,
      ...bounds(),
    });
    if (res.asset) {
      visible.unshift(res.asset);
      pageData.total += 1;
      pageData.filtered += 1;
      await select(res.asset, false);
    } else if (res.window) {
      windows.push(res.window);
      windows.sort((a, b) => a.start - b.start);
      renderWindows();
      renderVodTimeline();
    }
    msg("已保存");
  });

click("annotateBtn", () => openAnnotatePanel(null));
click("annClose", () => closeAnnotatePanel());
click("annUseStart", () => {
  el("annStart").value = sec((player.currentTime || 0) + offset);
});
click("annUsePeak", () => {
  el("annPeak").value = sec((player.currentTime || 0) + offset);
});
click("annUseEnd", () => {
  el("annEnd").value = sec((player.currentTime || 0) + offset);
});
click("annSave", () => saveAnnotation());
click("annUndo", async () => {
  if (editingAnnId == null) return;
  const targetId = editingAnnId;
  const targetRev = editingAnnRev;
  const draftToken = annDraft?.token ?? null;
  const undoBody = { id: targetId };
  if (targetRev != null) undoBody.expected_revision = targetRev;
  await apiPost("annotate-undo", undoBody);
  annotations = annotations.filter((a) => a.id !== targetId);
  if (annDraft && draftToken != null && annDraft.token === draftToken) {
    closeAnnotatePanel();
  } else {
    renderVodTimeline();
    renderAnnotations();
  }
  msg("已撤销标注 #" + targetId + "（修订历史已保留）");
});

document.onkeydown = (e) => {
  if (
    e.target.matches("input,select,textarea") ||
    e.ctrlKey ||
    e.metaKey ||
    e.altKey
  )
    return;
  const k = e.key.toLowerCase(),
    cut = { i: "start", p: "peak", o: "end" }[k],
    action = { k: "star", x: "next", z: "undo", m: "annotateBtn" }[k];
  if (cut) {
    el(cut).value = sec(player.currentTime + offset);
    timeline();
  }
  if (action && !el(action).disabled) el(action).click();
};

safe(async () => {
  await loadBootstrap();
  await loadAssets(1, { autoSelect: true });
  if (!visible.length && boot.videos.length) {
    el("source").value = String(boot.videos[0].id);
    await openFullVideoBrowse(boot.videos[0].id);
  }
});
