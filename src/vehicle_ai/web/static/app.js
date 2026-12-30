const $ = (selector) => document.querySelector(selector);
const sourceForm = $("#source");
const videoInput = sourceForm.elements.video;
const streamDuration = $("#stream-duration");
function syncStreamDuration() {
  const hasStream = Boolean(sourceForm.elements.url.value.trim() || sourceForm.elements.ip_cam_host.value.trim());
  streamDuration.hidden = !hasStream;
  sourceForm.elements.max_seconds.disabled = !hasStream;
}
let eventsSignature = "", revision = -1;
let canSeek = false, seekRun = "";
// The result list is fetched every second only while an analysis runs; when idle every
// EVENTS_IDLE_MS. The server answers 304 when nothing changed (ETag), so nothing is re-parsed.
const EVENTS_IDLE_MS = 5000;
let eventsTag = "", eventsFetchedAt = 0, lastStatus = "";
let submitting = false;
let playbackRequested = false;
let playbackSource = "";
let livePosition = null;  // where a realtime file analysis is, as a fraction of the file
let autoplayRequested = false;  // start the player once for a realtime file analysis
// The player starts this far behind the newest analyzed frame, so boxes are already
// there while it plays even when the analysis stalls for a moment (like a live buffer).
const LIVE_BUFFER_SECONDS = 2;
$("#open-playback").onclick = () => {
  playbackRequested = true;
  $("#screen-wrap").hidden = false;
  $("#open-playback").hidden = true;
  switchToVideoPlayer(true);
};
let videoDuration = 0;   // seconds, set when <video> metadata loads
// Boxes are drawn in the browser (overlay.js): live frames on a canvas, playback from the timeline.
let latestRoi = null;
const overlayStyle = () => sourceForm.elements.overlay_style.value;
const live = new Overlay.LivePlayer($("#frame"), overlayStyle, () => latestRoi);
const playbackOverlay = new Overlay.PlaybackOverlay($("#playback"), $("#playback-overlay"), overlayStyle);
sourceForm.elements.overlay_style.addEventListener("change", () => playbackOverlay.redraw());
let seekbarEvents = [];  // cached frame-events for seekbar
$("#mode").onchange = () => {
  const yaml = $("#mode").value === "yaml";
  $("#yaml-settings").hidden = !yaml;
  $("#manual-settings").hidden = yaml;
};
const labels = {idle: "Sẵn sàng", running: "Đang xử lý", stopping: "Đang dừng…", stopped: "Đã dừng", done: "Hoàn tất", error: "Có lỗi"};

function formatElapsed(seconds) {
  const tenths = Math.round(seconds * 10);
  const minutes = Math.floor(tenths / 600);
  const remainder = (tenths % 600 / 10).toFixed(1).padStart(4, "0").replace(".", ",");
  return `${minutes}:${remainder}`;
}

// ── Video player + Interactive detection ────────────────────────────────────
// While an analysis is still adding boxes, fetch them often so the player stays close behind it.
setInterval(() => {
  if (!$('#playback').hidden && !playbackOverlay.complete) playbackOverlay.refresh().catch(() => {});
  followAnalysis();
}, 250);

/**
 * Keep a playing realtime file just behind its analysis. A busy CPU can make the
 * analysis run a little slower than the video; at 1x the player would pass it and
 * show frames that have no boxes yet. Near the newest analyzed frame it slows down
 * until boxes arrive. A player sought far ahead on purpose is left alone (frames
 * there are analyzed on demand), and the speed returns to 1x once the analysis ends.
 */
let followingRate = false;
function followAnalysis() {
  const video = $('#playback');
  const active = !video.hidden && !video.paused && !playbackOverlay.complete && playbackOverlay.timeline.size;
  let rate = 1;
  if (active) {
    const gap = playbackOverlay.timeline.times.at(-1) - video.currentTime;  // > 0: analysis is ahead
    if (gap > -3) rate = gap < 0.2 ? 0.5 : gap < 1 ? 0.85 : 1;
  }
  if (rate !== 1 || followingRate) {
    if (video.playbackRate !== rate) video.playbackRate = rate;
    followingRate = rate !== 1;
  }
}
let _detectTimer  = null;
let detectBusy = false, detectPending = false, detectVersion = 0;
let _videoDetach  = [];      // teardown fns for current video listeners

/**
 * Seek the video to `seconds` and pause.
 * The 'pause' event fires → scheduleDetect() → captureAndAnalyze().
 */
let pendingSeek = null;  // seconds to seek to once a just-opened player has loaded
function seekToVehicle(seconds) {
  const video = $('#playback');
  if (!video) return;
  // The first frame the vehicle was detected in, so its box is on screen when the player stops.
  const target = Math.max(0, seconds);
  if (video.hidden) {
    // After a scan the player stays closed until asked for: open it, then seek on load.
    if ($('#open-playback').hidden) return;
    pendingSeek = target;
    $('#open-playback').click();
    if (video.readyState >= 1) applyPendingSeek(video);
    return;
  }
  video.currentTime = target;
  video.pause();
  video.scrollIntoView({behavior: 'smooth', block: 'nearest'});
}
function applyPendingSeek(video) {
  if (pendingSeek === null) return;
  video.currentTime = pendingSeek;
  pendingSeek = null;
  video.pause();
  video.scrollIntoView({behavior: 'smooth', block: 'nearest'});
}
/** Seek buttons work only for vehicles of the video the server holds, once it can be replayed. */
function updateSeekButtons(canSeek, run) {
  for (const button of document.querySelectorAll('.btn-seek')) {
    // The same file analysed twice has the same name; only the latest analysis has this timeline.
    const same = Boolean(run) && button.dataset.run === run;
    button.disabled = !(canSeek && same);
    button.title = !same ? "Xe này thuộc lượt phân tích trước; chỉ tua được xe của lượt gần nhất"
      : canSeek ? "Mở video và tua đến lúc xe xuất hiện" : "Xem được khi video đang phát hoặc đã quét xong";
  }
}

/**
 * Capture the current video frame via Canvas, POST it to /api/analyze-frame
 * and store the returned boxes in the playback overlay, which draws them on
 * its canvas whether the video is paused or playing.
 * Returns false when the server is busy or not ready. The frame is scaled to
 * maxWidth: encoding a full 1080p+ frame in the browser costs far more than
 * the server's analysis, while 960-1280 px still reads plates.
 */
async function analyzeCurrentFrame(showBadge, maxWidth) {
  const video = $('#playback');
  const badge = $('#detect-status');
  if (!video || video.hidden || video.seeking || video.readyState < 2) return false;
  const version = detectVersion;
  const time = video.currentTime;
  const canvas = $('#capture-canvas');
  const scale = Math.min(1, maxWidth / (video.videoWidth || maxWidth));
  canvas.width  = Math.round((video.videoWidth  || 960) * scale);
  canvas.height = Math.round((video.videoHeight || 540) * scale);
  canvas.getContext('2d').drawImage(video, 0, 0, canvas.width, canvas.height);
  const blob = await new Promise(res => canvas.toBlob(res, 'image/jpeg', 0.85));
  if (!blob || version !== detectVersion) return false;
  const resp = await fetch('/api/analyze-frame?format=boxes', {
    method: 'POST', headers: {'Content-Type': 'image/jpeg'}, body: blob,
  });
  if (resp.status === 429 || resp.status === 503) {
    if (showBadge) badge.textContent = resp.status === 429 ? 'Đang chờ lượt nhận diện…' : 'Đang chờ model nhận diện…';
    return false;
  }
  if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
  const data = await resp.json();
  if (version !== detectVersion) return true;
  playbackOverlay.addLocal(time, data.boxes, data.tracks, data.roi);
  if (showBadge) {
    badge.textContent = data.reads.length ? `Biển số: ${data.reads.join(', ')}` : ({
      'no-plate': 'Không thấy biển số trong khung hình',
      'detector-off': 'Chưa bật model phát hiện biển số',
      'ocr-off': 'Đã thấy biển số nhưng chưa bật OCR',
      unread: 'Đã thấy biển số nhưng chưa đọc đủ rõ',
    }[data.status] || 'Đã phân tích khung hình');
  }
  return true;
}

/**
 * True just ahead of a running analysis: its boxes arrive within a moment
 * (drawn ahead from the last ones until then), so asking the server to
 * analyze the same frames again would only compete with it.
 */
function awaitingAnalysis(t) {
  if (playbackOverlay.complete) return false;
  const end = playbackOverlay.timeline.size ? playbackOverlay.timeline.times.at(-1) : 0;
  return t >= end - 0.2 && t <= end + 3;
}

/**
 * While the server still analyzes this file, a playing player asks for boxes
 * only past that analysis (sought ahead). Each on-demand request runs the
 * models on the same CPU, so requests for small gaps behind it made the
 * analysis drop more frames, which left more gaps (measured: 176-285 of 902
 * frames analyzed instead of ~630). Gaps behind it are filled once it ends.
 */
function analysisWillCover(t) {
  if (playbackOverlay.complete) return false;
  const end = playbackOverlay.timeline.size ? playbackOverlay.timeline.times.at(-1) : 0;
  return t <= end + 3;
}

/** Paused on a frame the background analysis never reached: analyze it once. */
async function captureAndAnalyze() {
  const video = $('#playback'), badge = $('#detect-status');
  if (!video || video.hidden || !video.paused || video.seeking) return;
  if (playbackOverlay.hasBoxes(video.currentTime)) return;
  if (awaitingAnalysis(video.currentTime)) { scheduleDetect(500); return; }
  if (detectBusy) { detectPending = true; return; }
  detectBusy = true;
  badge.hidden = false;
  badge.textContent = '\uD83D\uDD0D Đang detect\u2026';
  try {
    if (!await analyzeCurrentFrame(true, 1280)) scheduleDetect(700);
  } catch (err) {
    badge.textContent = `Không phân tích được khung hình: ${err.message}`;
  } finally {
    detectBusy = false;
    if (detectPending) { detectPending = false; scheduleDetect(0); }
  }
}

/**
 * While the video plays through parts without recorded boxes, keep analyzing
 * the current frame so boxes stay on screen; results are kept for seeking back.
 */
let playDetectRunning = false;
async function detectWhilePlaying() {
  if (playDetectRunning) return;
  playDetectRunning = true;
  const video = $('#playback');
  try {
    while (!video.hidden && !video.paused && !video.ended) {
      if (playbackOverlay.covers(video.currentTime) || analysisWillCover(video.currentTime) || detectBusy) {
        await new Promise(r => setTimeout(r, 200));
        continue;
      }
      detectBusy = true;
      let ok = false;
      try { ok = await analyzeCurrentFrame(false, 960); } catch (_) { ok = false; } finally { detectBusy = false; }
      if (!ok) await new Promise(r => setTimeout(r, 150));
    }
  } finally {
    playDetectRunning = false;
  }
}

/** Debounced trigger. */
function scheduleDetect(ms) {
  clearTimeout(_detectTimer);
  _detectTimer = setTimeout(captureAndAnalyze, ms);
}

/** Wire seek/pause/play listeners onto the video element. */
function attachVideoDetection(video) {
  _videoDetach.forEach(fn => fn());
  _videoDetach = [];

  // Boxes come from the recorded timeline; frames it does not cover are
  // analyzed on demand, on pause and continuously while playing.
  const onPause = () => {
    if (playbackOverlay.hasBoxes(video.currentTime)) { $('#detect-status').hidden = true; return; }
    scheduleDetect(150);
  };
  const onSeeked = () => (video.paused ? onPause() : detectWhilePlaying());
  const onPlay = () => {
    clearTimeout(_detectTimer);
    detectPending = false;
    $('#detect-status').hidden = true;
    detectWhilePlaying();
  };
  const onSeeking = () => { detectVersion++; };  // results for the old position are dropped

  video.addEventListener('seeked', onSeeked);
  video.addEventListener('pause',  onPause);
  video.addEventListener('loadeddata', onPause);
  video.addEventListener('play',   onPlay);
  video.addEventListener('seeking', onSeeking);

  _videoDetach = [
    () => video.removeEventListener('seeked', onSeeked),
    () => video.removeEventListener('pause',  onPause),
    () => video.removeEventListener('loadeddata', onPause),
    () => video.removeEventListener('play',   onPlay),
    () => video.removeEventListener('seeking', onSeeking),
  ];
}

function renderSeekbar(events, duration) {
  const wrap = $('#seekbar-wrap'), container = $('#seekbar-markers');
  if (!container) return;
  container.replaceChildren();
  if (!events.length || !duration) { wrap.hidden = true; return; }
  wrap.hidden = false;
  for (const ev of events) {
    const pct = Math.min(100, Math.max(0, ev.t / duration * 100));
    const marker = document.createElement('div');
    marker.className = 'seek-marker' + (ev.confidence === 'low' ? ' low' : '');
    marker.style.left = `${pct}%`;
    const tip = document.createElement('div');
    tip.className = 'seek-tooltip';
    const ts = `${Math.floor(ev.t / 60)}:${String(Math.floor(ev.t % 60)).padStart(2, '0')}`;
    tip.textContent = `${ev.plate || '—'} @ ${ts}`;
    marker.appendChild(tip);
    marker.onclick = () => seekToVehicle(ev.t);
    container.appendChild(marker);
  }
}

async function fetchAndRenderSeekbar() {
  try {
    const data = await json('/api/frame-events');
    seekbarEvents = data.events || [];
    renderSeekbar(seekbarEvents, videoDuration);
  } catch (_) {}
}

function switchToVideoPlayer(hasVideo) {
  const img = $('#frame'), video = $('#playback');
  if (hasVideo) {
    if (video.getAttribute('data-loaded') !== '1') {
      // Fresh load for new session
      video.onloadedmetadata = () => {
        videoDuration = video.duration;
        renderSeekbar(seekbarEvents, videoDuration);
        if (autoplayRequested) {
          // Join a realtime analysis where it is and play on; muted so autoplay is allowed.
          autoplayRequested = false;
          const analyzed = playbackOverlay.timeline.size ? playbackOverlay.timeline.times.at(-1)
            : livePosition !== null && Number.isFinite(videoDuration) ? livePosition * videoDuration : 0;
          video.currentTime = Math.min(videoDuration || 0, Math.max(0, analyzed - LIVE_BUFFER_SECONDS));
          video.muted = true;
          video.play().catch(() => {});
        }
        applyPendingSeek(video);
      };
      $('#playback-src').src = '/api/video?t=' + Date.now();
      video.load();
      video.setAttribute('data-loaded', '1');
      attachVideoDetection(video);  // wire interactive detect
      playbackOverlay.refresh();
    }
    live.stop();
    img.hidden = true; video.hidden = false;
    $('#playback-overlay').hidden = false;
    $('#empty').hidden = true;
  } else {
    if (video.hasAttribute('data-loaded')) {
      clearTimeout(_detectTimer);
      detectVersion++;
      detectPending = false;
      _videoDetach.forEach(fn => fn());  _videoDetach = [];
      video.onloadedmetadata = null;
      const src = $('#playback-src');
      if (src) src.removeAttribute('src');
      video.load();
      video.removeAttribute('data-loaded');
    }
    video.hidden = true;
    $('#playback-overlay').hidden = true;
    playbackOverlay.clear();
    if ($('#detect-overlay')) $('#detect-overlay').hidden = true;
    if ($('#detect-status'))  $('#detect-status').hidden  = true;
  }
}

// ── Misc helpers ─────────────────────────────────────────────────────────────
const rejectionLabels = {
  vehicle_too_small: "xe quá nhỏ", roi_rejected: "ngoài ROI",
  no_plate_detected: "không thấy biển", plate_model_disabled: "chưa bật model biển",
  ocr_disabled: "chưa bật OCR", empty_vehicle_crop: "ảnh xe rỗng",
  empty_plate_crop: "vùng biển rỗng", plate_too_small: "biển quá nhỏ",
  plate_too_blurry: "biển mờ", plate_clipped: "biển bị cắt ở mép ảnh xe", plate_bad_aspect: "tỷ lệ khung biển không phù hợp",
  ocr_budget_skipped: "bỏ qua do ngân sách OCR",
  ocr_rejected: "OCR không chấp nhận", quality_below_threshold: "ảnh dưới ngưỡng",
  plate_not_confirmed: "chưa đủ phiếu biển", no_plate_read: "không có lần đọc biển",
  merged_duplicate: "đã gộp trùng", low_dropped: "bỏ nhãn vàng",
  no_qualified_evidence: "không có ảnh đạt ngưỡng",
  hidden_by_recognized_only: "ẩn do chỉ lấy xe đọc được biển"
};
function reasonParts(reasons, details = {}) {
  return Object.entries(reasons || {}).filter(([, value]) => Number(value) > 0).map(([key, value]) => {
    const detail = details?.[key];
    return detail ? `${rejectionLabels[key] || key} (${value} · ${detail})`
      : `${rejectionLabels[key] || key} (${value})`;
  });
}
function node(tag, text, className) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (className) el.className = className;
  return el;
}
function showPhoto(url) {
  $("#photo img").src = url;
  $("#photo").showModal();
}
$("#close-photo").onclick = () => $("#photo").close();

function renderEvents(rows) {
  const signature = JSON.stringify(rows);
  if (signature === eventsSignature) return;
  eventsSignature = signature;
  $("#count").textContent = `${rows.length} xe`;
  $("#cards").replaceChildren();
  if (!rows.length) $("#cards").append(node("p", "Chưa có xe đọc được biển số. Kết quả xuất hiện khi xe mất dấu hoặc phiên kết thúc."));
  for (const row of rows) {
    const card = node("article", undefined, "card");
    const head = node("div", undefined, "card-head");
    const photos = row.photos || {};
    if (photos.plate || photos.detected) {
      const image = node("img", undefined, "thumb");
      image.src = photos.plate || photos.detected;
      image.alt = "Ảnh xe / biển số"; image.loading = "lazy";
      image.onerror = () => { image.hidden = true; };
      head.append(image);
    }
    head.append(node("div", row["Biển số"] || "Chưa đọc được biển", "plate"));
    if (row["Biển số"]) {
      const copy = node("button", "Copy", "copy");
      copy.onclick = async () => {
        try { await navigator.clipboard.writeText(row["Biển số"]); copy.textContent = "Đã copy"; }
        catch { copy.textContent = "Không copy được"; }
      };
      head.append(copy);
    }
    card.append(head);
    if (row.confidence_status === "low") {
      card.append(node("p", "⚠ Độ tin cậy thấp · Cần kiểm tra ảnh, biển số chưa được xác nhận", "low-confidence"));
    }
    if (row.plate_format_status === "unverified"
        || row.plate_decision?.unmet?.includes("format_review")) {
      card.append(node("p", "Định dạng OCR chưa xác minh · Chuỗi được giữ lại để đối chiếu, không tự động chốt", "low-confidence"));
    }
    const meta = node("div", undefined, "metadata");
    let time = `${Number(row["Xuất hiện (giây)"] || 0).toFixed(1)}s`;
    if (row["Kết thúc (giây)"] != null) time += ` → ${Number(row["Kết thúc (giây)"]).toFixed(1)}s`;
    meta.append(node("span", `Xe #${row["Track ID"]}`, "badge"), node("span", time, "badge"));
    // ── Seek button ──────────────────────────────────────────────────────────
    const appear = Number(row["Xuất hiện (giây)"] || 0);
    const seekBtn = node("button", `▶ Xem @ ${appear.toFixed(1)}s`, "btn-seek");
    seekBtn.dataset.run = row.run_key || "";
    seekBtn.onclick = () => seekToVehicle(appear);
    meta.append(seekBtn);
    // ────────────────────────────────────────────────────────────────────────
    card.append(meta, node("p", row.Camera || ""), node("div", `Loại xe: ${row["Loại xe"] || "Chưa xác định"} · Hãng: ${row["Hãng"] || "Chưa xác định"}`, "details"));
    const decisions = row.classification_status || {};
    card.append(node("p", `Loại xe: ${decisions.vehicle_type?.confirmed ? "đã chốt" : "chưa chốt"} · Hãng: ${decisions.brand?.confirmed ? "đồng thuận trong các lớp model biết" : "chưa đồng thuận"}`, "details"));
    if (row.plate_decision?.best) {
      const decision = row.plate_decision;
      const reasons = {reads: "số lần đọc", score: "tổng điểm", mean: "điểm trung bình", margin: "cách biệt", share: "tỷ lệ phiếu", image_quality: "chất lượng ảnh", format_review: "định dạng cần xác nhận"};
      card.append(node("p", `Phiếu biển: ${decision.reads} lần · Tổng ${decision.score} · TB ${decision.mean} · Cách biệt ${decision.margin} · Tỷ lệ ${(decision.share * 100).toFixed(0)}%`
        + (decision.unmet?.length ? ` · Chưa đạt: ${decision.unmet.map(key => reasons[key] || key).join(", ")}` : ""), "details"));
    }
    if (row.image_scores?.plate > 0) {
      card.append(node("p", `Chất lượng ảnh biển: ${(row.image_scores.plate * 100).toFixed(0)}/100`, "details"));
    }
    const foundReasons = reasonParts(row.rejection_reasons, row.rejection_detail);
    if (foundReasons.length) {
      card.append(node("p", `Lý do trong track: ${foundReasons.join(" · ")}`, "details"));
    }
    for (const [kind, label] of [["plate", "biển"], ["detected", "xe"]]) {
      const candidates = row.photo_candidates?.[kind] || [];
      if (!candidates.length) continue;
      const gallery = node("details");
      gallery.append(node("summary", `${candidates.length} ảnh ${label} tốt nhất`));
      const images = node("div", undefined, "metadata");
      for (const candidate of candidates) {
        const button = node("button", undefined, "candidate-photo");
        const image = node("img", undefined, "thumb");
        image.src = candidate.url; image.loading = "lazy"; image.alt = `Ảnh ${label}`;
        const factors = candidate.quality_factors || {};
        button.title = `Chất lượng: ${(candidate.quality_score * 100).toFixed(1)}/100 · OCR: ${(candidate.ocr_score * 100).toFixed(1)}%`
          + (factors.area_pixels ? ` · ${factors.plate_width}×${factors.plate_height}px · Nét: ${factors.sharpness} · Cách mép: ${factors.edge_margin_pixels}px · W/H: ${factors.aspect_ratio}` : "");
        button.append(image, node("span", `${(candidate.quality_score * 100).toFixed(0)}/100`));
        button.onclick = () => showPhoto(candidate.url);
        images.append(button);
      }
      gallery.append(images); card.append(gallery);
    }
    if (row["Biển số"]) {
      const score = Math.min(1, Math.max(0, Number(row["Điểm biển"] || 0)));
      const confidence = node("div", undefined, "confidence");
      confidence.append(node("span", "Điểm OCR tốt nhất"), node("strong", `${(score * 100).toFixed(1)}%`));
      const bar = node("progress"); bar.max = 1; bar.value = score;
      card.append(confidence, bar);
    }
    const actions = node("div", undefined, "actions");
    for (const [kind, label] of [["plate", "biển"], ["detected", "xe"]]) {
      if (!photos[kind]) continue;
      const view = node("button", `Xem ảnh ${label}`);
      view.onclick = () => showPhoto(photos[kind]);
      const download = node("a", `↓ Tải ảnh ${label}`, "action");
      download.href = `${photos[kind]}${photos[kind].includes("?") ? "&" : "?"}download=1`;
      actions.append(view, download);
    }
    card.append(actions);
    $("#cards").append(card);
  }
}

/** The result list, or null when it has not changed since the last fetch (HTTP 304). */
async function fetchEvents() {
  const response = await fetch("/api/events", {cache: "no-store",
    headers: eventsTag ? {"If-None-Match": eventsTag} : {}});
  eventsFetchedAt = Date.now();
  if (response.status === 304) return null;
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  eventsTag = response.headers.get("ETag") || "";
  return response.json();
}
async function json(url, options) {
  const response = await fetch(url, options);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.error || `HTTP ${response.status}`);
  }
  return response.json();
}
// The camera is chosen on /camera (camera.js) and handed over through sessionStorage.
function applyCameraSource(source) {
  const values = CameraSource.formValues(source);
  for (const [name, value] of Object.entries(values)) sourceForm.elements[name].value = value;
  const selected = Boolean(source && source.kind !== "none");
  $("#camera-summary").textContent = selected ? CameraSource.describe(source) : "Chưa chọn camera";
  $("#camera-source").classList.toggle("selected", selected);
  $("#clear-camera").hidden = !selected;
  syncStreamDuration();
}
$("#clear-camera").onclick = () => {
  CameraSource.clear();
  applyCameraSource(null);
};
async function loadCameraSource() {
  const stored = CameraSource.load();
  if (stored) {
    applyCameraSource(stored);
  } else {
    // Nothing chosen in this tab yet: use the camera from .env, as before the camera page existed.
    try {
      const config = await json("/api/config");
      if (config.ip_cam_host) applyCameraSource({kind: "ipcam", ...config});
      else if (config.ip_cam_url) applyCameraSource({kind: "url", url: config.ip_cam_url, source_mode: "auto"});
      else applyCameraSource(null);
    } catch (error) {
      $("#error").textContent = `Không tải được cấu hình camera: ${error.message}`;
    }
  }
  if (new URLSearchParams(location.search).get("source") === "camera" && stored && stored.kind !== "none") {
    $("#error").textContent = "";
    $("#start").focus();
  }
}
async function refresh() {
  try {
    const status = await json("/api/status");
    const busy = submitting || ["running", "stopping"].includes(status.status);
    const changed = status.status !== lastStatus;
    lastStatus = status.status;
    const rows = busy || changed || Date.now() - eventsFetchedAt >= EVENTS_IDLE_MS ? await fetchEvents() : null;
    if (!submitting) {
      $("#status").textContent = !busy && videoInput.files.length ? pickedHint()
        : status.status === "running" && status.is_file_source
        ? (status.live_preview ? "Đang phát và nhận diện theo thời gian thực" : "Đang quét toàn bộ video") : labels[status.status];
    }
    $("#start").disabled = videoInput.disabled = busy;
    $("#stop").disabled = status.status !== "running";
    $("#stop").textContent = status.status === "stopping" ? "Đang dừng…" : "■ Dừng phiên phân tích";
    $("#camera").textContent = status.camera || "Chọn nguồn video để bắt đầu";
    $("#frames").textContent = `Nguồn ${status.source_index || 0}/${status.source_count || 0} · Khung hình ${status.frame} / ${status.total || "—"}`;
    const timingLine = $("#scan-timing");
    timingLine.hidden = submitting || status.elapsed_seconds == null;
    if (!timingLine.hidden) {
      const label = status.status === "done" ? "Hoàn tất sau" : "Thời gian xử lý";
      timingLine.textContent = `${label}: ${formatElapsed(status.elapsed_seconds)}`
        + (status.effective_fps != null ? ` · Tốc độ quét file: ${status.effective_fps.toFixed(2)} FPS` : "")
        + (status.eta_seconds != null ? ` · File hiện tại còn khoảng ${formatElapsed(status.eta_seconds)}` : "");
    }
    const diagnostic = status.diagnostic || {};
    const counts = status.result_counts || {confirmed: 0, low: 0};
    const totalResults = counts.confirmed + counts.low;
    $("#quality-summary").textContent = `Phiên hiện tại: ${counts.confirmed} đã chốt · ${counts.low} nhãn vàng`
      + (totalResults ? ` · Tỷ lệ chốt ${(counts.confirmed / totalResults * 100).toFixed(1)}%` : "")
      + (status.plates_only
        ? ` · Chỉ trả xe có biển số (đã ẩn ${status.hidden_by_plates_only || 0})`
        : "");
    // ── Video player switch ────────────────────────────────────────────────
    const isDone   = ['done', 'stopped'].includes(status.status);
    const liveFile = status.live_preview && status.is_file_source && status.status === "running";
    livePosition = liveFile && status.total > 0 ? status.frame / status.total : null;
    latestRoi = status.roi || null;
    if (playbackSource !== status.camera) {
      switchToVideoPlayer(false);
      playbackOverlay.reset();
      playbackRequested = false;
      playbackSource = status.camera;
    }
    const canReplay = !submitting && (isDone || liveFile) && status.has_video && status.is_file_source;
    if (!canReplay) playbackRequested = false;
    // A realtime file plays in one player that can be paused and sought while it is analyzed.
    if (canReplay && liveFile && !playbackRequested) playbackRequested = autoplayRequested = true;
    const hasVideo = canReplay && playbackRequested;
    $("#open-playback").hidden = !canReplay || hasVideo;
    $("#open-playback").textContent = "Xem lại video đã quét";
    seekRun = status.run_key || "";
    canSeek = canReplay;
    $("#screen-wrap").hidden = status.is_file_source && !status.live_preview && !hasVideo;
    switchToVideoPlayer(hasVideo);
    if (hasVideo) {
      fetchAndRenderSeekbar();
      playbackOverlay.refresh().catch(() => {});
    } else {
      videoDuration = 0;
      if ($('#seekbar-wrap')) $('#seekbar-wrap').hidden = true;
    }
    // ──────────────────────────────────────────────────────────────────────
    $("#brand-coverage").textContent = status.brand_classes?.length
      ? `Model hãng có ${status.brand_classes.length} lớp: ${status.brand_classes.join(", ")}. Đồng thuận không bảo đảm đúng với hãng ngoài danh sách.`
      : "Chưa có thông tin lớp của model hãng.";
    $("#diagnostic").textContent = diagnostic.status
      ? `Biển số: ${diagnostic.status} · Mẫu xe: ${diagnostic.samples ?? 0} · Phát hiện biển: ${diagnostic.plate_detections ?? 0} · OCR đạt: ${diagnostic.accepted_reads ?? 0} · Chuỗi OCR: ${diagnostic.text || "—"} · Điểm: ${Number(diagnostic.score || 0).toFixed(2)}`
      : "Chưa có dữ liệu";
    if (diagnostic.frame_size) {
      $("#diagnostic").textContent += ` · Khung ${diagnostic.frame_size} · Track detector ${diagnostic.detector_boxes || 0} · Ngoài ROI ${diagnostic.roi_rejected_this_frame || 0} · Xe nhỏ ${diagnostic.vehicle_too_small_this_frame || 0}`;
    }
    const timing = diagnostic.timings_ms;
    if (timing) {
      $("#diagnostic").textContent += ` · Detect xe: ${timing.vehicle} ms · Biển/crop/logo: ${timing.plate_and_crops} ms · OCR: ${timing.ocr} ms · Batch: ${diagnostic.ocr_batch || 0} · Track đã chốt: ${diagnostic.confirmed_tracks || 0}/${diagnostic.active_tracks || 0}`;
    }
    const threshold = diagnostic.thresholds || {};
    $("#threshold-summary").textContent = threshold.detector_confidence != null
      ? `Ngưỡng: conf xe ${threshold.detector_confidence} · detector biển ${threshold.plate_confidence} · xe ≥ ${threshold.min_vehicle_width}px · kích thước detector biển ${threshold.plate_imgsz}px · vùng dưới ${threshold.plate_lower_fraction} · quét toàn xe mỗi ${threshold.plate_full_scan_interval} lần · biển ≥ ${threshold.min_plate_width}px · nét ≥ ${threshold.min_plate_sharpness} · ảnh ≥ ${threshold.min_image_quality} · detect ≥ ${threshold.min_evidence_detection} · OCR ≥ ${threshold.min_evidence_ocr} · chốt ${threshold.plate_confirm_reads}/${threshold.plate_confirm_score}/${threshold.plate_confirm_mean}/${threshold.plate_confirm_margin}. Các ngưỡng này chưa được hiệu chỉnh bằng ground truth.`
      : "Chưa có thông số ngưỡng.";
    const seenReasons = reasonParts(diagnostic.rejections, diagnostic.rejection_detail);
    $("#rejection-summary").textContent = seenReasons.length
      ? `Lý do loại theo track: ${seenReasons.join(" · ")}`
      : "Chưa có track bị loại ở khâu lõi.";
    const filterStats = {...(status.filter_stats || {}), hidden_by_recognized_only: diagnostic.hidden_by_recognized_only || 0};
    const filterReasons = reasonParts(filterStats);
    $("#filter-summary").textContent = filterReasons.length
      ? `Bỏ ở khâu lọc/gộp: ${filterReasons.join(" · ")}`
      : "Chưa có thống kê lọc kết quả.";
    $("#progress").value = status.status === "done" ? 100 : status.total ? status.frame / status.total * 100 : 0;
    if (status.error) $("#error").textContent = status.error;
    // Show live AI stream only while running (not when video player is active)
    if (status.live_preview && !hasVideo && !submitting && status.revision && status.revision !== revision) {
      revision = status.revision;
      if (!live.running) live.start();
      $("#frame").hidden = false; $("#empty").hidden = true;
    }
    if (rows) renderEvents(rows);
    updateSeekButtons(canSeek, seekRun);
  } catch (error) { $("#error").textContent = `Không kết nối được máy chủ: ${error.message}`; }
  finally { setTimeout(refresh, 1000); }
}
$("#stop").onclick = async () => {
  $("#stop").disabled = true;
  try {
    await json("/api/stop", {method: "POST"});
    $("#status").textContent = labels.stopping;
  } catch (error) {
    $("#error").textContent = error.message;
    $("#stop").disabled = false;
  }
};
async function startAnalysis() {
  if (submitting || $("#start").disabled) return;
  const importing = videoInput.files.length > 0;
  const body = new FormData(sourceForm);
  if (importing) {
    if ($("#draw-roi").checked) {
      if (roiPoints.length < 3) {
        $("#error").textContent = "Hãy chọn ít nhất 3 điểm ROI hoặc bỏ chọn Vẽ ROI.";
        return;
      }
      body.set("roi_points", JSON.stringify(roiPoints));
    }
    for (const name of ["url", "ip_cam_host", "ip_cam_password", "max_seconds"]) {
      body.delete(name);
    }
    $("#status").textContent = "Đang tải video lên…";
  }
  submitting = true;
  $("#start").disabled = videoInput.disabled = true;
  $("#error").textContent = "";
  $("#scan-timing").hidden = true;
  // Reset all player state
  playbackRequested = false;
  switchToVideoPlayer(false);
  $('#frame').hidden = true; $('#empty').hidden = false;
  if ($('#seekbar-wrap')) $('#seekbar-wrap').hidden = true;
  videoDuration = 0; seekbarEvents = [];
  try {
    await json("/api/analyze", {method: "POST", body});
    if (importing) { videoInput.value = ""; resetRoi(); }
    revision = -1; live.stop(); $("#frame").hidden = true; $("#empty").hidden = false;
  } catch (error) {
    $("#error").textContent = error.message;
    $("#start").disabled = videoInput.disabled = false;
  }
  finally { submitting = false; }
}
let roiPoints = [], roiPreview = null;
const roiCanvas = $("#roi-frame");
function resetRoi() {
  if (roiPreview) {
    roiPreview.onloadeddata = roiPreview.onerror = null;
    URL.revokeObjectURL(roiPreview.src);
    roiPreview.removeAttribute("src");
    roiPreview.load();
  }
  roiPreview = null;
  roiPoints = [];
  $("#roi-editor").hidden = true;
}
function paintRoi() {
  if (!roiPreview || roiPreview.readyState < 2) return;
  const ctx = roiCanvas.getContext("2d"), w = roiCanvas.width, h = roiCanvas.height;
  ctx.drawImage(roiPreview, 0, 0, w, h);
  ctx.beginPath();
  roiPoints.forEach(([x,y], i) => i ? ctx.lineTo(x*w,y*h) : ctx.moveTo(x*w,y*h));
  ctx.closePath();
  ctx.strokeStyle = "#ffd744"; ctx.lineWidth = 3;
  ctx.fillStyle = "rgba(255,215,68,.18)"; ctx.fill(); ctx.stroke();
  ctx.fillStyle = "#ffd744";
  for (const [x,y] of roiPoints) { ctx.beginPath(); ctx.arc(x*w,y*h,4,0,2*Math.PI); ctx.fill(); }
  $("#roi-count").textContent = `${roiPoints.length} điểm`;
}
function prepareRoi() {
  resetRoi();
  if (!videoInput.files.length || !$("#draw-roi").checked) return;
  const video = roiPreview = document.createElement("video");
  video.muted = true;
  video.preload = "auto";
  video.onloadeddata = () => {
    roiCanvas.width = Math.min(960, video.videoWidth);
    roiCanvas.height = Math.max(1, Math.round(roiCanvas.width * video.videoHeight / video.videoWidth));
    $("#roi-editor").hidden = false;
    paintRoi();
  };
  video.onerror = () => { $("#error").textContent = "Trình duyệt không mở được ảnh xem trước. Hãy dùng video MP4/H.264 hoặc bỏ chọn Vẽ ROI."; };
  video.src = URL.createObjectURL(videoInput.files[0]);
}
roiCanvas.onclick = event => {
  if (roiPoints.length >= 100 || submitting) return;
  const r = roiCanvas.getBoundingClientRect();
  roiPoints.push([(event.clientX-r.left)/r.width, (event.clientY-r.top)/r.height]);
  paintRoi();
};
$("#roi-undo").onclick = () => { roiPoints.pop(); paintRoi(); };
$("#draw-roi").onchange = prepareRoi;
// Choosing a file only prepares it: the analysis starts when "Phân tích video" is pressed.
videoInput.onchange = () => {
  prepareRoi();
  if (videoInput.files.length && !submitting) {
    $("#error").textContent = "";
    $("#status").textContent = pickedHint();
  }
};
function pickedHint() {
  return `Đã chọn ${videoInput.files.length} video · bấm ▶ Phân tích video để bắt đầu`;
}
sourceForm.onsubmit = (event) => {
  event.preventDefault();
  startAnalysis();
};
loadCameraSource();
refresh();
