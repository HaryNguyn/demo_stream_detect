// Detection overlays drawn in the browser.
//
// The server sends clean frames and, separately, the boxes of each analyzed
// frame (normalized 0..1). Drawing here keeps the decode thread free, lets the
// boxes follow the vehicles between AI results, and makes seeking show boxes
// at once from the recorded timeline instead of running a model again.
//
// A box is [trackId, x1, y1, x2, y2] or [trackId, x1, y1, x2, y2, px1, py1, px2, py2]
// where p* is the plate box. Track info: {plate, confirmed, brand, type}.
const Overlay = (() => {
  // A track missed by one detection keeps its box this long, so boxes don't flicker.
  const HOLD_SECONDS = 0.6;
  const PALETTE = ["#3cbeff", "#5adc5a", "#ffaa46", "#f078ff", "#fae150", "#78beff", "#beff96", "#ffa5d7"];
  const color = (id) => PALETTE[Math.abs(id) % PALETTE.length];

  /** Where a srcW×srcH image lands inside a w×h box with object-fit: contain. */
  function containRect(w, h, srcW, srcH) {
    if (!srcW || !srcH) return {x: 0, y: 0, w, h};
    const scale = Math.min(w / srcW, h / srcH);
    return {x: (w - srcW * scale) / 2, y: (h - srcH * scale) / 2, w: srcW * scale, h: srcH * scale};
  }

  function drawRoi(ctx, roi, r) {
    if (!Array.isArray(roi) || roi.length < 3) return;
    ctx.save();
    ctx.beginPath();
    roi.forEach(([x, y], i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, r.x + x * r.w, r.y + y * r.h));
    ctx.closePath();
    ctx.strokeStyle = "rgba(255,215,68,.9)"; ctx.lineWidth = Math.max(1.5, r.w / 640);
    ctx.setLineDash([8, 6]); ctx.stroke();
    ctx.restore();
  }

  function label(ctx, text, x, y, fg, accent, r, size) {
    ctx.font = `600 ${size}px Inter, system-ui, sans-serif`;
    const pad = Math.round(size * 0.35), w = ctx.measureText(text).width + pad * 2, h = size + pad * 2;
    const left = Math.max(r.x, Math.min(x, r.x + r.w - w));
    const top = Math.max(r.y, Math.min(y - h, r.y + r.h - h));
    ctx.fillStyle = "rgba(14,18,28,.78)"; ctx.fillRect(left, top, w, h);
    ctx.fillStyle = accent; ctx.fillRect(left, top, Math.max(2, size / 6), h);
    ctx.fillStyle = fg; ctx.fillText(text, left + pad, top + pad + size * 0.82);
    return h;
  }

  /** Draw boxes inside rect r of a 2D context. style: "anpr" | "vehicle". */
  function draw(ctx, r, boxes, tracks, style, roi) {
    drawRoi(ctx, roi, r);
    const size = Math.round(Math.max(11, Math.min(22, r.w / 70)));
    const line = Math.max(1.5, r.w / 700);
    for (const box of boxes) {
      const [id, x1, y1, x2, y2] = box;
      const info = (tracks && (tracks[id] || tracks[String(id)])) || {};
      const accent = color(id);
      const X1 = r.x + x1 * r.w, Y1 = r.y + y1 * r.h, X2 = r.x + x2 * r.w, Y2 = r.y + y2 * r.h;
      const plate = info.plate || "";
      const plateColor = info.confirmed ? "#78ff82" : plate ? "#ffd166" : "#c0c8d8";
      ctx.lineWidth = line;
      if (style === "vehicle") {
        ctx.strokeStyle = accent; ctx.strokeRect(X1, Y1, X2 - X1, Y2 - Y1);
        const meta = [info.brand, info.type, `#${id}`].filter(Boolean).join(" | ");
        const h = label(ctx, plate || "OCR --", X1, Y1 - 2, plateColor, accent, r, size);
        label(ctx, meta, X1, Y1 - 2 - h, "#e4e9f5", accent, r, Math.round(size * 0.8));
      } else {
        // ANPR: faint vehicle box so every vehicle stays visible, strong plate box.
        ctx.globalAlpha = 0.55; ctx.strokeStyle = accent; ctx.strokeRect(X1, Y1, X2 - X1, Y2 - Y1);
        ctx.globalAlpha = 1;
        let anchorX = X1, anchorY = Y1 - 2;
        if (box.length >= 9) {
          const PX1 = r.x + box[5] * r.w, PY1 = r.y + box[6] * r.h, PX2 = r.x + box[7] * r.w, PY2 = r.y + box[8] * r.h;
          ctx.lineWidth = line * 1.6; ctx.strokeStyle = info.confirmed ? "#28c850" : "#3b9cff";
          ctx.strokeRect(PX1, PY1, PX2 - PX1, PY2 - PY1);
          anchorX = PX1; anchorY = PY1 - 3;
        }
        const text = `${plate || "Đang đọc"}${plate && !info.confirmed ? " ?" : ""}  #${id}`;
        label(ctx, text, anchorX, anchorY, plateColor, accent, r, size);
      }
    }
  }

  const lerp = (a, b, t) => a + (b - a) * t;

  /** Boxes between two analyzed frames; ids present in only one side use the nearer one. */
  function interpolate(prev, next, alpha) {
    const later = new Map(next.map(box => [box[0], box]));
    const out = [];
    for (const box of prev) {
      const other = later.get(box[0]);
      if (other) {
        const length = Math.min(box.length, other.length);
        const merged = [box[0]];
        for (let i = 1; i < length; i++) merged.push(lerp(box[i], other[i], alpha));
        // Keep a plate box if only one side has it.
        if (length < Math.max(box.length, other.length)) merged.push(...(box.length > length ? box : other).slice(length));
        out.push(merged);
        later.delete(box[0]);
      } else if (alpha < 0.5) {
        out.push(box);
      }
    }
    if (alpha >= 0.5) out.push(...later.values());
    return out;
  }

  // ── Live stream: /api/live frames + boxes, drawn on a canvas ──────────────
  class LivePlayer {
    constructor(canvas, getStyle, getRoi) {
      this.canvas = canvas; this.ctx = canvas.getContext("2d");
      this.getStyle = getStyle; this.getRoi = getRoi;
      this.controller = null; this.latest = null; this.dirty = false;
      this.history = new Map();  // trackId -> last two {frame, box}
      this.lastSnapshotFrame = -1; this.tracks = {}; this.fps = 25;
      this.frames = 0; this.fpsWindow = []; this.displayFps = 0;
      this.loop = this.loop.bind(this);
    }

    get running() { return this.controller !== null; }

    start() {
      this.stop();
      this.controller = new AbortController();
      this.read(this.controller.signal).catch(() => {}).finally(() => { this.controller = null; });
      requestAnimationFrame(this.loop);
    }

    stop() {
      if (this.controller) this.controller.abort();
      this.controller = null;
    }

    async read(signal) {
      const response = await fetch(`/api/live?t=${Date.now()}`, {signal, cache: "no-store"});
      if (!response.ok || !response.body) throw new Error(`HTTP ${response.status}`);
      const reader = response.body.getReader();
      let buffer = new Uint8Array(0);
      const separator = [13, 10, 13, 10];
      const decoder = new TextDecoder();
      for (;;) {
        const {value, done} = await reader.read();
        if (done) return;
        const joined = new Uint8Array(buffer.length + value.length);
        joined.set(buffer); joined.set(value, buffer.length); buffer = joined;
        for (;;) {
          const end = indexOf(buffer, separator);
          if (end < 0) break;
          const headers = parseHeaders(decoder.decode(buffer.subarray(0, end)));
          const length = Number(headers["content-length"]);
          if (!Number.isFinite(length) || buffer.length < end + 4 + length) break;
          const jpeg = buffer.slice(end + 4, end + 4 + length);
          buffer = buffer.slice(end + 4 + length);
          this.receive(jpeg, Number(headers["x-frame"] || 0), headers["x-tracks"]);
        }
      }
    }

    async receive(jpeg, frame, tracksHeader) {
      let snapshot = null;
      try { snapshot = tracksHeader ? JSON.parse(tracksHeader) : null; } catch { snapshot = null; }
      if (snapshot && snapshot.frame !== undefined && snapshot.frame !== this.lastSnapshotFrame) {
        this.lastSnapshotFrame = snapshot.frame;
        if (snapshot.t > 0) this.fps = snapshot.frame / snapshot.t;
        Object.assign(this.tracks, snapshot.tracks || {});
        const seen = new Set();
        for (const box of snapshot.boxes || []) {
          seen.add(box[0]);
          const past = this.history.get(box[0]) || [];
          this.history.set(box[0], [past[past.length - 1], {frame: snapshot.frame, box}].filter(Boolean));
        }
        const hold = Math.max(1, this.fps * HOLD_SECONDS);
        for (const [id, past] of [...this.history]) {
          if (!seen.has(id) && snapshot.frame - past[past.length - 1].frame > hold) this.history.delete(id);
        }
      }
      let bitmap;
      try { bitmap = await createImageBitmap(new Blob([jpeg], {type: "image/jpeg"})); } catch { return; }
      if (this.latest && this.latest.frame > frame) { bitmap.close(); return; }  // out of order
      if (this.latest) this.latest.bitmap.close();
      this.latest = {bitmap, frame};
      this.dirty = true;
      const now = performance.now();
      this.fpsWindow.push(now);
      while (this.fpsWindow.length && now - this.fpsWindow[0] > 1000) this.fpsWindow.shift();
      this.displayFps = this.fpsWindow.length;
    }

    /** Boxes moved to the displayed frame using each track's last observed motion. */
    predicted(frame) {
      const maxAhead = Math.max(1, this.fps * 0.5);  // never extrapolate more than 0.5 s
      const boxes = [];
      for (const [, past] of this.history) {
        const last = past[past.length - 1];
        if (last.frame !== this.lastSnapshotFrame) { boxes.push(last.box); continue; }  // held, not moved
        const ahead = Math.max(-maxAhead, Math.min(maxAhead, frame - last.frame));
        if (past.length < 2 || ahead === 0) { boxes.push(last.box); continue; }
        const first = past[0], span = last.frame - first.frame;
        if (span <= 0 || span > this.fps) { boxes.push(last.box); continue; }
        const moved = [last.box[0]];
        for (let i = 1; i < last.box.length; i++) {
          const velocity = i < first.box.length ? (last.box[i] - first.box[i]) / span : 0;
          moved.push(last.box[i] + velocity * ahead);
        }
        boxes.push(moved);
      }
      return boxes;
    }

    loop() {
      if (this.dirty && this.latest) {
        this.dirty = false;
        const {bitmap, frame} = this.latest;
        if (this.canvas.width !== bitmap.width || this.canvas.height !== bitmap.height) {
          this.canvas.width = bitmap.width; this.canvas.height = bitmap.height;
        }
        this.ctx.drawImage(bitmap, 0, 0);
        const r = {x: 0, y: 0, w: bitmap.width, h: bitmap.height};
        draw(this.ctx, r, this.predicted(frame), this.tracks, this.getStyle(), this.getRoi());
        this.frames++;
      }
      if (this.running || this.dirty) requestAnimationFrame(this.loop);
    }
  }

  function indexOf(bytes, pattern) {
    outer: for (let i = 0; i <= bytes.length - pattern.length; i++) {
      for (let j = 0; j < pattern.length; j++) if (bytes[i + j] !== pattern[j]) continue outer;
      return i;
    }
    return -1;
  }

  function parseHeaders(text) {
    const headers = {};
    for (const line of text.split("\r\n")) {
      const colon = line.indexOf(":");
      if (colon > 0) headers[line.slice(0, colon).trim().toLowerCase()] = line.slice(colon + 1).trim();
    }
    return headers;
  }

  // ── Playback: recorded timeline drawn over the <video> ───────────────────
  // Seconds between two analyzed frames that may be interpolated. A busy CPU leaves gaps
  // of 0.5-2 s; ByteTrack keeps the vehicle's id across them, so its box is interpolated.
  const MAX_GAP = 2.0;
  const NEAR = 0.6;     // without a frame on both sides, the nearest one is used this far

  /** Analyzed frames sorted by time: boxes per frame, optional per-frame track info. */
  class FrameStore {
    /** hold: seconds a missed track keeps its box; near: how far the nearest frame may be. */
    constructor(hold = HOLD_SECONDS, near = NEAR) {
      this.hold = hold; this.near = near; this.times = []; this.frames = []; this.infos = [];
    }

    get size() { return this.times.length; }

    index(t) {  // first analyzed frame with time >= t
      let lo = 0, hi = this.times.length;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (this.times[mid] < t) lo = mid + 1; else hi = mid; }
      return lo;
    }

    /** Insert keeping time order; a frame at (almost) the same time is replaced. */
    put(t, boxes, info = null) {
      const i = this.index(t - 0.02);
      if (i < this.times.length && Math.abs(this.times[i] - t) < 0.02) {
        this.frames[i] = boxes; this.infos[i] = info; return;
      }
      this.times.splice(i, 0, t); this.frames.splice(i, 0, boxes); this.infos.splice(i, 0, info);
    }

    append(t, boxes) { this.times.push(t); this.frames.push(boxes); this.infos.push(null); }

    /** Frames around t that can be drawn: two to interpolate between, or the nearest one. */
    around(t) {
      const i = this.index(t);
      const prev = i > 0 ? i - 1 : -1, next = i < this.times.length ? i : -1;
      if (prev >= 0 && next >= 0 && this.times[next] - this.times[prev] <= MAX_GAP) return {prev, next};
      const near = [prev, next].filter(k => k >= 0 && Math.abs(this.times[k] - t) <= this.near);
      return near.length ? {near: near[0]} : null;
    }

    covers(t) { return this.around(t) !== null; }

    boxesAt(t) {
      const at = this.around(t);
      if (!at) return [];
      let boxes;
      const last = this.times.length - 1;
      // Tracks keep ids across timeline frames only; on-demand frames (hold 0) are not moved.
      if (this.hold > 0 && at.near === last && t > this.times[last] && last > 0) boxes = this.ahead(t);
      else if (at.near !== undefined) boxes = [...this.frames[at.near]];
      else {
        const span = this.times[at.next] - this.times[at.prev];
        boxes = interpolate(this.frames[at.prev], this.frames[at.next], span > 0 ? (t - this.times[at.prev]) / span : 0);
      }
      // Keep tracks the detector missed for a moment, from earlier analyzed frames.
      const seen = new Set(boxes.map(box => box[0]));
      for (let k = this.index(t) - 1; k >= 0 && t - this.times[k] <= this.hold; k--) {
        for (const box of this.frames[k]) if (!seen.has(box[0])) { seen.add(box[0]); boxes.push(box); }
      }
      return boxes;
    }

    /**
     * Boxes past the newest analyzed frame (playing right behind a running
     * analysis): each track moves on with its speed between the last two frames.
     */
    ahead(t) {
      const last = this.times.length - 1, before = last - 1;
      const span = this.times[last] - this.times[before];
      const step = Math.min(t - this.times[last], this.near);
      if (span <= 0 || span > MAX_GAP) return [...this.frames[last]];
      const earlier = new Map(this.frames[before].map(box => [box[0], box]));
      return this.frames[last].map(box => {
        const old = earlier.get(box[0]);
        if (!old) return box;
        const moved = [box[0]];
        for (let i = 1; i < box.length; i++) {
          moved.push(i < old.length ? box[i] + (box[i] - old[i]) / span * step : box[i]);
        }
        return moved;
      });
    }

    /** Track info stored with the frame nearest to t (frames analyzed on demand). */
    infoAt(t) {
      const i = this.index(t);
      const k = [i - 1, i].filter(j => j >= 0 && j < this.times.length)
        .sort((a, b) => Math.abs(this.times[a] - t) - Math.abs(this.times[b] - t))[0];
      return k === undefined ? {} : (this.infos[k] || {});
    }
  }

  class PlaybackOverlay {
    constructor(video, canvas, getStyle) {
      this.video = video; this.canvas = canvas; this.ctx = canvas.getContext("2d");
      this.getStyle = getStyle;
      this.reset();
      this.redraw = () => this.render(this.video.currentTime);
      for (const name of ["seeked", "loadeddata", "pause", "play"]) video.addEventListener(name, this.redraw);
      window.addEventListener("resize", this.redraw);
      this.watch();
    }

    reset() {
      this.timeline = new FrameStore();  // from the background analysis (/api/tracks)
      // Frames analyzed on demand where the timeline has none. Their ids are per frame, so no
      // hold; a result arrives ~0.3 s after its frame, so the nearest one may be up to 1 s away.
      this.local = new FrameStore(0, 1.0);
      this.tracks = {}; this.roi = null;
      this.lastFrame = -1; this.complete = false; this.revision = null;
    }

    get times() { return this.timeline.times; }

    watch() {
      const video = this.video;
      if (video.requestVideoFrameCallback) {
        video.requestVideoFrameCallback((now, metadata) => { this.render(metadata.mediaTime); this.watch(); });
      } else {
        requestAnimationFrame(() => { if (!video.paused) this.render(video.currentTime); this.watch(); });
      }
    }

    /** Load new boxes from /api/tracks; only frames after the last one received. */
    async refresh() {
      if (this.complete || this.loading) return;
      this.loading = true;
      try { await this.load(); } finally { this.loading = false; }
    }

    async load() {
      const response = await fetch(`/api/tracks?since=${this.lastFrame}`, {cache: "no-store"});
      if (!response.ok) return;
      const data = await response.json();
      if (data.revision !== this.revision) {
        const partial = this.lastFrame !== -1;  // asked with an old source's "since"
        this.reset();
        this.revision = data.revision;
        if (partial) return this.load();
      }
      for (const [frame, t, boxes] of data.frames) {
        if (frame <= this.lastFrame) continue;
        this.timeline.append(t, boxes); this.lastFrame = frame;
      }
      Object.assign(this.tracks, data.tracks);
      this.roi = data.roi; this.complete = data.complete;
      this.redraw();
    }

    /** True when the background analysis has boxes for time t. */
    covers(t) { return this.timeline.covers(t); }

    /** True when boxes can be drawn at t, from the timeline or an on-demand analysis. */
    hasBoxes(t) { return this.timeline.covers(t) || this.local.covers(t); }

    /** Store boxes of a frame analyzed on demand (ids are per frame, info goes with it). */
    addLocal(t, boxes, info, roi) {
      this.local.put(t, boxes, info);
      if (roi !== undefined && this.roi === null) this.roi = roi;
      if (Math.abs(this.video.currentTime - t) < 1) this.redraw();
    }

    boxesAt(t) {
      return this.timeline.covers(t) ? this.timeline.boxesAt(t) : this.local.boxesAt(t);
    }

    render(t) {
      const video = this.video, canvas = this.canvas;
      if (video.hidden) return;
      const dpr = window.devicePixelRatio || 1;
      const w = Math.round(video.clientWidth * dpr), h = Math.round(video.clientHeight * dpr);
      if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; }
      canvas.style.width = `${video.clientWidth}px`; canvas.style.height = `${video.clientHeight}px`;
      canvas.style.left = `${video.offsetLeft}px`; canvas.style.top = `${video.offsetTop}px`;
      this.ctx.clearRect(0, 0, w, h);
      const r = containRect(w, h, video.videoWidth, video.videoHeight);
      if (this.timeline.covers(t)) {
        draw(this.ctx, r, this.timeline.boxesAt(t), this.tracks, this.getStyle(), this.roi);
      } else if (this.local.covers(t)) {
        draw(this.ctx, r, this.local.boxesAt(t), this.local.infoAt(t), this.getStyle(), this.roi);
      }
    }

    clear() { this.ctx.clearRect(0, 0, this.canvas.width, this.canvas.height); }
  }

  return {draw, interpolate, containRect, FrameStore, LivePlayer, PlaybackOverlay};
})();
