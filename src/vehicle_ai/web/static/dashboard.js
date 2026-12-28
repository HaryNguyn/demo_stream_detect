// Dashboard: reading statistics from /api/dashboard (image runs and video analysis).
const $ = (selector) => document.querySelector(selector);
const percent = new Intl.NumberFormat("vi-VN", {style: "percent", maximumFractionDigits: 1});
const number = new Intl.NumberFormat("vi-VN", {maximumFractionDigits: 1});
const pct = (value) => value == null ? "—" : percent.format(value);
const text = (selector, value) => { $(selector).textContent = value; };

// Status colors carry meaning with an icon and a label, never alone.
const OUTCOMES = [
  {key: "correct", label: "Đúng", icon: "✓", color: "#0aac23"},
  {key: "wrong", label: "Sai", icon: "✗", color: "#dc3c3d"},
  {key: "unread", label: "Chưa đọc được", icon: "?", color: "#fbb315"},
];
const VIDEO_OUTCOMES = [
  OUTCOMES[0], OUTCOMES[1],
  {key: "extra", label: "Ngoài đáp án", icon: "+", color: "#8f9bb3"},
  {key: "missed", label: "Bị sót", icon: "?", color: "#fbb315"},
];
const KIND_LABELS = {wrong: "✗ Đọc sai", extra: "+ Ngoài đáp án", missed: "? Bị sót"};
const STATUS_LABELS = {confirmed: "Đã chốt", low: "Chưa chốt"};

function cell(value) {
  const td = document.createElement("td");
  td.textContent = value;
  return td;
}

function renderOutcome(prefix, outcomes, counts) {
  const total = outcomes.reduce((sum, o) => sum + counts[o.key], 0);
  $(`#${prefix}outcome`).hidden = !total;
  if (!total) return;
  const bar = $(`#${prefix}outcome-bar`);
  bar.setAttribute("aria-label", outcomes.map((o) => `${o.label} ${counts[o.key]}`).join(", "));
  bar.replaceChildren(...outcomes.filter((o) => counts[o.key]).map((o) => {
    const part = document.createElement("span");
    part.style.flexGrow = counts[o.key];
    part.style.background = o.color;
    part.title = `${o.label}: ${counts[o.key]} (${pct(counts[o.key] / total)})`;
    return part;
  }));
  $(`#${prefix}outcome-legend`).replaceChildren(...outcomes.map((o) => {
    const item = document.createElement("li");
    const swatch = document.createElement("span");
    swatch.className = "dash-swatch";
    swatch.style.background = o.color;
    item.append(swatch, `${o.icon} ${o.label}: ${counts[o.key]} (${pct(counts[o.key] / total)})`);
    return item;
  }));
}

function clock(seconds) {
  const whole = Math.round(seconds);
  return `${Math.floor(whole / 60)}:${String(whole % 60).padStart(2, "0")}`;
}

function renderSources(sources, current) {
  const select = $("#source");
  select.replaceChildren(...sources.map((source) => {
    const option = document.createElement("option");
    option.value = source.key;
    option.textContent = `${source.name || "(không tên)"} · ${source.vehicles} xe`;
    option.selected = source.key === current;
    return option;
  }));
  select.disabled = !sources.length;
  $("#video-truth").disabled = !sources.length;
}

function renderRuns(runs, current) {
  const select = $("#run");
  select.replaceChildren(...runs.map((run) => {
    const option = document.createElement("option");
    const started = run.started_at ? new Date(run.started_at).toLocaleString("vi-VN") : "";
    option.value = run.run_id;
    option.textContent = `${started} · ${run.images} ảnh${run.has_truth ? " · có nhãn chuẩn" : ""}`;
    option.selected = run.run_id === current;
    return option;
  }));
  select.disabled = !runs.length;
  $("#truth").disabled = !runs.length;
}

function renderImage(image) {
  if (!image) {
    text("#image-status", "Chưa có lượt nhận diện ảnh nào. Hãy chạy ở trang Nhận diện từ ảnh.");
    return;
  }
  const ok = image.images - image.errors;
  text("#read-rate", pct(image.read_rate));
  text("#read-sub", `${image.read}/${ok} ảnh đọc được biển${image.errors ? ` · ${image.errors} ảnh lỗi` : ""}`);
  text("#accuracy", pct(image.accuracy));
  text("#accuracy-sub", image.labeled
    ? `${image.correct}/${image.labeled} ảnh có nhãn đúng · khi đọc được: ${pct(image.accuracy_when_read)}`
    : "Tải nhãn chuẩn Excel để tính");
  text("#confidence", image.confidence_mean == null ? "—" : percent.format(image.confidence_mean));
  text("#confidence-sub", image.confidence_mean == null ? "Chưa có điểm OCR"
    : `${pct(image.confidence_high_share)} biển đạt điểm ≥ 90%`);
  text("#speed", image.mean_ms == null ? "—" : `${number.format(image.mean_ms)} ms/ảnh`);
  text("#speed-sub", image.mean_ms == null ? "" : `Trung vị ${number.format(image.median_ms)} ms · p95 ${number.format(image.p95_ms)} ms · ${number.format(image.images_per_second)} ảnh/giây`);

  const notes = [];
  if (image.truth_labels && !image.labeled) notes.push(`Có ${image.truth_labels} nhãn nhưng không ghép được với tên ảnh của lượt này.`);
  if (image.text_missing) notes.push(`${image.text_missing} ảnh thuộc lượt chạy cũ chưa lưu chuỗi biển, không tính được độ chính xác và độ tin cậy; hãy chạy lại lượt này.`);
  text("#image-status", notes.join(" "));

  renderOutcome("", OUTCOMES, {correct: image.correct, wrong: image.wrong, unread: image.unread});

  const mistakes = image.mistakes || [];
  $("#mistakes-box").hidden = !mistakes.length;
  text("#mistakes-title", `Ảnh đọc sai hoặc chưa đọc (${mistakes.length})`);
  $("#mistakes").replaceChildren(...mistakes.map((item) => {
    const row = document.createElement("tr");
    row.append(cell(item.filename), cell(item.expected), cell(item.predicted || "—"),
      cell(item.score == null ? "—" : percent.format(item.score)),
      cell(item.kind === "wrong" ? "✗ Sai" : "? Chưa đọc được"));
    return row;
  }));
}

function renderVideo(video, sources) {
  renderSources(sources, video.source);
  text("#video-status", sources.length ? "" : "Chưa có kết quả video. Hãy phân tích video ở trang Nhận diện video.");
  const truth = video.truth;
  text("#v-recall", truth ? pct(truth.recall) : "—");
  text("#v-recall-sub", truth
    ? `${truth.correct}/${truth.answers} xe trong đáp án đọc đúng · ${truth.correct_confirmed} đã chốt`
    : "Tải đáp án Excel để tính");
  text("#v-precision", truth ? pct(truth.precision) : "—");
  text("#v-precision-sub", truth
    ? `${truth.correct}/${truth.plated} biển hệ thống trả về khớp đáp án`
    : `${video.plated} xe có biển`);
  text("#v-confirmed", pct(video.confirmed_share));
  text("#v-confirmed-sub", `${video.confirmed}/${video.plated} biển đạt đủ điều kiện chốt`);
  renderOutcome("v-", VIDEO_OUTCOMES, truth
    ? {correct: truth.correct, wrong: truth.wrong, extra: truth.extra, missed: truth.missed}
    : {correct: 0, wrong: 0, extra: 0, missed: 0});
  const mistakes = truth?.mistakes || [];
  $("#v-mistakes-box").hidden = !mistakes.length;
  text("#v-mistakes-title", `Xe đọc sai, ngoài đáp án hoặc bị sót (${mistakes.length})`);
  $("#v-mistakes").replaceChildren(...mistakes.map((item) => {
    const row = document.createElement("tr");
    const when = item.seconds != null ? `giây ${clock(item.seconds)} video` : (item.time || "—");
    row.append(cell(item.expected || "—"), cell(item.predicted || "—"), cell(when),
      cell(STATUS_LABELS[item.status] || "—"), cell(KIND_LABELS[item.kind]));
    return row;
  }));
  text("#v-confidence", video.confidence_mean == null ? "—" : percent.format(video.confidence_mean));
  text("#v-speed", video.effective_fps == null ? "—" : `${number.format(video.effective_fps)} khung/giây`);
  text("#v-speed-sub", video.frames
    ? `Phân tích ${pct(video.analyzed_share)} khung (${video.analyzed_frames}/${video.frames})` : "");
}

function render(data) {
  renderRuns(data.runs, data.image?.run_id);
  renderImage(data.image);
  renderVideo(data.video, data.sources || []);
}

async function load(run, source = $("#source").value) {
  const query = new URLSearchParams();
  if (run) query.set("run", run);
  if (source) query.set("source", source);
  const response = await fetch(`/api/dashboard?${query}`);
  const data = await response.json();
  if (!response.ok) throw new Error(data.error || response.statusText);
  render(data);
}

function report(error) { text("#image-status", `Không tải được thống kê: ${error.message}`); }
function reportVideo(error) { text("#video-status", `Không đối soát được: ${error.message}`); }

$("#run").addEventListener("change", (event) => load(event.target.value).catch(report));
$("#refresh").addEventListener("click", () => load($("#run").value).catch(report));
$("#source").addEventListener("change", () => load($("#run").value).catch(reportVideo));
$("#video-truth").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const body = new FormData();
  body.append("file", file);
  try {
    const response = await fetch(`/api/dashboard/video-truth?source=${encodeURIComponent($("#source").value)}`, {method: "POST", body});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || response.statusText);
    render(data);
  } catch (error) {
    reportVideo(error);
  } finally {
    event.target.value = "";
  }
});
$("#truth").addEventListener("change", async (event) => {
  const file = event.target.files[0];
  if (!file) return;
  const body = new FormData();
  body.append("file", file);
  try {
    const response = await fetch(`/api/dashboard/truth?run=${encodeURIComponent($("#run").value)}`, {method: "POST", body});
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || response.statusText);
    render(data);
  } catch (error) {
    report(error);
  } finally {
    event.target.value = "";
  }
});
load().catch(report);
