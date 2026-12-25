// /camera: edit the camera source, then route to the video recognition page.
const $ = (selector) => document.querySelector(selector);
const form = $("#camera-form");
const field = (name) => form.elements[name];

function currentSource() {
  const kind = field("source_kind").value;
  const source = {kind};
  if (kind === "url") {
    source.url = field("url").value.trim();
    source.source_mode = field("source_mode").value;
  } else {
    for (const name of CameraSource.FIELDS) {
      if (name.startsWith("ip_cam_")) source[name] = field(name).value.trim();
    }
    source.ip_cam_password = field("ip_cam_password").value;  // passwords may contain spaces
  }
  return source;
}

function fill(source) {
  if (!source || source.kind === "none") return;
  field("source_kind").value = source.kind === "url" ? "url" : "ipcam";
  for (const name of CameraSource.FIELDS) {
    if (source[name] !== undefined && source[name] !== "") field(name).value = source[name];
  }
}

function sync() {
  const url = field("source_kind").value === "url";
  $("#url-fields").hidden = !url;
  $("#ipcam-fields").hidden = url;
  field("ip_cam_path").disabled = field("ip_cam_brand").value !== "custom";
  $("#preview").textContent = CameraSource.maskedUrl(currentSource()) || "Chưa đủ thông tin";
}

function validate(source) {
  if (source.kind === "url") {
    if (!source.url) return "Nhập URL stream hoặc trang web.";
    // Same schemes as video/ip_camera.py STREAM_SCHEMES; the server re-validates.
    if (!/^(rtsps?|https?):\/\//i.test(source.url)) {
      return "URL phải bắt đầu bằng rtsp://, rtsps://, http:// hoặc https://.";
    }
    return "";
  }
  if (!source.ip_cam_host) return "Nhập IP hoặc host của camera IP.";
  if (!CameraSource.rtspPath(source)) return "Nhập Path RTSP cho mẫu camera Khác.";
  return "";
}

async function loadDefaults() {
  const stored = CameraSource.load();
  if (stored && stored.kind !== "none") {
    fill(stored);
    return;
  }
  // First visit in this tab: start from the camera configured in .env (never includes the password).
  try {
    const response = await fetch("/api/config");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const config = await response.json();
    if (config.ip_cam_url && !config.ip_cam_host) {
      fill({kind: "url", url: config.ip_cam_url, source_mode: "auto"});
    } else {
      fill({kind: "ipcam", ...config});
    }
  } catch (error) {
    $("#error").textContent = `Không tải được cấu hình camera mặc định: ${error.message}`;
  }
}

form.addEventListener("input", sync);
form.addEventListener("change", sync);
form.onsubmit = (event) => {
  event.preventDefault();
  const source = currentSource();
  const problem = validate(source);
  $("#error").textContent = problem;
  if (problem) return;
  CameraSource.save(source);
  window.location.href = "/?source=camera";
};
$("#clear").onclick = () => {
  CameraSource.clear();
  window.location.href = "/";
};
loadDefaults().then(sync);
