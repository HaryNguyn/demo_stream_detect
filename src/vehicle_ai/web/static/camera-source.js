// Camera source shared by /camera (edit) and / (video recognition).
// The selection lives in sessionStorage: it survives navigation inside this tab
// and disappears when the tab closes. It is never put in a URL or sent to
// /api/config, because it may hold the camera password.
const CameraSource = (() => {
  const KEY = "vehicleAI.cameraSource";
  const FIELDS = ["ip_cam_host", "ip_cam_port", "ip_cam_user", "ip_cam_password", "ip_cam_brand",
                  "ip_cam_channel", "ip_cam_stream", "ip_cam_path", "url", "source_mode"];

  function load() {
    try { return JSON.parse(sessionStorage.getItem(KEY) || "null"); } catch { return null; }
  }
  function save(source) { sessionStorage.setItem(KEY, JSON.stringify(source)); }
  // "cleared" keeps the .env camera from coming back after the user removed it.
  function clear() { save({kind: "none"}); }

  function rtspPath(source) {
    const channel = source.ip_cam_channel || "1";
    const main = (source.ip_cam_stream || "main") === "main";
    let path = (source.ip_cam_path || "").trim();
    if (!path) {
      if (source.ip_cam_brand === "custom") return "";
      path = source.ip_cam_brand === "dahua"
        ? `/cam/realmonitor?channel=${channel}&subtype=${main ? 0 : 1}`
        : `/Streaming/Channels/${channel}0${main ? 1 : 2}`;
    }
    return path.startsWith("/") ? path : `/${path}`;
  }

  // Same URL the server builds from the ip_cam_* fields; shown with the password masked.
  function maskedUrl(source) {
    if (!source || source.kind === "none") return "";
    if (source.kind === "url") return mask(source.url || "");
    const host = (source.ip_cam_host || "").trim();
    const path = rtspPath(source);
    if (!host || !path) return "";
    const auth = source.ip_cam_user ? `${source.ip_cam_user}:***@` : "";
    return `rtsp://${auth}${host}:${source.ip_cam_port || "554"}${path}`;
  }

  function mask(url) {
    return url.replace(/^([a-z][a-z0-9+.-]*:\/\/)([^@/]*)@/i, (_, scheme, auth) =>
      `${scheme}${auth.includes(":") ? auth.split(":")[0] + ":***" : auth}@`);
  }

  function describe(source) {
    if (!source || source.kind === "none") return "";
    if (source.kind === "url") {
      return `${source.source_mode === "webpage" ? "Trang web" : "URL stream"} · ${mask(source.url || "")}`;
    }
    const brand = {hikvision: "Hikvision", dahua: "Dahua", custom: "Camera"}[source.ip_cam_brand] || "Camera";
    return `${brand} ${source.ip_cam_host}:${source.ip_cam_port || "554"} · kênh ${source.ip_cam_channel || "1"}`
      + ` · luồng ${source.ip_cam_stream === "sub" ? "sub" : "main"}`;
  }

  // Form fields /api/analyze expects for this source; the others are sent empty.
  function formValues(source) {
    const values = Object.fromEntries(FIELDS.map(name => [name, ""]));
    values.source_mode = "auto";
    if (!source || source.kind === "none") return values;
    if (source.kind === "url") {
      values.url = source.url || "";
      values.source_mode = source.source_mode === "webpage" ? "webpage" : "auto";
      return values;
    }
    for (const name of FIELDS) if (name.startsWith("ip_cam_")) values[name] = source[name] || "";
    return values;
  }

  return {FIELDS, load, save, clear, maskedUrl, describe, formValues, rtspPath};
})();
