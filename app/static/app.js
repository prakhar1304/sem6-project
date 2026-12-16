const feed = document.getElementById("feed");
const hint = document.getElementById("feedHint");
const banner = document.getElementById("banner");

document.getElementById("startBtn").onclick = () => {
  feed.src = "/video_feed?t=" + Date.now();
  feed.hidden = false;
  hint.hidden = true;
};

document.getElementById("stopBtn").onclick = async () => {
  await fetch("/stop", { method: "POST" });
  feed.removeAttribute("src");
  feed.hidden = true;
  hint.hidden = false;
};

function renderEvents(events) {
  const tbody = document.getElementById("events");
  if (!events.length) return;
  tbody.innerHTML = events.map(e => `
    <tr><td>${e.time}</td><td>${e.source}</td><td class="tag-fire">${e.labels}</td>
    <td>${e.conf}</td><td>${e.alert ? "sent" : "—"}</td></tr>`).join("");
}

async function poll() {
  try {
    const s = await (await fetch("/status")).json();
    document.getElementById("fps").textContent = s.fps;
    document.getElementById("ms").textContent = s.inference_ms;
    document.getElementById("nDet").textContent = s.live ? s.detections.length : 0;
    const hit = s.live && s.detections.length > 0;
    banner.className = "banner " + (hit ? "alert" : "ok");
    banner.textContent = hit
      ? "🔥 " + [...new Set(s.detections.map(d => d.label))].join(" + ") + " detected"
      : "No fire detected";
    renderEvents(s.events);
  } catch (_) { /* server restarting */ }
}
setInterval(poll, 1000);

document.getElementById("uploadForm").onsubmit = async (ev) => {
  ev.preventDefault();
  const out = document.getElementById("uploadResult");
  const file = document.getElementById("file").files[0];
  if (!file) return;
  out.innerHTML = `<p class="muted">Running detection on ${file.name}…</p>`;
  const body = new FormData();
  body.append("file", file);
  const res = await fetch("/detect", { method: "POST", body });
  const data = await res.json();
  if (!res.ok) { out.innerHTML = `<p class="tag-fire">${data.error}</p>`; return; }
  if (data.type === "image") {
    const list = data.detections.length
      ? data.detections.map(d => `<li>${d.label} — ${(d.conf * 100).toFixed(1)}%</li>`).join("")
      : "<li>No fire or smoke detected</li>";
    out.innerHTML = `<img src="${data.url}" alt="result"><ul>${list}</ul><p class="muted">${data.inference_ms} ms</p>`;
  } else {
    const counts = Object.entries(data.counts).map(([k, v]) => `${k}: ${v}`).join(", ") || "none";
    out.innerHTML = `<video src="${data.url}" controls></video>
      <ul><li>${data.frames_with_detection} of ${data.frames} frames contain fire/smoke</li><li>Boxes — ${counts}</li></ul>`;
  }
  poll();
};
