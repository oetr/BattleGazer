from _markdown_bundle import MARKDOWN_LIBRARIES
from _qt_webchannel import QT_WEBCHANNEL_JS


STYLES = r'''
:root {
  color-scheme: dark;
  --page: #101319;
  --bar: #171b23;
  --agent: #1b222c;
  --user: #21363a;
  --line: #28303a;
  --text: #edf1f6;
  --muted: #929dab;
  --accent: #78d3c0;
  --error: #f17e82;
}
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; background: var(--page); color: var(--text);
  font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif; }
body { overflow: hidden; }
#app { height: 100%; display: flex; flex-direction: column; }
.toolbar { min-height: 62px; flex: none; display: flex; align-items: center; gap: 12px; padding: 0 20px;
  background: var(--bar); border-bottom: 1px solid var(--line); }
.brand-wrap { display: flex; min-width: 0; flex-direction: column; }
.brand { overflow: hidden; font-weight: 650; letter-spacing: .01em; font-size: 15px; text-overflow: ellipsis; white-space: nowrap; }
.sub { margin-top: 2px; color: var(--muted); font-size: 11px; }
.spacer { flex: 1; }
.voice-status { display: flex; align-items: center; gap: 8px; color: var(--muted); font-size: 12px; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: #798392; }
.dot.active { background: var(--accent); box-shadow: 0 0 0 3px #78d3c022; }
.dot.error { background: var(--error); }
button { color: inherit; font: inherit; }
.mic { display: flex; align-items: center; gap: 8px; padding: 9px 13px; border: 1px solid #3a4651;
  border-radius: 11px; background: #222a34; cursor: pointer; font-size: 13px; }
.mic:hover { background: #2b3540; border-color: #566372; }
.mic.muted { color: #ffd3d2; border-color: #69444a; background: #33252a; }
.mic.pending { outline: 1px dashed #efb369; outline-offset: 2px; }
.mic svg { width: 17px; height: 17px; fill: none; stroke: currentColor; stroke-width: 1.8;
  stroke-linecap: round; stroke-linejoin: round; }
.mic .slash { display: none; }
.mic.muted .slash { display: block; }
.feed { position: relative; flex: 1; overflow: auto; overscroll-behavior: contain; scrollbar-color: #3c4652 transparent;
  scrollbar-width: thin; padding: 16px clamp(14px, 4vw, 56px) 22px; }
.stream { display: block; max-width: 1100px; margin: 0 auto; }
.entry { display: flex; width: 100%; margin-bottom: 12px; animation: appear .16s ease-out; }
.entry.agent { justify-content: flex-start; }
.entry.user { justify-content: flex-end; }
.bubble { min-width: 0; max-width: 100%; overflow-wrap: anywhere; white-space: pre-wrap;
  word-break: break-word; line-height: 1.5; font-size: 12.5px; }
.entry.agent .bubble { width: 100%; max-width: 100%; padding: 0; border: none; border-radius: 0;
  background: none; white-space: normal; }
.entry.user .bubble { width: fit-content; max-width: min(68%, 680px); padding: 8px 11px; border-radius: 10px;
  background: var(--user); white-space: pre-wrap; }
.message-text { display: block; min-width: 0; }
.agent .bubble p { margin: 0 0 8px; }
.agent .bubble p:last-child { margin-bottom: 0; }
.agent .bubble h1, .agent .bubble h2, .agent .bubble h3,
.agent .bubble h4, .agent .bubble h5, .agent .bubble h6 { line-height: 1.3; margin: 12px 0 6px; }
.agent .bubble h1 { font-size: 1.35em; }
.agent .bubble h2 { font-size: 1.22em; }
.agent .bubble h3 { font-size: 1.1em; }
.agent .bubble h4, .agent .bubble h5, .agent .bubble h6 { font-size: 1em; }
.agent .bubble h1:first-child, .agent .bubble h2:first-child, .agent .bubble h3:first-child,
.agent .bubble h4:first-child, .agent .bubble h5:first-child, .agent .bubble h6:first-child { margin-top: 0; }
.agent .bubble ul, .agent .bubble ol { margin: 4px 0 8px; padding-left: 22px; }
.agent .bubble li { padding-left: 1px; }
.agent .bubble li + li { margin-top: 2px; }
.agent .bubble blockquote { margin: 8px 0; padding-left: 10px; border-left: 2px solid #52616f; color: var(--muted); }
.agent .bubble blockquote p { margin-bottom: 4px; }
.agent .bubble pre { max-width: 100%; overflow-x: auto; margin: 7px 0; padding: 9px 10px; border-radius: 7px;
  background: #1a2029; white-space: pre; }
.agent .bubble code { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 11.5px; }
.agent .bubble pre code { font-size: 11.5px; }
.agent .bubble table { display: block; width: 100%; max-width: 100%; margin: 7px 0; overflow-x: auto;
  border-collapse: collapse; font-size: 11.5px; }
.agent .bubble th, .agent .bubble td { padding: 4px 7px; border: 1px solid var(--line); text-align: left; }
.agent .bubble th { background: #1a2029; font-weight: 600; }
.agent .bubble a { color: #8ed6c6; text-decoration: underline; text-underline-offset: 2px; }
.agent .bubble hr { border: 0; border-top: 1px solid var(--line); margin: 9px 0; }
.bubble.draft { color: #b7c1ca; border: 1px dashed #53636c; background: #1b2b30; }
.bubble.final { color: #c8d4d6; }
.speech-indicator { display: inline-block; width: 7px; height: 7px; margin: 0 7px 1px 0; border-radius: 50%;
  background: var(--accent); animation: pulse 1.2s ease-in-out infinite; }
.sent-mark { margin-left: 8px; color: #91b7ad; font-size: 10px; }
.tool-row { display: inline-flex; vertical-align: middle; align-items: center; justify-content: center;
  width: 22px; height: 22px; margin: 2px 3px 6px 0; padding: 2px; border-radius: 6px;
  color: #aeb8c4; cursor: default; animation: appear .16s ease-out; }
.tool-icon { display: block; width: 16px; height: 16px; flex: none; }
.tool-icon svg { display: block; width: 16px; height: 16px; fill: none; stroke: currentColor; stroke-width: 1.7;
  stroke-linecap: round; stroke-linejoin: round; }
.tool-row.running { color: var(--accent); animation: pulse 1.1s ease-in-out infinite; }
.tool-row.completed { color: #9ca9b7; }
.tool-row.failed { color: var(--error); background: #36272c; }
.tool-row.cancelled { color: #717b87; opacity: .65; }
.thinking-row { display: block; margin: 1px 0 8px; color: var(--muted); font-size: 11.5px; line-height: 1.35;
  overflow-wrap: anywhere; }
.jump { position: fixed; bottom: 76px; left: 50%; transform: translateX(-50%); padding: 9px 14px; border: 1px solid #41515a;
  border-radius: 999px; background: #23343a; color: #d7eee7; box-shadow: 0 8px 28px #0006; cursor: pointer; font-size: 12px; }
.jump:hover { background: #2b4449; }
.composer { display: flex; flex: none; gap: 10px; padding: 13px clamp(18px, 5vw, 76px); border-top: 1px solid var(--line);
  background: var(--bar); }
.composer textarea { flex: 1; min-width: 0; min-height: 40px; max-height: 140px; resize: none; overflow-y: auto;
  padding: 10px 14px; border: 1px solid #37414d; border-radius: 11px; outline: none;
  background: #11151b; color: var(--text); font: inherit; line-height: 1.4; }
.composer textarea:focus { border-color: #5d998b; }
.send { padding: 0 17px; border: 0; border-radius: 11px; background: #365e58; color: #e1f5ee; cursor: pointer; }
.send:hover { background: #477b70; }
@keyframes pulse { 50% { opacity: .45; } }
@keyframes appear { from { opacity: .5; transform: translateY(3px); } to { opacity: 1; transform: translateY(0); } }
'''


SCRIPT = r'''
(() => {
  const feed = document.getElementById("feed");
  const stream = document.getElementById("stream");
  const jump = document.getElementById("jump");
  const microphone = document.getElementById("mic");
  const input = document.getElementById("message-input");
  const rows = new Map();
  const models = new Map();
  let visibleIds = [];
  let pendingNewIds = [];
  let pendingEvents = [];
  let renderedStart = 0;
  let historyLength = 0;
  let loadingOlder = false;
  let loadingHistory = true;
  let initialized = false;
  let following = true;
  let api = null;
  let requestGeneration = 0;
  let requestedMuted = false;
  let acknowledgedMuted = false;

  const svgNamespace = "http://www.w3.org/2000/svg";
  const toolIconShapes = {
    screenshot_gaze: [["path", { d: "M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z" }],
      ["circle", { cx: "12", cy: "12", r: "3" }]],
    screenshot_pointer: [["path", { d: "M5 3 18 14l-6 1-3 6L5 3Z" }],
      ["path", { d: "M18 4v4m-2-2h4M19 17v4m-2-2h4" }]],
    screenshot_monitor: [["rect", { x: "3", y: "4", width: "18", height: "13", rx: "1.5" }],
      ["path", { d: "M8 21h8m-4-4v4" }]],
    desktop_state: [["rect", { x: "2.5", y: "4", width: "19", height: "15", rx: "2" }],
      ["path", { d: "M10 21h4m-2-2v2m0-13v5m0 3h.01" }]],
    move_pointer: [["path", { d: "M5 3 18 14l-6 1-3 6L5 3Z" }]],
    move_pointer_delta: [["path", { d: "M5 3 18 14l-6 1-3 6L5 3Z" }]],
    click: [["path", { d: "M7 3v10m0-6h3m-3 2h3m-3 2h3m2-5v8a4 4 0 0 1-8 0V9a4 4 0 0 1 8 0Z" }]],
    click_in_screenshot: [["path", { d: "M7 3v10m0-6h3m-3 2h3m-3 2h3m2-5v8a4 4 0 0 1-8 0V9a4 4 0 0 1 8 0Z" }]],
    scroll: [["path", { d: "m7 8 5-5 5 5M12 3v18m-5-5 5 5 5-5" }]],
    press_keys: [["rect", { x: "2.5", y: "5", width: "19", height: "14", rx: "2" }],
      ["path", { d: "M6 9h.01M9 9h.01M12 9h.01M15 9h.01M18 9h.01M6 12h.01M9 12h.01M12 12h.01M15 12h.01M18 12h.01M8 15h8" }]],
    type_text: [["rect", { x: "2.5", y: "5", width: "19", height: "14", rx: "2" }],
      ["path", { d: "M6 9h.01M9 9h.01M12 9h.01M15 9h.01M18 9h.01M6 12h.01M9 12h.01M12 12h.01M15 12h.01M18 12h.01M8 15h8" }]],
    draw_overlay: [["path", { d: "m14 5 5 5M4 20l4.5-1 11-11a2.1 2.1 0 0 0-3-3l-11 11L4 20Z" }]],
    clear_overlays: [["path", { d: "M3 14 13 4a2.8 2.8 0 0 1 4 0l4 4a2.8 2.8 0 0 1 0 4l-5 5H8l-5-3Zm0 0 6 6h8m-6-8 5 5" }]],
    other: [["path", { d: "M14 6a5 5 0 0 0-6 6l-5 5 4 4 5-5a5 5 0 0 0 6-6l-3 3-4-4 3-3Z" }]]
  };
  const atBottom = () => feed.scrollHeight - feed.scrollTop - feed.clientHeight < 48;
  const updateJump = () => { jump.hidden = following && pendingNewIds.length === 0; };
  const setText = (element, value) => { element.textContent = typeof value === "string" ? value : ""; };
  function createToolIcon(name) {
    const svg = document.createElementNS(svgNamespace, "svg");
    svg.setAttribute("viewBox", "0 0 24 24");
    svg.setAttribute("aria-hidden", "true");
    for (const [tag, attributes] of toolIconShapes[name] || toolIconShapes.other) {
      const shape = document.createElementNS(svgNamespace, tag);
      for (const [key, value] of Object.entries(attributes)) shape.setAttribute(key, value);
      svg.appendChild(shape);
    }
    return svg;
  }
  const agentStatusLabel = (status) => ({
    ready: "Ready", done: "Ready", thinking: "Thinking…", working: "Executing…",
    listening: "Waiting for input", waiting: "Waiting for input",
    error: "Attention needed", "tool error": "Attention needed", stopped: "Paused"
  })[String(status || "").toLowerCase()] || "Ready";

  function createRow(item) {
    if (item.type === "tool") {
      const row = document.createElement("div");
      const name = typeof item.name === "string" ? item.name : "tool";
      const status = typeof item.status === "string" ? item.status : "proposed";
      if (name === "thinking_about") {
        row.className = `thinking-row ${status}`;
        row.dataset.id = item.id;
        row.title = `${name} · ${status}`;
        setText(row, item.description);
        return row;
      }
      row.className = `tool-row ${status}`;
      row.dataset.id = item.id;
      const icon = document.createElement("span");
      icon.className = "tool-icon";
      icon.appendChild(createToolIcon(name));
      row.title = `${name} · ${status}`;
      row.setAttribute("aria-label", `${name} · ${status}`);
      row.appendChild(icon);
      return row;
    }
    const row = document.createElement("div");
    row.className = `entry ${item.role === "assistant" ? "agent" : "user"}`;
    row.dataset.id = item.id;
    const bubble = document.createElement("div");
    bubble.className = "bubble";
    if (item.type === "speech" && item.status === "draft") {
      bubble.classList.add("draft");
      const indicator = document.createElement("span");
      indicator.className = "speech-indicator";
      indicator.setAttribute("aria-label", "Live transcription");
      bubble.appendChild(indicator);
    } else if (item.type === "speech" && item.status === "final") {
      bubble.classList.add("final");
    }
    const text = document.createElement("div");
    text.className = "message-text";
    const messageText = typeof item.text === "string" ? item.text : "";
    if (item.type === "message" && item.role === "assistant") {
      text.innerHTML = DOMPurify.sanitize(marked.parse(messageText), { USE_PROFILES: { html: true } });
    } else {
      setText(text, messageText);
    }
    bubble.appendChild(text);
    if (item.type === "speech" && item.status === "sent") {
      const mark = document.createElement("span");
      mark.className = "sent-mark";
      mark.textContent = "sent";
      bubble.appendChild(mark);
    }
    row.appendChild(bubble);
    return row;
  }

  function removeRow(id) {
    const row = rows.get(id);
    if (row) row.remove();
    rows.delete(id);
    visibleIds = visibleIds.filter((visibleId) => visibleId !== id);
    pendingNewIds = pendingNewIds.filter((pendingId) => pendingId !== id);
  }

  function renderUpdate(item) {
    const previous = rows.get(item.id);
    if (!previous) return;
    const replacement = createRow(item);
    previous.replaceWith(replacement);
    rows.set(item.id, replacement);
  }

  function appendVisible(id, shouldScroll) {
    const item = models.get(id);
    if (!item || rows.has(id)) return;
    const row = createRow(item);
    rows.set(id, row);
    visibleIds.push(id);
    stream.appendChild(row);
    while (visibleIds.length > 180) {
      const oldest = visibleIds.shift();
      const oldRow = rows.get(oldest);
      if (oldRow) oldRow.remove();
      rows.delete(oldest);
      renderedStart += 1;
    }
    if (shouldScroll && following) feed.scrollTop = feed.scrollHeight;
  }

  function acceptEvent(item) {
    if (!item || typeof item.id !== "string") return;
    if (!initialized || loadingHistory) {
      pendingEvents.push(item);
      return;
    }
    if (item.type === "speech" && item.status === "clear") {
      models.delete(item.id);
      removeRow(item.id);
      updateJump();
      return;
    }
    const isNew = !models.has(item.id);
    models.set(item.id, item);
    if (!isNew) {
      renderUpdate(item);
      return;
    }
    if (following) {
      appendVisible(item.id, true);
    } else {
      pendingNewIds.push(item.id);
      api.getHistoryIndex(item.id, (index) => {
        if (index < 0 || !api) return;
        historyLength = Math.max(historyLength, index + 1);
        if (index < renderedStart) {
          pendingNewIds = pendingNewIds.filter((id) => id !== item.id);
          updateJump();
        }
      });
      updateJump();
    }
  }

  function parseResponse(raw) {
    return typeof raw === "string" ? JSON.parse(raw) : raw;
  }

  function requestOlder() {
    if (loadingOlder || renderedStart <= 0 || !api) return;
    loadingOlder = true;
    api.loadOlder(renderedStart, (raw) => {
      try {
        const response = parseResponse(raw);
        const batch = response.items || [];
        const anchor = stream.firstElementChild;
        const oldTop = anchor ? anchor.getBoundingClientRect().top : 0;
        const added = [];
        for (const item of batch) {
          models.set(item.id, item);
          if (visibleIds.includes(item.id)) renderUpdate(item);
          else added.push(item.id);
        }
        for (const id of added.reverse()) {
          const row = createRow(models.get(id));
          rows.set(id, row);
          visibleIds.unshift(id);
          stream.insertBefore(row, stream.firstChild);
        }
        renderedStart = Number(response.before) || 0;
        while (visibleIds.length > 180) {
          const newest = visibleIds.pop();
          const row = rows.get(newest);
          if (row) row.remove();
          rows.delete(newest);
        }
        if (anchor && anchor.isConnected) feed.scrollTop += anchor.getBoundingClientRect().top - oldTop;
      } catch (_) {
        loadingOlder = false;
      }
      loadingOlder = false;
    });
  }

  function requestNewer() {
    if (loadingOlder || !api || renderedStart + visibleIds.length >= historyLength) return;
    loadingOlder = true;
    api.loadNewer(renderedStart + visibleIds.length, (raw) => {
      try {
        const response = parseResponse(raw);
        const anchor = stream.lastElementChild;
        const oldBottom = anchor ? anchor.getBoundingClientRect().bottom : 0;
        const loadedIds = new Set();
        for (const item of response.items || []) {
          loadedIds.add(item.id);
          if (models.has(item.id) && rows.has(item.id)) {
            models.set(item.id, item);
            renderUpdate(item);
          } else {
            models.set(item.id, item);
            appendVisible(item.id, false);
          }
        }
        pendingNewIds = pendingNewIds.filter((id) => !loadedIds.has(id));
        historyLength = Math.max(historyLength, Number(response.after) || 0);
        if (!following && anchor && anchor.isConnected) {
          feed.scrollTop += anchor.getBoundingClientRect().bottom - oldBottom;
        }
      } catch (_) {
        loadingOlder = false;
      }
      loadingOlder = false;
    });
  }

  function applyInitialHistory(raw) {
    try {
      const response = parseResponse(raw);
      const items = response.items || [];
      const wasFollowing = following;
      models.clear();
      visibleIds = [];
      pendingNewIds = [];
      rows.clear();
      stream.replaceChildren();
      for (const item of items) models.set(item.id, item);
      renderedStart = Number(response.before) || 0;
      historyLength = Math.max(historyLength, renderedStart + items.length);
      for (const item of items) appendVisible(item.id, false);
      initialized = true;
      loadingHistory = false;
      const queued = pendingEvents;
      pendingEvents = [];
      for (const event of queued) acceptEvent(event);
      following = wasFollowing || following;
      if (following) feed.scrollTop = feed.scrollHeight;
      updateJump();
    } catch (_) {
      initialized = true;
      loadingHistory = false;
    }
  }

  function jumpToLatest() {
    if (!api) return;
    pendingNewIds = [];
    following = true;
    loadingHistory = true;
    api.getInitialHistory((raw) => {
      applyInitialHistory(raw);
      feed.scrollTop = feed.scrollHeight;
      following = true;
      updateJump();
    });
  }

  function setAgentStatus(status) {
    setText(document.getElementById("agent-status"), agentStatusLabel(status));
  }

  function setMetadata(data) {
    if (typeof data === "string") {
      try { data = JSON.parse(data); } catch (_) { data = {}; }
    }
    data = data || {};
    setText(document.getElementById("metadata-provider"),
      typeof data.provider === "string" && data.provider ? data.provider : "Provider");
    setText(document.getElementById("metadata-model"),
      typeof data.model === "string" && data.model ? data.model : "Model");
    const count = data.context_tokens;
    if (Number.isSafeInteger(count) && count >= 0) {
      const compact = count >= 1000 ? `${parseFloat((count / 1000).toFixed(1))}k` : String(count);
      setText(document.getElementById("metadata-context"), `≈${compact} tokens`);
    } else {
      setText(document.getElementById("metadata-context"), "Context unavailable");
    }
  }

  function setMicrophoneState(state, detail) {
    if (typeof state === "string") {
      try { state = JSON.parse(state); } catch (_) { state = {}; }
    }
    if (typeof state === "boolean") state = { muted: state, available: true, status: detail || "" };
    state = state || {};
    const generation = state.request_generation;
    if (Number.isInteger(generation) && generation < requestGeneration) return;
    if (Number.isInteger(generation)) requestGeneration = generation;
    acknowledgedMuted = typeof state.acknowledged_muted === "boolean"
      ? state.acknowledged_muted : !!state.muted;
    if (typeof state.requested_muted === "boolean") requestedMuted = state.requested_muted;
    else if (Number.isInteger(generation) && generation > 0) requestedMuted = acknowledgedMuted;
    const pending = state.pending === true;
    microphone.classList.toggle("muted", acknowledgedMuted);
    microphone.classList.toggle("pending", pending);
    microphone.setAttribute("aria-label", acknowledgedMuted ? "Unmute microphone" : "Mute microphone");
    microphone.title = acknowledgedMuted ? "Unmute microphone" : "Mute microphone";
    document.getElementById("mic-label").textContent = pending
      ? (requestedMuted ? "Muting…" : "Unmuting…")
      : (acknowledgedMuted ? "Microphone muted" : "Microphone on");
    const available = state.available !== false;
    const dot = document.getElementById("voice-dot");
    const rawStatus = typeof state.status === "string" ? state.status : "";
    const failed = rawStatus === "Voice error";
    const label = failed ? "Voice error"
      : acknowledgedMuted ? "Muted"
      : rawStatus === "Connecting to voice service" || rawStatus === "Voice starting" ? "Starting…"
      : !available ? "Voice unavailable"
      : "Listening";
    dot.className = `dot${available && !acknowledgedMuted ? " active" : ""}${failed ? " error" : ""}`;
    setText(document.getElementById("voice-label"), pending
      ? (requestedMuted ? "Muting…" : "Unmuting…") : label);
  }

  function resizeInput() {
    input.style.height = "auto";
    input.style.height = `${Math.min(input.scrollHeight, 140)}px`;
  }

  document.getElementById("composer").addEventListener("submit", (event) => {
    event.preventDefault();
    const text = input.value.trim();
    if (text && api) {
      api.submitMessage(text);
      input.value = "";
      resizeInput();
    }
  });
  input.addEventListener("input", resizeInput);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      document.getElementById("composer").requestSubmit();
    }
  });
  microphone.addEventListener("click", () => {
    if (!api) return;
    requestedMuted = !requestedMuted;
    requestGeneration += 1;
    setMicrophoneState({
      muted: acknowledgedMuted,
      requested_muted: requestedMuted,
      request_generation: requestGeneration,
      pending: true,
      available: true,
      status: acknowledgedMuted ? "Muted" : "Listening"
    });
    api.setMicrophoneMuted(requestedMuted, requestGeneration);
  });
  jump.addEventListener("click", jumpToLatest);
  resizeInput();
  feed.addEventListener("scroll", () => {
    if (atBottom()) {
      if (renderedStart + visibleIds.length < historyLength) {
        following = false;
        requestNewer();
      } else following = true;
    } else {
      following = false;
      if (feed.scrollTop < 120) requestOlder();
      if (feed.scrollTop + feed.clientHeight > feed.scrollHeight - 120) requestNewer();
    }
    updateJump();
  });

  if (window.qt && qt.webChannelTransport && typeof QWebChannel === "function") {
    new QWebChannel(qt.webChannelTransport, (channel) => {
      api = channel.objects.bridge;
      api.eventReceived.connect((event) => {
        const item = typeof event === "string" ? JSON.parse(event) : event;
        acceptEvent(item);
        api.getHistoryLength((length) => { historyLength = Math.max(historyLength, Number(length) || 0); });
      });
      api.microphoneState.connect(setMicrophoneState);
      api.agentStatus.connect(setAgentStatus);
      api.conversationMetadata.connect(setMetadata);
      api.getAgentStatus(setAgentStatus);
      api.getConversationMetadata(setMetadata);
      api.ready();
      api.getMicrophoneState((raw) => {
        try { setMicrophoneState(parseResponse(raw)); } catch (_) { /* Ignore malformed startup state. */ }
      });
      api.getHistoryLength((length) => { historyLength = Math.max(historyLength, Number(length) || 0); });
      api.getInitialHistory(applyInitialHistory);
    });
  }
})();
'''


HTML = '''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>@@STYLES@@</style>
<script>@@QT_WEBCHANNEL_JS@@</script>
<script>@@MARKDOWN_LIBRARIES@@</script>
</head>
<body>
<div id="app">
  <header class="toolbar">
    <div class="brand-wrap"><div class="brand"><span id="metadata-provider">Provider</span> · <span id="metadata-model">Model</span></div>
      <div class="sub"><span id="metadata-context">Context unavailable</span> · <span id="agent-status">Conversation</span></div></div>
    <div class="spacer"></div>
    <div class="voice-status"><span class="dot" id="voice-dot"></span><span id="voice-label">Starting…</span></div>
    <button class="mic" id="mic" aria-label="Mute microphone" title="Mute microphone">
      <svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="2" width="6" height="13" rx="3"></rect>
        <path d="M5 10a7 7 0 0 0 14 0M12 17v5m-4 0h8"></path><path class="slash" d="M4 4l16 16"></path></svg>
      <span id="mic-label">Microphone on</span>
    </button>
  </header>
  <main class="feed" id="feed" aria-live="polite"><div class="stream" id="stream"></div></main>
  <form class="composer" id="composer">
    <textarea id="message-input" placeholder="Write a message…" rows="1" aria-label="Message"></textarea>
    <button class="send" type="submit" aria-label="Send message">Send</button>
  </form>
  <button class="jump" id="jump" hidden>↓ &nbsp;Jump to latest</button>
</div>
<script>@@SCRIPT@@</script>
</body>
</html>'''


def conversation_html() -> str:
    return (HTML.replace("@@STYLES@@", STYLES)
            .replace("@@QT_WEBCHANNEL_JS@@", QT_WEBCHANNEL_JS)
            .replace("@@MARKDOWN_LIBRARIES@@", MARKDOWN_LIBRARIES)
            .replace("@@SCRIPT@@", SCRIPT))
