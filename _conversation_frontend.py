from _markdown_bundle import MARKDOWN_LIBRARIES, HIGHLIGHT_JS
from _qt_webchannel import QT_WEBCHANNEL_JS


STYLES = r'''
:root {
  color-scheme: dark;
  --page: #0e151e;
  --surface: #192431;
  --user: #1d3b3e;
  --line: #344557;
  --text: #edf1f6;
  --muted: #afc0d3;
  --accent: #81dfca;
  --error: #ffb6bf;
}
* { box-sizing: border-box; }
html, body { height: 100%; margin: 0; background: var(--page); color: var(--text);
  font-family: Inter, "Segoe UI", system-ui, -apple-system, sans-serif; }
body { overflow: hidden; }
#app { height: 100%; min-width: 0; display: flex; flex-direction: column; }
button { color: inherit; font: inherit; }
.feed { position: relative; min-width: 0; flex: 1; overflow: auto; overscroll-behavior: contain;
  scrollbar-color: #56697b transparent; scrollbar-width: thin; padding: 24px clamp(16px, 4vw, 56px); }
.stream { min-width: 0; max-width: 860px; margin: 0 auto; }
.welcome { display: none; }
.stream:empty + .welcome { display: flex; flex-direction: column; min-height: 100%;
  align-items: center; justify-content: center; gap: 12px; color: var(--muted); font-size: 14px; }
.welcome svg { color: var(--accent); }
.welcome h1 { margin: 0; color: var(--text); font-size: 24px; font-weight: 600; }
.welcome p { margin: 0; text-align: center; line-height: 1.8; }
.welcome kbd { font: inherit; font-size: 12px; padding: 2px 6px; border-radius: 5px;
  background: var(--surface); color: var(--text); border: 1px solid var(--line); }
.entry { display: flex; width: 100%; margin-bottom: 20px; animation: appear .16s ease-out; }
.entry:last-child { margin-bottom: 0; }
.entry.agent { justify-content: flex-start; }
.entry.user { justify-content: flex-end; }
.bubble { min-width: 0; max-width: 100%; overflow-wrap: anywhere; white-space: pre-wrap;
  word-break: break-word; line-height: 1.6; font-size: .9375rem; }
.entry.agent .bubble { width: 100%; max-width: 100%; padding: 0; border: none; border-radius: 0;
  background: none; white-space: normal; }
.entry.user .bubble { width: fit-content; max-width: min(68%, 640px); padding: 10px 16px; border-radius: 14px 14px 4px;
  background: var(--user); white-space: pre-wrap; }
.message-text { display: block; min-width: 0; }
.agent .bubble p, .agent .bubble li { max-width: 74ch; }
.agent .bubble p { margin: 0 0 12px; }
.agent .bubble p:last-child { margin-bottom: 0; }
.agent .bubble h1, .agent .bubble h2, .agent .bubble h3,
.agent .bubble h4, .agent .bubble h5, .agent .bubble h6 { line-height: 1.3; margin: 20px 0 8px; }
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
.agent .bubble img { display: block; max-width: 100%; height: auto; }
.agent .bubble svg { max-width: 100%; height: auto; }
.agent .bubble svg, .agent .bubble svg * { pointer-events: none !important; }
.agent .bubble pre { min-width: 0; max-width: 100%; overflow-x: auto; margin: 12px 0; padding: 12px 16px;
  border: 1px solid var(--line); border-radius: 8px; background: var(--surface); white-space: pre; }
.agent .bubble code { font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .875em; }
.agent .bubble table { display: block; min-width: 0; width: 100%; max-width: 100%; margin: 12px 0; overflow-x: auto;
  border-collapse: collapse; font-size: .9em; }
.agent .bubble th, .agent .bubble td { padding: 6px 12px; border: 1px solid var(--line); text-align: left; }
.agent .bubble th { background: var(--surface); font-weight: 600; }
.agent .bubble a { color: var(--accent); overflow-wrap: anywhere; text-decoration: underline; text-underline-offset: 3px; }
.agent .bubble :not(pre) > code { white-space: pre-wrap; overflow-wrap: anywhere; padding: 2px 4px;
  border-radius: 4px; background: var(--surface); }
.agent .bubble pre code { white-space: pre; }
.agent .bubble .hljs { color: #d6deeb; background: transparent; }
.agent .bubble .hljs-comment, .agent .bubble .hljs-quote { color: #a4b4c7; font-style: italic; }
.agent .bubble .hljs-keyword, .agent .bubble .hljs-selector-tag, .agent .bubble .hljs-literal { color: #c792ea; }
.agent .bubble .hljs-string, .agent .bubble .hljs-attr { color: #c3e88d; }
.agent .bubble .hljs-number, .agent .bubble .hljs-built_in { color: #f78c6c; }
.agent .bubble .hljs-title, .agent .bubble .hljs-function { color: #82aaff; }
.agent .bubble .hljs-type, .agent .bubble .hljs-class { color: #ffcb6b; }
.agent .bubble hr { border: 0; border-top: 1px solid var(--line); margin: 9px 0; }
.bubble.draft { color: #b7c1ca; border: 1px dashed #53636c; background: #1b2b30; }
.bubble.final { color: #c8d4d6; }
.speech-indicator { display: inline-block; width: 7px; height: 7px; margin: 0 7px 1px 0; border-radius: 50%;
  background: var(--accent); animation: pulse 1.2s ease-in-out infinite; }
.sent-mark { color: #a6cfc6; font-size: .8rem; }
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
.tool-row.activity { width: auto; max-width: 100%; height: auto; gap: 8px; padding: 5px 8px;
  border: 1px solid var(--line); font-size: .8125rem; line-height: 1.4; animation: none; }
.activity .purpose { overflow-wrap: anywhere; }
.activity .state { flex: none; font-size: .75rem; font-weight: 600; }
.activity.running .tool-icon { animation: pulse 1.1s ease-in-out infinite; }
.thinking-row { display: block; margin: 4px 0 12px; color: var(--muted); font-size: .8125rem; line-height: 1.45;
  overflow-wrap: anywhere; }
.jump { position: fixed; bottom: 18px; left: 50%; transform: translateX(-50%); padding: 9px 14px; border: 1px solid #41515a;
  border-radius: 999px; background: #23343a; color: #d7eee7; box-shadow: 0 8px 28px #0006; cursor: pointer; font-size: 12px; }
.jump:hover { background: #2b4449; }
@media (max-width: 560px) {
  .entry.user .bubble { max-width: 86%; }
  .feed { padding: 16px; }
}
@media (prefers-reduced-motion: reduce) { * { animation: none !important; } }
@keyframes pulse { 50% { opacity: .45; } }
@keyframes appear { from { opacity: .5; transform: translateY(3px); } to { opacity: 1; transform: translateY(0); } }
'''


SCRIPT = r'''
(() => {
  const feed = document.getElementById("feed");
  const stream = document.getElementById("stream");
  const jump = document.getElementById("jump");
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

  const svgNamespace = "http://www.w3.org/2000/svg";
  const htmlNamespace = "http://www.w3.org/1999/xhtml";
  const localFileLinks = new WeakMap();

  function approvedLink(value) {
    // Do not let URL parsing normalize control characters or backslashes into
    // a different destination. Only explicit web URLs and local file URLs are
    // handed to the desktop; there is no custom-protocol dispatch.
    if (/[\u0000-\u001f\u007f\\]/.test(value)) return null;
    const destination = value.trim();
    if (!/^(?:https?:\/\/|file:\/\/\/(?!\/))/i.test(destination)) return null;
    try {
      const url = new URL(destination);
      if (url.username || url.password) return null;
      if (url.protocol === "http:" || url.protocol === "https:") {
        return url.hostname ? url : null;
      }
      const path = decodeURIComponent(url.pathname);
      return url.protocol === "file:" && !url.hostname && path.startsWith("/")
        && !path.startsWith("//") && !/[\u0000-\u001f\u007f\\]/.test(path)
        && !/[?#]/.test(url.href) ? url : null;
    } catch {
      return null;
    }
  }

  DOMPurify.addHook("uponSanitizeAttribute", (node, data) => {
    if (node.namespaceURI !== htmlNamespace || node.localName !== "a" || data.attrName !== "href") return;
    const url = approvedLink(data.attrValue);
    if (!url) data.keepAttr = false;
    else if (url.protocol === "file:") localFileLinks.set(node, url.href);
  });
  DOMPurify.addHook("afterSanitizeAttributes", node => {
    // DOMPurify deliberately drops file: by default. Restore only the narrowly
    // validated HTML-anchor exception, never a resource-loading/SVG attribute.
    // All other attributes retain DOMPurify's normal URI and namespace checks.
    const localFile = localFileLinks.get(node);
    if (localFile) {
      node.setAttribute("href", localFile);
      localFileLinks.delete(node);
    }
  });

  function localSvgReference(value) {
    const match = /^url\(\s*(['"]?)#([A-Za-z_][A-Za-z0-9_.:-]*)\1\s*\)$/i.exec(value.trim());
    return match ? `url(#${match[2]})` : null;
  }

  function staticSvgPaint(value) {
    const paint = value.trim();
    const reference = localSvgReference(paint);
    if (reference) return reference;
    if (/^(?:none|context-fill|context-stroke)$/i.test(paint)) return paint;
    // Accept CSS colors, not arbitrary CSS functions, escapes, variables, or
    // paint-server URLs with fallbacks. This also rejects escaped "url" names.
    const color = /^(?:#[0-9a-f]+|[a-z-]+|(?:rgba?|hsla?|hwb|lab|lch|oklab|oklch|color)\([a-z0-9.%+,\s\/-]+\))$/i;
    return color.test(paint) && CSS.supports("color", paint) ? paint : null;
  }

  function sanitizedMarkdown(messageText) {
    const fragment = DOMPurify.sanitize(marked.parse(messageText), {
      USE_PROFILES: { html: true, svg: true },
      FORBID_TAGS: [
        "script", "style", "iframe", "form", "button", "input", "textarea",
        "object", "embed", "select", "option", "audio", "video", "source", "track",
        "foreignObject", "image", "use", "animate", "animateColor", "animateMotion",
        "animateTransform", "set", "discard", "mpath", "filter"
      ],
      // All approved links use the same click-only native route, never a
      // renderer download, new-window target, or hyperlink-auditing request.
      FORBID_ATTR: ["style", "target", "download", "ping"],
      RETURN_DOM_FRAGMENT: true
    });
    // Use namespace identity rather than a CSS descendant selector so SVG
    // roots, nested SVGs, and every spelling of namespaced href are covered.
    for (const element of fragment.querySelectorAll("*")) {
      if (element.namespaceURI !== svgNamespace) continue;
      if (element.localName === "a") {
        element.replaceWith(...element.childNodes);
        continue;
      }
      for (const attribute of [...element.attributes]) {
        const name = attribute.localName.toLowerCase();
        let value = attribute.value;
        if (["href", "src", "base", "filter", "cursor", "color-profile"].includes(name)) {
          value = null;
        } else if (name === "fill" || name === "stroke") {
          value = staticSvgPaint(value);
        } else if (["clip-path", "mask", "marker-start", "marker-mid", "marker-end"].includes(name)) {
          value = value.trim() === "none" ? "none" : localSvgReference(value);
        } else if (/url\s*\(|\\/i.test(value)) {
          value = null;
        }
        if (value === null) element.removeAttributeNode(attribute);
        else if (value !== attribute.value) attribute.value = value;
      }
    }
    return fragment;
  }

  const toolIconShapes = {
    run_python: [["path", { d: "m7 6-5 6 5 6m10-12 5 6-5 6M14 4l-4 16" }]],
    screenshot_gaze: [["path", { d: "M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7-10-7-10-7Z" }],
      ["circle", { cx: "12", cy: "12", r: "3" }]],
    screenshot_pointer: [["path", { d: "M4 2 18 13l-6 1-3 7L4 2Z" }],
      ["path", { d: "M3 17v4h5m8-14h5v5" }]],
    screenshot_monitor: [["rect", { x: "3", y: "4", width: "18", height: "13", rx: "1.5" }],
      ["path", { d: "M8 21h8m-4-4v4" }]],
    desktop_state: [["rect", { x: "2.5", y: "4", width: "19", height: "15", rx: "2" }],
      ["path", { d: "M10 21h4m-2-2v2m0-13v5m0 3h.01" }]],
    move_pointer: [["path", { d: "M4 2 18 13l-6 1-3 7L4 2Z" }]],
    move_pointer_delta: [["path", { d: "M4 2 18 13l-6 1-3 7L4 2Z" }]],
    move_mouse_relative: [["path", { d: "M3 12h18M12 3v18M6 9l-3 3 3 3m12-6 3 3-3 3M9 6l3-3 3 3m-6 12 3 3 3-3" }]],
    click: [["path", { d: "M4 2 18 13l-6 1-3 7L4 2Z" }],
      ["path", { d: "M17 3v4m-2-2h4m1 7v4m-2-2h4" }]],
    click_in_screenshot: [["path", { d: "M4 2 18 13l-6 1-3 7L4 2Z" }],
      ["path", { d: "M17 3v4m-2-2h4m1 7v4m-2-2h4" }]],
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
      row.appendChild(icon);
      if (name === "run_python") {
        row.classList.add("activity");
        const purpose = document.createElement("span");
        purpose.className = "purpose";
        setText(purpose, item.description || "Python");
        const state = document.createElement("span");
        state.className = "state";
        setText(state, status);
        row.append(purpose, state);
        row.title = `${purpose.textContent} · ${status}`;
      } else {
        row.title = `${name} · ${status}`;
      }
      row.setAttribute("aria-label", row.title);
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
      text.replaceChildren(sanitizedMarkdown(messageText));
      text.querySelectorAll("pre code").forEach(block => {
        if (!window.hljs) return;

        const language = [...block.classList]
          .find(name => name.startsWith("language-"))
          ?.slice(9);

        if (!language || !hljs.getLanguage(language)) return;

        hljs.highlightElement(block);
      });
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

  function navigateToMessage(messageId) {
    if (typeof messageId !== "string" || !api) return;
    api.getHistoryIndex(messageId, (index) => {
      if (!Number.isInteger(index) || index < 0) return;
      const start = Math.max(0, index - 20);
      const end = Math.min(historyLength, start + 40);
      api.loadOlder(end, (raw) => {
        try {
          const response = parseResponse(raw);
          const items = response.items || [];
          models.clear();
          rows.clear();
          visibleIds = [];
          pendingNewIds = [];
          stream.replaceChildren();
          renderedStart = Number(response.before) || 0;
          for (const item of items) {
            models.set(item.id, item);
            appendVisible(item.id, false);
          }
          const target = rows.get(messageId);
          if (target) {
            target.scrollIntoView({ behavior: "smooth", block: "center" });
            following = false;
            updateJump();
          }
        } catch (_) { /* Ignore malformed history slices. */ }
      });
    });
  }

  jump.addEventListener("click", jumpToLatest);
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
      api.navigationRequested.connect(navigateToMessage);
      api.ready();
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
<script>@@HIGHLIGHT_JS@@</script>
</head>
<body>
<div id="app">
  <main class="feed" id="feed" aria-live="polite">
    <div class="stream" id="stream"></div>
    <section class="welcome">
      <svg width="52" height="52" viewBox="0 0 48 48" fill="none" stroke="currentColor" stroke-width="2.5"
           stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <path d="M6 16V9Q6 6 9 6H16M32 6H39Q42 6 42 9V16M42 32V39Q42 42 39 42H32M16 42H9Q6 42 6 39V32"/>
        <path d="M8 24Q24 5 40 24Q24 43 8 24Z"/><circle cx="24" cy="24" r="5"/>
      </svg>
      <h1>BattleGazer</h1>
      <p>Write a message to start a conversation.</p>
      <p><kbd>Enter</kbd> Send &nbsp; <kbd>Shift + Enter</kbd> New line</p>
    </section>
  </main>
  <button class="jump" id="jump" hidden>↓ &nbsp;Jump to latest</button>
</div>
<script>@@SCRIPT@@</script>
</body>
</html>'''


def conversation_html() -> str:
    return (HTML.replace("@@STYLES@@", STYLES)
            .replace("@@QT_WEBCHANNEL_JS@@", QT_WEBCHANNEL_JS)
            .replace("@@MARKDOWN_LIBRARIES@@", MARKDOWN_LIBRARIES)
            .replace("@@HIGHLIGHT_JS@@", HIGHLIGHT_JS)
            .replace("@@SCRIPT@@", SCRIPT))
