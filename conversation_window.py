from __future__ import annotations

import json
import threading
from collections.abc import Mapping


MAX_RENDERED_ITEMS = 140
INITIAL_ITEMS = 50
LOAD_ITEMS = 40


class ConversationHistory:
    def __init__(self) -> None:
        self._items: list[dict[str, object]] = []
        self._by_id: dict[str, int] = {}
        self._lock = threading.RLock()

    def apply(self, event: Mapping[str, object]) -> dict[str, object]:
        kind = event.get("type")
        identifier = event.get("id")
        if kind not in ("message", "speech", "tool"):
            raise ValueError("event type must be message, speech, or tool")
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError("event id must be a non-empty string")
        normalized = dict(event)
        if kind in ("message", "speech"):
            role = "user" if kind == "speech" else event.get("role")
            if role not in ("user", "assistant"):
                raise ValueError("message role must be user or assistant")
            text = event.get("text")
            if not isinstance(text, str):
                raise ValueError("message text must be a string")
            status = event.get("status", "sent")
            allowed = ("draft", "final", "sent") if kind == "speech" else ("sent",)
            if status not in allowed and not (kind == "speech" and status == "clear"):
                raise ValueError(f"invalid {kind} status")
            normalized.update(role=role, status=status)
        else:
            status = event.get("status")
            if status not in ("proposed", "running", "completed", "failed", "cancelled"):
                raise ValueError("invalid tool status")
            name = event.get("name", "tool")
            description = event.get("description", str(name).replace("_", " "))
            if not isinstance(name, str) or not isinstance(description, str):
                raise ValueError("tool name and description must be strings")
            normalized.update(name=name, description=description)
        with self._lock:
            if kind == "speech" and status == "clear":
                index = self._by_id.pop(identifier, None)
                if index is not None:
                    self._items.pop(index)
                    self._by_id = {str(item["id"]): position
                                   for position, item in enumerate(self._items)}
                return normalized
            index = self._by_id.get(identifier)
            if index is None:
                self._by_id[identifier] = len(self._items)
                self._items.append(normalized)
            else:
                current = self._items[index]
                if current.get("type") != kind:
                    raise ValueError("event id cannot be reused for a different event type")
                if kind == "tool" and current.get("status") in ("completed", "failed"):
                    if status == "cancelled":
                        return dict(current)
                current.update(normalized)
            return dict(self._items[self._by_id[identifier]])

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def latest(self, limit: int = INITIAL_ITEMS) -> tuple[list[dict[str, object]], int]:
        with self._lock:
            start = max(0, len(self._items) - max(0, limit))
            return [dict(item) for item in self._items[start:]], start

    def older(self, before: int, limit: int = LOAD_ITEMS) -> tuple[list[dict[str, object]], int]:
        with self._lock:
            end = min(max(0, before), len(self._items))
            start = max(0, end - max(0, limit))
            return [dict(item) for item in self._items[start:end]], start


HTML = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
:root{color-scheme:dark;--page:#101319;--bar:#171b23;--agent:#1b222c;--user:#21363a;--line:#28303a;--text:#edf1f6;--muted:#929dab;--accent:#78d3c0;--warn:#efb369;--error:#f17e82}
*{box-sizing:border-box}html,body{height:100%;margin:0;background:var(--page);color:var(--text);font-family:Inter,"Segoe UI",system-ui,-apple-system,sans-serif}body{overflow:hidden}#app{height:100%;display:flex;flex-direction:column}.toolbar{height:62px;flex:none;display:flex;align-items:center;gap:12px;padding:0 20px;background:var(--bar);border-bottom:1px solid var(--line)}.brand{font-weight:650;letter-spacing:.01em;font-size:15px}.sub{font-size:12px;color:var(--muted);margin-top:2px}.brand-wrap{display:flex;flex-direction:column}.spacer{flex:1}.voice-status{display:flex;align-items:center;gap:8px;color:var(--muted);font-size:12px}.dot{width:8px;height:8px;border-radius:50%;background:#798392}.dot.active{background:var(--accent);box-shadow:0 0 0 3px #78d3c022}.dot.error{background:var(--error)}button{font:inherit;color:inherit}.mic{border:1px solid #3a4651;border-radius:11px;background:#222a34;padding:9px 13px;display:flex;align-items:center;gap:8px;cursor:pointer;font-size:13px;transition:background .15s,border-color .15s}.mic:hover{background:#2b3540;border-color:#566372}.mic.muted{color:#ffd3d2;border-color:#69444a;background:#33252a}.mic svg{width:17px;height:17px;fill:none;stroke:currentColor;stroke-width:1.8;stroke-linecap:round;stroke-linejoin:round}.mic .slash{display:none}.mic.muted .slash{display:block}.composer{flex:none;display:flex;gap:10px;padding:13px clamp(18px,5vw,76px);border-top:1px solid var(--line);background:var(--bar)}.composer input{flex:1;min-width:0;border:1px solid #37414d;border-radius:11px;background:#11151b;color:var(--text);padding:11px 14px;font:inherit;outline:none}.composer input:focus{border-color:#5d998b}.send{border:0;border-radius:11px;background:#365e58;color:#e1f5ee;padding:0 17px;cursor:pointer}.send:hover{background:#477b70}.feed{flex:1;overflow:auto;overscroll-behavior:contain;scrollbar-color:#3c4652 transparent;scrollbar-width:thin;padding:24px clamp(18px,5vw,76px) 32px}.stream{display:flex;flex-direction:column;gap:15px;max-width:1100px;margin:0 auto}.entry{display:flex;width:100%;animation:appear .16s ease-out}.entry.agent{justify-content:flex-start}.entry.user{justify-content:flex-end}.bubble{white-space:pre-wrap;overflow-wrap:anywhere;word-break:break-word;line-height:1.58;font-size:15px;padding:14px 18px;border:1px solid #ffffff08;border-radius:17px;max-width:90%;min-width:0}.agent .bubble{background:var(--agent);border-top-left-radius:5px}.user .bubble{background:var(--user);max-width:75%;border-top-right-radius:5px}.bubble.draft{color:#b7c1ca;border:1px dashed #53636c;background:#1b2b30}.bubble.final{color:#c8d4d6}.bubble p{margin:0 0 .9em}.bubble p:last-child{margin-bottom:0}.bubble a{color:#90d6ca}.speech-indicator{display:inline-block;width:7px;height:7px;margin:0 7px 1px 0;border-radius:50%;background:var(--accent);animation:pulse 1.2s ease-in-out infinite}.sent-mark{font-size:10px;color:#91b7ad;margin-left:8px}.tool-row{align-self:center;max-width:94%;display:flex;align-items:center;gap:10px;padding:8px 12px;border:1px solid transparent;border-radius:10px;color:#b4bdc8;font-size:12px;line-height:1.4}.tool-icon{width:22px;height:22px;display:grid;place-items:center;border-radius:7px;background:#242b35;color:#aebac7;font-size:13px;flex:none}.tool-row.running .tool-icon{color:var(--accent);animation:pulse .9s ease-in-out infinite}.tool-row.completed .tool-icon{color:#7ed8ae;background:#1e332c}.tool-row.failed .tool-icon{color:var(--error);background:#36272c}.tool-row.cancelled{color:#717b87}.tool-row.cancelled .tool-icon,.tool-row.cancelled .description{text-decoration:line-through}.tool-row.cancelled .tool-icon{opacity:.65}.description{overflow-wrap:anywhere}.jump{position:absolute;bottom:24px;left:50%;transform:translateX(-50%);border:1px solid #41515a;border-radius:999px;background:#23343a;color:#d7eee7;padding:9px 14px;box-shadow:0 8px 28px #0006;cursor:pointer;font-size:12px}.jump:hover{background:#2b4449}.empty{color:#84909e;text-align:center;padding:15vh 20px;font-size:14px}@keyframes pulse{50%{opacity:.45}}@keyframes appear{from{opacity:.5;transform:translateY(3px)}to{opacity:1;transform:translateY(0)}}
</style>
<script src="qrc:///qtwebchannel/qwebchannel.js"></script>
</head>
<body>
<div id="app">
<header class="toolbar">
 <div class="brand-wrap"><div class="brand">BattleGazer</div><div class="sub" id="agent-status">Conversation</div></div>
 <div class="spacer"></div>
 <div class="voice-status"><span class="dot" id="voice-dot"></span><span id="voice-label">Voice starting</span></div>
 <button class="mic" id="mic" aria-label="Mute microphone" title="Mute microphone"><svg viewBox="0 0 24 24" aria-hidden="true"><rect x="9" y="2" width="6" height="13" rx="3"></rect><path d="M5 10a7 7 0 0 0 14 0M12 17v5m-4 0h8"></path><path class="slash" d="M4 4l16 16"></path></svg><span id="mic-label">Microphone on</span></button>
</header>
<main class="feed" id="feed" aria-live="polite"><div class="stream" id="stream"></div></main>
<form class="composer" id="composer"><input id="message-input" placeholder="Write a message…" autocomplete="off" aria-label="Message"><button class="send" type="submit" aria-label="Send message">Send</button></form>
<button class="jump" id="jump" hidden>↓ &nbsp;Jump to latest</button>
</div>
<script>
(()=>{
 const feed=document.getElementById('feed'),stream=document.getElementById('stream'),jump=document.getElementById('jump'),mic=document.getElementById('mic');
 let api=null,offset=0,loading=false,follow=true,items=[];const rendered=new Map();
 const icons={screenshot:'▧',click:'●',move:'⌖',scroll:'↕',keyboard:'⌨',draw:'✎',other:'◇'};
 function iconFor(name){if(name.includes('screenshot')||name.includes('desktop_state'))return 'screenshot';if(name.includes('click'))return 'click';if(name.includes('move_pointer'))return 'move';if(name==='scroll')return 'scroll';if(name.includes('keys')||name.includes('type_text'))return 'keyboard';if(name.includes('overlay'))return 'draw';return 'other'}
 function atBottom(){return feed.scrollHeight-feed.scrollTop-feed.clientHeight<48}
 function updateJump(){jump.hidden=follow||atBottom()}
 function safeText(element,text){element.textContent=typeof text==='string'?text:''}
 function makeNode(item){const outer=document.createElement('div');outer.dataset.id=item.id;if(item.type==='speech'&&item.status==='clear')return outer;if(item.type==='tool'){outer.className='tool-row '+item.status;const glyph=document.createElement('span');glyph.className='tool-icon';glyph.textContent=icons[iconFor(item.name)]||icons.other;const desc=document.createElement('span');desc.className='description';safeText(desc,item.description);outer.append(glyph,desc);return outer}outer.className='entry '+(item.role==='assistant'?'agent':'user');const bubble=document.createElement('div');bubble.className='bubble';if(item.type==='speech'&&item.status==='draft'){bubble.classList.add('draft');const indicator=document.createElement('span');indicator.className='speech-indicator';indicator.setAttribute('aria-label','Live transcription');bubble.appendChild(indicator)}const text=document.createElement('span');safeText(text,item.text);bubble.appendChild(text);if(item.type==='speech'&&item.status==='sent'){const mark=document.createElement('span');mark.className='sent-mark';mark.textContent='sent';bubble.appendChild(mark)}outer.appendChild(bubble);return outer}
 function updateNode(node,item){const replacement=makeNode(item);node.replaceWith(replacement);rendered.set(item.id,replacement)}
 function trimLatest(){while(stream.children.length>140){const last=stream.lastElementChild;if(!last)break;rendered.delete(last.dataset.id);last.remove()}}
 function append(item,scroll=true){const old=rendered.get(item.id);if(item.status==='clear'){if(old){old.remove();rendered.delete(item.id)}return}if(old){updateNode(old,item)}else{const node=makeNode(item);stream.appendChild(node);rendered.set(item.id,node);trimLatest()}if(scroll&&follow){feed.scrollTop=feed.scrollHeight}else updateJump()}
 function prependOlder(batch,next){if(!batch.length){offset=next;return}const anchor=[...stream.children].find(node=>node.getBoundingClientRect().bottom>feed.getBoundingClientRect().top);const oldTop=anchor?anchor.getBoundingClientRect().top:0;for(const item of [...batch].reverse()){const node=makeNode(item);stream.insertBefore(node,stream.firstChild);rendered.set(item.id,node)}while(stream.children.length>140){const last=stream.lastElementChild;if(!last)break;rendered.delete(last.dataset.id);last.remove()}if(anchor&&anchor.isConnected){feed.scrollTop+=anchor.getBoundingClientRect().top-oldTop}offset=next;loading=false}
 function requestOlder(){if(loading||offset<=0||!api)return;loading=true;api.loadOlder(offset,function(raw){try{const response=JSON.parse(raw);prependOlder(response.items||[],response.before||0)}catch(_){loading=false}})}
 function init(){if(!window.qt||!qt.webChannelTransport)return;new QWebChannel(qt.webChannelTransport,function(channel){api=channel.objects.bridge;api.eventReceived.connect(function(event){const item=typeof event==='string'?JSON.parse(event):event;append(item,true)});api.microphoneState.connect(setMicState);api.agentStatus.connect(text=>safeText(document.getElementById('agent-status'),text||'Conversation'));api.getInitialHistory(function(raw){try{const data=JSON.parse(raw);items=data.items||[];offset=data.before||0;for(const item of items)append(item,false);feed.scrollTop=feed.scrollHeight;follow=true;updateJump()}catch(_){}});api.getMicrophoneState(function(raw){try{setMicState(JSON.parse(raw))}catch(_){}})})}
 function setMicState(state,detail){if(typeof state==='string'){try{state=JSON.parse(state)}catch(_){state={}}}if(typeof state==='boolean')state={muted:state,available:true,status:detail||''};const muted=!!state.muted,available=state.available!==false;mic.classList.toggle('muted',muted);mic.setAttribute('aria-label',muted?'Unmute microphone':'Mute microphone');mic.title=muted?'Unmute microphone':'Mute microphone';document.getElementById('mic-label').textContent=muted?'Microphone muted':'Microphone on';const dot=document.getElementById('voice-dot'),label=document.getElementById('voice-label');dot.className='dot'+(available&&!muted?' active':'')+(!available?' error':'');label.textContent=state.status||(!available?'Voice unavailable':muted?'Muted':'Listening')}
 const composer=document.getElementById('composer'),input=document.getElementById('message-input');composer.addEventListener('submit',event=>{event.preventDefault();const text=input.value.trim();if(text&&api){api.submitMessage(text);input.value=''}});mic.addEventListener('click',()=>{if(api)api.setMicrophoneMuted(!mic.classList.contains('muted'))});jump.addEventListener('click',()=>{follow=true;feed.scrollTop=feed.scrollHeight;updateJump()});feed.addEventListener('scroll',()=>{if(atBottom()){follow=true;jump.hidden=true}else{follow=false;jump.hidden=false;if(feed.scrollTop<80)requestOlder()}});init();
})();
</script>
</body>
</html>'''


def create_conversation_window(history: ConversationHistory, settings: object,
                               microphone_state: object,
                               set_microphone_muted: object,
                               submit_message: object) -> object:
    from PySide6.QtCore import Qt, Signal, Slot
    from PySide6.QtWebChannel import QWebChannel
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QApplication, QMainWindow
    from PySide6.QtCore import QObject

    class WebBridge(QObject):
        eventReceived = Signal(object)
        microphoneState = Signal(object)
        agentStatus = Signal(str)
        microphoneToggleRequested = Signal(bool)
        messageSubmitted = Signal(str)

        def __init__(self) -> None:
            super().__init__()
            self.current_microphone = microphone_state()

        @Slot(result=str)
        def getInitialHistory(self) -> str:
            entries, before = history.latest(INITIAL_ITEMS)
            return json.dumps({"items": entries, "before": before}, ensure_ascii=False)

        @Slot(object)
        def emitTranscription(self, event: object) -> None:
            if isinstance(event, dict):
                self.eventReceived.emit(event)

        @Slot(object)
        def setMicrophoneState(self, state: object) -> None:
            if isinstance(state, dict):
                self.microphoneState.emit(state)

        @Slot(int, result=str)
        def loadOlder(self, before: int) -> str:
            entries, next_before = history.older(before)
            return json.dumps({"items": entries, "before": next_before}, ensure_ascii=False)

        @Slot(result=str)
        def getMicrophoneState(self) -> str:
            self.current_microphone = microphone_state()
            return json.dumps(self.current_microphone, ensure_ascii=False)

        @Slot(bool)
        def setMicrophoneMuted(self, muted: bool) -> None:
            self.microphoneToggleRequested.emit(muted)

        @Slot(str)
        def submitMessage(self, text: str) -> None:
            text = text.strip()
            if text:
                self.messageSubmitted.emit(text)

    class Window(QMainWindow):
        closed = Signal()

        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("BattleGazer — Conversation")
            self.setMinimumSize(480, 400)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
            self.view = QWebEngineView(self)
            self.view.page().setBackgroundColor(Qt.GlobalColor.transparent)
            channel = QWebChannel(self.view.page())
            self.web_bridge = WebBridge()
            channel.registerObject("bridge", self.web_bridge)
            self.view.page().setWebChannel(channel)
            self.setCentralWidget(self.view)
            self.setStyleSheet("QMainWindow{background:#101319;border:1px solid #28303a}")
            self.web_bridge.microphoneToggleRequested.connect(self._set_microphone_muted)
            self.web_bridge.messageSubmitted.connect(submit_message)
            geometry = settings.value("geometry")
            if geometry is not None:
                self.restoreGeometry(geometry)
            else:
                self.resize(920, 760)
                screen = QApplication.primaryScreen()
                if screen is not None:
                    self.move(screen.availableGeometry().center() - self.rect().center())
            self.view.setHtml(HTML)

        def publish(self, item: Mapping[str, object]) -> None:
            self.web_bridge.eventReceived.emit(dict(item))        @Slot(bool)
        def _set_microphone_muted(self, muted: bool) -> None:
            state = set_microphone_muted(muted)
            self.web_bridge.microphoneState.emit(dict(state))

        def publish(self, item: Mapping[str, object]) -> None:
            self.web_bridge.eventReceived.emit(dict(item))

        def set_microphone_state(self, state: Mapping[str, object]) -> None:
            self.web_bridge.microphoneState.emit(dict(state))

        def set_agent_status(self, status: str) -> None:
            self.web_bridge.agentStatus.emit(status)

        def closeEvent(self, event: object) -> None:
            settings.setValue("geometry", self.saveGeometry())
            self.closed.emit()
            super().closeEvent(event)

    return Window()
