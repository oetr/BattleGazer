from __future__ import annotations

import json
import threading
from collections import deque
from collections.abc import Mapping

from _conversation_frontend import conversation_html


INITIAL_ITEMS = 50
LOAD_ITEMS = 40
HTML = conversation_html()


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
                index = self._by_id.get(identifier)
                if index is not None and self._items[index].get("status") in ("final", "sent"):
                    return dict(self._items[index])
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

    def position(self, identifier: str) -> int:
        with self._lock:
            return self._by_id.get(identifier, -1)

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

    def newer(self, after: int, limit: int = LOAD_ITEMS) -> tuple[list[dict[str, object]], int]:
        with self._lock:
            start = min(max(0, after), len(self._items))
            end = min(len(self._items), start + max(0, limit))
            return [dict(item) for item in self._items[start:end]], end

def create_conversation_window(history: ConversationHistory, settings: object,
                               microphone_state: object,
                               set_microphone_muted: object,
                               submit_message: object,
                               conversation_metadata: object | None = None) -> object:
    from PySide6.QtCore import QObject, Qt, Signal, Slot
    from PySide6.QtWebChannel import QWebChannel
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QApplication, QMainWindow

    application = QApplication.instance()
    if application is not None:
        application.setQuitOnLastWindowClosed(False)

    class WebBridge(QObject):
        eventReceived = Signal(str)
        microphoneState = Signal(str)
        agentStatus = Signal(str)
        conversationMetadata = Signal(str)
        microphoneToggleRequested = Signal(bool, int)
        messageSubmitted = Signal(str)

        def __init__(self) -> None:
            super().__init__()
            self.ready_for_events = False
            self.pending_events: deque[dict[str, object]] = deque()
            self.agent_status = "ready"
            self.conversation_metadata = dict(conversation_metadata() if conversation_metadata else {})

        @Slot(result=str)
        def getInitialHistory(self) -> str:
            entries, before = history.latest(INITIAL_ITEMS)
            return json.dumps({"items": entries, "before": before}, ensure_ascii=False)

        @Slot(result=int)
        def getHistoryLength(self) -> int:
            return len(history)

        @Slot(str, result=int)
        def getHistoryIndex(self, identifier: str) -> int:
            return history.position(identifier)

        @Slot(int, result=str)
        def loadOlder(self, before: int) -> str:
            entries, next_before = history.older(before)
            return json.dumps({"items": entries, "before": next_before}, ensure_ascii=False)

        @Slot(int, result=str)
        def loadNewer(self, after: int) -> str:
            entries, next_after = history.newer(after)
            return json.dumps({"items": entries, "after": next_after}, ensure_ascii=False)

        @Slot(result=str)
        def getMicrophoneState(self) -> str:
            return json.dumps(microphone_state(), ensure_ascii=False)

        @Slot(result=str)
        def getAgentStatus(self) -> str:
            return self.agent_status

        @Slot(result=str)
        def getConversationMetadata(self) -> str:
            return json.dumps(self.conversation_metadata, ensure_ascii=False)

        @Slot()
        def ready(self) -> None:
            self.ready_for_events = True
            while self.pending_events:
                self.eventReceived.emit(json.dumps(self.pending_events.popleft(), ensure_ascii=False))

        @Slot(bool, int)
        def setMicrophoneMuted(self, muted: bool, generation: int) -> None:
            self.microphoneToggleRequested.emit(muted, generation)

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
                saved_size = settings.value("size")
                saved_position = settings.value("position")
                if saved_size is not None:
                    self.resize(saved_size)
                    if saved_position is not None:
                        self.move(saved_position)
                else:
                    self.resize(920, 760)

                screen = QApplication.primaryScreen()
                if screen is not None:
                    self.move(screen.availableGeometry().center() - self.rect().center())
            self.view.setHtml(HTML)

        def publish(self, item: Mapping[str, object]) -> None:
            normalized = dict(item)
            if self.web_bridge.ready_for_events:
                self.web_bridge.eventReceived.emit(json.dumps(normalized, ensure_ascii=False))
            else:
                self.web_bridge.pending_events.append(normalized)

        def is_ready(self) -> bool:
            return self.web_bridge.ready_for_events

        @Slot(bool, int)
        def _set_microphone_muted(self, muted: bool, generation: int) -> None:
            state = set_microphone_muted(muted, generation)
            self.web_bridge.microphoneState.emit(json.dumps(dict(state), ensure_ascii=False))

        def set_microphone_state(self, state: Mapping[str, object]) -> None:
            self.web_bridge.microphoneState.emit(json.dumps(dict(state), ensure_ascii=False))

        def set_agent_status(self, status: str) -> None:
            self.web_bridge.agent_status = status
            self.web_bridge.agentStatus.emit(status)

        def set_conversation_metadata(self, metadata: Mapping[str, object]) -> None:
            self.web_bridge.conversation_metadata = dict(metadata)
            self.web_bridge.conversationMetadata.emit(
                json.dumps(self.web_bridge.conversation_metadata, ensure_ascii=False)
            )

        def closeEvent(self, event: object) -> None:
            settings.setValue("geometry", self.saveGeometry())
            settings.setValue("size", self.size())
            settings.setValue("position", self.pos())
            self.closed.emit()
            super().closeEvent(event)

    return Window()
