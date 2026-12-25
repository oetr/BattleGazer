from __future__ import annotations

import json
import threading
import time
from collections import deque
from collections.abc import Mapping
from html import escape
from pathlib import Path

from _conversation_frontend import conversation_html


INITIAL_ITEMS = 50
LOAD_ITEMS = 40
HTML = conversation_html()
STATUS_LABELS = {
    "done": "Ready",
    "ready": "Ready",
    "thinking": "Thinking…",
    "working": "Working…",
    "listening": "Listening...",
    "error": "Error",
}


class ConversationHistory:
    def __init__(self) -> None:
        self._items: list[dict[str, object]] = []
        self._by_id: dict[str, int] = {}
        self._lock = threading.RLock()

    def clear(self):
        with self._lock:
            self._items.clear()
            self._by_id.clear()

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

    def speech_drafts(self):
        with self._lock:
            return [item['id'] for item in self._items if item['type'] == 'speech' and item['status'] == 'draft']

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

    def find_latest(self, query: str) -> str | None:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        needle = query.casefold()
        with self._lock:
            for item in reversed(self._items):
                text = item.get("text")
                if isinstance(text, str) and needle in text.casefold():
                    return str(item["id"])
        return None

def create_conversation_window(history: ConversationHistory, settings: object,
                               microphone_state: object,
                               set_audio_muted: object,
                               submit_message: object,
                               conversation_metadata: object | None = None,
                               set_agent_enabled: object | None = None,
                               *, screenshots_enabled: bool = False, output_name: str = '') -> object:
    from PySide6.QtCore import QByteArray, QEvent, QObject, QSize, Qt, QTimer, Signal, Slot, QUrl
    from PySide6.QtGui import QColor, QDesktopServices, QIcon, QKeyEvent, QPainter, QPalette, QPixmap
    from PySide6.QtSvg import QSvgRenderer
    from PySide6.QtWebChannel import QWebChannel
    from PySide6.QtWebEngineCore import (
        QWebEnginePage, QWebEngineProfile, QWebEngineSettings, QWebEngineUrlRequestInterceptor,
    )
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import (
        QApplication, QMainWindow, QWidget, QGridLayout, QVBoxLayout, QHBoxLayout, QLabel,
        QPushButton, QToolButton, QTextEdit, QSizePolicy,
    )
    from conversation_panel import PanelOverlay, SCROLL_STYLE, scale_type

    def header_icon(size: int, artwork: str) -> QIcon:
        svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">{artwork}</svg>'
        renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
        pixmap = QPixmap(size, size)
        pixmap.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixmap)
        renderer.render(painter)
        painter.end()
        return QIcon(pixmap)

    def microphone_icon(muted: bool) -> QIcon:
        slash = '<path d="M4 4 20 20"/>' if muted else ""
        return header_icon(18,
            '<g fill="none" stroke="#d7e0eb" stroke-width="1.8" '
            'stroke-linecap="round" stroke-linejoin="round">'
            '<rect x="9" y="3" width="6" height="12" rx="3"/>'
            '<path d="M5 11a7 7 0 0 0 14 0M12 18v3M8 21h8"/>'
            f"{slash}</g>"
        )

    def clown_icon() -> QIcon:
        return header_icon(20,
            '<g fill="none" stroke="#d7e0eb" stroke-width="1.7" stroke-linejoin="round">'
            '<path d="M2 13Q12 1 22 13Q12 25 2 13Z"/><circle cx="12" cy="13" r="3"/>'
            '<path d="M17 2v5M14.5 4.5h5" stroke="#bca6f5" stroke-linecap="round"/></g>'
        )

    application = QApplication.instance()
    if application is not None:
        application.setQuitOnLastWindowClosed(False)

    class OfflineInterceptor(QWebEngineUrlRequestInterceptor):
        def __init__(self, parent: object) -> None:
            super().__init__(parent)
            self.blocked_requests: list[str] = []

        def interceptRequest(self, info: object) -> None:
            url = info.requestUrl()
            if url.scheme().lower() in {"http", "https", "ws", "wss", "ftp", "file"}:
                self.blocked_requests.append(url.toString())
                info.block(True)

    class MessageComposer(QTextEdit):
        send_requested = Signal()

        def keyPressEvent(self, event: QKeyEvent) -> None:
            if (event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
                    and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier
                    and not event.isAutoRepeat()):
                self.send_requested.emit()
                event.accept()
                return
            super().keyPressEvent(event)

    class WebBridge(QObject):
        eventReceived = Signal(str)
        navigationRequested = Signal(str)

        def __init__(self) -> None:
            super().__init__()
            self.ready_for_events = False
            self.pending_events: deque[dict[str, object]] = deque()
            self.pending_navigations: deque[str] = deque()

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
            return json.dumps({"items": entries, "after": next_after,
                               "before": min(max(0, after), len(history))}, ensure_ascii=False)

        @Slot()
        def ready(self) -> None:
            self.ready_for_events = True
            while self.pending_events:
                self.eventReceived.emit(json.dumps(self.pending_events.popleft(), ensure_ascii=False))
            while self.pending_navigations:
                self.navigationRequested.emit(self.pending_navigations.popleft())

    class ConversationPage(QWebEnginePage):
        def __init__(self, profile: object, parent: object) -> None:
            super().__init__(profile, parent)
            self.initial_document_pending = True
            self._hovered_link = ""
            self._pressed_link = ""
            self._press_position = None
            self._clicked_link = ""
            self._click_deadline = 0.0
            self._click_expiry = QTimer(self)
            self._click_expiry.setSingleShot(True)
            self._click_expiry.timeout.connect(self._clear_link_click)
            self.linkHovered.connect(self._remember_hovered_link)

        def _remember_hovered_link(self, url: str) -> None:
            if url != self._hovered_link:
                self._clear_link_click()
                self._pressed_link = ""
            self._hovered_link = url

        def _clear_link_click(self) -> None:
            self._clicked_link = ""
            self._click_deadline = 0.0
            self._click_expiry.stop()

        def eventFilter(self, watched: QObject, event: QEvent) -> bool:
            # Chromium also calls synthetic anchor.click() "LinkClicked". Only
            # native input on the WebView may authorize an external launch.
            if (event.type() == QEvent.Type.MouseButtonPress
                    and event.button() == Qt.MouseButton.LeftButton):
                self._clear_link_click()
                self._pressed_link = self._hovered_link
                self._press_position = event.position().toPoint()
            elif event.type() == QEvent.Type.MouseMove and self._press_position is not None:
                distance = (event.position().toPoint() - self._press_position).manhattanLength()
                if distance >= QApplication.startDragDistance():
                    self._pressed_link = ""
            elif (event.type() == QEvent.Type.MouseButtonRelease
                    and event.button() == Qt.MouseButton.LeftButton):
                if self._pressed_link and self._pressed_link == self._hovered_link:
                    self._clicked_link = self._pressed_link
                    self._click_deadline = time.monotonic() + 0.5
                    self._click_expiry.start(500)
                self._pressed_link = ""
                self._press_position = None
            elif event.type() in (QEvent.Type.Leave, QEvent.Type.Hide):
                self._clear_link_click()
                self._pressed_link = ""
                self._press_position = None
            return super().eventFilter(watched, event)

        def _open_external_link(self, url: QUrl) -> None:
            if not url.isValid() or url.isRelative():
                return
            scheme = url.scheme().lower()
            if scheme in ("https", "http"):
                if url.host() and not url.userInfo():
                    QDesktopServices.openUrl(url)
                return
            if scheme != "file" or not url.isLocalFile() or url.authority():
                return
            local_path = url.toLocalFile()
            if (local_path.startswith("//") or "\\" in local_path
                    or any(ord(character) < 0x20 or ord(character) == 0x7f for character in local_path)):
                return
            path = Path(local_path)
            if not path.is_absolute() or url.hasQuery() or url.hasFragment():
                return
            try:
                # Resolve symlinks before checking the extension and mode so a
                # document-looking link cannot disguise an executable target.
                resolved = path.resolve(strict=True)
                if (not resolved.is_file() or resolved.stat().st_mode & 0o111
                        or any(suffix.lower() in {
                            ".desktop", ".sh", ".bash", ".zsh", ".fish", ".ksh",
                            ".exe", ".com", ".bat", ".cmd", ".msi", ".scr",
                            ".ps1", ".psm1", ".vbs", ".vbe", ".js", ".jse",
                            ".wsf", ".wsh", ".py", ".pyw", ".pl", ".rb",
                            ".jar", ".app", ".appimage", ".run", ".command",
                            ".url", ".lnk", ".webloc", ".scpt", ".workflow",
                        } for suffix in (*path.suffixes, *resolved.suffixes))):
                    return
            except (OSError, ValueError, RuntimeError):
                return
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(resolved)))

        def acceptNavigationRequest(self, url: QUrl, navigation_type: object,
                                    is_main_frame: bool) -> bool:
            if is_main_frame and self.initial_document_pending and url.scheme().lower() == "data":
                self.initial_document_pending = False
                return True
            if (is_main_frame
                    and navigation_type == QWebEnginePage.NavigationType.NavigationTypeLinkClicked):
                clicked_link, deadline = self._clicked_link, self._click_deadline
                self._clear_link_click()
                if clicked_link and url == QUrl(clicked_link) and time.monotonic() <= deadline:
                    self._open_external_link(url)
            return False

        def createWindow(self, window_type: object) -> object:
            return None

    class Window(QMainWindow):
        closed = Signal()

        def _load_history(self):
            if hasattr(self, 'web_channel'):
                previous = self.view.page()
                previous.setWebChannel(None)
                previous.deleteLater()
            page = ConversationPage(self.web_profile, self.view)
            self.view.setPage(page)
            page.setBackgroundColor(Qt.GlobalColor.transparent)
            web_settings = page.settings()
            for setting in (
                    QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows,
                    QWebEngineSettings.WebAttribute.PluginsEnabled,
                    QWebEngineSettings.WebAttribute.JavascriptCanAccessClipboard,
                    QWebEngineSettings.WebAttribute.JavascriptCanPaste,
                    QWebEngineSettings.WebAttribute.LocalContentCanAccessFileUrls,
                    QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls,
                    QWebEngineSettings.WebAttribute.HyperlinkAuditingEnabled,
                    QWebEngineSettings.WebAttribute.FullScreenSupportEnabled):
                web_settings.setAttribute(setting, False)
            page.featurePermissionRequested.connect(
                lambda origin, feature: page.setFeaturePermission(
                    origin, feature, QWebEnginePage.PermissionPolicy.PermissionDeniedByUser
                )
            )
            page.permissionRequested.connect(lambda permission: permission.deny())
            page.newWindowRequested.connect(lambda request: None)

            page.linkHovered.connect(self._show_link_preview)
            self.web_bridge = WebBridge()
            channel = QWebChannel(page)
            channel.registerObject("bridge", self.web_bridge)
            page.setWebChannel(channel)
            self.web_channel = channel
            self.view.setHtml(HTML)
            self.view.focusProxy().installEventFilter(page)
            self.view.focusProxy().installEventFilter(self)

        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("BattleGazer — Conversation")
            self.focus_mode = False
            self.setMinimumSize(480, 400)
            self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)

            self.web_profile = QWebEngineProfile(self)
            self.offline_interceptor = OfflineInterceptor(self.web_profile)
            self.web_profile.setUrlRequestInterceptor(self.offline_interceptor)
            self.view = QWebEngineView(self)
            self.link_preview = QLabel(self.view)
            self.link_preview.setObjectName("linkPreview")
            self.link_preview.setTextFormat(Qt.TextFormat.PlainText)
            self.link_preview.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
            self.link_preview.setStyleSheet(
                "QLabel { background: #222a34; color: #d7e0eb; border: 1px solid #3a4651;"
                "border-top-right-radius: 4px; padding: 3px 6px; font-size: 11px; }"
            )
            self._preview_destination = ""
            self.link_preview.hide()
            self.view.installEventFilter(self)
            self.view.loadStarted.connect(lambda: self._show_link_preview(""))

            root = QWidget(self)
            root.setObjectName("conversationRoot")
            layout = QGridLayout(root)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(0)
            header = QWidget(root)
            header.setObjectName("conversationHeader")
            header.setMinimumHeight(60)
            header.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
            header_layout = QHBoxLayout(header)
            header_layout.setContentsMargins(16, 8, 16, 8)
            header_layout.setSpacing(8)
            identity = QVBoxLayout()
            identity.setContentsMargins(0, 0, 0, 0)
            identity.setSpacing(2)
            model_row = QHBoxLayout()
            model_row.setContentsMargins(0, 0, 0, 0)
            model_row.setSpacing(8)
            self.provider_model = QLabel("Provider · Model", header)
            self.provider_model.setObjectName("providerModel")
            self.provider_model.setTextFormat(Qt.TextFormat.PlainText)
            scale_type(self.provider_model, 1.08)
            self.provider_model.setTextInteractionFlags(
                Qt.TextInteractionFlag.TextSelectableByMouse
                | Qt.TextInteractionFlag.TextSelectableByKeyboard
            )
            self.context_tokens = QLabel("Context unavailable", header)
            self.context_tokens.setObjectName("contextTokens")
            scale_type(self.context_tokens, 0.92)
            self.provider_model.setMinimumWidth(1)
            self.context_tokens.setMinimumWidth(1)
            self.agent_status = QLabel("● Ready", header)
            self.agent_status.setObjectName("agentStatus")
            self.agent_status.setTextFormat(Qt.TextFormat.PlainText)
            self.agent_status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            self.agent_status.installEventFilter(self)
            model_row.addWidget(self.provider_model)
            model_row.addWidget(self.context_tokens)
            model_row.addStretch(1)
            identity.addLayout(model_row)
            identity.addWidget(self.agent_status)
            header_layout.addLayout(identity, 1)
            self.agent_toggle_button = QPushButton(header)
            self.agent_toggle_button.setObjectName("agentToggleButton")
            self.agent_toggle_button.setCheckable(True)
            self.agent_toggle_button.clicked.connect(self._set_agent_enabled)
            self.clown_vision_button = QToolButton(header)
            self.clown_vision_button.setObjectName("clownVisionButton")
            self.clown_vision_button.setCheckable(True)
            self.clown_vision_button.setIcon(clown_icon())
            self.clown_vision_button.setIconSize(QSize(20, 20))
            self.clown_vision_button.setAccessibleName("Clown Vision")
            self.clown_vision_button.setToolTip("Clown Vision: toggle candy colors for the model’s screenshots")
            self.clown_vision_button.setVisible(screenshots_enabled)
            self.reflex_button = QToolButton(header)
            self.reflex_button.setObjectName("reflexButton")
            self.reflex_button.setCheckable(True)
            self.reflex_button.setAccessibleName("Reflex Mode")
            self.reflex_button.setIconSize(QSize(20, 20))
            self.reflex_button.toggled.connect(self._render_reflex)
            self._render_reflex(False)
            self.microphone_icon = microphone_icon(False)
            self.muted_icon = microphone_icon(True)
            self.microphone_button = QToolButton(header)
            self.microphone_button.setObjectName("microphoneButton")
            self.microphone_button.setIconSize(QSize(18, 18))
            self.microphone_button.clicked.connect(self._toggle_microphone)
            for button in (self.clown_vision_button, self.reflex_button, self.microphone_button):
                button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
                button.setFixedSize(36, 36)
                button.setAutoRaise(True)
                header_layout.addWidget(button)
            header_layout.addWidget(self.agent_toggle_button)
            layout.addWidget(header, 0, 0)
            layout.addWidget(self.view, 1, 0)
            layout.setRowStretch(1, 1)

            composer = QWidget(root)
            composer.setObjectName("nativeComposer")
            composer_layout = QHBoxLayout(composer)
            composer_layout.setContentsMargins(16, 12, 16, 12)
            composer_layout.setSpacing(12)
            self.message_input = MessageComposer(composer)
            self.message_input.setObjectName("messageInput")
            self.message_input.setPlaceholderText("Message BattleGazer…")
            self.message_input.setAccessibleName("Message")
            self.message_input.setToolTip("Enter to send · Shift+Enter for a new line")
            scale_type(self.message_input, 1.08)
            input_palette = self.message_input.palette()
            input_palette.setColor(QPalette.ColorRole.Text, QColor("#edf1f6"))
            input_palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#929dab"))
            self.message_input.setPalette(input_palette)
            self.message_input.setMinimumHeight(42)
            self.message_input.setMaximumHeight(140)
            self.message_input.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            self.message_input.textChanged.connect(self._resize_composer)
            self.message_input.send_requested.connect(self._submit_message)
            self.send_button = QPushButton("Send", composer)
            self.send_button.setObjectName("sendButton")
            self.send_button.setMinimumHeight(42)
            self.send_button.clicked.connect(self._submit_message)
            composer_layout.addWidget(self.message_input, 1)
            composer_layout.addWidget(self.send_button)
            layout.addWidget(composer, 2, 0)
            self.panels = PanelOverlay(header)
            self.panels.covered.connect(self.view.setDisabled)
            self.panels.covered.connect(composer.setDisabled)
            layout.addWidget(self.panels, 1, 0, 2, 1)
            self.setCentralWidget(root)
            self.setStyleSheet(SCROLL_STYLE + """
                QMainWindow, #conversationRoot { background: #0e151e; color: #edf1f6; }
                #conversationHeader, #nativeComposer { background: #151f2b; }
                #conversationHeader { border-bottom: 1px solid #304052; }
                #conversationHeader QLabel { background: transparent; }
                #nativeComposer { border-top: 1px solid #304052; }
                #providerModel { color: #929dab; font-weight: 600; }
                #contextTokens { color: #afc0d3; }
                #agentStatus { color: #9ce3d6; }
                #conversationHeader QToolButton { border: 1px solid transparent; border-radius: 8px;
                    background: transparent; padding: 0px; }
                #conversationHeader QToolButton:hover { background: #293848; }
                #clownVisionButton:checked { background: #45395e; border-color: #bca6f5; }
                #reflexButton:checked { background: #514021; border-color: #ffd166; }
                #sendButton, #agentToggleButton { border: 1px solid transparent; border-radius: 8px;
                    background: #81dfca; color: #092c28; padding: 8px 16px; font-weight: 600; }
                #sendButton:hover, #agentToggleButton:hover { background: #a1eddb; }
                #sendButton:disabled { background: #293848; color: #9caab9; }
                #agentToggleButton:checked { background: #ac3445; color: white; }
                #agentToggleButton:checked:hover { background: #c13d50; }
                #conversationHeader QToolButton:focus, #agentToggleButton:focus, #sendButton:focus { border-color: white; }
                #messageInput { border: 1px solid #72889e; border-radius: 10px;
                    background: #0e151e; color: #edf1f6; selection-background-color: #365e58;
                    selection-color: #edf1f6; padding: 8px 10px; }
                #messageInput:focus { border-color: #81dfca; }
            """)
            if output_name:
                self.setWindowTitle(f'BattleGazer — {output_name}')
                # XComposite excludes root children by ID, not clients inside a WM frame.
                self.setWindowFlags(Qt.WindowType.Tool | Qt.WindowType.FramelessWindowHint
                                    | Qt.WindowType.WindowDoesNotAcceptFocus | Qt.WindowType.BypassWindowManagerHint)
                self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
                self.setMinimumSize(320, 200)
                composer.hide()
                self.reflex_button.hide()
                self.microphone_button.hide()
                self.agent_toggle_button.hide()
                self.context_tokens.hide()
                self.provider_model.setText(output_name)
                self._python_activity = None
                self._status_label = 'Worker output'
                self._render_agent_status()
                close = QPushButton('Hide', header)
                close.setObjectName('sendButton')
                close.clicked.connect(self.hide)
                header_layout.addWidget(close)
                self._load_history()
                return
            initial_metadata = conversation_metadata() if conversation_metadata else {}
            self.set_conversation_metadata(initial_metadata)
            self.set_microphone_state(microphone_state())
            self.set_agent_enabled(True)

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
            self._load_history()

        def reset_workspace(self, name, tasks, enabled):
            self.focus_mode = False
            self.panels.dismiss()
            self.workspace_panel.clear_page()
            history.clear()
            # Replace the document and its WebChannel together, including queued navigation.
            self._load_history()
            self.message_input.clear()
            self.message_input.setPlaceholderText('Describe what you want to build together…')
            self.setWindowTitle(f'BattleGazer — {name}')
            self.set_conversation_metadata({})
            self.set_agent_enabled(enabled)
            if hasattr(self, 'task_panel'):
                self.task_panel.reset_workspace(tasks)
            self.permission_panel.refresh(force=True)
            self.message_input.setFocus()

        def install_workspaces(self, store):
            from workspace_panel import WorkspacePanel
            self.workspace_panel = WorkspacePanel(store, self.panels)
            self.workspace_panel.workers.system.changed.connect(self._refresh_audio)
            self.workspace_panel.toggle.setIcon(header_icon(18,
                '<path d="M3 6a2 2 0 0 1 2-2h5l2 3h7a2 2 0 0 1 2 2v9a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2Z '
                'M9 13h6m-3-3v6" fill="none" stroke="#a7e8dc" stroke-width="1.7" stroke-linecap="round"/>'))
            self.workspace_panel.render_toggle()

        def install_permissions(self, bridge):
            from permission_panel import PermissionPanel
            self.permission_panel = PermissionPanel(bridge, self.panels)
            self.permission_panel.toggle.setIcon(header_icon(18,
                '<path d="M12 2 3.5 5.2v6C3.5 16 7 20 12 22c5-2 8.5-6 8.5-10.8v-6Z M8 12l3 3 5-6" '
                'fill="none" stroke="#a7e8dc" stroke-width="1.8" stroke-linejoin="round"/>'))

        def install_tasks(self, tasks):
            from task_panel import TaskPanel
            self.task_panel = TaskPanel(tasks, self.panels)
            self.task_panel.toggle.setIcon(header_icon(18,
                '<path d="M4 5h3v3H4zM4 11h3v3H4zM4 17h3v3H4zM11 6.5h9M11 12.5h9M11 18.5h6" '
                'fill="none" stroke="#a7e8dc" stroke-width="1.7" stroke-linecap="round"/>'))

        def resizeEvent(self, event):
            super().resizeEvent(event)
            compact = self.width() < max(660, self.fontMetrics().height() * 38)
            self.context_tokens.setVisible(not output_name and not compact)
            self.panels.set_compact(compact)

        def _show_link_preview(self, destination: str) -> None:
            url = QUrl(destination)
            display = (
                url.toLocalFile() if url.isLocalFile() and not url.authority() else destination
            )
            # Filenames can legally contain newlines and bidi controls. Keep
            # the browser-style preview single-line and show those explicitly.
            self._preview_destination = "".join(
                f"\\u{ord(character):04x}" if (
                    ord(character) < 0x20 or 0x7f <= ord(character) <= 0x9f
                    or character in "\u061c\u200e\u200f\u2028\u2029\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"
                ) else character for character in display
            )
            self._position_link_preview()

        def _position_link_preview(self) -> None:
            if not self._preview_destination:
                self.link_preview.clear()
                self.link_preview.hide()
                return
            width = max(1, self.view.width() - 12)
            text = self.link_preview.fontMetrics().elidedText(
                self._preview_destination, Qt.TextElideMode.ElideMiddle, max(1, width - 14)
            )
            self.link_preview.setText(text)
            self.link_preview.adjustSize()
            self.link_preview.resize(min(width, self.link_preview.width()), self.link_preview.height())
            self.link_preview.move(0, max(0, self.view.height() - self.link_preview.height()))
            self.link_preview.show()
            self.link_preview.raise_()

        def eventFilter(self, watched: QObject, event: QEvent) -> bool:
            if event.type() == QEvent.Type.Resize and watched is self.agent_status:
                self._render_agent_status()
            elif event.type() in (QEvent.Type.Leave, QEvent.Type.Hide):
                self._show_link_preview("")
                self.view.page()._remember_hovered_link("")
            elif watched is self.view and event.type() == QEvent.Type.Resize:
                self._position_link_preview()
            return super().eventFilter(watched, event)

        def clown_vision_enabled(self) -> bool:
            return self.clown_vision_button.isChecked()

        def _render_reflex(self, enabled: bool) -> None:
            color = '#ffd166' if enabled else '#d7e0eb'
            fill = color if enabled else 'none'
            self.reflex_button.setIcon(header_icon(20,
                f'<path d="M14 2 4 14h7l-1 8 10-12h-7Z" fill="{fill}" stroke="{color}" '
                'stroke-width="1.7" stroke-linejoin="round"/>'))
            self.reflex_button.setToolTip(
                'Reflex Mode on: speech and messages wait until the next round. Use Stop to interrupt.'
                if enabled else 'Turn on Reflex Mode to act without reconsidering or waiting for more speech.')

        def _refresh_audio(self) -> None:
            self.set_microphone_state(microphone_state())

        def _toggle_microphone(self) -> None:
            state = dict(microphone_state())
            generation = state.get("request_generation", 0)
            if isinstance(generation, bool) or not isinstance(generation, int):
                generation = 0
            set_audio_muted(state.get('audio_muted', state.get('muted')) is False, generation + 1)

        def _set_agent_enabled(self, enabled: bool) -> None:
            if set_agent_enabled is not None:
                set_agent_enabled(enabled)
            self.set_agent_enabled(enabled)

        def set_focus_mode(self, enabled):
            self.focus_mode = enabled
            self.set_agent_enabled(self.agent_toggle_button.isChecked())

        def set_agent_enabled(self, enabled: bool) -> None:
            self.agent_toggle_button.setChecked(enabled)
            self.agent_toggle_button.setText("■ Stop" if enabled else "▶ Start")
            self.agent_toggle_button.setAccessibleName("Stop" if enabled else "Start")
            self.agent_toggle_button.setToolTip(
                "Stop model work and suspend background tasks" if enabled
                else "Resume the agent; suspended tasks stay suspended"
            )
            self.message_input.setEnabled(enabled and not self.focus_mode)
            self.send_button.setEnabled(enabled and not self.focus_mode)
            self.microphone_button.setEnabled(enabled)
            self.reset_agent_activity()

        def reset_agent_activity(self) -> None:
            self._python_activity = None
            self._status_label = "● Ready" if self.agent_toggle_button.isChecked() else "■ Stopped"
            if self.focus_mode and self.agent_toggle_button.isChecked():
                self._status_label = 'Focus · main agent off'
            self._render_agent_status()

        def _submit_message(self) -> None:
            if not self.message_input.isEnabled():
                return
            text = self.message_input.toPlainText().strip()
            if text:
                submit_message(text)
                self.message_input.clear()

        def _resize_composer(self) -> None:
            height = round(self.message_input.document().size().height()) + 20
            self.message_input.setFixedHeight(max(42, min(140, height)))

        def publish(self, item: Mapping[str, object]) -> None:
            normalized = dict(item)
            if (item.get("type") == "tool" and item.get("name") == "run_python"
                    and self.agent_toggle_button.isChecked()):
                if item.get("status") == "running":
                    self._python_activity = (item["id"], item.get("description") or "Python")
                    self._render_agent_status()
                elif (item.get("status") in ("completed", "failed", "cancelled")
                      and self._python_activity and self._python_activity[0] == item["id"]):
                    self._python_activity = None
                    self._render_agent_status()
            if self.web_bridge.ready_for_events:
                self.web_bridge.eventReceived.emit(json.dumps(normalized, ensure_ascii=False))
            else:
                self.web_bridge.pending_events.append(normalized)

        def is_ready(self) -> bool:
            return self.web_bridge.ready_for_events

        def navigate_to_message(self, identifier: str) -> None:
            if self.web_bridge.ready_for_events:
                self.web_bridge.navigationRequested.emit(identifier)
            else:
                self.web_bridge.pending_navigations.append(identifier)

        def set_microphone_state(self, state: Mapping[str, object]) -> None:
            muted = state.get('audio_muted', state.get('muted')) is True
            action = state.get('audio_action', 'Enable microphone' if muted else 'Mute microphone')
            self.microphone_button.setIcon(self.muted_icon if muted else self.microphone_icon)
            self.microphone_button.setToolTip(action)
            self.microphone_button.setAccessibleName(action)

        def set_agent_status(self, status: str) -> None:
            if self.agent_toggle_button.isChecked():
                label = STATUS_LABELS.get(status.strip().lower(), status)
                self._status_label = f"● {label}"
                self._render_agent_status()

        def _render_agent_status(self) -> None:
            text = f"● {self._python_activity[1]}" if self._python_activity else self._status_label
            label = self.agent_status
            short = label.fontMetrics().elidedText(text, Qt.TextElideMode.ElideRight, label.width())
            label.setText(short)
            label.setAccessibleName(text)
            label.setToolTip(f"<qt>{escape(text)}</qt>" if short != text else "")

        def set_conversation_metadata(self, metadata: Mapping[str, object]) -> None:
            provider = metadata.get("provider", "Provider")
            model = metadata.get("model", "Model")
            self.provider_model.setText(f"{provider} · {model}")
            count = metadata.get("context_tokens")
            if isinstance(count, int) and not isinstance(count, bool) and count >= 0:
                compact = f"{count / 1000:.1f}k" if count >= 1000 else str(count)
                self.context_tokens.setText(f"≈{compact} context")
            else:
                self.context_tokens.setText("Context unavailable")
            self.provider_model.setToolTip(f'<qt>{escape(self.provider_model.text())}<br>{self.context_tokens.text()}</qt>')

        def dispose(self):
            self.hide()
            # A Hide during teardown must not query a replacement page. Delete the
            # current page before its window-owned WebEngine profile.
            page = self.view.page()
            for target in (self.agent_status, self.view, self.view.focusProxy()):
                if target is not None:
                    target.removeEventFilter(self)
                    target.removeEventFilter(page)
            page.deleteLater()
            self.deleteLater()

        def closeEvent(self, event: object) -> None:
            if output_name:
                self.hide()
                event.accept()
                return
            settings.setValue("geometry", self.saveGeometry())
            settings.setValue("size", self.size())
            settings.setValue("position", self.pos())
            self.closed.emit()
            super().closeEvent(event)

    return Window()
