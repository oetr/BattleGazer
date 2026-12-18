"""Real WebEngine regressions; desktop launches are always mocked."""
from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QTWEBENGINE_DISABLE_SANDBOX", "1")

from PySide6.QtCore import QCoreApplication, QEvent, QPoint, QPointF, QSettings, Qt, QUrl
from PySide6.QtGui import QDesktopServices, QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from conversation_window import ConversationHistory, create_conversation_window


class ConversationLinkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.settings = QSettings(str(Path(self.temporary.name) / "settings.ini"), QSettings.Format.IniFormat)
        self.history = ConversationHistory()
        self.history.apply({"type": "message", "id": "links", "role": "assistant",
                            "text": "[Website](https://example.com/test?q=1)"})
        self.window = create_conversation_window(
            self.history, self.settings, lambda: {"muted": True}, lambda *args: None,
            lambda text: None,
        )
        self.addCleanup(self.close_window)
        self.window.show()
        self.page = self.window.view.page()
        self.wait_for(self.window.is_ready)
        self.wait_for(lambda: self.javascript("!!document.querySelector('#stream a')"))
        self.opener = self.enterContext(patch.object(QDesktopServices, "openUrl", return_value=True))

    def close_window(self):
        self.window.close()
        self.window.view.removeEventFilter(self.window)
        target = self.window.view.focusProxy()
        if target is not None:
            target.removeEventFilter(self.window)
            target.removeEventFilter(self.page)
        self.page.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def wait_for(self, predicate, timeout=8):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            self.app.processEvents()
            if predicate():
                return
            QTest.qWait(20)
        self.fail("Condition timed out")

    def javascript(self, script):
        result = []
        self.page.runJavaScript(script, result.append)
        self.wait_for(lambda: bool(result))
        return result[0]

    def hover(self, selector="#stream a"):
        position = json.loads(self.javascript(
            "JSON.stringify((() => {const r=document.querySelector("
            + json.dumps(selector) + ").getBoundingClientRect(); return [r.x+r.width/2,r.y+r.height/2];})())"
        ))
        point = QPoint(round(position[0]), round(position[1]))
        # Offscreen Qt can retain the global cursor position between windows;
        # move off the link first so a fresh hover event is guaranteed.
        QTest.mouseMove(self.window.view.focusProxy(), QPoint(self.window.view.width() - 2,
                                                             self.window.view.height() - 2))
        QTest.qWait(30)
        QTest.mouseMove(self.window.view.focusProxy(), point)
        self.wait_for(lambda: bool(self.page._hovered_link))
        return point

    def test_permission_overlay_keeps_the_web_view_and_reading_position_in_place(self):
        from types import SimpleNamespace
        from desktop_control import ToolProfile
        from permissions import Permissions, Terms

        window = self.window
        store = Permissions(ToolProfile.DESKTOP)
        window.install_permissions(SimpleNamespace(permissions=store, stopped=False))
        panel = window.permission_panel
        window.resize(920, 760)
        window.message_input.setPlainText('unfinished draft')
        for i in range(30):
            window.publish(self.history.apply(dict(type='message', id=str(i), role='user', text='Reading')))
        self.wait_for(lambda: self.javascript("document.getElementById('stream').children.length >= 31"))
        feed = "document.getElementById('feed')"
        self.javascript(f'{feed}.scrollTop = 320')
        self.wait_for(lambda: self.javascript(f'{feed}.scrollTop') == 320)
        view = window.view.geometry()
        composer = window.message_input.parentWidget().geometry()
        panel.toggle.click()
        self.wait_for(lambda: 0 < panel.height() < view.height())
        self.assertEqual(panel.scroll.verticalScrollBar().maximum(), 0)
        self.assertFalse(window.message_input.isEnabled())
        for _ in range(16):
            store.decide(store.propose([Terms('gaze')]), [])
        panel.tabs['History'].click()
        bar = panel.scroll.verticalScrollBar()
        self.wait_for(lambda: panel.height() == window.height() - view.top() and bar.maximum() > 0)
        self.assertEqual(window.view.geometry(), view)
        self.assertEqual(window.message_input.parentWidget().geometry(), composer)
        self.assertEqual(panel.width(), window.width())
        position = bar.maximum()
        bar.setValue(position)
        store.decide(store.propose([Terms('gaze')]), [])
        panel.refresh()
        self.wait_for(lambda: bar.maximum() > position)
        self.assertEqual(bar.value(), position)
        self.assertEqual(self.javascript(f'{feed}.scrollTop'), 320)
        panel.close_button.click()
        self.assertEqual(self.javascript(f'{feed}.scrollTop'), 320)
        self.assertEqual(window.message_input.toPlainText(), 'unfinished draft')
        self.assertTrue(window.message_input.isEnabled())
        panel.toggle.click()
        panel.tabs['History'].click()
        window.resize(480, 400)
        self.wait_for(lambda: panel.height() == window.height() - view.top())
        self.assertEqual(panel.width(), 480)
        for button in (window.agent_toggle_button, panel.tabs['Overview'], panel.close_button):
            self.assertIs(window.childAt(button.mapTo(window, button.rect().center())), button)

    def test_only_real_click_opens_once_and_webview_stays_put(self):
        original = self.page.url()
        point = self.hover()
        self.opener.assert_not_called()
        # A synthetic click has the same Qt navigation type as a real click.
        self.javascript("document.querySelector('#stream a').click(); true")
        QTest.qWait(150)
        self.opener.assert_not_called()
        self.assertFalse(self.page.acceptNavigationRequest(
            QUrl("https://example.com/test?q=1"), self.page.NavigationType.NavigationTypeLinkClicked, True))
        self.opener.assert_not_called()
        QTest.mouseClick(self.window.view.focusProxy(), Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, point)
        self.wait_for(lambda: self.opener.call_count == 1)
        self.assertEqual(self.opener.call_args.args[0], QUrl("https://example.com/test?q=1"))
        self.assertEqual(self.page.url(), original)
        self.javascript("document.querySelector('#stream a').click(); true")
        QTest.qWait(100)
        self.assertEqual(self.opener.call_count, 1)
        for kind in (self.page.NavigationType.NavigationTypeOther,
                     self.page.NavigationType.NavigationTypeRedirect,
                     self.page.NavigationType.NavigationTypeFormSubmitted):
            self.assertFalse(self.page.acceptNavigationRequest(QUrl("https://example.com"), kind, True))
        self.assertFalse(self.page.acceptNavigationRequest(
            QUrl("https://example.com"), self.page.NavigationType.NavigationTypeLinkClicked, False))
        self.assertEqual(self.opener.call_count, 1)

    def test_native_destination_validation(self):
        for destination in ("https://example.com/path", "http://example.com/path"):
            self.page._open_external_link(QUrl(destination))
        self.assertEqual(self.opener.call_count, 2)
        self.opener.reset_mock()
        for destination in ("javascript:alert(1)", "data:text/html,hi", "vbscript:msgbox(1)",
                            "custom:launch", "ftp://example.com/a", "https:///", "/relative",
                            "https://user:password@example.com", "file://remote-host/etc/passwd",
                            "file:///%2fremote-host/report.pdf", "file:///tmp/%00report.pdf",
                            "file:///tmp/%5creport.pdf", "file:///tmp/report.pdf?", "file:///tmp/report.pdf#",
                            "file:relative.pdf", "file:///missing.pdf"):
            self.page._open_external_link(QUrl(destination))
        self.opener.assert_not_called()
        directory = Path(self.temporary.name)
        report = directory / "report with spaces.pdf"
        report.write_bytes(b"test fixture")
        self.page._open_external_link(QUrl.fromLocalFile(str(report)))
        self.opener.assert_called_once_with(QUrl.fromLocalFile(str(report)))
        self.opener.reset_mock()
        self.page._open_external_link(QUrl.fromLocalFile(str(directory)))
        for extension in ("desktop", "sh", "EXE", "bat", "cmd", "py", "js", "AppImage", "lnk"):
            executable = directory / ("launch." + extension)
            executable.write_bytes(b"test fixture")
            self.page._open_external_link(QUrl.fromLocalFile(str(executable)))
        executable = directory / "executable.pdf"
        executable.write_bytes(b"test fixture")
        executable.chmod(0o755)
        self.page._open_external_link(QUrl.fromLocalFile(str(executable)))
        alias = directory / "alias.pdf"
        alias.symlink_to(directory / "launch.sh")
        self.page._open_external_link(QUrl.fromLocalFile(str(alias)))
        self.opener.assert_not_called()

    def test_release_without_press_and_drag_do_not_authorize_synthetic_click(self):
        point = self.hover()
        target = self.window.view.focusProxy()
        QTest.mouseRelease(target, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        self.javascript("document.querySelector('#stream a').click(); true")
        QTest.qWait(100)
        self.opener.assert_not_called()
        QTest.mousePress(target, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        moved = point + QPoint(QApplication.startDragDistance() + 2, 0)
        event = QMouseEvent(QEvent.Type.MouseMove, QPointF(moved),
                            QPointF(target.mapToGlobal(moved)), Qt.MouseButton.NoButton,
                            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(target, event)
        QTest.mouseRelease(target, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, moved)
        self.javascript("document.querySelector('#stream a').click(); true")
        QTest.qWait(100)
        self.opener.assert_not_called()

    def test_blank_and_download_links_use_the_same_native_route(self):
        report = Path(self.temporary.name) / "report.pdf"
        report.write_bytes(b"document fixture")
        local_url = QUrl.fromLocalFile(str(report)).toString(QUrl.ComponentFormattingOption.FullyEncoded)
        destinations = ["https://example.com/report", local_url]
        downloads = []
        self.window.web_profile.downloadRequested.connect(downloads.append)
        original = self.page.url()
        for index, destination in enumerate(destinations):
            identifier = f"variant{index}"
            self.publish_message(identifier,
                f'<a href="{destination}" target="_blank" download="report.pdf" '
                'ping="https://example.invalid/ping">Open report</a>')
            selector = f"[data-id={identifier}] a"
            self.assertFalse(self.javascript(
                f"(() => {{ const a=document.querySelector('{selector}'); "
                "return ['target','download','ping'].some(name=>a.hasAttribute(name)); })()"))
            point = self.hover(selector)
            QTest.mouseClick(self.window.view.focusProxy(), Qt.MouseButton.LeftButton,
                             Qt.KeyboardModifier.NoModifier, point)
            self.wait_for(lambda: self.opener.call_count == index + 1)
            self.assertEqual(self.opener.call_args.args[0], QUrl(destination))
            self.assertEqual(self.page.url(), original)
            self.javascript(f"document.querySelector('{selector}').click(); true")
            QTest.qWait(100)
            self.assertEqual(self.opener.call_count, index + 1)
        self.assertEqual(downloads, [])

    def test_navigation_gate_rejects_expired_mismatched_and_repeated_data_requests(self):
        self.assertFalse(self.page.initial_document_pending)
        link_type = self.page.NavigationType.NavigationTypeLinkClicked
        self.assertFalse(self.page.acceptNavigationRequest(
            QUrl("data:text/html,not-the-conversation"),
            self.page.NavigationType.NavigationTypeOther, True))
        self.page._clicked_link = "https://example.com/report"
        self.page._click_deadline = time.monotonic() + 0.5
        self.assertFalse(self.page.acceptNavigationRequest(QUrl("https://example.com/different"), link_type, True))
        self.assertFalse(self.page._clicked_link)
        self.page._clicked_link = "https://example.com/report"
        self.page._click_deadline = time.monotonic() - 0.1
        self.assertFalse(self.page.acceptNavigationRequest(QUrl("https://example.com/report"), link_type, True))
        self.opener.assert_not_called()

    def test_html_anchor_url_policy_and_clicked_local_document(self):
        report = Path(self.temporary.name) / "report with spaces.pdf"
        report.write_bytes(b"document fixture")
        file_url = QUrl.fromLocalFile(str(report)).toString(QUrl.ComponentFormattingOption.FullyEncoded)
        item = {"type": "message", "id": "policy", "role": "assistant", "text": (
            f'[Report]({file_url})\n\n'
            '<a href="https://example.com/path">HTTPS</a> '
            '<a href="http://example.com/path">HTTP</a> '
            '<a href="javascript:alert(1)">script</a> '
            '<a href="java&#x09;script:alert(1)">obfuscated</a> '
            '<a href="data:text/html,hello">data</a> '
            '<a href="vbscript:msgbox(1)">vbs</a> '
            '<a href="file://remote-host/share/report.pdf">remote file</a> '
            '<a href="file:relative.pdf">relative file</a> '
            '<a href="file:////remote-host/share/report.pdf">UNC file</a> '
            '<a href="file:///tmp/a.pdf?query=1">file query</a> '
            '<a href="file:///tmp/a.pdf?">empty file query</a> '
            '<a href="file:///tmp/a.pdf#">empty file fragment</a> '
            '<a href="file:///%2fremote-host/report.pdf">encoded UNC</a> '
            '<a href="file:///tmp/%00report.pdf">encoded control</a> '
            '<a href="ftp://example.com/a">FTP</a> '
            '<a href="custom:launch">custom</a> '
            '<a href="https://user:secret@example.com">credentials</a> '
            '<img src="file:///tmp/should-not-load.png">'
        )}
        self.history.apply(item)
        self.window.publish(item)
        self.wait_for(lambda: self.javascript("!!document.querySelector('[data-id=policy] a')"))
        links = json.loads(self.javascript(
            "JSON.stringify([...document.querySelectorAll('[data-id=policy] a')].map(a => a.getAttribute('href')))"
        ))
        self.assertEqual(links[:3], [file_url, "https://example.com/path", "http://example.com/path"])
        self.assertTrue(all(link is None for link in links[3:]), links)
        self.assertFalse(self.javascript("document.querySelector('[data-id=policy] img').hasAttribute('src')"))
        self.opener.assert_not_called()
        point = self.hover("[data-id=policy] a")
        self.assertEqual(self.window.link_preview.text(), str(report))
        QTest.mouseClick(self.window.view.focusProxy(), Qt.MouseButton.LeftButton,
                         Qt.KeyboardModifier.NoModifier, point)
        self.wait_for(lambda: self.opener.call_count == 1)
        self.opener.assert_called_once_with(QUrl.fromLocalFile(str(report)))

    def test_hover_preview_is_plain_text_responsive_and_never_launches(self):
        self.assertFalse(self.window.link_preview.isVisible())
        self.hover()
        self.wait_for(self.window.link_preview.isVisible)
        label = self.window.link_preview
        self.assertEqual(label.text(), "https://example.com/test?q=1")
        self.assertEqual(label.textFormat(), Qt.TextFormat.PlainText)
        self.assertTrue(label.testAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents))
        self.assertEqual(label.x(), 0)
        self.assertEqual(label.y() + label.height(), self.window.view.height())
        self.opener.assert_not_called()
        self.window._show_link_preview("file:///tmp/report%20%3Cimg%3E.pdf")
        self.assertEqual(label.text(), "/tmp/report <img>.pdf")
        single_line_height = label.height()
        self.window._show_link_preview("file:///tmp/" + "%0A" * 100 + "%E2%80%AEreport.pdf")
        self.assertEqual(label.height(), single_line_height)
        self.assertNotIn("\n", label.text())
        self.assertNotIn("\u202e", label.text())
        self.assertIn("\\u000a", label.text())
        self.window._show_link_preview("https://example.com/" + "long-path/" * 100)
        self.window.resize(480, 450)
        self.app.processEvents()
        self.assertLessEqual(label.width(), self.window.view.width())
        self.assertEqual(label.y() + label.height(), self.window.view.height())
        self.assertIn("…", label.text())
        QTest.mouseMove(self.window.message_input.viewport(), QPoint(10, 10))
        self.wait_for(lambda: not label.isVisible())
        self.window._show_link_preview("https://example.com")
        self.window.hide()
        self.app.processEvents()
        self.assertEqual(label.text(), "")
        self.opener.assert_not_called()

    def test_noop_wheel_does_not_disarm_a_real_link_click(self):
        point = self.hover()
        target = self.window.view.focusProxy()
        event = QWheelEvent(QPointF(point), QPointF(target.mapToGlobal(point)), QPoint(),
                            QPoint(0, 120), Qt.MouseButton.NoButton,
                            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False)
        QApplication.sendEvent(target, event)
        self.app.processEvents()
        self.opener.assert_not_called()
        QTest.mouseClick(target, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, point)
        self.wait_for(lambda: self.opener.call_count == 1)

    def publish_message(self, identifier, text, role="assistant"):
        item = {"type": "message", "id": identifier, "role": role, "text": text}
        self.history.apply(item)
        self.window.publish(item)
        self.wait_for(lambda: self.javascript(
            f"!!document.querySelector('[data-id={identifier}] .message-text')"))

    def test_offline_library_globals_and_static_svg_drawings(self):
        libraries = json.loads(self.javascript(
            "JSON.stringify({marked:typeof marked.parse,purifier:typeof DOMPurify.sanitize,"
            "version:DOMPurify.version,highlight:typeof hljs.highlightElement})"))
        self.assertEqual(libraries, {"marked": "function", "purifier": "function",
                                     "version": "3.4.17", "highlight": "function"})
        self.publish_message("drawing", '''<svg xmlns="http://www.w3.org/2000/svg" width="120" height="60" viewBox="0 0 120 60">
<defs><linearGradient id="drawing_gradient"><stop offset="0" stop-color="red"/><stop offset="1" stop-color="blue"/></linearGradient><radialGradient id="drawing_radial"><stop offset="0" stop-color="white"/><stop offset="1" stop-color="black"/></radialGradient></defs>
<g transform="translate(1 2)" stroke="#fff"><rect width="30" height="20" fill="url(#drawing_gradient)"/><circle cx="40" cy="20" r="10" fill="url('#drawing_radial')"/><ellipse cx="60" cy="20" rx="8" ry="5"/><line x1="0" y1="30" x2="30" y2="30"/><polyline points="1,1 2,2 3,1"/><polygon points="5,5 6,6 7,5"/><path d="M10 10L20 20" fill="rgb(10 20 30 / 50%)"/><text x="1" y="55">Static drawing</text></g>
</svg>''')
        state = json.loads(self.javascript("""JSON.stringify((() => {
          const svg = document.querySelector('[data-id=drawing] svg');
          const rect = svg.querySelector('rect');
          return {ns:svg.namespaceURI, viewBox:svg.getAttribute('viewBox'),
            width:svg.getBoundingClientRect().width, height:svg.getBoundingClientRect().height,
            gradient:!!svg.querySelector('linearGradient stop'), radial:!!svg.querySelector('radialGradient'),
            fill:rect.getAttribute('fill'), stroke:svg.querySelector('g').getAttribute('stroke'),
            transform:svg.querySelector('g').getAttribute('transform'),
            pathFill:svg.querySelector('path').getAttribute('fill'),
            shapes:['rect','circle','ellipse','line','polyline','polygon','path','text'].every(tag=>!!svg.querySelector(tag)),
            inert:[svg,...svg.querySelectorAll('*')].every(node=>getComputedStyle(node).pointerEvents==='none')};
        })())"""))
        self.assertEqual(state["ns"], "http://www.w3.org/2000/svg")
        self.assertEqual(state["viewBox"], "0 0 120 60")
        self.assertEqual((state["width"], state["height"]), (120, 60))
        self.assertTrue(all(state[key] for key in ("gradient", "radial", "shapes", "inert")))
        self.assertEqual(state["fill"], "url(#drawing_gradient)")
        self.assertEqual(state["stroke"], "#fff")
        self.assertEqual(state["transform"], "translate(1 2)")
        self.assertEqual(state["pathFill"], "rgb(10 20 30 / 50%)")
        self.publish_message("wide", '<svg width="4000" height="2000" viewBox="0 0 4000 2000"><rect width="4000" height="2000" fill="green"/></svg>')
        self.window.resize(480, 500)
        self.app.processEvents()
        self.assertTrue(self.javascript("""(() => {
          const svg=document.querySelector('[data-id=wide] svg');
          const bounds=svg.getBoundingClientRect();
          const feed=document.getElementById('feed');
          return bounds.width <= svg.parentElement.clientWidth + 1
            && Math.abs(bounds.height/bounds.width - 0.5) < 0.01
            && feed.scrollWidth <= feed.clientWidth + 1;
        })()"""))
        self.publish_message("literal", '<svg><text>Literal user input</text></svg>', role="user")
        self.assertFalse(self.javascript("!!document.querySelector('[data-id=literal] svg')"))
        self.opener.assert_not_called()

    def test_svg_active_content_and_external_references_are_removed_before_insertion(self):
        references = ["https://example.invalid/svg-resource.svg#g", "file:///tmp/resource.svg#g",
                      "//example.invalid/svg-resource.svg#g", "relative.svg#g",
                      "data:image/svg+xml,resource", "blob:https://example.invalid/resource"]
        attributes = ["fill", "stroke", "filter", "clip-path", "mask", "marker-start",
                      "marker-mid", "marker-end", "color-profile"]
        shapes = [f'<rect width="10" height="10" {name}="url({url})"/>'
                  for name in attributes for url in references]
        shapes += [
            '<rect width="10" height="10" fill="u\\72l(https://example.invalid/escaped.svg#g)"/>',
            '<rect width="10" height="10" fill="url(https://example.invalid/fallback.svg#g) red"/>',
            '<rect width="10" height="10" fill="var(--paint, url(https://example.invalid/var.svg#g))"/>',
            '<rect width="10" height="10" filter="url(#local) url(https://example.invalid/list.svg#g)"/>',
        ]
        self.publish_message("hostile", '''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="100" height="50" viewBox="0 0 100 50" href="https://example.invalid/root" xlink:href="file:///tmp/root.svg" fill="url(https://example.invalid/root.svg#g)" onload="window.svgExecuted=true">
<script>window.svgExecuted=true</script><style>body{color:red}</style>
<foreignObject><iframe src="https://example.invalid/frame"></iframe></foreignObject>
<image href="https://example.invalid/image.svg"/><use xlink:href="https://example.invalid/use.svg#g"/>
<animate attributeName="href" values="https://example.invalid/animate"/><animateColor attributeName="fill" values="red;blue"/><animateMotion/><animateTransform/><set attributeName="fill" to="red"/>
<a href="https://example.invalid/link"><text x="0" y="20">unwrapped</text><rect width="10" height="10" pointer-events="all"/></a>
<defs><linearGradient id="hostile_gradient" href="https://example.invalid/gradient.svg#g"><stop offset="0" stop-color="blue"/></linearGradient></defs>
<g style="fill:red" onclick="window.svgExecuted=true">''' + "".join(shapes) + '</g></svg>')
        state = json.loads(self.javascript("""JSON.stringify((() => {
          const root=document.querySelector('[data-id=hostile]');
          const svg=root.querySelector('svg');
          return {exists:!!svg, active:!!root.querySelector('script,style,iframe,foreignObject,image,use,animate,animateColor,animateMotion,animateTransform,set,svg a,filter'),
            linked:[svg,...svg.querySelectorAll('*')].some(node=>[...node.attributes].some(a=>a.localName==='href')),
            badAttributes:[...root.querySelectorAll('*')].some(node=>[...node.attributes].some(a=>a.name==='style'||a.name.startsWith('on')||/example\\.invalid|resource\\.svg|relative\\.svg|data:image|blob:|var\\(|\\\\72l/.test(a.value))),
            text:svg.textContent, inert:[svg,...svg.querySelectorAll('*')].every(node=>getComputedStyle(node).pointerEvents==='none'),
            executed:!!window.svgExecuted};
        })())"""))
        self.assertTrue(state["exists"])
        self.assertTrue(state["inert"])
        self.assertIn("unwrapped", state["text"])
        self.assertFalse(any(state[key] for key in ("active", "linked", "badAttributes", "executed")), state)
        QTest.qWait(250)
        self.assertFalse(any("example.invalid" in url or "/tmp/resource.svg" in url
                             for url in self.window.offline_interceptor.blocked_requests))
        self.opener.assert_not_called()


if __name__ == "__main__":
    unittest.main()
