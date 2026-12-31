import contextlib
import http.client
import os
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import machine_intelligence.dashboard_server as ds
from tests.test_dashboard_data import LATHE, _snapshot_tree
from tests.test_dashboard_server import DashboardServerTestBase

UI_DIR = Path(ds.__file__).resolve().parent / "dashboard_web"
STATIC_FILES = (
    ("/static/dashboard.css", "dashboard.css", ds.DASHBOARD_CSS_CONTENT_TYPE),
    ("/static/dashboard-core.js", "dashboard-core.js", ds.DASHBOARD_JS_CONTENT_TYPE),
    ("/static/dashboard-overview.js", "dashboard-overview.js", ds.DASHBOARD_JS_CONTENT_TYPE),
    ("/static/dashboard-sessions.js", "dashboard-sessions.js", ds.DASHBOARD_JS_CONTENT_TYPE),
    ("/static/dashboard-trends.js", "dashboard-trends.js", ds.DASHBOARD_JS_CONTENT_TYPE),
    ("/static/dashboard-events.js", "dashboard-events.js", ds.DASHBOARD_JS_CONTENT_TYPE),
    ("/static/dashboard-baselines.js", "dashboard-baselines.js", ds.DASHBOARD_JS_CONTENT_TYPE),
    ("/static/dashboard-ml.js", "dashboard-ml.js", ds.DASHBOARD_JS_CONTENT_TYPE),
    ("/static/dashboard-quality.js", "dashboard-quality.js", ds.DASHBOARD_JS_CONTENT_TYPE),
)
PAGE_ROUTES = (
    "/",
    "/overview",
    "/sensor-trends",
    "/sessions",
    "/events",
    "/baselines",
    "/ml",
    "/quality",
    f"/overview?machine_id={LATHE}",
    f"/sessions?machine_id={LATHE}&split=eval",
    f"/sensor-trends?machine_id={LATHE}&session_id=1&method=global_zscore",
    f"/events?machine_id={LATHE}&session_id=1&fault_type=increased_vibration&method=global_zscore",
    f"/baselines?machine_id={LATHE}&method=robust_mad&train_alarm_rate=0.01",
    f"/ml?machine_id={LATHE}&method=pca_reconstruction&train_alarm_rate=0.05",
    f"/quality?flag=vibration_zero&machine_id={LATHE}",
)


def _find_browser():
    candidates = [
        os.environ.get("CHROME_PATH"),
        shutil.which("chrome"),
        shutil.which("google-chrome"),
        shutil.which("chromium"),
        shutil.which("chromium-browser"),
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return candidate
    return None


BROWSER = _find_browser()


def _is_wsl():
    if not sys.platform.startswith("linux"):
        return False
    if os.environ.get("WSL_DISTRO_NAME") or os.environ.get("WSL_INTEROP"):
        return True
    try:
        version = Path("/proc/version").read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        return False
    return "microsoft" in version


def _is_wsl_windows_browser(browser=None):
    browser = BROWSER if browser is None else browser
    return bool(browser) and str(browser).lower().endswith(".exe") and _is_wsl()


def _convert_wsl_path(flag, path):
    result = subprocess.run(
        ["wslpath", flag, str(path)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    converted = result.stdout.strip()
    if not converted:
        raise RuntimeError(f"wslpath {flag} returned an empty path for {path!r}.")
    return converted


def _to_windows_path(path):
    return _convert_wsl_path("-w", path)


def _windows_temp_dir():
    result = subprocess.run(
        ["cmd.exe", "/d", "/c", "echo", "%TEMP%"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    windows_temp = result.stdout.strip()
    if not windows_temp or windows_temp == "%TEMP%":
        raise RuntimeError("Could not determine the Windows temporary directory.")
    return Path(_convert_wsl_path("-u", windows_temp))


def _wait_for_server(host, port, timeout=5.0, interval=0.05):
    deadline = time.monotonic() + timeout
    last_error = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"Test server at http://{host}:{port} did not become reachable "
                f"within {timeout:g}s: {last_error or 'no connection attempt completed'}"
            )
        connection = http.client.HTTPConnection(host, port, timeout=min(1.0, remaining))
        try:
            connection.request("GET", "/")
            response = connection.getresponse()
            response.read()
            return
        except (OSError, http.client.HTTPException) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        finally:
            connection.close()
        time.sleep(min(interval, max(0.0, deadline - time.monotonic())))


def _wait_for_windows_server(host, port, timeout=5.0, interval=0.05):
    url = f"http://{host}:{port}/"
    deadline = time.monotonic() + timeout
    last_error = None
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError(
                f"Test server at {url} did not become reachable from Windows "
                f"within {timeout:g}s: {last_error or 'no connection attempt completed'}"
            )
        attempt_timeout = min(1.0, remaining)
        try:
            result = subprocess.run(
                [
                    "curl.exe",
                    "--silent",
                    "--show-error",
                    "--fail",
                    "--head",
                    "--max-time",
                    f"{attempt_timeout:.3f}",
                    url,
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=attempt_timeout,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            last_error = f"{type(exc).__name__}: {exc}"
        else:
            if result.returncode == 0:
                return
            detail = (result.stderr or result.stdout).strip()
            last_error = f"curl.exe exit {result.returncode}: {detail or 'no output'}"
        time.sleep(min(interval, max(0.0, deadline - time.monotonic())))


@contextlib.contextmanager
def _chrome_profile_dir():
    use_windows_paths = _is_wsl_windows_browser()
    parent = _windows_temp_dir() if use_windows_paths else None
    with tempfile.TemporaryDirectory(dir=parent) as profile:
        yield _to_windows_path(profile) if use_windows_paths else profile


class DashboardBrowserEnvironmentTests(unittest.TestCase):
    def test_wsl_windows_browser_detection_requires_wsl_and_exe(self):
        module = sys.modules[__name__]
        with mock.patch.object(module, "_is_wsl", return_value=True):
            self.assertTrue(
                _is_wsl_windows_browser("/mnt/c/Program Files/Google/Chrome/Application/chrome.exe")
            )
            self.assertTrue(_is_wsl_windows_browser(r"C:\Chrome\CHROME.EXE"))
            self.assertFalse(_is_wsl_windows_browser("/usr/bin/google-chrome"))
            with mock.patch.object(module, "BROWSER", None):
                self.assertFalse(_is_wsl_windows_browser(None))
        with mock.patch.object(module, "_is_wsl", return_value=False):
            self.assertFalse(
                _is_wsl_windows_browser(r"C:\Program Files\Google\Chrome\Application\chrome.exe")
            )

    def test_to_windows_path_uses_wslpath_and_strips_newline(self):
        completed = subprocess.CompletedProcess(
            ["wslpath", "-w", "/mnt/c/Temp/profile"],
            0,
            stdout="C:\\Temp\\profile\r\n",
            stderr="",
        )
        with mock.patch.object(subprocess, "run", return_value=completed) as run:
            result = _to_windows_path("/mnt/c/Temp/profile")
        self.assertEqual(result, "C:\\Temp\\profile")
        self.assertEqual(run.call_args.args[0], ["wslpath", "-w", "/mnt/c/Temp/profile"])
        self.assertTrue(run.call_args.kwargs["check"])

    def test_windows_temp_dir_uses_windows_temp_and_wslpath(self):
        def fake_run(args, **kwargs):
            if args[0] == "cmd.exe":
                return subprocess.CompletedProcess(args, 0, stdout="C:\\Temp\r\n", stderr="")
            self.assertEqual(args, ["wslpath", "-u", "C:\\Temp"])
            return subprocess.CompletedProcess(args, 0, stdout="/mnt/c/Temp\n", stderr="")

        with mock.patch.object(subprocess, "run", side_effect=fake_run):
            self.assertEqual(_windows_temp_dir(), Path("/mnt/c/Temp"))

    def test_wsl_windows_browser_uses_windows_profile_and_cleans_up(self):
        module = sys.modules[__name__]
        with tempfile.TemporaryDirectory() as windows_temp:
            seen = {}

            def fake_to_windows(path):
                seen["profile"] = Path(path)
                return "C:\\Temp\\dashboard-profile"

            with (
                mock.patch.object(module, "BROWSER", "/mnt/c/chrome/chrome.exe"),
                mock.patch.object(module, "_is_wsl", return_value=True),
                mock.patch.object(
                    module, "_windows_temp_dir", return_value=Path(windows_temp)
                ) as windows_temp_dir,
                mock.patch.object(module, "_to_windows_path", side_effect=fake_to_windows),
            ):
                with _chrome_profile_dir() as profile:
                    self.assertEqual(profile, "C:\\Temp\\dashboard-profile")
                    self.assertEqual(seen["profile"].parent, Path(windows_temp))
                    self.assertTrue(seen["profile"].is_dir())
                windows_temp_dir.assert_called_once_with()
            self.assertFalse(seen["profile"].exists())

    def test_native_browser_keeps_default_profile_without_conversion(self):
        module = sys.modules[__name__]
        for browser in ("/usr/bin/google-chrome", r"C:\Chrome\chrome.exe"):
            with (
                mock.patch.object(module, "BROWSER", browser),
                mock.patch.object(module, "_is_wsl", return_value=False),
                mock.patch.object(module, "_windows_temp_dir") as windows_temp_dir,
                mock.patch.object(module, "_to_windows_path") as to_windows_path,
            ):
                with _chrome_profile_dir() as profile:
                    self.assertTrue(Path(profile).is_dir())
                    windows_temp_dir.assert_not_called()
                    to_windows_path.assert_not_called()

    def test_wait_for_server_retries_until_server_responds(self):
        failing_connection = mock.MagicMock()
        failing_connection.request.side_effect = ConnectionRefusedError("not ready yet")
        ready_connection = mock.MagicMock()
        ready_connection.getresponse.return_value.read.return_value = b""
        with (
            mock.patch.object(
                http.client,
                "HTTPConnection",
                side_effect=[failing_connection, ready_connection],
            ) as connection,
            mock.patch.object(time, "sleep") as sleep,
        ):
            _wait_for_server("127.0.0.1", 12345, timeout=1.0, interval=0.01)
        self.assertEqual(connection.call_count, 2)
        failing_connection.request.assert_called_once_with("GET", "/")
        failing_connection.close.assert_called_once_with()
        ready_connection.request.assert_called_once_with("GET", "/")
        ready_connection.close.assert_called_once_with()
        sleep.assert_called_once_with(0.01)

    def test_wait_for_server_timeout_includes_address_and_last_error(self):
        connection = mock.MagicMock()
        connection.request.side_effect = ConnectionRefusedError("refused")
        with (
            mock.patch.object(http.client, "HTTPConnection", return_value=connection),
            mock.patch.object(time, "monotonic", side_effect=[0.0, 0.1, 0.1, 1.0]),
            mock.patch.object(time, "sleep") as sleep,
        ):
            with self.assertRaises(RuntimeError) as raised:
                _wait_for_server("127.0.0.1", 12345, timeout=1.0, interval=0.01)
        message = str(raised.exception)
        self.assertIn("http://127.0.0.1:12345", message)
        self.assertIn("within 1s", message)
        self.assertIn("ConnectionRefusedError: refused", message)
        sleep.assert_called_once_with(0.01)

    def test_wait_for_windows_server_retries_until_curl_succeeds(self):
        failed = subprocess.CompletedProcess(
            ["curl.exe"], 7, stdout="", stderr="Failed to connect to 127.0.0.1"
        )
        succeeded = subprocess.CompletedProcess(["curl.exe"], 0, stdout="", stderr="")
        with (
            mock.patch.object(subprocess, "run", side_effect=[failed, succeeded]) as run,
            mock.patch.object(time, "sleep") as sleep,
        ):
            _wait_for_windows_server("127.0.0.1", 12345, timeout=1.0, interval=0.01)
        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            command = call.args[0]
            self.assertEqual(command[0], "curl.exe")
            self.assertEqual(command[-1], "http://127.0.0.1:12345/")
            self.assertIn("--max-time", command)
            self.assertTrue(call.kwargs["capture_output"])
            self.assertTrue(call.kwargs["text"])
        sleep.assert_called_once_with(0.01)

    def test_wait_for_windows_server_timeout_includes_address_and_last_error(self):
        failed = subprocess.CompletedProcess(
            ["curl.exe"],
            7,
            stdout="",
            stderr="Failed to connect to 127.0.0.1 port 12345: Connection refused",
        )
        with (
            mock.patch.object(subprocess, "run", return_value=failed) as run,
            mock.patch.object(time, "monotonic", side_effect=[0.0, 0.1, 0.1, 1.0]),
            mock.patch.object(time, "sleep") as sleep,
        ):
            with self.assertRaises(RuntimeError) as raised:
                _wait_for_windows_server("127.0.0.1", 12345, timeout=1.0, interval=0.01)
        message = str(raised.exception)
        self.assertIn("http://127.0.0.1:12345/", message)
        self.assertIn("from Windows", message)
        self.assertIn("within 1s", message)
        self.assertIn("curl.exe exit 7", message)
        self.assertIn("Connection refused", message)
        run.assert_called_once()
        sleep.assert_called_once_with(0.01)


class DashboardUiTests(DashboardServerTestBase):
    def test_page_routes_serve_read_only_dashboard_shell(self):
        for path in PAGE_ROUTES:
            status, headers, body = self.request("GET", path)
            self.assertEqual(status, 200, path)
            self.assertEqual(headers.get("content-type"), ds.DASHBOARD_HTML_CONTENT_TYPE, path)
            self.assertEqual(headers.get("cache-control"), "no-store", path)
            self.assert_security_headers(headers)
            html = body.decode("utf-8")
            self.assertTrue(html.lower().startswith("<!doctype html>"), path)
            for phrase in (
                "SIMULATED DATA",
                "Historical simulated records only",
                "Not live telemetry",
                "Sensor units are not documented",
                'href="/static/dashboard.css"',
                'src="/static/dashboard-core.js"',
                'data-route="overview"',
                'data-route="sensor-trends"',
                'data-route="sessions"',
                'data-route="events"',
                'data-route="baselines"',
                'data-route="ml"',
                'data-route="quality"',
                'src="/static/dashboard-events.js"',
                'src="/static/dashboard-baselines.js"',
                'src="/static/dashboard-ml.js"',
                'src="/static/dashboard-quality.js"',
            ):
                self.assertIn(phrase, html, path)
            self.assertNotIn("<script>", html.lower(), path)

    def test_head_requests_for_pages_and_static_files_have_no_body(self):
        for path in (
            "/",
            "/overview",
            "/sensor-trends",
            "/sessions",
            "/events",
            "/baselines",
            "/ml",
            "/quality",
        ) + tuple(route for route, _, _ in STATIC_FILES):
            get_status, get_headers, get_body = self.request("GET", path)
            head_status, head_headers, head_body = self.request("HEAD", path)
            self.assertEqual(get_status, 200, path)
            self.assertEqual(head_status, 200, path)
            self.assertTrue(get_body, path)
            self.assertEqual(head_body, b"", path)
            self.assertEqual(head_headers.get("content-type"), get_headers.get("content-type"), path)
            self.assertEqual(
                head_headers.get("content-length"), get_headers.get("content-length"), path
            )
            self.assert_security_headers(head_headers)

    def test_allowlisted_static_files_are_served_with_security_headers(self):
        for route, filename, content_type in STATIC_FILES:
            status, headers, body = self.request("GET", route)
            self.assertEqual(status, 200, route)
            self.assertEqual(headers.get("content-type"), content_type, route)
            self.assertEqual(body, (UI_DIR / filename).read_bytes(), route)
            self.assert_security_headers(headers)
            csp = headers["content-security-policy"]
            self.assertIn("default-src 'none'", csp)
            self.assertIn("script-src 'self'", csp)
            self.assertIn("style-src 'self'", csp)
            self.assertIn("connect-src 'self'", csp)
            self.assertIn("frame-ancestors 'none'", csp)
            self.assertNotIn("unsafe-eval", csp)
            self.assertNotIn("http:", csp)
            self.assertNotIn("https:", csp)

    def test_static_routes_reject_unapproved_paths_and_traversal(self):
        for path in (
            "/static/dashboard_server.py",
            "/static/dashboard.js",
            "/static/unknown.js",
            "/static/",
            "/static/dashboard-core.js/extra",
            "/static/../dashboard_server.py",
            "/static/%2e%2e/dashboard_server.py",
            "/static/..%2fdashboard_server.py",
            "/static/..%5cdashboard_server.py",
            "/dashboard_web/index.html",
            "/machine_intelligence/dashboard_web/index.html",
            "/machine_intelligence/dashboard_web/dashboard-core.js",
            "/machine_intelligence/dashboard_server.py",
        ):
            self.assert_json_error(path, 404, "not_found")

    def test_ui_sources_cover_required_controls_messages_and_no_external_assets(self):
        html = (UI_DIR / "index.html").read_text(encoding="utf-8")
        css = (UI_DIR / "dashboard.css").read_text(encoding="utf-8")
        scripts = "\n".join(
            (UI_DIR / name).read_text(encoding="utf-8")
            for name in (
                "dashboard-core.js",
                "dashboard-overview.js",
                "dashboard-sessions.js",
                "dashboard-trends.js",
                "dashboard-events.js",
                "dashboard-baselines.js",
                "dashboard-ml.js",
                "dashboard-quality.js",
            )
        )
        for phrase in (
            "SIMULATED DATA",
            "Historical simulated records only",
            "Not live telemetry",
            "Sensor units are not documented",
        ):
            self.assertIn(phrase, html)
        for endpoint in (
            "/api/overview",
            "/api/sensor-trends",
            "/api/sessions",
            "/api/events",
            "/api/baselines",
            "/api/ml",
            "/api/quality",
        ):
            self.assertIn(endpoint, scripts)
        for feature in (
            "machine_id",
            "session_id",
            "split",
            "method",
            "fault_type",
            "train_alarm_rate",
            "flag",
            "not documented",
            "output_unavailable",
            "popstate",
            "history.pushState",
            "history.replaceState",
            "AbortController",
            "Historical simulated",
            "Not live telemetry",
        ):
            self.assertIn(feature, scripts)
        self.assertIn("@media", css)
        self.assertIn("overflow-x: auto", css)
        self.assertNotIn("@import", css)
        self.assertNotIn("https://", scripts)
        self.assertNotIn("http://", scripts.replace("http://www.w3.org/2000/svg", ""))
        for marker in ("cdn.", "unpkg", "jsdelivr", "googleapis", "cdnjs"):
            self.assertNotIn(marker, scripts.lower())
            self.assertNotIn(marker, html.lower())
            self.assertNotIn(marker, css.lower())
        self.assertNotIn("https://", html)

    def test_sensor_trends_chart_and_table_wording(self):
        source = (UI_DIR / "dashboard-trends.js").read_text(encoding="utf-8")
        for phrase in (
            '"Sample position 1"',
            '"Sample position " + values.length',
            "X-axis shows sample order in the returned data, not elapsed time.",
            'label: "Overlaps another event at every sample"',
            'label: "Synthetic active-event samples"',
        ):
            self.assertIn(phrase, source)
        self.assertNotIn('"Sample 1"', source)
        self.assertNotIn('"Sample " + values.length', source)
        self.assertNotIn('label: "Always overlapped"', source)

    def test_sensor_trends_guards_machine_without_sessions(self):
        source = (UI_DIR / "dashboard-trends.js").read_text(encoding="utf-8")
        self.assertIn(
            "const noSessionsForMachine = machineKnown && sessionsForMachine.length === 0;",
            source,
        )
        self.assertIn("if (machineKnown && !noSessionsForMachine) {", source)
        self.assertIn("} else if (noSessionsForMachine) {", source)
        self.assertIn('label: "No sessions available"', source)
        self.assertIn('"No sessions available for this machine"', source)
        self.assertIn('"No sessions are available for machine "', source)
        self.assertNotIn("if (machineKnown) {\n      if (!requestedSession)", source)

    def test_navigation_registers_all_seven_pages_and_direct_routes(self):
        core = (UI_DIR / "dashboard-core.js").read_text(encoding="utf-8")
        html = (UI_DIR / "index.html").read_text(encoding="utf-8")
        pages = (
            ("overview", "/overview", "dashboard-overview.js", "Overview — Simulated Data Dashboard"),
            ("sensor-trends", "/sensor-trends", "dashboard-trends.js", "Sensor Trends — Simulated Data Dashboard"),
            ("sessions", "/sessions", "dashboard-sessions.js", "Sessions / Utilization — Simulated Data Dashboard"),
            ("events", "/events", "dashboard-events.js", "Events / Anomaly Timelines — Simulated Data Dashboard"),
            ("baselines", "/baselines", "dashboard-baselines.js", "Statistical Baselines — Simulated Data Dashboard"),
            ("ml", "/ml", "dashboard-ml.js", "ML / Comparisons — Simulated Data Dashboard"),
            ("quality", "/quality", "dashboard-quality.js", "History / Data Quality — Simulated Data Dashboard"),
        )
        for route, path, filename, title in pages:
            if route == "overview":
                self.assertIn('if (pathname === "/" || pathname === "/overview") return "overview";', core)
            else:
                self.assertIn(f'if (pathname === "{path}") return "{route}";', core)
            self.assertIn(title, core)
            self.assertIn(f'href="{path}" data-nav data-route="{route}"', html)
            source = (UI_DIR / filename).read_text(encoding="utf-8")
            self.assertIn(f'D.registerPage("{route}",', source, filename)
        self.assertIn('window.addEventListener("popstate"', core)
        self.assertIn("window.history.pushState", core)

    def test_stage4_pages_use_existing_apis_filters_and_error_panels(self):
        cases = {
            "dashboard-events.js": (
                "/api/events?",
                "/api/sensor-trends?",
                'params.get("machine_id")',
                'params.get("session_id")',
                'params.get("fault_type")',
                'params.get("method")',
                'D.buildErrorPanel(error, { resetHref: "/events" })',
                'D.navigate("/events", {',
            ),
            "dashboard-baselines.js": (
                "/api/baselines?",
                'params.get("machine_id")',
                'params.get("method")',
                'params.get("train_alarm_rate")',
                'D.buildErrorPanel(error, { resetHref: "/baselines" })',
                'D.navigate("/baselines", {',
            ),
            "dashboard-ml.js": (
                "/api/ml?",
                'params.get("machine_id")',
                'params.get("method")',
                'params.get("train_alarm_rate")',
                'D.buildErrorPanel(error, { resetHref: "/ml" })',
                'D.navigate("/ml", {',
            ),
            "dashboard-quality.js": (
                "/api/quality?",
                'params.get("flag")',
                'params.get("machine_id")',
                'D.buildErrorPanel(error, { resetHref: "/quality" })',
                'D.navigate("/quality", {',
            ),
        }
        for filename, tokens in cases.items():
            source = (UI_DIR / filename).read_text(encoding="utf-8")
            for token in tokens:
                self.assertIn(token, source, filename)

    def test_stage4_pages_include_synthetic_and_quality_wording(self):
        events = (UI_DIR / "dashboard-events.js").read_text(encoding="utf-8")
        for phrase in (
            "Synthetic event annotations — not confirmed physical faults",
            "Synthetic event timeline",
            "Statistical and ML evaluation flags",
            "not confirmed physical faults",
            "Not live telemetry",
            "Synthetic active-event samples",
        ):
            self.assertIn(phrase, events)

        baselines = (UI_DIR / "dashboard-baselines.js").read_text(encoding="utf-8")
        for phrase in (
            "Historical simulated baseline evaluation — not live telemetry",
            "Phase 3 methods, split, and dataset",
            "Stored thresholds",
            "Threshold sensitivity",
            "does not recalculate scores or thresholds",
            "Synthetic labels",
        ):
            self.assertIn(phrase, baselines)

        ml = (UI_DIR / "dashboard-ml.js").read_text(encoding="utf-8")
        for phrase in (
            "Historical simulated ML and comparison results — not live telemetry",
            "Phase 4 improvement checks",
            "Model comparison metrics",
            "Phase 3 reference",
            "PCA components",
            "the dashboard does not recompute models, scores, or thresholds",
            "Synthetic labels never enter fitting or threshold selection",
        ):
            self.assertIn(phrase, ml)

        quality = (UI_DIR / "dashboard-quality.js").read_text(encoding="utf-8")
        for phrase in (
            "Historical simulated data-quality records — not live telemetry",
            "Dataset provenance and history",
            "Validation findings",
            "Unusual-record flags",
            "not confirmed physical faults or live anomaly detections",
            "Sensor units are not documented",
            "Output availability and completeness",
            "Approved figures and reports",
        ):
            self.assertIn(phrase, quality)

    def test_shell_static_and_filtered_requests_do_not_modify_files(self):
        before = _snapshot_tree(self.root)
        for path in PAGE_ROUTES + tuple(route for route, _, _ in STATIC_FILES):
            self.request("GET", path)
        self.request("GET", "/static/../dashboard_server.py")
        self.request("HEAD", "/overview")
        after = _snapshot_tree(self.root)
        self.assertEqual(before, after)


@unittest.skipUnless(BROWSER, "Chrome or Chromium is not available for rendering tests.")
class DashboardBrowserRenderingTests(DashboardServerTestBase):
    def dump_dom(self, path):
        if _is_wsl_windows_browser():
            _wait_for_windows_server(self.host, self.port)
        else:
            _wait_for_server(self.host, self.port)
        with _chrome_profile_dir() as profile:
            result = subprocess.run(
                [
                    BROWSER,
                    "--headless=new",
                    "--disable-gpu",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--disable-extensions",
                    "--user-data-dir=" + profile,
                    "--virtual-time-budget=4000",
                    "--dump-dom",
                    f"http://{self.host}:{self.port}{path}",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(
            result.stdout.strip(),
            f"Browser returned an empty DOM. returncode={result.returncode!r} stderr={result.stderr!r}",
        )
        return result.stdout

    def test_overview_renders_historical_simulated_summary(self):
        dom = self.dump_dom(f"/overview?machine_id={LATHE}")
        for text in (
            "Overview",
            "Recorded rows",
            "Machine snapshots",
            LATHE,
            "Latest recorded simulated row",
            "units: not documented",
            "Not live telemetry",
            "SIMULATED DATA",
        ):
            self.assertIn(text, dom)
        self.assertNotIn("Loading dashboard data", dom)

    def test_sensor_trends_renders_charts_units_events_and_flags(self):
        dom = self.dump_dom(
            f"/sensor-trends?machine_id={LATHE}&session_id=1&method=global_zscore"
        )
        for text in (
            "Sensor Trends",
            "Session metadata",
            "Sensor trends",
            "Spindle speed",
            "Units: not documented",
            "Historical simulated samples",
            "Synthetic events in this session",
            f"{LATHE}-EV001",
            "Evaluation flags",
            "Global z-score",
            "Sample records",
            "Sample position 1",
            "Sample position 2",
            "X-axis shows sample order in the returned data, not elapsed time.",
            "Overlaps another event at every sample",
            "Synthetic active-event samples",
            "<svg",
        ):
            self.assertIn(text, dom)
        self.assertNotIn("Loading dashboard data", dom)

    def test_sensor_trends_defaults_to_first_machine_and_session(self):
        dom = self.dump_dom("/sensor-trends")
        for text in ("Session metadata", f"{LATHE}:0", "Units: not documented", "<svg"):
            self.assertIn(text, dom)
        self.assertNotIn("Unknown session", dom)

    def test_sessions_renders_utilization_caveat_and_filtered_session(self):
        dom = self.dump_dom(f"/sessions?machine_id={LATHE}&split=eval")
        for text in (
            "Sessions / Utilization",
            "Recorded session time",
            f"{LATHE}:1",
            "eval",
            "Physical machine utilization is not defined by this dataset",
            "Not live telemetry",
        ):
            self.assertIn(text, dom)
        self.assertNotIn(f"{LATHE}:0", dom)
        self.assertNotIn("Loading dashboard data", dom)

    def test_events_renders_synthetic_timeline_and_evaluation_flags(self):
        dom = self.dump_dom(
            f"/events?machine_id={LATHE}&session_id=1&fault_type=increased_vibration&method=global_zscore"
        )
        for text in (
            "Events / Anomaly Timelines",
            "Synthetic event annotations — not confirmed physical faults",
            "Synthetic event timeline",
            f"{LATHE}-EV001",
            "Statistical and ML evaluation flags",
            "Global z-score",
            "Triggered sensors",
            "Not live telemetry",
            "SIMULATED DATA",
            'aria-current="page"',
        ):
            self.assertIn(text, dom)
        self.assertNotIn("Loading dashboard data", dom)

    def test_events_fault_filter_renders_empty_state(self):
        dom = self.dump_dom(f"/events?machine_id={LATHE}&fault_type=temperature_anomaly")
        self.assertIn("No synthetic events match the current filters.", dom)
        self.assertNotIn(f"{LATHE}-EV001", dom)
        self.assertNotIn("Loading dashboard data", dom)

    def test_baselines_renders_methods_thresholds_and_metrics(self):
        dom = self.dump_dom(
            f"/baselines?machine_id={LATHE}&method=robust_mad&train_alarm_rate=0.01"
        )
        for text in (
            "Statistical Baselines",
            "Historical simulated baseline evaluation — not live telemetry",
            "Robust median/MAD",
            "threshold_sensitivity.csv",
            "Evaluation metrics",
            "Stored thresholds",
            "Threshold sensitivity",
            "Per-event detection",
            "Training flag diagnostic",
            "Sensor flag counts",
            "Simulated data only.",
            "Not live telemetry",
            "SIMULATED DATA",
            'aria-current="page"',
        ):
            self.assertIn(text, dom)
        self.assertNotIn("Loading dashboard data", dom)

    def test_ml_renders_comparison_pca_and_improvement(self):
        dom = self.dump_dom(
            f"/ml?machine_id={LATHE}&method=pca_reconstruction&train_alarm_rate=0.05"
        )
        for text in (
            "ML / Comparisons",
            "Historical simulated ML and comparison results — not live telemetry",
            "Phase 4 improvement checks",
            "Strict improvement",
            "1 of 1 checks",
            "Model comparison metrics",
            "PCA reconstruction error",
            "PCA components",
            "Loading: Spindle speed",
            "Feature scaling parameters",
            "Phase 3 reference",
            "Not live telemetry",
            "SIMULATED DATA",
            'aria-current="page"',
        ):
            self.assertIn(text, dom)
        self.assertNotIn("Loading dashboard data", dom)

    def test_quality_renders_provenance_validation_findings_and_assets(self):
        dom = self.dump_dom(f"/quality?flag=vibration_zero&machine_id={LATHE}")
        for text in (
            "History / Data Quality",
            "Historical simulated data-quality records — not live telemetry",
            "Dataset provenance and history",
            "data/raw/event_simulated_seed42.csv",
            "abc123",
            "Validation findings",
            "vibration_zero",
            "Unusual-record flags",
            "Operating load (units: not documented)",
            "Output availability and completeness",
            "Approved figures and reports",
            "fig1_sensor_distributions.svg",
            "phase4_machine_learning.md",
            "Not live telemetry",
            "SIMULATED DATA",
            'aria-current="page"',
        ):
            self.assertIn(text, dom)
        self.assertNotIn("Loading dashboard data", dom)

    def test_stage4_pages_show_invalid_filter_error_panels(self):
        cases = (
            (f"/events?machine_id={LATHE}&session_id=9", "Unknown session"),
            ("/baselines?train_alarm_rate=0.03", "Unsupported train_alarm_rate"),
            ("/ml?method=bad_method", "Unknown method"),
            ("/quality?flag=bad_flag", "Unknown flag"),
        )
        for path, message in cases:
            dom = self.dump_dom(path)
            for text in ("This filter is not valid", message, "Clear filters"):
                self.assertIn(text, dom, path)
            self.assertNotIn("Loading dashboard data", dom, path)

    def test_browser_shows_missing_output_error_panel(self):
        (self.root / "data" / "analysis" / "events_analysis.csv").unlink()
        dom = self.dump_dom(f"/sensor-trends?machine_id={LATHE}&session_id=1")
        for text in (
            "Required output files are missing or incomplete",
            "output_unavailable",
            "events_analysis.csv",
            "Phase 1–4",
            "Retry",
        ):
            self.assertIn(text, dom)

    def test_browser_shows_invalid_filter_error_panel(self):
        dom = self.dump_dom("/overview?machine_id=UNKNOWN")
        for text in ("This filter is not valid", "Unknown machine_id", "Clear filters"):
            self.assertIn(text, dom)


if __name__ == "__main__":
    unittest.main()
