import contextlib
import http.client
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

import machine_intelligence.dashboard_server as ds
from tests.test_dashboard_data import LATHE, _snapshot_tree, build_fixture


class DashboardServerTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        build_fixture(self.root)
        self.server = ds.create_server(root=self.root, port=0)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.host, self.port = self.server.server_address[:2]

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self._tmp.cleanup()

    def request(self, method, path, body=None, headers=None):
        connection = http.client.HTTPConnection(self.host, self.port, timeout=5)
        try:
            connection.request(method, path, body=body, headers=headers or {})
            response = connection.getresponse()
            raw = response.read()
            response_headers = {
                name.lower(): value for name, value in response.getheaders()
            }
            return response.status, response_headers, raw
        finally:
            connection.close()

    def get_json(self, path, method="GET"):
        status, headers, raw = self.request(method, path)
        payload = json.loads(raw.decode("utf-8")) if raw else None
        return status, headers, payload

    def assert_security_headers(self, headers):
        for name, value in ds.SECURITY_HEADERS.items():
            self.assertEqual(headers.get(name.lower()), value, name)
        self.assertNotIn("python", headers.get("server", "").lower())

    def assert_json_error(self, path, expected_status, expected_code):
        status, headers, raw = self.request("GET", path)
        self.assertEqual(status, expected_status, path)
        self.assertEqual(headers.get("content-type"), ds.JSON_CONTENT_TYPE, path)
        self.assert_security_headers(headers)
        payload = json.loads(raw.decode("utf-8"))
        self.assertIn("error", payload)
        self.assertEqual(payload["error"]["code"], expected_code, path)
        self.assertIsInstance(payload["error"]["message"], str, path)
        self.assertTrue(payload["error"]["message"], path)
        return payload


class DashboardServerTests(DashboardServerTestBase):
    def test_default_bind_host_is_loopback(self):
        server = ds.create_server(root=self.root, port=0)
        try:
            self.assertEqual(server.server_address[0], "127.0.0.1")
            self.assertGreater(server.server_address[1], 0)
        finally:
            server.server_close()
        self.assertEqual(self.host, "127.0.0.1")

    def test_create_server_accepts_loopback_host(self):
        server = ds.create_server(root=self.root, host="127.0.0.1", port=0)
        try:
            self.assertEqual(server.server_address[0], "127.0.0.1")
            self.assertGreater(server.server_address[1], 0)
        finally:
            server.server_close()

    def test_create_server_and_http_server_reject_non_loopback_hosts(self):
        for host in ("0.0.0.0", "::", "192.168.1.10"):
            with self.assertRaises(ValueError) as raised:
                ds.create_server(root=self.root, host=host, port=0)
            self.assertIn("not a loopback address", str(raised.exception))
            self.assertIn(ds.DEFAULT_HOST, str(raised.exception))
        data = ds.DashboardData.from_root(self.root)
        with self.assertRaises(ValueError):
            ds.DashboardHTTPServer(("0.0.0.0", 0), data)

    def test_cli_rejects_non_loopback_host(self):
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            with mock.patch.object(
                ds.DashboardHTTPServer,
                "serve_forever",
                side_effect=AssertionError("server loop must not start"),
            ):
                exit_code = ds.main(
                    ["--root", str(self.root), "--host", "0.0.0.0", "--port", "0"]
                )
        self.assertEqual(exit_code, 2)
        self.assertIn("not a loopback address", stderr.getvalue())
        self.assertIn(ds.DEFAULT_HOST, stderr.getvalue())

    def test_cli_process_cannot_start_on_non_loopback_host(self):
        project_root = Path(__file__).resolve().parent.parent
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "machine_intelligence.dashboard_server",
                "--root",
                str(self.root),
                "--host",
                "0.0.0.0",
                "--port",
                "0",
            ],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("not a loopback address", result.stderr)
        self.assertNotIn("listening on", result.stdout)

    def test_all_api_endpoints_return_read_only_page_data(self):
        cases = [
            (
                "/api/status",
                lambda payload: (
                    self.assertTrue(payload["all_complete"]),
                    self.assertIn("analysis", payload["groups"]),
                ),
            ),
            (
                "/api/overview",
                lambda payload: (
                    self.assertEqual(payload["dataset"]["row_count"], 4),
                    self.assertEqual(len(payload["machines"]), 1),
                    self.assertEqual(payload["machines"][0]["latest_record"]["source_line"], 6),
                ),
            ),
            (
                f"/api/overview?machine_id={LATHE}",
                lambda payload: self.assertEqual(payload["filters"]["machine_id"], LATHE),
            ),
            (
                f"/api/sessions?machine_id={LATHE}&split=eval&limit=1",
                lambda payload: (
                    self.assertEqual(payload["summary"]["session_count"], 1),
                    self.assertEqual(payload["sessions"]["rows"][0]["session_key"], f"{LATHE}:1"),
                    self.assertEqual(payload["sessions"]["returned_rows"], 1),
                    self.assertFalse(payload["sessions"]["truncated"]),
                ),
            ),
            (
                "/api/sessions?limit=1",
                lambda payload: (
                    self.assertEqual(payload["sessions"]["returned_rows"], 1),
                    self.assertEqual(payload["sessions"]["total_rows"], 2),
                    self.assertTrue(payload["sessions"]["truncated"]),
                    self.assertEqual(payload["sessions"]["limit"], 1),
                ),
            ),
            (
                f"/api/sensor-trends?machine_id={LATHE}&session_id=1"
                "&method=global_zscore&limit=1",
                lambda payload: (
                    self.assertEqual(payload["filters"]["session_id"], 1),
                    self.assertIsInstance(payload["filters"]["session_id"], int),
                    self.assertEqual(payload["filters"]["method"], "global_zscore"),
                    self.assertEqual(payload["samples"]["returned_rows"], 1),
                    self.assertEqual(payload["samples"]["total_rows"], 2),
                    self.assertTrue(payload["samples"]["truncated"]),
                    self.assertEqual(payload["flags"]["source_phase"], 3),
                ),
            ),
            (
                f"/api/events?machine_id={LATHE}&session_id=1"
                "&fault_type=increased_vibration&limit=5",
                lambda payload: (
                    self.assertEqual(payload["tables"]["sessions"]["total_rows"], 1),
                    self.assertEqual(payload["tables"]["events"]["total_rows"], 1),
                    self.assertEqual(
                        payload["tables"]["events"]["rows"][0]["fault_type"],
                        "increased_vibration",
                    ),
                ),
            ),
            (
                f"/api/baselines?machine_id={LATHE}&method=robust_mad"
                "&train_alarm_rate=0.01&limit=10",
                lambda payload: (
                    self.assertEqual(payload["filters"]["method"], "robust_mad"),
                    self.assertAlmostEqual(payload["filters"]["train_alarm_rate"], 0.01),
                    self.assertEqual(payload["metrics_source"], "threshold_sensitivity.csv"),
                    self.assertEqual(payload["tables"]["metrics"]["total_rows"], 1),
                ),
            ),
            (
                f"/api/ml?machine_id={LATHE}&method=pca_reconstruction"
                "&train_alarm_rate=0.05&limit=10",
                lambda payload: (
                    self.assertEqual(payload["filters"]["method"], "pca_reconstruction"),
                    self.assertEqual(payload["tables"]["metrics"]["total_rows"], 1),
                    self.assertEqual(payload["tables"]["pca_components"]["total_rows"], 2),
                    self.assertEqual(payload["improvement"]["strict_improvement_count"], 1),
                    self.assertEqual(payload["improvement"]["total_checks"], 1),
                ),
            ),
            (
                f"/api/quality?flag=vibration_zero&machine_id={LATHE}&limit=1",
                lambda payload: (
                    self.assertEqual(payload["validation"]["warning_count"], 1),
                    self.assertEqual(payload["unusual_records"]["total_rows"], 1),
                    self.assertEqual(
                        payload["unusual_records"]["rows"][0]["flag"], "vibration_zero"
                    ),
                ),
            ),
        ]
        for path, check in cases:
            status, headers, payload = self.get_json(path)
            self.assertEqual(status, 200, path)
            self.assertEqual(headers["content-type"], ds.JSON_CONTENT_TYPE, path)
            self.assert_security_headers(headers)
            self.assertTrue(payload["read_only"], path)
            self.assertEqual(payload["data_status"], "simulated", path)
            check(payload)

    def test_head_requests_return_headers_without_body(self):
        for path in (
            "/api/status",
            f"/api/overview?machine_id={LATHE}",
            "/overview",
            "/static/dashboard-core.js",
            "/assets/figures/fig1_sensor_distributions.svg",
            "/assets/reports/phase4_machine_learning.md",
        ):
            get_status, get_headers, get_body = self.request("GET", path)
            head_status, head_headers, head_body = self.request("HEAD", path)
            self.assertEqual(get_status, 200, path)
            self.assertEqual(head_status, 200, path)
            self.assertTrue(get_body, path)
            self.assertEqual(head_body, b"", path)
            self.assertEqual(head_headers["content-type"], get_headers["content-type"], path)
            self.assertEqual(head_headers["content-length"], get_headers["content-length"], path)
            self.assert_security_headers(head_headers)

    def test_disallowed_methods_return_405_json(self):
        for method in ("POST", "PUT", "DELETE", "PATCH", "OPTIONS", "TRACE"):
            body = b"{}" if method in ("POST", "PUT", "PATCH") else None
            status, headers, raw = self.request(method, "/api/status", body=body)
            self.assertEqual(status, 405, method)
            self.assertEqual(headers.get("allow"), "GET, HEAD", method)
            self.assertEqual(headers.get("content-type"), ds.JSON_CONTENT_TYPE, method)
            self.assert_security_headers(headers)
            payload = json.loads(raw.decode("utf-8"))
            self.assertEqual(payload["error"]["code"], "method_not_allowed", method)
            self.assertIn(method, payload["error"]["message"], method)
        status, headers, raw = self.request(
            "POST", "/assets/figures/fig1_sensor_distributions.svg", body=b""
        )
        self.assertEqual(status, 405)
        self.assertEqual(headers.get("allow"), "GET, HEAD")
        self.assertEqual(json.loads(raw.decode("utf-8"))["error"]["code"], "method_not_allowed")

    def test_unknown_routes_return_404_json(self):
        for path in (
            "/api",
            "/api/unknown",
            "/api/status/",
            "/api/status/extra",
            "/README.md",
            "/data/raw/event_simulated_seed42.csv",
            "/machine_intelligence/dashboard_data.py",
        ):
            self.assert_json_error(path, 404, "not_found")

    def test_invalid_query_parameters_return_clear_400_json(self):
        cases = [
            ("/api/status?extra=1", "invalid_query"),
            ("/api/overview?machine_id=UNKNOWN", "invalid_filter"),
            ("/api/overview?machine_id=", "invalid_filter"),
            ("/api/sessions?limit=abc", "invalid_query"),
            ("/api/sessions?limit=1.5", "invalid_query"),
            ("/api/sessions?limit=0", "invalid_filter"),
            ("/api/sessions?limit=-1", "invalid_filter"),
            ("/api/sessions?limit=5001", "invalid_filter"),
            ("/api/sessions?split=test", "invalid_filter"),
            ("/api/sessions?limit=1&limit=2", "invalid_query"),
            ("/api/sensor-trends?machine_id=SIM-LATHE-001", "missing_query"),
            ("/api/sensor-trends?session_id=1", "missing_query"),
            (
                "/api/sensor-trends?machine_id=SIM-LATHE-001&session_id=abc",
                "invalid_query",
            ),
            (
                "/api/sensor-trends?machine_id=SIM-LATHE-001&session_id=99",
                "invalid_filter",
            ),
            (
                "/api/sensor-trends?machine_id=SIM-LATHE-001&session_id=1&method=bad",
                "invalid_filter",
            ),
            ("/api/events?session_id=1", "invalid_filter"),
            ("/api/events?fault_type=bad", "invalid_filter"),
            ("/api/events?limit=0", "invalid_filter"),
            ("/api/baselines?method=pca_reconstruction", "invalid_filter"),
            ("/api/baselines?train_alarm_rate=abc", "invalid_filter"),
            ("/api/baselines?train_alarm_rate=0.03", "invalid_filter"),
            ("/api/ml?method=bad", "invalid_filter"),
            ("/api/ml?limit=5001", "invalid_filter"),
            ("/api/quality?flag=bad", "invalid_filter"),
            ("/api/quality?machine_id=UNKNOWN", "invalid_filter"),
        ]
        for path, code in cases:
            payload = self.assert_json_error(path, 400, code)
            self.assertNotIn("Traceback", payload["error"]["message"])
        payload = self.assert_json_error("/api/status?extra=1", 400, "invalid_query")
        self.assertIn("Allowed parameters: none", payload["error"]["message"])

    def test_missing_outputs_return_503_and_missing_assets_return_404(self):
        (self.root / "data" / "analysis" / "events_analysis.csv").unlink()
        payload = self.assert_json_error("/api/events", 503, "output_unavailable")
        self.assertEqual(payload["error"]["group"], "analysis")
        self.assertEqual(payload["error"]["missing"], ["events_analysis.csv"])
        self.assertIn("Phase 1-4", payload["error"]["message"])

        status, headers, status_payload = self.get_json("/api/status")
        self.assertEqual(status, 200)
        self.assertFalse(status_payload["all_complete"])
        status, headers, overview_payload = self.get_json("/api/overview")
        self.assertEqual(status, 200)
        self.assertEqual(len(overview_payload["machines"]), 1)

        (self.root / "reports" / "figures" / "fig1_sensor_distributions.svg").unlink()
        self.assert_json_error(
            "/assets/figures/fig1_sensor_distributions.svg", 404, "asset_unavailable"
        )

    def test_malformed_output_returns_500_json(self):
        (self.root / "data" / "baselines" / "phase3_summary.json").write_text(
            "{not valid json", encoding="utf-8"
        )
        payload = self.assert_json_error("/api/baselines", 500, "data_error")
        self.assertIn("baselines/phase3_summary.json", payload["error"]["message"])
        self.assertNotIn("Traceback", payload["error"]["message"])

    def test_security_headers_are_present_on_success_and_error_responses(self):
        cases = [
            ("GET", "/api/status", None, 200),
            ("HEAD", "/api/status", None, 200),
            ("GET", "/api/status?extra=1", None, 400),
            ("POST", "/api/status", b"{}", 405),
            ("GET", "/missing", None, 404),
            ("GET", "/api/unknown", None, 404),
            ("GET", "/assets/figures/fig1_sensor_distributions.svg", None, 200),
            ("GET", "/assets/reports/phase4_machine_learning.md", None, 200),
        ]
        for method, path, body, expected_status in cases:
            status, headers, raw = self.request(method, path, body=body)
            self.assertEqual(status, expected_status, (method, path))
            self.assert_security_headers(headers)
            self.assertIn("default-src 'none'", headers["content-security-policy"])
            self.assertIn("frame-ancestors 'none'", headers["content-security-policy"])
            self.assertEqual(headers.get("cache-control"), "no-store")
            self.assertEqual(headers.get("referrer-policy"), "no-referrer")
            if path.startswith("/api/"):
                self.assertEqual(headers.get("content-type"), ds.JSON_CONTENT_TYPE)

    def test_requests_do_not_modify_files(self):
        before = _snapshot_tree(self.root)
        requests = [
            ("GET", "/api/status"),
            ("GET", f"/api/overview?machine_id={LATHE}"),
            ("GET", f"/api/sessions?machine_id={LATHE}&limit=1"),
            ("GET", f"/api/sensor-trends?machine_id={LATHE}&session_id=1"),
            ("GET", f"/api/events?machine_id={LATHE}"),
            ("GET", f"/api/baselines?machine_id={LATHE}"),
            ("GET", f"/api/ml?machine_id={LATHE}"),
            ("GET", "/api/quality"),
            ("HEAD", "/api/status"),
            ("GET", "/assets/figures/fig1_sensor_distributions.svg"),
            ("GET", "/assets/reports/phase4_machine_learning.md"),
            ("GET", "/overview"),
            ("GET", "/static/dashboard-core.js"),
            ("GET", "/api/status?extra=1"),
            ("POST", "/api/status"),
            ("GET", "/assets/figures/../README.md"),
        ]
        for method, path in requests:
            self.request(method, path)
        after = _snapshot_tree(self.root)
        self.assertEqual(before, after)

    def test_assets_only_serve_approved_files_and_block_traversal(self):
        figure = self.root / "reports" / "figures" / "fig1_sensor_distributions.svg"
        status, headers, body = self.request(
            "GET", "/assets/figures/fig1_sensor_distributions.svg"
        )
        self.assertEqual(status, 200)
        self.assertTrue(headers["content-type"].startswith("image/svg+xml"))
        self.assertEqual(body, figure.read_bytes())
        self.assertTrue(headers["content-length"].isdigit())
        self.assert_security_headers(headers)

        report = self.root / "reports" / "phase4_machine_learning.md"
        status, headers, body = self.request(
            "GET", "/assets/reports/phase4_machine_learning.md"
        )
        self.assertEqual(status, 200)
        self.assertTrue(headers["content-type"].startswith("text/markdown"))
        self.assertEqual(body, report.read_bytes())
        self.assert_security_headers(headers)

        for path in (
            "/figures/fig1_sensor_distributions.svg",
            "/reports/figures/fig1_sensor_distributions.svg",
        ):
            status, headers, body = self.request("GET", path)
            self.assertEqual(status, 200, path)
            self.assertEqual(body, figure.read_bytes(), path)
        status, headers, body = self.request("GET", "/reports/phase4_machine_learning.md")
        self.assertEqual(status, 200)
        self.assertEqual(body, report.read_bytes())

        secret = "TOP-SECRET-CONTENT"
        (self.root / "reports" / "private.md").write_text(secret, encoding="utf-8")
        (self.root / "reports" / "figures" / "private.svg").write_text(
            secret, encoding="utf-8"
        )
        (self.root / "private.txt").write_text(secret, encoding="utf-8")
        for path, expected_code in (
            ("/assets/figures/fig2_session_overview.svg", "asset_unavailable"),
            ("/assets/figures/private.svg", "asset_not_allowed"),
            ("/assets/reports/private.md", "asset_not_allowed"),
            ("/private.txt", "not_found"),
        ):
            status, headers, raw = self.request("GET", path)
            self.assertEqual(status, 404, path)
            self.assertEqual(headers.get("content-type"), ds.JSON_CONTENT_TYPE, path)
            self.assert_security_headers(headers)
            payload = json.loads(raw.decode("utf-8"))
            self.assertEqual(payload["error"]["code"], expected_code, path)
            self.assertNotIn(secret.encode("utf-8"), raw, path)

        traversal_paths = (
            "/assets/figures/../private.txt",
            "/assets/figures/%2e%2e/private.txt",
            "/assets/figures/%2e%2e%2fprivate.txt",
            "/assets/figures/..%2f..%2fprivate.txt",
            "/assets/figures/..%5cprivate.txt",
            "/assets/reports/../private.txt",
            "/assets/reports/..%2fprivate.txt",
            "/assets/figures/fig1_sensor_distributions.svg/../private.svg",
            "/figures/../private.txt",
            "/reports/../private.txt",
            "/reports/figures/%2e%2e/%2e%2e/private.txt",
            "/assets/figures/%2e%2e%2f%2e%2e%2fprivate.txt",
        )
        for path in traversal_paths:
            self.assert_json_error(path, 404, "asset_not_allowed")

    def test_symlink_escape_asset_route_is_rejected(self):
        secret = "TOP-SECRET-OUTSIDE-CONTENT"
        outside = self.root / "outside.txt"
        outside.write_text(secret, encoding="utf-8")
        link = self.root / "reports" / "figures" / "fig2_session_overview.svg"
        try:
            link.symlink_to(outside)
        except (OSError, NotImplementedError) as exc:
            if os.name != "nt":
                self.skipTest(f"Symlinks are not available: {exc}")
            outside_dir = self.root / "outside-dir"
            outside_dir.mkdir()
            (outside_dir / "data.txt").write_text(secret, encoding="utf-8")
            try:
                import _winapi
                _winapi.CreateJunction(str(outside_dir), str(link))
            except (OSError, ImportError, AttributeError) as junction_exc:
                self.skipTest(
                    f"Symlinks and directory junctions are not available: {junction_exc}"
                )
        status, headers, raw = self.request(
            "GET", "/assets/figures/fig2_session_overview.svg"
        )
        self.assertEqual(status, 404)
        self.assertEqual(headers.get("content-type"), ds.JSON_CONTENT_TYPE)
        self.assert_security_headers(headers)
        self.assertNotIn(secret.encode("utf-8"), raw)
        payload = json.loads(raw.decode("utf-8"))
        self.assertEqual(payload["error"]["code"], "asset_not_allowed")



if __name__ == "__main__":
    unittest.main()
