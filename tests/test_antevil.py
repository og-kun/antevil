#!/usr/bin/env python3
"""antevil MVP tests. Stdlib unittest; fake llama-server stub, no model.

Run: python3 -m unittest discover -s tests -v   (from ~/workspace/antevil)
"""
import json
import os
import stat
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import antevil  # noqa: E402

STUB = Path(__file__).resolve().parent / "fake_llama_server.py"


def manifest(name="granite4-tiny", weights=4.2, thinking=False, **kw):
    m = {
        "name": name, "file": f"{name}.gguf", "params_b": 6.9,
        "quant": "Q4_K_M", "native_ctx": 1048576, "default_ctx": 32768,
        "max_ctx": 131072, "template": "gguf",
        "thinking": {"supported": thinking,
                     "format": "deepseek" if thinking else "none",
                     "toggle": "chat_template_kwargs" if thinking else None},
        "sampling": {"temperature": 0.7}, "gpu_layers": "auto",
        "roles": ["runner"], "weights_gb": weights,
        "kv_gb_per_1k_ctx": 0.01, "status": "ready",
    }
    m.update(kw)
    return m


class DaemonFixture(unittest.TestCase):
    budget = 16.0
    pinned = []

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.models_dir = root / "models"
        self.models_dir.mkdir()
        # .py stub spawned via sys.executable on every platform
        # (a /bin/sh wrapper cannot run on Windows).
        stub = STUB
        self.config = {
            "root": str(root), "models_dir": str(self.models_dir),
            "audit_log": str(root / "audit.log"),
            "bind": "127.0.0.1", "port": 0, "budget_gb": self.budget,
            "llama_server_bin": str(stub), "health_timeout_s": 60,
            "pinned": self.pinned,
        }
        self.app = antevil.Antevil(self.config)
        self.servers = antevil.create_servers(self.app)
        self.port = self.servers[0].server_address[1]
        self.thread = threading.Thread(
            target=self.servers[0].serve_forever, daemon=True)
        self.thread.start()

    def tearDown(self):
        self.app.manager.shutdown()
        for s in self.servers:
            s.shutdown()
            s.server_close()
        self.tmp.cleanup()

    def add_model(self, m):
        (self.models_dir / m["file"]).write_bytes(b"GGUF-stub")
        self.app.registry.register(m)
        return m

    def call(self, method, path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", data=data, method=method,
            headers={"Content-Type": "application/json"})
        try:
            opener = urllib.request.build_opener(
                urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=15) as r:
                return r.status, dict(r.headers), r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, dict(e.headers), e.read().decode()


class TestManifestValidation(unittest.TestCase):
    def test_valid(self):
        self.assertEqual(antevil.validate_manifest(manifest()), [])

    def test_missing_fields(self):
        errs = antevil.validate_manifest({"name": "x"})
        self.assertTrue(any("missing required field" in e for e in errs))

    def test_ctx_ordering(self):
        errs = antevil.validate_manifest(
            manifest(default_ctx=200000, max_ctx=131072))
        self.assertTrue(any("default_ctx" in e for e in errs))
        errs = antevil.validate_manifest(manifest(max_ctx=2000000))
        self.assertTrue(any("max_ctx" in e for e in errs))

    def test_path_escape_refused(self):
        errs = antevil.validate_manifest(manifest(file="../evil.gguf"))
        self.assertTrue(errs)

    def test_thinking_must_be_bool(self):
        m = manifest()
        m["thinking"] = {"supported": "probably"}
        self.assertTrue(antevil.validate_manifest(m))


class TestBindPolicy(unittest.TestCase):
    def test_allowed(self):
        for host in ("127.0.0.1", "localhost", "100.64.0.11",
                     "100.64.0.10", "100.127.255.254"):
            self.assertTrue(antevil.is_allowed_bind(host), host)

    def test_refused(self):
        for host in ("0.0.0.0", "192.168.0.64", "10.0.0.5", "8.8.8.8",
                     "100.128.0.1", "::", "example.com"):
            self.assertFalse(antevil.is_allowed_bind(host), host)

    def test_serve_refuses_public_bind(self):
        with tempfile.TemporaryDirectory() as td:
            app = antevil.Antevil({"root": td, "bind": "0.0.0.0",
                                   "port": 0})
            with self.assertRaises(ValueError):
                antevil.create_servers(app)


class TestAuditChain(unittest.TestCase):
    def test_verify_and_tamper(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.log"
            log = antevil.AuditLog(path)
            log.append("daemon.start", version="0.1.0")
            log.append("model.load", model="granite4-tiny",
                       estimate_gb=4.98)
            log.append("infer.chat", model="granite4-tiny", tokens=5)
            ok, count, err = antevil.AuditLog.verify(path)
            self.assertTrue(ok, err)
            self.assertEqual(count, 3)
            # Tamper: rewrite a number in line 2.
            lines = path.read_text().splitlines()
            lines[1] = lines[1].replace("4.98", "0.01")
            path.write_text("\n".join(lines) + "\n")
            ok, _count, err = antevil.AuditLog.verify(path)
            self.assertFalse(ok)
            self.assertIn("tampered", err)

    def test_truncation_detected(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.log"
            log = antevil.AuditLog(path)
            log.append("a")
            log.append("b")
            lines = path.read_text().splitlines()
            path.write_text(lines[1] + "\n")  # first entry gone
            ok, _c, err = antevil.AuditLog.verify(path)
            self.assertFalse(ok)


class TestToolEnvelope(unittest.TestCase):
    def test_bare_payload_refused_tessera_case(self):
        # the classic bare-payload hole: payload, no header.
        with self.assertRaises(ValueError) as cm:
            antevil.validate_tool_envelope(
                {"tool": "model.load", "args": {"model": "x"}})
        self.assertIn("bare payload", str(cm.exception))

    def test_hash_mismatch_refused(self):
        env = antevil.make_tool_envelope("model.load", {"model": "x"})
        env["payload"]["args"]["model"] = "evil"
        with self.assertRaises(ValueError):
            antevil.validate_tool_envelope(env)

    def test_unregistered_tool_refused(self):
        env = antevil.make_tool_envelope("shell.exec", {"cmd": "rm -rf /"})
        with self.assertRaises(ValueError):
            antevil.validate_tool_envelope(env)

    def test_valid_envelope(self):
        env = antevil.make_tool_envelope("model.list", {})
        tool, args = antevil.validate_tool_envelope(env)
        self.assertEqual(tool, "model.list")


class TestMemoryGuard(DaemonFixture):
    budget = 10.0

    def test_estimate_includes_kv_and_headroom(self):
        est, basis = antevil.estimate_load_gb(manifest(), 32768)
        # (4.2 + 0.01*32.768) * 1.10
        self.assertAlmostEqual(est, (4.2 + 0.32768) * 1.10, places=3)
        self.assertEqual(basis, "weights+kv")

    def test_estimate_uses_max_of_estimate_and_measured(self):
        # Measured larger than weights+KV: guard rises to reality
        # (smoke test: estimate 2.23 GB, RSS 3.85 GB).
        m = manifest(measured_load_gb=6.5, measured_ctx=32768)
        est, basis = antevil.estimate_load_gb(m, 32768)
        self.assertEqual(est, 6.5)
        self.assertEqual(basis, "measured")
        # Measured smaller: guard never shrinks below the arithmetic.
        m = manifest(measured_load_gb=0.02, measured_ctx=32768)
        est, basis = antevil.estimate_load_gb(m, 32768)
        self.assertAlmostEqual(est, (4.2 + 0.32768) * 1.10, places=3)
        self.assertEqual(basis, "weights+kv")
        # Invalid measured values are refused at validation.
        self.assertTrue(antevil.validate_manifest(
            manifest(measured_load_gb=-1)))
        self.assertTrue(antevil.validate_manifest(
            manifest(measured_ctx=0)))

    def test_rss_writeback_after_first_load(self):
        self.add_model(manifest(name="calib-model", weights=1.0))
        orig = antevil.process_rss_gb
        antevil.process_rss_gb = lambda pid: 3.846
        try:
            loaded = self.app.manager.ensure_loaded("calib-model")
        finally:
            antevil.process_rss_gb = orig
        self.assertEqual(loaded.measured_rss_gb, 3.846)
        # Accounting reflects reality immediately (max of estimate/RSS).
        self.assertEqual(loaded.estimate_gb, 3.846)
        self.assertEqual(loaded.basis, "measured")
        # Persisted to the manifest on disk and in the registry.
        on_disk = json.loads(
            (self.models_dir / "calib-model.json").read_text())
        self.assertEqual(on_disk["measured_load_gb"], 3.846)
        self.assertEqual(on_disk["measured_ctx"], 32768)
        # Next load's estimate uses the measured value.
        est, basis = antevil.estimate_load_gb(
            self.app.registry.get("calib-model"), 32768)
        self.assertEqual((est, basis), (3.846, "measured"))
        ps = self.app.manager.ps()
        self.assertEqual(ps[0]["measured_rss_gb"], 3.846)

    def test_refusal_with_numbers(self):
        self.add_model(manifest(name="huge-27b", weights=17.8))
        status, _h, body = self.call("POST", "/api/chat", {
            "model": "huge-27b", "stream": False,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 507)
        detail = json.loads(body)
        self.assertEqual(detail["model"], "huge-27b")
        self.assertEqual(detail["budget_gb"], 10.0)
        self.assertGreater(detail["estimate_gb"], 10.0)
        self.assertIn("refusing before spawn", detail["error"])
        # Nothing spawned, nothing loaded.
        self.assertEqual(self.app.manager.ps(), [])

    def test_eviction_frees_room(self):
        self.add_model(manifest(name="a-model", weights=6.0))
        self.add_model(manifest(name="b-model", weights=6.0))
        for name in ("a-model", "b-model"):
            status, _h, _b = self.call("POST", "/api/chat", {
                "model": name, "stream": False,
                "messages": [{"role": "user", "content": "17*24?"}]})
            self.assertEqual(status, 200)
        loaded = [m["name"] for m in self.app.manager.ps()]
        self.assertEqual(loaded, ["b-model"])  # a evicted (LRU, idle)


class TestPinnedBlocker(DaemonFixture):
    budget = 10.0
    pinned = ["pinned-model"]

    def test_pinned_never_evicted_refusal_names_it(self):
        self.add_model(manifest(name="pinned-model", weights=6.0))
        self.add_model(manifest(name="other-model", weights=6.0))
        status, _h, _b = self.call("POST", "/api/chat", {
            "model": "pinned-model", "stream": False,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        status, _h, body = self.call("POST", "/api/chat", {
            "model": "other-model", "stream": False,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 507)
        self.assertEqual(json.loads(body)["pinned_blockers"],
                         ["pinned-model"])


class TestApiShim(DaemonFixture):
    def setUp(self):
        super().setUp()
        self.add_model(manifest(name="thinker", thinking=True))
        self.add_model(manifest(name="granite4-tiny", thinking=False))

    def test_tags_and_show(self):
        status, _h, body = self.call("GET", "/api/tags")
        self.assertEqual(status, 200)
        names = {m["name"] for m in json.loads(body)["models"]}
        self.assertEqual(names, {"thinker", "granite4-tiny"})
        status, _h, body = self.call("POST", "/api/show",
                                     {"model": "granite4-tiny"})
        details = json.loads(body)["details"]
        self.assertEqual(details["context_length"], 1048576)

    def test_unregistered_model_404(self):
        status, _h, _b = self.call("POST", "/api/chat", {
            "model": "nope", "stream": False, "messages": []})
        self.assertEqual(status, 404)

    def test_chat_nonstream_thinking_translation(self):
        status, _h, body = self.call("POST", "/api/chat", {
            "model": "thinker", "stream": False, "think": True,
            "messages": [{"role": "user", "content": "17*24?"}]})
        self.assertEqual(status, 200)
        out = json.loads(body)
        self.assertEqual(out["message"]["content"], "408")
        self.assertIn("408", out["message"]["thinking"])
        self.assertTrue(out["done"])
        self.assertEqual(out["eval_count"], 5)

    def test_chat_stream_ndjson_thinking(self):
        status, _h, body = self.call("POST", "/api/chat", {
            "model": "thinker", "stream": True, "think": True,
            "messages": [{"role": "user", "content": "17*24?"}]})
        self.assertEqual(status, 200)
        lines = [json.loads(l) for l in body.strip().splitlines()]
        thinking = "".join(l["message"].get("thinking", "") for l in lines)
        content = "".join(l["message"]["content"] for l in lines)
        self.assertIn("408", thinking)
        self.assertEqual(content, "408")
        self.assertTrue(lines[-1]["done"])

    def test_think_unsupported_clear_error(self):
        status, _h, body = self.call("POST", "/api/chat", {
            "model": "granite4-tiny", "stream": False, "think": True,
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 400)
        self.assertIn("does not support thinking",
                      json.loads(body)["error"])

    def test_generate(self):
        status, _h, body = self.call("POST", "/api/generate", {
            "model": "granite4-tiny", "stream": False,
            "prompt": "17*24?"})
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body)["response"], "408")

    def test_openai_face_stream(self):
        status, _h, body = self.call("POST", "/v1/chat/completions", {
            "model": "thinker", "stream": True,
            "chat_template_kwargs": {"enable_thinking": True},
            "messages": [{"role": "user", "content": "17*24?"}]})
        self.assertEqual(status, 200)
        self.assertIn("reasoning_content", body)
        self.assertIn("[DONE]", body)
        status, _h, body = self.call("GET", "/v1/models")
        ids = {m["id"] for m in json.loads(body)["data"]}
        self.assertIn("thinker", ids)

    def test_ctx_clamp_header(self):
        status, headers, _b = self.call("POST", "/api/chat", {
            "model": "granite4-tiny", "stream": False,
            "options": {"num_ctx": 999999},
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 200)
        self.assertEqual(headers.get("X-Antevil-Ctx-Clamped"),
                         "999999->131072")

    def test_tool_endpoint_bare_and_valid(self):
        status, _h, body = self.call("POST", "/hum/tool",
                                     {"tool": "model.list", "args": {}})
        self.assertEqual(status, 400)
        self.assertIn("bare payload", json.loads(body)["error"])
        status, _h, body = self.call(
            "POST", "/hum/tool",
            antevil.make_tool_envelope("model.list", {}))
        self.assertEqual(status, 200)
        self.assertIn("thinker", json.loads(body)["models"])

    def test_ps_after_load_and_audit_chain(self):
        self.call("POST", "/api/chat", {
            "model": "granite4-tiny", "stream": False,
            "messages": [{"role": "user", "content": "hi"}]})
        status, _h, body = self.call("GET", "/api/ps")
        self.assertEqual([m["name"] for m in json.loads(body)["models"]],
                         ["granite4-tiny"])
        ok, count, err = antevil.AuditLog.verify(
            Path(self.config["audit_log"]))
        self.assertTrue(ok, err)
        self.assertGreaterEqual(count, 2)  # load + infer attribution


class TestRegisterCli(unittest.TestCase):
    def test_register_creates_manifest_with_hash(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            gguf = root / "granite4-tiny.gguf"
            gguf.write_bytes(b"GGUF" + b"\x00" * 100)
            config = root / "config.json"
            config.write_text(json.dumps({"root": str(root)}))
            rc = antevil.main(["--config", str(config), "register",
                               str(gguf), "--params-b", "6.9",
                               "--quant", "Q4_K_M",
                               "--native-ctx", "1048576"])
            self.assertEqual(rc, 0)
            m = json.loads((root / "models" / "granite4-tiny.json")
                           .read_text())
            self.assertEqual(len(m["sha256"]), 64)
            self.assertFalse(m["thinking"]["supported"])  # measured only
            rc = antevil.main(["--config", str(config), "audit", "verify"])
            self.assertEqual(rc, 0)


class TestToolPassthrough(unittest.TestCase):
    def test_tools_forwarded_and_messages_converted(self):
        payload = {
            "model": "m", "stream": True,
            "tools": [{"type": "function", "function": {
                "name": "workspace.list", "parameters": {"type": "object"}}}],
            "messages": [
                {"role": "user", "content": "list"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"function": {"name": "workspace.list",
                                  "arguments": {"path": "."}}}]},
                {"role": "tool", "content": "{\"ok\": true}"},
            ],
        }
        body = antevil.ollama_chat_to_openai(payload, manifest())
        self.assertEqual(body["tools"][0]["function"]["name"],
                         "workspace.list")
        call = body["messages"][1]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]),
                         {"path": "."})
        self.assertEqual(body["messages"][2]["tool_call_id"], call["id"])

    def test_streamed_fragments_aggregate(self):
        acc = antevil.ToolCallAccumulator()
        acc.feed({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "id": "c1", "function": {
                "name": "workspace.list", "arguments": "{\"pa"}}]}}]})
        acc.feed({"choices": [{"delta": {"tool_calls": [
            {"index": 0, "function": {"arguments": "th\": \".\"}"}}]}}]})
        calls = acc.ollama_calls()
        self.assertEqual(calls, [{"function": {
            "name": "workspace.list", "arguments": {"path": "."}},
            "id": "c1"}])

    def test_nonstream_tool_calls_converted(self):
        chunk = {"choices": [{"message": {"content": "", "tool_calls": [
            {"id": "c1", "function": {"name": "workspace.read",
                                      "arguments": "{\"path\": \"a\"}"}}]},
            "finish_reason": "tool_calls"}], "usage": {}}
        out = antevil.openai_delta_to_ollama(chunk, "m", done=True)
        self.assertEqual(
            out["message"]["tool_calls"][0]["function"]["arguments"],
            {"path": "a"})


    def test_text_tool_call_recovered(self):
        content = '<xml>\n{"name": "workspace.list", "arguments": {"path": "."}}\n</xml>'
        calls = antevil.extract_text_tool_calls(content, {"workspace.list"})
        self.assertEqual(calls[0]["function"]["arguments"], {"path": "."})
        self.assertEqual(
            antevil.extract_text_tool_calls(content, {"other.tool"}), [])


class TestWindowsBranches(unittest.TestCase):
    """Windows code paths, mocked — no Windows machine in this loop;
    windows-latest CI is the real-platform check."""

    def setUp(self):
        self._win = antevil.IS_WINDOWS
        antevil.IS_WINDOWS = True

    def tearDown(self):
        antevil.IS_WINDOWS = self._win

    def test_resolve_bare_name_gains_exe(self):
        self.assertEqual(antevil.resolve_llama_server_cmd("llama-server"),
                         ["llama-server.exe"])
        self.assertEqual(
            antevil.resolve_llama_server_cmd(r"C:\tools\llama-server.exe"),
            [r"C:\tools\llama-server.exe"])

    def test_resolve_path_without_ext_gains_exe_when_present(self):
        with tempfile.TemporaryDirectory() as d:
            base = Path(d) / "llama-server"
            Path(str(base) + ".exe").write_bytes(b"MZ")
            self.assertEqual(antevil.resolve_llama_server_cmd(str(base)),
                             [str(base) + ".exe"])

    def test_resolve_batch_wrapper_via_comspec(self):
        cmd = antevil.resolve_llama_server_cmd(r"C:\tools\llama.bat")
        self.assertEqual(cmd[1:], ["/c", r"C:\tools\llama.bat"])

    def test_resolve_py_stub_uses_this_python(self):
        self.assertEqual(antevil.resolve_llama_server_cmd("stub.py"),
                         [sys.executable, "stub.py"])

    def test_popen_kwargs_no_console_window(self):
        self.assertEqual(antevil._popen_kwargs(),
                         {"creationflags": 0x08000000})
        antevil.IS_WINDOWS = False
        self.assertEqual(antevil._popen_kwargs(), {})

    def test_rss_dispatches_to_psapi_branch(self):
        orig = antevil._windows_rss_gb
        antevil._windows_rss_gb = lambda pid: 3.846
        try:
            self.assertEqual(antevil.process_rss_gb(1234), 3.846)
        finally:
            antevil._windows_rss_gb = orig

    def test_windows_rss_via_fake_ctypes(self):
        import types
        fake = types.ModuleType("ctypes")
        fake_wintypes = types.ModuleType("ctypes.wintypes")
        fake_wintypes.DWORD = int
        fake.c_size_t = int
        fake.Structure = object
        fake.sizeof = lambda obj: 72
        fake.byref = lambda obj: obj

        class FakeDLL:
            def __init__(self, name, use_last_error=False):
                self.name = name
            def OpenProcess(self, access, inherit, pid):
                return 42
            def CloseHandle(self, handle):
                return True
            def GetProcessMemoryInfo(self, handle, counters, cb):
                counters.WorkingSetSize = 3_846_000_000
                return True
        fake.WinDLL = FakeDLL
        saved = {k: sys.modules.get(k) for k in ("ctypes", "ctypes.wintypes")}
        sys.modules["ctypes"] = fake
        sys.modules["ctypes.wintypes"] = fake_wintypes
        try:
            self.assertEqual(antevil._windows_rss_gb(1234), 3.846)
        finally:
            for k, v in saved.items():
                if v is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = v

    def test_signal_handlers_install_and_restore(self):
        import signal as signal_mod
        old = {n: signal_mod.getsignal(getattr(signal_mod, n))
               for n in ("SIGINT", "SIGTERM")
               if hasattr(signal_mod, n)}
        try:
            installed = antevil._install_signal_handlers()
            self.assertIn("SIGINT", installed)
            handler = signal_mod.getsignal(signal_mod.SIGINT)
            with self.assertRaises(KeyboardInterrupt):
                handler(signal_mod.SIGINT, None)
        finally:
            for n, h in old.items():
                signal_mod.signal(getattr(signal_mod, n), h)



if __name__ == "__main__":
    unittest.main()
