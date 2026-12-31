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
        stub = root / "llama-server"
        stub.write_text(f"#!/bin/sh\nexec {sys.executable} {STUB} \"$@\"\n")
        stub.chmod(stub.stat().st_mode | stat.S_IEXEC)
        self.config = {
            "root": str(root), "models_dir": str(self.models_dir),
            "audit_log": str(root / "audit.log"),
            "bind": "127.0.0.1", "port": 0, "budget_gb": self.budget,
            "llama_server_bin": str(stub), "health_timeout_s": 10,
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
            with urllib.request.urlopen(req, timeout=15) as r:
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


if __name__ == "__main__":
    unittest.main()
