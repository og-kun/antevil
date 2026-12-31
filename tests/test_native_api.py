#!/usr/bin/env python3
"""Native /antevil/v1/* API + client tests (stub llama-server, no model)."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import antevil  # noqa: E402
from antevil_client import AntevilClient, AntevilError  # noqa: E402
from test_antevil import DaemonFixture, manifest  # noqa: E402


class TestNativeApi(DaemonFixture):
    budget = 10.0

    def setUp(self):
        super().setUp()
        self.add_model(manifest(name="thinker", thinking=True))
        self.add_model(manifest(name="granite4-tiny", thinking=False))
        self.client = AntevilClient(f"http://127.0.0.1:{self.port}")

    def test_models_with_measured_facts(self):
        models = {m["name"]: m for m in self.client.models()}
        self.assertTrue(models["thinker"]["thinking"]["supported"])
        self.assertFalse(models["granite4-tiny"]["thinking"]["supported"])
        self.assertEqual(models["granite4-tiny"]["native_ctx"], 1048576)
        self.assertGreater(
            models["granite4-tiny"]["estimate_gb_at_default_ctx"], 4.2)
        self.assertFalse(models["thinker"]["loaded"])

    def test_node_status_budget(self):
        node = self.client.node()
        self.assertEqual(node["budget_gb"], 10.0)
        self.assertEqual(node["loaded_gb"], 0)
        self.assertEqual(node["headroom_gb"], 10.0)

    def test_chat_bare_payload_refused(self):
        status, _h, body = self.call("POST", "/antevil/v1/chat", {
            "model": "thinker",
            "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(status, 400)
        err = json.loads(body)["error"]
        self.assertEqual(err["type"], "envelope_refused")
        self.assertIn("bare payload", err["message"])

    def test_chat_stream_thinking_first_class_events(self):
        events = list(self.client.chat(
            "thinker", [{"role": "user", "content": "17*24?"}],
            think=True,
            hum={"requester": "my-agent", "comrad": "agent-1",
                 "purpose": "test", "budget": {"max_tokens": 64}}))
        types = [e["type"] for e in events]
        self.assertEqual(types, ["thinking", "content", "done"])
        self.assertIn("408", events[0]["text"])
        self.assertEqual(events[1]["text"], "408")
        # Attribution landed in the audit log (content did not).
        audit = self.client.audit()
        self.assertTrue(audit["chain_ok"])
        infer = [e for e in audit["entries"]
                 if e["event"] == "infer.chat"][-1]
        self.assertEqual(infer["requester"], "my-agent")
        self.assertEqual(infer["comrad"], "agent-1")
        self.assertNotIn("17*24", json.dumps(audit))

    def test_chat_nonstream(self):
        out = self.client.chat(
            "thinker", [{"role": "user", "content": "17*24?"}],
            think=True, stream=False)
        self.assertEqual(out["type"], "message")
        self.assertEqual(out["content"], "408")
        self.assertIn("408", out["thinking"])

    def test_budget_thinking_refusal(self):
        with self.assertRaises(AntevilError) as cm:
            self.client.chat(
                "thinker", [{"role": "user", "content": "hi"}],
                think=True, stream=False,
                hum={"budget": {"thinking": False}})
        self.assertEqual(cm.exception.type, "budget_refused")

    def test_memory_refusal_native_shape(self):
        self.add_model(manifest(name="huge-27b", weights=17.8))
        with self.assertRaises(AntevilError) as cm:
            self.client.chat(
                "huge-27b", [{"role": "user", "content": "hi"}],
                stream=False)
        e = cm.exception
        self.assertEqual(e.status, 507)
        self.assertEqual(e.type, "memory_refusal")
        self.assertEqual(e.detail["budget_gb"], 10.0)
        self.assertGreater(e.detail["estimate_gb"], 10.0)

    def test_tool_via_client_and_audit_tail(self):
        out = self.client.load("granite4-tiny")
        self.assertEqual(out["loaded"], "granite4-tiny")
        ps = self.client.ps()
        self.assertEqual([m["name"] for m in ps["models"]],
                         ["granite4-tiny"])
        self.assertTrue(self.client.unload("granite4-tiny")["unloaded"])
        audit = self.client.audit(limit=5)
        self.assertTrue(audit["chain_ok"])
        self.assertLessEqual(len(audit["entries"]), 5)


if __name__ == "__main__":
    unittest.main()
