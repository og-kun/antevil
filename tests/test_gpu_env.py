#!/usr/bin/env python3
"""CUDA backend env detection: bundled llama-server GPU offload."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import antevil  # noqa: E402


class TestLlamaServerEnv(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.bindir = Path(self.tmp.name)
        self.binary = self.bindir / "llama-server"
        self.binary.write_text("stub")
        cuda = self.bindir / "cuda_v12"
        cuda.mkdir()
        (cuda / "libggml-cuda.so").write_text("stub")

    def tearDown(self):
        self.tmp.cleanup()

    def test_gpu_layers_sets_backend_path(self):
        if antevil.IS_WINDOWS:
            self.skipTest("posix only")
        env = antevil.llama_server_env(str(self.binary), 16, base_env={})
        self.assertIsNotNone(env)
        self.assertTrue(env["GGML_BACKEND_PATH"].endswith(
            "cuda_v12/libggml-cuda.so"))
        self.assertIn("cuda_v12", env["LD_LIBRARY_PATH"])

    def test_cpu_only_inherits(self):
        self.assertIsNone(
            antevil.llama_server_env(str(self.binary), 0, base_env={}))

    def test_operator_env_wins(self):
        self.assertIsNone(antevil.llama_server_env(
            str(self.binary), 16,
            base_env={"GGML_BACKEND_PATH": "/elsewhere.so"}))

    def test_no_backend_inherits(self):
        bare = Path(self.tmp.name) / "bare" / "llama-server"
        bare.parent.mkdir()
        bare.write_text("stub")
        self.assertIsNone(
            antevil.llama_server_env(str(bare), 16, base_env={}))


if __name__ == "__main__":
    unittest.main()
