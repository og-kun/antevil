#!/usr/bin/env python3
"""antevil — a governed inference daemon.

antevil = ANTE + anvil (the forge surface every model gets struck on),
and, almost "anti-evil".

A single-file, stdlib-only daemon that spawns one llama-server child per
loaded GGUF model, speaks the Ollama-compatible and OpenAI-compatible APIs
existing consumers already use, refuses loads that would exceed a declared
memory budget (with the numbers, before spawning), binds only to loopback
or tailnet addresses, and keeps a hash-chained audit log.

Copyright (c) 2026 Zachary Scott Nelson
MIT License — see LICENSE.
"""

from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import os
import signal
import socket
import struct
import tempfile
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

VERSION = "0.2.0"
IS_WINDOWS = sys.platform.startswith("win")
TOOL_SCHEMA = "antevil.tool/1"
CHAT_SCHEMA = "antevil.chat/1"
REGISTERED_TOOLS = {
    "model.register",
    "model.unregister",
    "model.load",
    "model.unload",
    "model.download",
    "model.list",
    "node.ps",
    "node.budget.set",
    "peer.add",
    "infer.chat",
    "infer.generate",
    "infer.embed",
}
# Tools actually dispatched over HTTP in the MVP. Others are registered
# (named, schema-bound) but refuse as not-yet-implemented rather than
# silently doing something ungoverned.
IMPLEMENTED_TOOLS = {"model.load", "model.unload", "model.list", "node.ps",
                     "model.register"}


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------

def canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --------------------------------------------------------------------------
# Bind policy (§9): loopback or tailnet (CGNAT 100.64.0.0/10) only.
# --------------------------------------------------------------------------

TAILNET = ipaddress.ip_network("100.64.0.0/10")


def is_allowed_bind(host: str) -> bool:
    if host in ("localhost",):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip in TAILNET


def validate_binds(binds) -> list:
    """Return list of refusal reasons; empty means all binds allowed."""
    errors = []
    for host in binds:
        if not is_allowed_bind(host):
            errors.append(
                f"bind {host!r} refused: antevil binds only to loopback or "
                f"tailnet (100.64.0.0/10) addresses, never 0.0.0.0/LAN/public")
    return errors


# --------------------------------------------------------------------------
# Manifest validation (§4). Manifests are data, never code.
# --------------------------------------------------------------------------

REQUIRED_MANIFEST_FIELDS = ("name", "file", "native_ctx", "default_ctx",
                            "max_ctx")


def validate_manifest(m) -> list:
    errors = []
    if not isinstance(m, dict):
        return ["manifest must be a JSON object"]
    for f in REQUIRED_MANIFEST_FIELDS:
        if f not in m:
            errors.append(f"missing required field: {f}")
    if errors:
        return errors
    name = m["name"]
    if not isinstance(name, str) or not name or any(
            c in name for c in "/\\ \t"):
        errors.append("name must be a non-empty string without slashes/spaces")
    if not isinstance(m["file"], str) or not m["file"].endswith(".gguf"):
        errors.append("file must name a .gguf file")
    if "/" in str(m["file"]) or "\\" in str(m["file"]):
        errors.append("file must be a bare filename inside the models dir")
    for f in ("native_ctx", "default_ctx", "max_ctx"):
        if not isinstance(m[f], int) or m[f] <= 0:
            errors.append(f"{f} must be a positive integer")
    if not errors:
        if m["default_ctx"] > m["max_ctx"]:
            errors.append("default_ctx must be <= max_ctx")
        if m["max_ctx"] > m["native_ctx"]:
            errors.append("max_ctx must be <= native_ctx")
    thinking = m.get("thinking", {})
    if not isinstance(thinking, dict):
        errors.append("thinking must be an object")
    elif "supported" in thinking and not isinstance(thinking["supported"],
                                                     bool):
        errors.append("thinking.supported must be a boolean (measured, "
                      "not claimed)")
    sha = m.get("sha256")
    if sha is not None and not (isinstance(sha, str) and len(sha) == 64
                                 and all(c in "0123456789abcdef"
                                         for c in sha.lower())):
        errors.append("sha256 must be 64 hex characters")
    measured = m.get("measured_load_gb")
    if measured is not None and not (
            isinstance(measured, (int, float))
            and not isinstance(measured, bool) and measured > 0):
        errors.append("measured_load_gb must be a positive number")
    measured_ctx = m.get("measured_ctx")
    if measured_ctx is not None and not (
            isinstance(measured_ctx, int)
            and not isinstance(measured_ctx, bool) and measured_ctx > 0):
        errors.append("measured_ctx must be a positive integer")
    if m.get("status", "ready") not in ("ready", "broken"):
        errors.append("status must be 'ready' or 'broken'")
    return errors


def thinking_supported(manifest) -> bool:
    return bool(manifest.get("thinking", {}).get("supported", False))


# --------------------------------------------------------------------------
# Memory guard arithmetic (§6)
# --------------------------------------------------------------------------

def _windows_rss_gb(pid: int):
    """Working-set size via psapi GetProcessMemoryInfo (ctypes, stdlib).

    Returns GB or None. Split out so tests can mock it / the ctypes layer.
    """
    try:
        import ctypes
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD),
                        ("PageFaultCount", wintypes.DWORD),
                        ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t),
                        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                        ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t),
                        ("PrivateUsage", ctypes.c_size_t)]

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        # PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_VM_READ
        handle = kernel32.OpenProcess(0x1000 | 0x0010, False, int(pid))
        if not handle:
            return None
        try:
            counters = PROCESS_MEMORY_COUNTERS_EX()
            counters.cb = ctypes.sizeof(counters)
            ok = psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb)
            if not ok or not counters.WorkingSetSize:
                return None
            return round(counters.WorkingSetSize / 1e9, 3)
        finally:
            kernel32.CloseHandle(handle)
    except Exception:
        return None


def resolve_llama_server_cmd(binary: str) -> list:
    """Argv prefix for the configured llama-server binary, per platform.

    Windows: bare ``llama-server`` -> ``llama-server.exe``; a configured
    path without extension gains ``.exe`` when that file exists; ``.bat``/
    ``.cmd`` wrappers run through ``%COMSPEC% /c`` (CreateProcess cannot
    exec batch files directly). A ``.py`` binary runs under this Python on
    every platform (also how the test stub is spawned).
    """
    binary = str(binary)
    lower = binary.lower()
    if lower.endswith(".py"):
        return [sys.executable, binary]
    if IS_WINDOWS:
        if lower.endswith((".bat", ".cmd")):
            return [os.environ.get("COMSPEC", "cmd.exe"), "/c", binary]
        if lower == "llama-server":
            return ["llama-server.exe"]
        if not lower.endswith(".exe") and Path(binary + ".exe").exists():
            return [binary + ".exe"]
    return [binary]


def _popen_kwargs() -> dict:
    """Platform Popen kwargs: no console window flash on Windows."""
    if IS_WINDOWS:
        return {"creationflags": 0x08000000}  # CREATE_NO_WINDOW
    return {}


def llama_server_env(binary: str, gpu_layers=None, base_env=None):
    """Child env so a bundled llama-server actually sees its GPU.

    Some distributions (Ollama's bundled llama-server) ship the ggml
    CUDA backend in a sibling ``cuda_v*/libggml-cuda.so`` that ggml
    does not find on its own: ``--n-gpu-layers N`` then silently runs
    CPU-only (verified 2026-12-31: no VRAM use, ``--list-devices``
    empty). When GPU layers are requested and such a backend sits
    next to the binary, point GGML_BACKEND_PATH at it and put its
    directory on LD_LIBRARY_PATH. An operator-set GGML_BACKEND_PATH
    always wins; returns None (inherit env) when nothing applies."""
    if IS_WINDOWS:
        return None
    if not (isinstance(gpu_layers, int) and gpu_layers > 0):
        return None
    env = dict(os.environ if base_env is None else base_env)
    if env.get("GGML_BACKEND_PATH"):
        return None
    bindir = Path(str(binary)).expanduser().parent
    if not bindir.is_absolute():
        return None
    candidates = sorted(bindir.glob("cuda_v*/libggml-cuda.so"))
    if not candidates:
        return None
    backend = candidates[-1]
    env["GGML_BACKEND_PATH"] = str(backend)
    extra = [str(backend.parent), str(bindir)]
    existing = env.get("LD_LIBRARY_PATH", "")
    env["LD_LIBRARY_PATH"] = ":".join(extra + ([existing] if existing else []))
    return env


def _install_signal_handlers():
    """SIGINT/SIGTERM (+SIGBREAK on Windows) -> KeyboardInterrupt, so
    serve()'s finally-block unloads children and closes the audit log
    on every platform. Returns the signal names installed."""
    def _raise(signum, frame):
        raise KeyboardInterrupt
    installed = []
    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            signal.signal(sig, _raise)
            installed.append(name)
        except (ValueError, OSError):
            pass  # not main thread / unsupported: KeyboardInterrupt remains
    return installed


def process_rss_gb(pid: int):
    """Resident set size of a child process in GB, or None if unreadable.

    Windows psapi working set; Linux /proc; `ps` fallback covers macOS.
    None (unreadable) leaves the labelled weights+KV estimate in charge. RSS includes mmap'd weights, KV cache, and runtime — exactly
    the gap the weights+KV estimate undercounted in the 2026-12-31 smoke
    test (estimate 2.23 GB vs RSS 3.85 GB for llama3.2-3b).
    """
    if IS_WINDOWS:
        return _windows_rss_gb(pid)
    try:
        for line in Path(f"/proc/{int(pid)}/status").read_text(
                encoding="utf-8", errors="replace").splitlines():
            if line.startswith("VmRSS:"):
                return round(int(line.split()[1]) * 1024 / 1e9, 3)
    except Exception:
        pass
    try:
        out = subprocess.run(["ps", "-o", "rss=", "-p", str(int(pid))],
                             capture_output=True, text=True, timeout=5)
        kb = int(out.stdout.strip())
        if kb > 0:
            return round(kb * 1024 / 1e9, 3)
    except Exception:
        pass
    return None


def estimate_load_gb(manifest, ctx: int, models_dir: Path | None = None):
    """Return (estimate_gb, basis). Estimate includes 10% headroom.

    Basis is labelled honestly: 'measured', 'weights+kv', or 'heuristic'.
    When a measured RSS exists (written back after a real load), the
    estimate is max(weights+KV estimate, measured scaled to ctx) — a
    small measured value never shrinks the guard below the arithmetic
    estimate, and a large measured value raises it to reality.
    """
    weights = manifest.get("weights_gb")
    if not isinstance(weights, (int, float)) or weights <= 0:
        weights = None
        if models_dir is not None:
            p = models_dir / manifest["file"]
            if p.exists():
                weights = p.stat().st_size / 1e9
        if weights is None:
            # ~0.55 GB per billion params at Q4-ish; labelled heuristic.
            weights = float(manifest.get("params_b", 7)) * 0.55
            basis = "heuristic"
        else:
            basis = "weights+kv"
    else:
        basis = "weights+kv"

    kv_per_1k = manifest.get("kv_gb_per_1k_ctx")
    if isinstance(kv_per_1k, (int, float)) and kv_per_1k > 0:
        kv = float(kv_per_1k) * ctx / 1000.0
    elif all(k in manifest for k in ("layers", "kv_heads", "head_dim")):
        # K and V, fp16: layers * kv_heads * head_dim * 2 tensors * 2 bytes
        bytes_per_token = (manifest["layers"] * manifest["kv_heads"]
                           * manifest["head_dim"] * 4)
        kv = bytes_per_token * ctx / 1e9
    else:
        kv = float(manifest.get("params_b", 7)) * 0.02 * ctx / 32768.0
        basis = "heuristic" if basis == "heuristic" else "weights+kv-heuristic"

    estimate = round((float(weights) + kv) * 1.10, 3)
    measured = manifest.get("measured_load_gb")
    if (isinstance(measured, (int, float))
            and not isinstance(measured, bool) and measured > 0):
        # Measured RSS at measured_ctx (default_ctx for older manifests);
        # scale only the KV-ish share crudely by ctx ratio.
        base_ctx = manifest.get("measured_ctx") or manifest.get(
            "default_ctx") or ctx
        ratio = ctx / base_ctx if base_ctx else 1.0
        measured_scaled = round(float(measured) * (0.85 + 0.15 * ratio), 3)
        if measured_scaled >= estimate:
            return measured_scaled, "measured"
    return estimate, basis


def _stderr_tail(errlog, limit=500) -> str:
    try:
        errlog.seek(0)
        text = errlog.read().decode("utf-8", "replace").strip()
        return text[-limit:] if text else "(no stderr)"
    except Exception:
        return "(stderr unreadable)"
    finally:
        try:
            errlog.close()
        except Exception:
            pass


def _urlopen_local(req, timeout=None):
    """urlopen bypassing env proxies: daemon<->child and CLI traffic is
    loopback/tailnet only and must never route through HTTP_PROXY
    (a proxied 127.0.0.1 call returns 502 on some CI/host setups)."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    return opener.open(req, timeout=timeout)


class MemoryRefusal(Exception):
    """Load refused before spawning, with the numbers (§6)."""

    def __init__(self, detail: dict):
        super().__init__(detail["error"])
        self.detail = detail


class ThinkingUnsupported(Exception):
    pass


# --------------------------------------------------------------------------
# Hash-chained audit log (§8)
# --------------------------------------------------------------------------

class AuditLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._prev = "0" * 64
        if self.path.exists() and self.path.stat().st_size > 0:
            try:
                last = self.path.read_text(encoding="utf-8").strip().splitlines()[-1]
                self._prev = json.loads(last).get("hash", self._prev)
            except Exception:
                # Corrupt tail: keep genesis prev; verify() will fail loudly.
                pass

    def append(self, event: str, **fields) -> dict:
        with self._lock:
            entry = {"ts": now_iso(), "event": event, **fields,
                     "prev_hash": self._prev}
            entry["hash"] = sha256_text(canonical_json(entry))
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(canonical_json(entry) + "\n")
            self._prev = entry["hash"]
            return entry

    @staticmethod
    def verify(path: Path):
        """Return (ok, count, error). Tamper/truncation fails loudly."""
        path = Path(path)
        if not path.exists():
            return False, 0, f"audit log not found: {path}"
        prev = "0" * 64
        count = 0
        for lineno, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError as e:
                return False, count, f"line {lineno}: invalid JSON: {e}"
            if entry.get("prev_hash") != prev:
                return False, count, (f"line {lineno}: prev_hash mismatch "
                                      f"(chain broken or log truncated)")
            claimed = entry.pop("hash", None)
            actual = sha256_text(canonical_json(entry))
            if claimed != actual:
                return False, count, (f"line {lineno}: hash mismatch "
                                      f"(entry tampered)")
            prev = claimed
            count += 1
        return True, count, None


# --------------------------------------------------------------------------
# Registry (§4): registered models only. A GGUF without a manifest is
# not served.
# --------------------------------------------------------------------------

class Registry:
    def __init__(self, models_dir: Path):
        self.models_dir = Path(models_dir)
        self.manifests: dict[str, dict] = {}
        self.errors: list[str] = []

    def load(self):
        self.manifests.clear()
        self.errors.clear()
        if not self.models_dir.exists():
            return self
        for path in sorted(self.models_dir.glob("*.json")):
            try:
                m = json.loads(path.read_text(encoding="utf-8"))
            except Exception as e:
                self.errors.append(f"{path.name}: {e}")
                continue
            errs = validate_manifest(m)
            if errs:
                self.errors.append(f"{path.name}: {'; '.join(errs)}")
                continue
            self.manifests[m["name"]] = m
        return self

    def get(self, name: str):
        if name in self.manifests:
            return self.manifests[name]
        if name.endswith(":latest"):
            return self.manifests.get(name[:-len(":latest")])
        return self.manifests.get(name + ":latest") or None

    def register(self, manifest: dict) -> dict:
        errs = validate_manifest(manifest)
        if errs:
            raise ValueError("; ".join(errs))
        self.models_dir.mkdir(parents=True, exist_ok=True)
        path = self.models_dir / f"{manifest['name']}.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n",
                        encoding="utf-8")
        self.manifests[manifest["name"]] = manifest
        return manifest

    def update_manifest(self, name: str, updates: dict) -> dict:
        """Persist measured facts (e.g. RSS write-back) into a manifest.

        The on-disk manifest is re-read first so a concurrent registry
        reload cannot lose fields; the merged manifest must still
        validate or nothing is written.
        """
        manifest = self.get(name)
        if manifest is None:
            raise KeyError(f"model not registered: {name}")
        path = self.models_dir / f"{manifest['name']}.json"
        merged = dict(manifest)
        if path.exists():
            try:
                merged.update(json.loads(path.read_text(encoding="utf-8")))
            except Exception:
                pass
        merged.update(updates)
        errs = validate_manifest(merged)
        if errs:
            raise ValueError("; ".join(errs))
        self.models_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(merged, indent=2) + "\n",
                       encoding="utf-8")
        tmp.replace(path)
        manifest.update(merged)
        self.manifests[manifest["name"]] = manifest
        return manifest


# --------------------------------------------------------------------------
# GGUF metadata (minimal reader for `register`; §7 step 1)
# --------------------------------------------------------------------------

_GGUF_SCALAR = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
                4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<B", 1),
                10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8)}


def read_gguf_metadata(path: Path) -> dict:
    """Best-effort GGUF header/KV parse. Returns {} on any failure —
    registration then relies on CLI-supplied values, labelled as such."""
    try:
        with open(path, "rb") as fh:
            data = fh.read(8 * 1024 * 1024)
        if data[:4] != b"GGUF":
            return {}
        off = 4
        version, = struct.unpack_from("<I", data, off); off += 4
        if version < 2:
            return {}
        _tensors, kv_count = struct.unpack_from("<QQ", data, off); off += 16

        def read_str(off):
            n, = struct.unpack_from("<Q", data, off); off += 8
            return data[off:off + n].decode("utf-8", "replace"), off + n

        def read_value(off, vtype):
            if vtype == 8:  # string
                return read_str(off)
            if vtype == 9:  # array
                etype, = struct.unpack_from("<I", data, off); off += 4
                count, = struct.unpack_from("<Q", data, off); off += 8
                vals = []
                for _ in range(min(count, 64)):
                    v, off = read_value(off, etype)
                    vals.append(v)
                for _ in range(max(0, count - 64)):
                    _v, off = read_value(off, etype)
                return vals, off
            fmt, size = _GGUF_SCALAR[vtype]
            val, = struct.unpack_from(fmt, data, off)
            return val, off + size

        meta = {}
        for _ in range(kv_count):
            key, off = read_str(off)
            vtype, = struct.unpack_from("<I", data, off); off += 4
            val, off = read_value(off, vtype)
            if isinstance(val, (str, int, float)) and len(str(val)) < 512:
                meta[key] = val
        return meta
    except Exception:
        return {}


# --------------------------------------------------------------------------
# Child lifecycle + memory guard (§2, §6)
# --------------------------------------------------------------------------

@dataclass
class LoadedModel:
    manifest: dict
    proc: subprocess.Popen
    port: int
    ctx: int
    estimate_gb: float
    basis: str
    pinned: bool = False
    measured_rss_gb: float | None = None
    last_used: float = field(default_factory=time.time)
    inflight: int = 0

    @property
    def name(self):
        return self.manifest["name"]


class ModelManager:
    def __init__(self, registry: Registry, audit: AuditLog, config: dict):
        self.registry = registry
        self.audit = audit
        self.config = config
        self.budget_gb = float(config.get("budget_gb", 16))
        self.loaded: dict[str, LoadedModel] = {}
        self._lock = threading.RLock()

    # -- accounting ------------------------------------------------------
    def loaded_total_gb(self) -> float:
        return round(sum(m.estimate_gb for m in self.loaded.values()), 3)

    def ps(self) -> list:
        out = []
        for m in self.loaded.values():
            alive = m.proc.poll() is None
            out.append({
                "name": m.name, "model": m.name, "ctx": m.ctx,
                "size_gb": m.estimate_gb, "estimate_basis": m.basis,
                "measured_rss_gb": m.measured_rss_gb,
                "pinned": m.pinned, "inflight": m.inflight,
                "alive": alive,
                "expires_at": None if m.pinned else int(
                    m.last_used + self.config.get("idle_ttl_s", 600)),
            })
        return out

    # -- load / unload ----------------------------------------------------
    def ensure_loaded(self, name: str, ctx: int | None = None) -> LoadedModel:
        manifest = self.registry.get(name)
        if manifest is None:
            raise KeyError(f"model not registered: {name}")
        if manifest.get("status") == "broken":
            raise RuntimeError(
                f"model {name} is registered broken: "
                f"{manifest.get('broken_reason', 'see manifest')}")
        ctx = ctx or manifest["default_ctx"]
        ctx = min(ctx, manifest["max_ctx"])
        with self._lock:
            existing = self.loaded.get(manifest["name"])
            if existing and existing.proc.poll() is None and existing.ctx >= ctx:
                existing.last_used = time.time()
                return existing
            if existing:  # dead, or ctx too small: replace
                self._unload_locked(existing, reason="replace")

            estimate, basis = estimate_load_gb(
                manifest, ctx, self.registry.models_dir)
            evicted = []
            while self.loaded_total_gb() + estimate > self.budget_gb:
                victim = self._eviction_candidate()
                if victim is None:
                    detail = {
                        "error": (
                            f"memory guard refusal: loading "
                            f"{manifest['name']} needs ~{estimate} GB "
                            f"({basis}) but budget is {self.budget_gb} GB "
                            f"with {self.loaded_total_gb()} GB already "
                            f"loaded; refusing before spawn instead of "
                            f"OOM-killing the runner"),
                        "model": manifest["name"],
                        "estimate_gb": estimate, "estimate_basis": basis,
                        "budget_gb": self.budget_gb,
                        "loaded_gb": self.loaded_total_gb(),
                        "loaded": [{"name": m.name,
                                    "estimate_gb": m.estimate_gb,
                                    "pinned": m.pinned,
                                    "inflight": m.inflight}
                                   for m in self.loaded.values()],
                        "pinned_blockers": [m.name for m in
                                            self.loaded.values() if m.pinned],
                        "evicted": evicted,
                    }
                    self.audit.append("model.load.refused", **detail)
                    raise MemoryRefusal(detail)
                evicted.append(victim.name)
                self._unload_locked(victim, reason="evict-lru")

            loaded = self._spawn(manifest, ctx, estimate, basis)
            self._calibrate(loaded)
            self.loaded[loaded.name] = loaded
            self.audit.append("model.load", model=loaded.name, ctx=ctx,
                              estimate_gb=loaded.estimate_gb,
                              basis=loaded.basis,
                              measured_rss_gb=loaded.measured_rss_gb,
                              evicted=evicted)
            return loaded

    def _calibrate(self, loaded: LoadedModel):
        """Measure child RSS after load; write it back to the manifest.

        First real load records measured_load_gb/measured_ctx so the
        next load's guard uses max(estimate, measured) instead of the
        weights+KV arithmetic that undercounted RSS by ~1.6 GB in the
        reference smoke test. Later loads only raise the recorded value
        (at the same ctx), never lower it on a lucky reading. The
        loaded model's accounting size becomes max(estimate, RSS) so
        loaded_total_gb() reflects reality immediately. Calibration
        failure is reported in the audit log, never fatal to the load.
        """
        if not self.config.get("calibrate_rss", True):
            return
        try:
            rss = process_rss_gb(loaded.proc.pid)
        except Exception:
            rss = None
        if not rss or rss <= 0:
            self.audit.append("model.calibrate.failed",
                              model=loaded.name,
                              error="RSS unreadable after load")
            return
        loaded.measured_rss_gb = rss
        if rss > loaded.estimate_gb:
            loaded.estimate_gb = rss
            loaded.basis = "measured"
        manifest = loaded.manifest
        prev = manifest.get("measured_load_gb")
        if prev is None or rss > float(prev):
            try:
                self.registry.update_manifest(loaded.name, {
                    "measured_load_gb": rss,
                    "measured_ctx": loaded.ctx,
                    "measured_at": now_iso(),
                })
            except Exception as e:
                self.audit.append("model.calibrate.failed",
                                  model=loaded.name,
                                  error=f"manifest write-back: {e}")
                return
        self.audit.append("model.calibrate", model=loaded.name,
                          measured_rss_gb=rss, ctx=loaded.ctx,
                          estimate_gb=loaded.estimate_gb)

    def _eviction_candidate(self):
        idle = [m for m in self.loaded.values()
                if not m.pinned and m.inflight == 0]
        if not idle:
            return None
        return min(idle, key=lambda m: m.last_used)

    def _spawn(self, manifest, ctx, estimate, basis) -> LoadedModel:
        # sha256 verified on load if present (§4): swapped file fails closed.
        model_path = self.registry.models_dir / manifest["file"]
        if manifest.get("sha256") and model_path.exists():
            actual = sha256_file(model_path)
            if actual != manifest["sha256"].lower():
                self.audit.append("model.load.refused",
                                  model=manifest["name"],
                                  error="sha256 mismatch on load")
                raise RuntimeError(
                    f"sha256 mismatch for {manifest['name']}: file swapped "
                    f"or corrupt; failing closed")
        port = free_port()
        binary = self.config.get("llama_server_bin", "llama-server")
        cmd = resolve_llama_server_cmd(binary) + ["--model", str(model_path),
               "--host", "127.0.0.1", "--port", str(port),
               "--ctx-size", str(ctx), "--jinja",
               "--reasoning-format", "deepseek", "--parallel", "1"]
        gpu = manifest.get("gpu_layers")
        if isinstance(gpu, int):
            cmd += ["--n-gpu-layers", str(gpu)]
        budget = manifest.get("thinking", {}).get("budget")
        if isinstance(budget, int):
            cmd += ["--reasoning-budget", str(budget)]
        # Child stderr to a temp file so a failed load reports WHY
        # (missing dylib, bad flag, bind error) instead of a bare timeout.
        errlog = tempfile.TemporaryFile()
        try:
            proc = subprocess.Popen(
                cmd, stdout=subprocess.DEVNULL, stderr=errlog,
                env=llama_server_env(binary, gpu), **_popen_kwargs())
        except OSError as e:
            errlog.close()
            raise RuntimeError(f"cannot spawn llama-server ({binary}): {e}")
        deadline = time.time() + float(self.config.get("health_timeout_s", 120))
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    f"llama-server for {manifest['name']} exited during "
                    f"load (code {proc.returncode}): "
                    f"{_stderr_tail(errlog)}")
            try:
                with _urlopen_local(
                        f"http://127.0.0.1:{port}/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(0.1)
        else:
            proc.kill()
            raise RuntimeError(
                f"llama-server for {manifest['name']} not healthy within "
                f"{self.config.get('health_timeout_s', 120)}s: "
                f"{_stderr_tail(errlog)}")
        pinned = manifest["name"] in self.config.get("pinned", [])
        return LoadedModel(manifest, proc, port, ctx, estimate, basis,
                           pinned=pinned)

    def unload(self, name: str, reason: str = "request") -> bool:
        with self._lock:
            m = self.loaded.get(name) or next(
                (x for x in self.loaded.values()
                 if x.name == name.removesuffix(":latest")), None)
            if m is None:
                return False
            self._unload_locked(m, reason=reason)
            return True

    def _unload_locked(self, m: LoadedModel, reason: str):
        self.loaded.pop(m.name, None)
        if m.proc.poll() is None:
            m.proc.terminate()
            try:
                m.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                m.proc.kill()
        self.audit.append("model.unload", model=m.name, reason=reason)

    def reap_idle(self):
        ttl = float(self.config.get("idle_ttl_s", 600))
        now = time.time()
        with self._lock:
            for m in list(self.loaded.values()):
                if (not m.pinned and m.inflight == 0
                        and now - m.last_used > ttl):
                    self._unload_locked(m, reason="idle-ttl")

    def shutdown(self):
        with self._lock:
            for m in list(self.loaded.values()):
                self._unload_locked(m, reason="daemon-shutdown")


# --------------------------------------------------------------------------
# API translation (§3, §5). Pure functions, contract-tested.
# --------------------------------------------------------------------------

def _messages_to_openai(messages) -> list:
    """Ollama-shape messages -> OpenAI shape for llama-server.

    Assistant tool_calls carry arguments as a dict in Ollama shape and
    as a JSON string in OpenAI shape; tool results need a
    tool_call_id in OpenAI shape (Ollama omits it). Ids are synthesized
    deterministically by position when absent so a tool result can be
    bound to the preceding call."""
    out = []
    last_call_ids: list[str] = []
    tool_idx = 0
    for msg in messages or []:
        if not isinstance(msg, dict):
            out.append(msg)
            continue
        m = dict(msg)
        calls = m.get("tool_calls")
        if calls:
            converted = []
            last_call_ids = []
            for i, call in enumerate(calls):
                fn = dict((call or {}).get("function") or {})
                args = fn.get("arguments")
                if isinstance(args, dict):
                    fn["arguments"] = json.dumps(args)
                elif args is None:
                    fn["arguments"] = "{}"
                cid = (call or {}).get("id") or f"call_{len(out)}_{i}"
                last_call_ids.append(cid)
                converted.append({"id": cid, "type": "function",
                                  "function": fn})
            m["tool_calls"] = converted
            tool_idx = 0
            if m.get("content") is None:
                m["content"] = ""
        if m.get("role") == "tool" and not m.get("tool_call_id"):
            if tool_idx < len(last_call_ids):
                m["tool_call_id"] = last_call_ids[tool_idx]
            else:
                m["tool_call_id"] = "call_0"
            tool_idx += 1
        out.append(m)
    return out


def ollama_chat_to_openai(payload: dict, manifest: dict) -> dict:
    think = payload.get("think")
    if think and not thinking_supported(manifest):
        raise ThinkingUnsupported(
            f'"{manifest["name"]}" does not support thinking '
            f'(measured at registration; registry tells the truth)')
    options = payload.get("options") or {}
    sampling = {**manifest.get("sampling", {}),
                **{k: options[k] for k in
                   ("temperature", "top_p", "top_k") if k in options}}
    body = {"model": manifest["name"],
            "messages": _messages_to_openai(payload.get("messages")),
            "stream": bool(payload.get("stream", True)),
            **sampling}
    if payload.get("tools"):
        body["tools"] = payload["tools"]
    if payload.get("tool_choice") is not None:
        body["tool_choice"] = payload["tool_choice"]
    if options.get("num_predict"):
        body["max_tokens"] = options["num_predict"]
    if think is not None and thinking_supported(manifest):
        body["chat_template_kwargs"] = {"enable_thinking": bool(think)}
    return body


def _tool_calls_to_ollama(calls) -> list:
    """OpenAI tool_calls -> Ollama shape (arguments as a dict)."""
    out = []
    for call in calls or []:
        fn = (call or {}).get("function") or {}
        name = fn.get("name")
        if not name:
            continue
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except ValueError:
                args = {"_raw": args}
        if not isinstance(args, dict):
            args = {"_raw": args}
        entry = {"function": {"name": name, "arguments": args}}
        if (call or {}).get("id"):
            entry["id"] = call["id"]
        out.append(entry)
    return out


def extract_text_tool_calls(content: str, allowed_names) -> list:
    """Some GGUF chat templates (qwen2.5-coder via llama-server)
    emit tool calls as text — e.g. <xml>{"name": ..., "arguments":
    {...}}</xml> — instead of native tool_calls. When tools were
    requested, recover whole JSON call objects naming an allowed
    tool; anything else stays plain content."""
    if not content or not allowed_names:
        return []
    calls = []
    decoder = json.JSONDecoder()
    i = 0
    while i < len(content):
        start = content.find("{", i)
        if start < 0:
            break
        try:
            obj, end = decoder.raw_decode(content[start:])
        except ValueError:
            i = start + 1
            continue
        i = start + end
        items = obj if isinstance(obj, list) else [obj]
        for item in items:
            if not isinstance(item, dict):
                continue
            fn = item.get("function") if isinstance(
                item.get("function"), dict) else item
            name = fn.get("name")
            args = fn.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args) if args.strip() else {}
                except ValueError:
                    continue
            if name in allowed_names and isinstance(args, dict):
                calls.append({"function": {"name": name,
                                           "arguments": args}})
    return calls


class ToolCallAccumulator:
    """Aggregate streamed OpenAI tool_call fragments by index.

    llama-server streams name first, then argument JSON in fragments;
    Ollama consumers expect whole calls. Fragments are held until the
    stream ends, then emitted once in the final chunk."""

    def __init__(self):
        self._by_index: dict[int, dict] = {}

    def feed(self, chunk: dict) -> None:
        choices = chunk.get("choices") or []
        if not choices:
            return
        delta = choices[0].get("delta") or choices[0].get("message") or {}
        for call in delta.get("tool_calls") or []:
            idx = call.get("index", len(self._by_index))
            slot = self._by_index.setdefault(
                idx, {"id": "", "function": {"name": "", "arguments": ""}})
            if call.get("id"):
                slot["id"] = call["id"]
            fn = call.get("function") or {}
            if fn.get("name"):
                slot["function"]["name"] += fn["name"]
            if fn.get("arguments"):
                slot["function"]["arguments"] += fn["arguments"]

    def ollama_calls(self) -> list:
        return _tool_calls_to_ollama(
            [self._by_index[k] for k in sorted(self._by_index)])


def openai_delta_to_ollama(chunk: dict, model: str, done: bool = False) -> dict:
    delta = {}
    choices = chunk.get("choices") or []
    if choices:
        delta = choices[0].get("delta") or choices[0].get("message") or {}
    msg = {"role": "assistant",
           "content": delta.get("content") or ""}
    thinking = delta.get("reasoning_content")
    if thinking:
        msg["thinking"] = thinking
    calls = _tool_calls_to_ollama(delta.get("tool_calls"))
    if calls:
        msg["tool_calls"] = calls
    out = {"model": model, "created_at": now_iso(), "message": msg,
           "done": done}
    if done:
        usage = chunk.get("usage") or {}
        out["done_reason"] = (choices[0].get("finish_reason")
                              if choices else None) or "stop"
        out["prompt_eval_count"] = usage.get("prompt_tokens")
        out["eval_count"] = usage.get("completion_tokens")
    return out


def tags_entry(manifest: dict, models_dir: Path) -> dict:
    p = models_dir / manifest["file"]
    size = p.stat().st_size if p.exists() else int(
        manifest.get("weights_gb", 0) * 1e9)
    return {
        "name": manifest["name"], "model": manifest["name"],
        "modified_at": now_iso(), "size": size,
        "digest": manifest.get("sha256", ""),
        "details": {
            "format": "gguf", "family": manifest.get("family", ""),
            "parameter_size": (f"{manifest['params_b']}B"
                               if manifest.get("params_b") else ""),
            "quantization_level": manifest.get("quant", ""),
            "context_length": manifest["native_ctx"],
        },
    }


# --------------------------------------------------------------------------
# .hum tool envelope (§8 basics): no bare payloads — the classic bare-payload hole.
# Every tool invocation carries a schema-bound header whose args_hash
# matches the payload; anything else is refused and logged.
# --------------------------------------------------------------------------

def validate_tool_envelope(body, audit: AuditLog | None = None):
    """Return (tool, args) or raise ValueError with the refusal reason."""
    def refuse(reason):
        if audit:
            audit.append("tool.refused", error=reason)
        raise ValueError(reason)

    if not isinstance(body, dict):
        refuse("bare payload refused: tool invocation must be an object "
               "with a schema-bound header")
    header = body.get("header")
    payload = body.get("payload")
    if not isinstance(header, dict) or payload is None:
        refuse("bare payload refused: missing schema-bound header "
               "(schema id + version + argument hash required; "
               "the classic bare-payload case)")
    if header.get("schema") != TOOL_SCHEMA:
        refuse(f"unknown tool schema: {header.get('schema')!r} "
               f"(expected {TOOL_SCHEMA!r})")
    claimed = header.get("args_hash")
    actual = sha256_text(canonical_json(payload))
    if claimed != actual:
        refuse("args_hash mismatch: payload does not match its header")
    if not isinstance(payload, dict) or "tool" not in payload:
        refuse("payload must name a tool")
    tool = payload["tool"]
    if tool not in REGISTERED_TOOLS:
        refuse(f"unregistered tool refused: {tool!r}")
    return tool, payload.get("args") or {}


def make_tool_envelope(tool: str, args: dict) -> dict:
    payload = {"tool": tool, "args": args}
    return {"header": {"schema": TOOL_SCHEMA,
                       "args_hash": sha256_text(canonical_json(payload))},
            "payload": payload}


def validate_chat_envelope(body, audit: AuditLog | None = None) -> dict:
    """Native chat is envelope-first: same no-bare-payload rule, schema
    antevil.chat/1, payload carries the .hum envelope (requester, agent,
    purpose, budget). Returns the payload."""
    def refuse(reason):
        if audit:
            audit.append("chat.refused", error=reason)
        raise ValueError(reason)

    if not isinstance(body, dict) or not isinstance(body.get("header"), dict) \
            or body.get("payload") is None:
        refuse("bare payload refused: native chat requires a schema-bound "
               "header (antevil.chat/1) around the payload + .hum envelope")
    header, payload = body["header"], body["payload"]
    if header.get("schema") != CHAT_SCHEMA:
        refuse(f"unknown chat schema: {header.get('schema')!r} "
               f"(expected {CHAT_SCHEMA!r})")
    if header.get("args_hash") != sha256_text(canonical_json(payload)):
        refuse("args_hash mismatch: payload does not match its header")
    if not isinstance(payload, dict) or not payload.get("model"):
        refuse("payload must name a model")
    hum = payload.get("hum") or {}
    if not isinstance(hum, dict):
        refuse("hum envelope must be an object")
    budget = hum.get("budget") or {}
    if not isinstance(budget, dict):
        refuse("hum.budget must be an object")
    return payload


def make_chat_envelope(payload: dict) -> dict:
    return {"header": {"schema": CHAT_SCHEMA,
                       "args_hash": sha256_text(canonical_json(payload))},
            "payload": payload}


# --------------------------------------------------------------------------
# HTTP daemon (§3)
# --------------------------------------------------------------------------

class Antevil:
    def __init__(self, config: dict):
        self.config = config
        root = Path(config.get("root", "~/.antevil")).expanduser()
        self.models_dir = Path(config.get(
            "models_dir", root / "models")).expanduser()
        self.audit = AuditLog(Path(config.get(
            "audit_log", root / "audit.log")).expanduser())
        self.registry = Registry(self.models_dir).load()
        self.manager = ModelManager(self.registry, self.audit, config)

    # -- inference plumbing ------------------------------------------------
    def _child_chat(self, loaded: LoadedModel, body: dict):
        """POST to the child's OpenAI face. Yields parsed chunks if
        streaming, else returns one dict. Caller handles inflight."""
        data = json.dumps(body).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{loaded.port}/v1/chat/completions",
            data=data, headers={"Content-Type": "application/json"})
        resp = _urlopen_local(req, timeout=600)
        if not body.get("stream"):
            return json.loads(resp.read().decode())
        def gen():
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                yield json.loads(data_str)
        return gen()


def make_handler(app: Antevil):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):  # quiet; audit log is the record
            pass

        # -- helpers ------------------------------------------------------
        def _send_json(self, obj, status=200, headers=None):
            body = json.dumps(obj).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_line(self, obj):
            self.wfile.write((json.dumps(obj) + "\n").encode())
            self.wfile.flush()

        def _read_json(self):
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b"{}"
            return json.loads(raw.decode() or "{}")

        def _error(self, status, message, **extra):
            self._send_json({"error": message, **extra}, status=status)

        # -- routing --------------------------------------------------------
        def do_GET(self):
            try:
                if self.path == "/":
                    body = b"antevil is running"
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path == "/api/tags":
                    app.registry.load()
                    self._send_json({"models": [
                        tags_entry(m, app.models_dir)
                        for m in app.registry.manifests.values()
                        if m.get("status") != "broken"]})
                elif self.path == "/api/ps":
                    app.manager.reap_idle()
                    self._send_json({"models": app.manager.ps()})
                elif self.path.startswith("/antevil/v1/"):
                    self._native_get()
                elif self.path == "/v1/models":
                    app.registry.load()
                    self._send_json({"object": "list", "data": [
                        {"id": name, "object": "model", "owned_by": "antevil"}
                        for name in app.registry.manifests]})
                else:
                    self._error(404, f"not found: {self.path}")
            except Exception as e:
                self._error(500, str(e))

        def do_POST(self):
            try:
                payload = self._read_json()
                routes = {
                    "/api/chat": lambda: self._ollama_chat(payload),
                    "/api/generate": lambda: self._ollama_generate(payload),
                    "/api/show": lambda: self._show(payload),
                    "/v1/chat/completions": lambda: self._openai_chat(payload),
                    "/v1/completions": lambda: self._openai_completions(payload),
                    "/v1/embeddings": lambda: self._embeddings(payload),
                    "/hum/tool": lambda: self._tool(payload),
                    "/antevil/v1/tool": lambda: self._tool(payload),
                    "/antevil/v1/chat": lambda: self._native_chat(payload),
                }
                fn = routes.get(self.path)
                if fn is None:
                    self._error(404, f"not found: {self.path}")
                else:
                    fn()
            except MemoryRefusal as e:
                if self.path.startswith("/antevil/"):
                    self._send_json({"error": {
                        "type": "memory_refusal",
                        "message": e.detail["error"],
                        "detail": e.detail}}, status=507)
                else:
                    self._send_json(e.detail, status=507)
            except ThinkingUnsupported as e:
                self._error(400, str(e))
            except KeyError as e:
                self._error(404, str(e).strip("'"))
            except ValueError as e:
                self._error(400, str(e))
            except Exception as e:
                self._error(502, f"{type(e).__name__}: {e}")

        # -- shared inference prep -------------------------------------------
        def _prepare(self, payload):
            name = payload.get("model")
            if not name:
                raise ValueError("model is required")
            app.registry.load()
            manifest = app.registry.get(name)
            if manifest is None:
                raise KeyError(f"model not registered: {name}")
            options = payload.get("options") or {}
            requested_ctx = options.get("num_ctx") or payload.get("num_ctx")
            headers = {}
            ctx = manifest["default_ctx"]
            if requested_ctx:
                ctx = int(requested_ctx)
                if ctx > manifest["max_ctx"]:
                    headers["X-Antevil-Ctx-Clamped"] = (
                        f"{ctx}->{manifest['max_ctx']}")
                    ctx = manifest["max_ctx"]
            return manifest, ctx, headers

        def _run_chat(self, payload, manifest, ctx):
            body = ollama_chat_to_openai(payload, manifest)
            loaded = app.manager.ensure_loaded(manifest["name"], ctx)
            loaded.inflight += 1
            started = time.time()
            try:
                result = app._child_chat(loaded, body)
                return loaded, body, result, started
            except Exception:
                loaded.inflight -= 1
                raise

        def _finish(self, loaded, started, tokens=None, **attribution):
            loaded.inflight -= 1
            loaded.last_used = time.time()
            app.audit.append("infer.chat", model=loaded.name,
                             duration_s=round(time.time() - started, 3),
                             tokens=tokens, **attribution)

        # -- Ollama face ------------------------------------------------------
        def _ollama_chat(self, payload):
            manifest, ctx, headers = self._prepare(payload)
            loaded, body, result, started = self._run_chat(
                payload, manifest, ctx)
            if not body["stream"]:
                try:
                    out = openai_delta_to_ollama(result, manifest["name"],
                                                 done=True)
                    if not out["message"].get("tool_calls"):
                        allowed = {(t.get("function") or {}).get("name")
                                   for t in payload.get("tools") or []}
                        calls = extract_text_tool_calls(
                            out["message"].get("content") or "", allowed)
                        if calls:
                            out["message"]["tool_calls"] = calls
                            out["message"]["content"] = ""
                    self._send_json(out, headers=headers)
                finally:
                    self._finish(loaded, started,
                                 (result.get("usage") or {}).get(
                                     "completion_tokens"))
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            for k, v in headers.items():
                self.send_header(k, v)
            self.end_headers()
            last = {}
            tool_acc = ToolCallAccumulator()
            content_parts = []
            try:
                for chunk in result:
                    last = chunk
                    tool_acc.feed(chunk)
                    _d = ((chunk.get("choices") or [{}])[0].get("delta")
                          or {})
                    if _d.get("content"):
                        content_parts.append(_d["content"])
                    out_chunk = openai_delta_to_ollama(
                        chunk, manifest["name"])
                    # Tool-call fragments are held and emitted whole
                    # in the final chunk (Ollama shape).
                    out_chunk["message"].pop("tool_calls", None)
                    line = (json.dumps(out_chunk) + "\n").encode()
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                    self.wfile.flush()
                final_obj = openai_delta_to_ollama(
                    last, manifest["name"], done=True)
                final_obj["message"].pop("tool_calls", None)
                calls = tool_acc.ollama_calls()
                if not calls:
                    allowed = {(t.get("function") or {}).get("name")
                               for t in payload.get("tools") or []}
                    calls = extract_text_tool_calls(
                        "".join(content_parts), allowed)
                if calls:
                    final_obj["message"]["tool_calls"] = calls
                final = (json.dumps(final_obj) + "\n").encode()
                self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n"
                                 % (len(final), final))
            finally:
                self._finish(loaded, started)

        def _ollama_generate(self, payload):
            chat_payload = {**payload, "messages": [
                {"role": "user", "content": payload.get("prompt", "")}]}
            manifest, ctx, headers = self._prepare(payload)
            loaded, body, result, started = self._run_chat(
                chat_payload, manifest, ctx)
            if not body["stream"]:
                try:
                    chunk = openai_delta_to_ollama(result, manifest["name"],
                                                   done=True)
                    self._send_json({
                        "model": manifest["name"], "created_at": now_iso(),
                        "response": chunk["message"]["content"],
                        "thinking": chunk["message"].get("thinking", ""),
                        "done": True, "done_reason": chunk["done_reason"],
                        "eval_count": chunk["eval_count"]}, headers=headers)
                finally:
                    self._finish(loaded, started)
                return
            # Streaming generate: reuse chat stream shape with response field.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                for chunk in result:
                    o = openai_delta_to_ollama(chunk, manifest["name"])
                    line = (json.dumps({
                        "model": manifest["name"], "created_at": now_iso(),
                        "response": o["message"]["content"],
                        "thinking": o["message"].get("thinking", ""),
                        "done": False}) + "\n").encode()
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                    self.wfile.flush()
                final = (json.dumps({
                    "model": manifest["name"], "created_at": now_iso(),
                    "response": "", "done": True,
                    "done_reason": "stop"}) + "\n").encode()
                self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n"
                                 % (len(final), final))
            finally:
                self._finish(loaded, started)

        def _show(self, payload):
            app.registry.load()
            manifest = app.registry.get(payload.get("model", ""))
            if manifest is None:
                raise KeyError(f"model not registered: {payload.get('model')}")
            self._send_json({
                "model": manifest["name"], "manifest": manifest,
                "details": tags_entry(manifest, app.models_dir)["details"],
                "capabilities": (["completion", "tools", "thinking"]
                                 if thinking_supported(manifest)
                                 else ["completion", "tools"]),
            })

        # -- OpenAI face --------------------------------------------------------
        def _openai_chat(self, payload):
            manifest, ctx, headers = self._prepare(payload)
            kwargs = payload.get("chat_template_kwargs") or {}
            think = kwargs.get("enable_thinking")
            chat_payload = {"model": manifest["name"],
                            "messages": payload.get("messages") or [],
                            "stream": payload.get("stream", False),
                            "think": think,
                            "options": {"temperature":
                                        payload.get("temperature"),
                                        "num_predict":
                                        payload.get("max_tokens")}}
            chat_payload["options"] = {
                k: v for k, v in chat_payload["options"].items()
                if v is not None}
            if payload.get("tools"):
                chat_payload["tools"] = payload["tools"]
            if payload.get("tool_choice") is not None:
                chat_payload["tool_choice"] = payload["tool_choice"]
            loaded, body, result, started = self._run_chat(
                chat_payload, manifest, ctx)
            if not body["stream"]:
                try:
                    self._send_json(result, headers=headers)
                finally:
                    self._finish(loaded, started)
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                for chunk in result:
                    line = f"data: {json.dumps(chunk)}\n\n".encode()
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                    self.wfile.flush()
                end = b"data: [DONE]\n\n"
                self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(end), end))
            finally:
                self._finish(loaded, started)

        def _openai_completions(self, payload):
            prompt = payload.get("prompt", "")
            if isinstance(prompt, list):
                prompt = "".join(str(p) for p in prompt)
            self._openai_chat({**payload, "messages": [
                {"role": "user", "content": prompt}]})

        def _embeddings(self, payload):
            app.registry.load()
            manifest = app.registry.get(payload.get("model", ""))
            if manifest is None:
                raise KeyError(f"model not registered: {payload.get('model')}")
            if "embedding" not in manifest.get("roles", []):
                self._error(501, f"{manifest['name']} is not registered "
                                 f"as embedding-capable")
                return
            loaded = app.manager.ensure_loaded(manifest["name"])
            data = json.dumps({"input": payload.get("input"),
                               "model": manifest["name"]}).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{loaded.port}/v1/embeddings", data=data,
                headers={"Content-Type": "application/json"})
            with _urlopen_local(req, timeout=120) as r:
                self._send_json(json.loads(r.read().decode()))

        # -- native antevil API (/antevil/v1/*) ---------------------------------
        # Envelope-first, thinking as a first-class stream event,
        # refusal-with-numbers error shape, no bare payloads. The Ollama /
        # OpenAI shims remain for migration; this is the future face.
        def _native_error(self, status, type_, message, detail=None):
            self._send_json({"error": {"type": type_, "message": message,
                                       "detail": detail or {}}},
                            status=status)

        def _native_get(self):
            from urllib.parse import urlparse, parse_qs
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/antevil/v1/models":
                app.registry.load()
                loaded = {m["name"] for m in app.manager.ps()}
                models = []
                for m in app.registry.manifests.values():
                    est, basis = estimate_load_gb(
                        m, m["default_ctx"], app.models_dir)
                    models.append({
                        "name": m["name"], "status": m.get("status", "ready"),
                        "params_b": m.get("params_b"), "quant": m.get("quant"),
                        "native_ctx": m["native_ctx"],
                        "default_ctx": m["default_ctx"],
                        "max_ctx": m["max_ctx"],
                        "thinking": m.get("thinking", {}),
                        "roles": m.get("roles", []),
                        "estimate_gb_at_default_ctx": est,
                        "estimate_basis": basis,
                        "loaded": m["name"] in loaded,
                        "sha256": m.get("sha256", ""),
                    })
                self._send_json({"models": models,
                                 "registry_errors": app.registry.errors})
            elif path.startswith("/antevil/v1/models/"):
                app.registry.load()
                name = path[len("/antevil/v1/models/"):]
                manifest = app.registry.get(name)
                if manifest is None:
                    self._native_error(404, "not_registered",
                                       f"model not registered: {name}")
                    return
                self._send_json({"manifest": manifest})
            elif path == "/antevil/v1/node":
                self._send_json({
                    "version": VERSION, "api": "antevil/v1",
                    "budget_gb": app.manager.budget_gb,
                    "loaded_gb": app.manager.loaded_total_gb(),
                    "headroom_gb": round(app.manager.budget_gb
                                         - app.manager.loaded_total_gb(), 3),
                    "loaded": app.manager.ps(),
                    "registered": sorted(app.registry.manifests),
                })
            elif path == "/antevil/v1/audit":
                limit = int((parse_qs(parsed.query).get("limit")
                             or ["50"])[0])
                entries = []
                if app.audit.path.exists():
                    lines = app.audit.path.read_text(
                        encoding="utf-8").splitlines()
                    for line in lines[-limit:]:
                        try:
                            entries.append(json.loads(line))
                        except json.JSONDecodeError:
                            entries.append({"event": "unparseable",
                                            "raw": line[:200]})
                ok, count, err = AuditLog.verify(app.audit.path)
                self._send_json({"entries": entries,
                                 "chain_ok": ok, "chain_count": count,
                                 "chain_error": err})
            else:
                self._native_error(404, "not_found", f"not found: {path}")

        def _native_chat(self, payload):
            try:
                req = validate_chat_envelope(payload, app.audit)
            except ValueError as e:
                self._native_error(400, "envelope_refused", str(e))
                return
            hum = req.get("hum") or {}
            budget = hum.get("budget") or {}
            think = req.get("think")
            if budget.get("thinking") is False and think:
                self._native_error(
                    400, "budget_refused",
                    ".hum budget forbids thinking for this request "
                    "(budget.thinking=false, think=true)")
                return
            chat_payload = {
                "model": req["model"],
                "messages": req.get("messages") or [],
                "stream": bool(req.get("stream", True)),
                "think": think,
                "options": dict(req.get("options") or {}),
            }
            if budget.get("max_tokens"):
                chat_payload["options"]["num_predict"] = int(
                    budget["max_tokens"])
            manifest, ctx, _headers = self._prepare(chat_payload)
            loaded, body, result, started = self._run_chat(
                chat_payload, manifest, ctx)
            attribution = {k: hum[k] for k in
                           ("requester", "comrad", "purpose") if hum.get(k)}
            if not body["stream"]:
                try:
                    chunk = openai_delta_to_ollama(result, manifest["name"],
                                                   done=True)
                    self._send_json({
                        "type": "message", "model": manifest["name"],
                        "thinking": chunk["message"].get("thinking", ""),
                        "content": chunk["message"]["content"],
                        "usage": result.get("usage"),
                        "duration_s": round(time.time() - started, 3),
                    })
                finally:
                    self._finish(loaded, started,
                                 (result.get("usage") or {}).get(
                                     "completion_tokens"), **attribution)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def emit(event):
                line = (json.dumps(event) + "\n").encode()
                self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                self.wfile.flush()

            usage = None
            try:
                for chunk in result:
                    o = openai_delta_to_ollama(chunk, manifest["name"])
                    if o["message"].get("thinking"):
                        emit({"type": "thinking",
                              "text": o["message"]["thinking"]})
                    if o["message"]["content"]:
                        emit({"type": "content",
                              "text": o["message"]["content"]})
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                emit({"type": "done", "model": manifest["name"],
                      "usage": usage,
                      "duration_s": round(time.time() - started, 3)})
                self.wfile.write(b"0\r\n\r\n")
            finally:
                self._finish(loaded, started,
                             (usage or {}).get("completion_tokens"),
                             **attribution)

        # -- .hum tool face ------------------------------------------------------
        def _tool(self, payload):
            tool, args = validate_tool_envelope(payload, app.audit)
            if tool not in IMPLEMENTED_TOOLS:
                app.audit.append("tool.refused", tool=tool,
                                 error="registered but not implemented in MVP")
                self._error(501, f"{tool} is registered but not "
                                 f"implemented in the MVP")
                return
            app.audit.append("tool.invoke", tool=tool)
            if tool == "model.list":
                app.registry.load()
                self._send_json({"models": sorted(app.registry.manifests)})
            elif tool == "node.ps":
                self._send_json({"models": app.manager.ps(),
                                 "budget_gb": app.manager.budget_gb,
                                 "loaded_gb": app.manager.loaded_total_gb()})
            elif tool == "model.load":
                loaded = app.manager.ensure_loaded(
                    args["model"], args.get("ctx"))
                self._send_json({"loaded": loaded.name, "ctx": loaded.ctx,
                                 "estimate_gb": loaded.estimate_gb})
            elif tool == "model.unload":
                self._send_json({"unloaded": app.manager.unload(args["model"])})
            elif tool == "model.register":
                manifest = app.registry.register(args["manifest"])
                app.audit.append("model.register", model=manifest["name"])
                self._send_json({"registered": manifest["name"]})

    return Handler


def create_servers(app: Antevil):
    binds = app.config.get("binds") or [app.config.get("bind", "127.0.0.1")]
    errors = validate_binds(binds)
    if errors:
        raise ValueError("; ".join(errors))
    port = int(app.config.get("port", 11434))
    handler = make_handler(app)
    return [ThreadingHTTPServer((host, port), handler) for host in binds]


def serve(config: dict):
    app = Antevil(config)
    servers = create_servers(app)  # bind refusal happens here, fail closed
    app.audit.append("daemon.start", version=VERSION,
                     binds=[s.server_address[0] for s in servers],
                     port=servers[0].server_address[1],
                     budget_gb=app.manager.budget_gb)
    for s in servers[1:]:
        threading.Thread(target=s.serve_forever, daemon=True).start()
    _install_signal_handlers()
    print(f"antevil {VERSION} serving on "
          f"{[s.server_address for s in servers]} "
          f"budget {app.manager.budget_gb} GB", flush=True)
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        app.manager.shutdown()
        app.audit.append("daemon.stop")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

def load_config(path: str | None) -> dict:
    config = {"bind": "127.0.0.1", "port": 11434, "budget_gb": 16}
    cfg_path = Path(path).expanduser() if path else Path(
        "~/.antevil/config.json").expanduser()
    if cfg_path.exists():
        config.update(json.loads(cfg_path.read_text(encoding="utf-8")))
    return config


def cmd_register(args) -> int:
    gguf = Path(args.gguf).expanduser()
    if not gguf.exists():
        print(f"no such file: {gguf}", file=sys.stderr)
        return 1
    config = load_config(args.config)
    root = Path(config.get("root", "~/.antevil")).expanduser()
    models_dir = Path(config.get("models_dir", root / "models")).expanduser()
    meta = read_gguf_metadata(gguf)
    arch = meta.get("general.architecture", "")
    native_ctx = args.native_ctx or meta.get(f"{arch}.context_length") \
        or meta.get("llama.context_length") or 32768
    name = args.name or gguf.stem
    manifest = {
        "name": name, "file": gguf.name,
        "sha256": sha256_file(gguf),
        "params_b": args.params_b, "quant": args.quant or "",
        "family": arch,
        "native_ctx": int(native_ctx),
        "default_ctx": args.default_ctx or min(32768, int(native_ctx)),
        "max_ctx": args.max_ctx or min(131072, int(native_ctx)),
        "template": "gguf",
        # Measured, not claimed: false until a smoke test proves otherwise.
        "thinking": {"supported": bool(args.thinking_measured),
                     "format": "deepseek" if args.thinking_measured else "none",
                     "toggle": "chat_template_kwargs"
                     if args.thinking_measured else None},
        "sampling": {"temperature": 0.7, "top_p": 0.9, "top_k": 40},
        "gpu_layers": "auto", "roles": args.role or [],
        "weights_gb": round(gguf.stat().st_size / 1e9, 3),
        "source": args.source or f"registered {now_iso()}",
        "license": args.license or "",
        "status": "ready",
    }
    if manifest["params_b"] is None:
        manifest.pop("params_b")
    registry = Registry(models_dir).load()
    try:
        registry.register(manifest)
    except ValueError as e:
        print(f"registration refused: {e}", file=sys.stderr)
        return 1
    AuditLog(Path(config.get("audit_log", root / "audit.log")).expanduser()
             ).append("model.register", model=name,
                      sha256=manifest["sha256"])
    print(f"registered {name} (native_ctx {manifest['native_ctx']}, "
          f"thinking.supported={manifest['thinking']['supported']} — "
          f"measured only, flip after smoke test)")
    print(f"note: GGUF must live at {models_dir / gguf.name} "
          f"(copy, never move, until verified)")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="antevil",
                                     description="ANTE's governed "
                                                 "inference daemon")
    parser.add_argument("--config", help="config.json path")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("serve", help="run the daemon")
    p.add_argument("--bind", help="loopback or tailnet IP only")
    p.add_argument("--port", type=int)
    p.add_argument("--budget-gb", type=float)

    p = sub.add_parser("register", help="register a GGUF + manifest")
    p.add_argument("gguf")
    p.add_argument("--name")
    p.add_argument("--params-b", type=float)
    p.add_argument("--quant")
    p.add_argument("--native-ctx", type=int)
    p.add_argument("--default-ctx", type=int)
    p.add_argument("--max-ctx", type=int)
    p.add_argument("--role", action="append")
    p.add_argument("--source")
    p.add_argument("--license")
    p.add_argument("--thinking-measured", action="store_true",
                   help="only after a smoke test saw reasoning stream")

    sub.add_parser("list", help="list registered models (local registry)")

    p = sub.add_parser("ps", help="loaded models, from the running daemon")
    p.add_argument("--url", default="http://127.0.0.1:11434")

    p = sub.add_parser("audit", help="audit log tools")
    audit_sub = p.add_subparsers(dest="audit_cmd", required=True)
    audit_sub.add_parser("verify", help="verify the hash chain")

    args = parser.parse_args(argv)
    config = load_config(args.config)

    if args.cmd == "serve":
        if args.bind:
            config["bind"] = args.bind
            config.pop("binds", None)
        if args.port:
            config["port"] = args.port
        if args.budget_gb:
            config["budget_gb"] = args.budget_gb
        try:
            serve(config)
        except ValueError as e:
            print(f"refusing to start: {e}", file=sys.stderr)
            return 1
        return 0
    if args.cmd == "register":
        return cmd_register(args)
    if args.cmd == "list":
        root = Path(config.get("root", "~/.antevil")).expanduser()
        registry = Registry(Path(config.get(
            "models_dir", root / "models")).expanduser()).load()
        for err in registry.errors:
            print(f"warning: {err}", file=sys.stderr)
        for name, m in sorted(registry.manifests.items()):
            print(f"{name}\t{m.get('quant', '')}\tctx "
                  f"{m['default_ctx']}/{m['max_ctx']}/{m['native_ctx']}\t"
                  f"thinking={thinking_supported(m)}\t{m.get('status')}")
        return 0
    if args.cmd == "ps":
        try:
            with _urlopen_local(args.url + "/api/ps",
                                        timeout=5) as r:
                data = json.loads(r.read().decode())
        except Exception as e:
            print(f"daemon not reachable at {args.url}: {e}",
                  file=sys.stderr)
            return 1
        for m in data["models"]:
            print(f"{m['name']}\t{m['size_gb']} GB\tctx {m['ctx']}\t"
                  f"pinned={m['pinned']}")
        if not data["models"]:
            print("(nothing loaded)")
        return 0
    if args.cmd == "audit" and args.audit_cmd == "verify":
        root = Path(config.get("root", "~/.antevil")).expanduser()
        path = Path(config.get("audit_log",
                               root / "audit.log")).expanduser()
        ok, count, err = AuditLog.verify(path)
        if ok:
            print(f"audit chain OK: {count} entries, {path}")
            return 0
        print(f"audit chain FAILED after {count} entries: {err}",
              file=sys.stderr)
        return 1
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
