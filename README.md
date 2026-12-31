# antevil

**Not just inference — *governed* inference.**

antevil is a single-file, stdlib-only Python daemon that runs GGUF models
via [llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`,
speaks the Ollama-compatible and OpenAI-compatible APIs existing consumers
already use, refuses loads that would exceed a declared memory budget
(with the numbers, *before* spawning), binds only to loopback or
Tailscale CGNAT addresses, and keeps a hash-chained audit log.

## The name

**antevil** = **ANTE + anvil**: the forge surface every model gets struck
on. It's also almost **anti-evil**. `antevil serve`, `antevil register`,
`antevil ps` — reads right in a terminal.

## Why it exists

Local inference runners will happily load a model that doesn't fit and die
with an OOM kill — no refusal, no numbers, just death. They also withhold
thinking control per model, audit, and governance. llama.cpp already ships
an excellent engine (`llama-server`: OpenAI-compatible API, streaming,
Jinja templates, reasoning split). antevil is the governance layer around
it: registry, memory budget, audit, and a native envelope-first API.

## Design principles

- **Envelope-first (native API).** Every native chat/tool call carries a
  schema-bound header (`antevil.chat/1`, `antevil.tool/1`) with an argument
  hash, wrapping the payload and its [.hum](#hum-governed-inference)
  envelope (requester, agent, purpose, budget). **No bare payloads** — a
  payload without a header, or whose hash doesn't match its header, is
  refused and logged.
- **Thinking as a first-class stream event.** Native streaming emits
  `{"type": "thinking", "text": …}`, then `content`, then `done` with
  usage. Reasoning is data, not instructions: never executed, never fed
  back as system content, logged only as attribution.
- **Refusal with numbers.** The memory guard does arithmetic *before*
  spawning: estimate (weights + KV cache at ctx + 10% headroom, basis
  labelled measured/weights+kv/heuristic) vs node budget. Over budget →
  HTTP 507 with model, estimate, budget, what's loaded, which pins block.
  Context above a manifest's `max_ctx` is clamped with a warning header,
  not silently honored.
- **Registered models only.** A GGUF without a validated manifest is not
  served. `thinking.supported` is *measured, not claimed* — false until a
  smoke test sees reasoning actually stream. `think: true` against a
  non-thinking model is a clear error naming the model, not a hang.
- **Private bind only.** Loopback or Tailscale CGNAT (100.64.0.0/10) only;
  `0.0.0.0`, LAN, and public binds are refused at startup, fail-closed.
  Children bind loopback ephemeral ports; the daemon is the only door.
- **Hash-chained audit log.** Append-only JSONL, `prev_hash` + `hash` over
  canonical JSON. Loads, refusals (with numbers), tool invocations, and
  inference *attribution* (requester, model, tokens, duration — not prompt
  or response content). `antevil audit verify` walks the chain; tampering
  or truncation fails loudly.
- **No fake data.** Unloaded is unloaded, offline is offline, an estimate
  is labelled an estimate. Empty where none.

## Quickstart

Requirements: Python 3.11+, a `llama-server` binary from
[llama.cpp](https://github.com/ggml-org/llama.cpp), and at least one GGUF
model. No pip dependencies.

```bash
git clone https://github.com/og-kun/antevil.git
cd antevil

# Register a model (writes a manifest under ~/.antevil/models/)
python3 antevil.py register /path/to/model.gguf --name my-model

# Serve (loopback by default; --bind takes a loopback or 100.64.0.0/10 IP)
python3 antevil.py serve --port 11434 --budget-gb 16

python3 antevil.py list          # local registry
python3 antevil.py ps            # loaded models, from the running daemon
python3 antevil.py audit verify  # walk the hash chain
```

Then point any Ollama or OpenAI client at `http://127.0.0.1:11434`, or use
the native client:

```python
from antevil_client import AntevilClient
c = AntevilClient("http://127.0.0.1:11434")
for event in c.chat("my-model",
                    [{"role": "user", "content": "17*24?"}],
                    think=False,
                    hum={"requester": "my-agent", "comrad": "agent-1",
                         "purpose": "analyst review",
                         "budget": {"max_tokens": 2048}}):
    print(event)   # {"type": "thinking"|"content"|"done", ...}
print(c.node())          # budget / headroom / loaded
c.load("my-model")       # governed tool call, envelope built for you
```

Refusals raise `AntevilError` with `.status`, `.type`, and `.detail`
(the numbers) preserved whole.

## APIs — native is the future, shims are the bridge

**Native `/antevil/v1/*`** (envelope-first):

| Endpoint | What |
|---|---|
| `GET /antevil/v1/models` | Registered models with measured facts (ctx, thinking, estimate at default ctx, loaded?) |
| `GET /antevil/v1/models/<name>` | Full manifest |
| `GET /antevil/v1/node` | Version, budget, loaded GB, headroom, loaded models |
| `GET /antevil/v1/audit?limit=N` | Audit tail + chain verification status |
| `POST /antevil/v1/chat` | Envelope-first chat; NDJSON thinking/content/done events, or one message object |
| `POST /antevil/v1/tool` | Governed tool invocation (`model.load/unload/list/register`, `node.ps`), schema-bound header required |

Native errors are refusal-shaped: `{"error": {"type": "memory_refusal",
"message": …, "detail": {…numbers…}}}`.

**Migration shims** (zero changes for existing consumers):

- Ollama-compatible: `GET /api/tags`, `GET /api/ps`, `POST /api/chat`
  (NDJSON `message.thinking`/`message.content` streaming),
  `POST /api/generate`, `POST /api/show`, `GET /`.
- OpenAI-compatible: `GET /v1/models`, `POST /v1/chat/completions`
  (SSE `reasoning_content` deltas), `POST /v1/completions`,
  `POST /v1/embeddings` (embedding-registered models only).

## CLI

```
antevil serve [--bind 100.64.0.10] [--port 11434] [--budget-gb 16]
antevil register model.gguf [--name N] [--params-b 6.9] [--quant Q4_K_M]
                            [--native-ctx N] [--role runner]
                            [--thinking-measured]   # only after smoke test
antevil list          # local registry
antevil ps            # loaded models, from the running daemon
antevil audit verify  # walk the hash chain
```

Config (`~/.antevil/config.json`): `bind`/`binds`, `port`, `budget_gb`,
`models_dir`, `audit_log`, `llama_server_bin`, `idle_ttl_s`, `pinned`.

Layout: `~/.antevil/models/<name>.gguf` + `<name>.json` manifest,
`~/.antevil/audit.log`, `~/.antevil/config.json`.

## .hum: governed inference

antevil is a [.hum](https://github.com/og-kun/hum) host: manifests are
data, registered tools only, owner-approved writes, single-use audited
approvals, fail-closed, defensive only, identity outside self. Every
state-changing operation is a named, registered tool with a schema;
inference requests may carry a .hum envelope (who asked, which agent,
purpose, token/time/thinking budget) that the daemon enforces and
attributes in the audit log. No bare payloads, ever: every invocation
carries its schema-bound header, validated before execution.

## Status

**v0.2.0 — MVP + calibration + Windows.** Registry + manifests, load/unload/LRU-evict by memory,
memory guard with refusal, Ollama + OpenAI shims, native `/antevil/v1`
API + client, thinking passthrough streaming, private-bind refusal,
hash-chained audit, .hum tool-envelope basics, CLI.

Verified against a real `llama-server` and real GGUF models on Linux and
macOS (chat, streaming, think-refusal, over-budget refusal, audit verify).
After each real load the child's measured RSS is written back to the
manifest (`measured_load_gb`/`measured_ctx`, only ever raised), and future
estimates take max(weights+KV arithmetic, measured scaled to ctx) — a
small measured value never shrinks the guard.

**Windows:** supported in code — `llama-server.exe` resolution (bare name,
extensionless path, `.bat`/`.cmd` via `%COMSPEC%`), working-set RSS via
psapi (`GetProcessMemoryInfo`, ctypes stdlib; unreadable RSS leaves the
labelled weights+KV estimate in charge), no-console-window child spawn,
SIGINT/SIGTERM/SIGBREAK clean shutdown, `~/.antevil` layout under the user
profile. Verified by the test suite on `windows-latest` CI; not yet
smoke-tested against a real model on a Windows machine. Thinking-model
streaming is covered by tests against a stub; live verification with a
reasoning model is pending.

Roadmap: approval tokens for writes, daemon identity + signing,
multi-node routing (proxy to the node holding the model, envelope intact),
owner-approved tool/policy manifests required at startup, packaging.

Deliberately not building: registry hosting, GUI first,
training/quantization, MLX/safetensors runtime, public/multi-tenant
serving, fake data.

## Tests

```
python3 -m unittest discover -s tests -v
```

Memory-guard refusal + eviction + pinned blocker, manifest validation,
audit chain verify/tamper/truncation, bare-payload refusal, bind refusal,
Ollama/OpenAI shim translation and native API against a fake
`llama-server` stub (`tests/fake_llama_server.py`) — no real model needed.

## License

MIT — see [LICENSE](LICENSE). Copyright (c) 2026 Zachary Scott Nelson.
