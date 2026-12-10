"""A web page for talking to one of the ladder's trained models.

On a laptop, from the repo root, straight from a fetched run folder in results/:

    uv run python -m demo.server                        # r4-mla on http://127.0.0.1:8765
    uv run python -m demo.server --run r1-rope

In a container or on a VM, from one exported weights file (demo/README.md says how to make and deploy it):

    python -m demo.server --weights demo/weights/r4-mla.pt --host 0.0.0.0

Standard-library HTTP only. Read-only on the run folders; never part of a run's identity.

These are base language models: they continue text. "Ask" mode writes the message as "Q: ...\\nA:" and lets the
model write the answer line; "Continue" mode feeds the text as it is.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from mgpt.config import ModelConfig
from mgpt.model import GPT

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE.parent / "results" / "experiments" / "ladder" / "runs"
WEIGHTS_FORMAT = "mgpt-demo-weights/1"
MAX_BODY_BYTES = 256_000
LOOPBACK = {"127.0.0.1", "localhost", "::1"}
PRETTY = {
    "rope": "RoPE", "learned": "learned positions",
    "rmsnorm": "RMSNorm", "layernorm": "LayerNorm",
    "swiglu": "SwiGLU", "gelu": "a GELU MLP", "moe": "a mixture of experts",
    "mla": "multi-head latent attention", "mha": "standard attention",
}

log = logging.getLogger("demo")


class App:
    """Everything the request handler needs. main() fills it in; tests set the pieces they use."""

    model: Any  # a GPT, or anything with .cfg.block_size that returns (logits, _, _)
    enc: Any  # encode(text, disallowed_special=()), decode(ids), eot_token
    device: torch.device = torch.device("cpu")
    port: int = 8765
    local_only: bool = True
    info: dict = {}
    lock = threading.Lock()  # one reply at a time: there is one model and no batching


# --------------------------------------------------------------------------
# Loading a model
# --------------------------------------------------------------------------


def read_run(run: str, runs_dir: Path = RUNS_DIR) -> tuple[dict, dict, dict]:
    """(state dict, model config, facts for the page) from a run folder's newest valid checkpoint."""
    from mgpt.checkpoint import load_latest_valid  # only this path needs the training-side loader

    run_dir = Path(runs_dir) / run
    payload, path = load_latest_valid(run_dir / "checkpoints", log=log)
    if payload is None:
        have = sorted(p.name for p in Path(runs_dir).glob("*") if (p / "checkpoints").is_dir())
        raise SystemExit(
            f"no readable checkpoint in {run_dir / 'checkpoints'}.\n"
            f"  Runs with checkpoints here: {', '.join(have) or 'none'}\n"
            "  Fetch them with cloud/fetch_results.sh --with-checkpoints, or serve an exported file with --weights."
        )
    try:
        result = json.loads((run_dir / "result.json").read_text())
    except (OSError, ValueError):
        result = {}
    step = int(payload["step"])
    meta = {
        "run": run,
        "step": step,
        "val_loss": result.get("val_loss"),
        "tokens_seen": result.get("tokens_seen"),
        # True only for the model the results table reports: the finished run's last step.
        "final": result.get("status") == "complete" and int(result.get("steps", -1)) == step,
    }
    return payload["model"], dict(payload["run"]["model"]), meta


def read_weights(path: Path) -> tuple[dict, dict, dict]:
    """(state dict, model config, facts for the page) from a file written by demo.export_weights."""
    path = Path(path)
    if not path.is_file():
        raise SystemExit(f"weights file not found: {path}\n  demo/README.md says how to make it or where to get it.")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(blob, dict) or blob.get("format") != WEIGHTS_FORMAT:
        raise SystemExit(f"{path} is not a demo weights file (expected format {WEIGHTS_FORMAT!r}). "
                         "A training checkpoint must go through demo.export_weights first.")
    return blob["model"], dict(blob["config"]), dict(blob["meta"])


def build_model(state: dict, cfg: dict, meta: dict, device: torch.device) -> tuple[GPT, dict]:
    model = GPT(ModelConfig(**cfg))
    model.load_state_dict(state, strict=True)
    info = {
        **meta,
        "device": str(device),
        "block_size": int(cfg["block_size"]),
        "n_params": sum(p.numel() for p in model.parameters()),
        "components": [PRETTY.get(str(cfg[k]), str(cfg[k])) for k in ("pos_encoding", "norm", "mlp", "attention")],
    }
    return model.to(device).eval(), info


# --------------------------------------------------------------------------
# Prompt and sampling
# --------------------------------------------------------------------------


def one_line(text: str) -> str:
    return " ".join(str(text).split())


def prompt_budget(block_size: int, max_new_tokens: int) -> int:
    """Tokens the prompt may use: room for the whole reply where possible, never less than half the window.

    (Past the window the sampler slides, so a short budget costs old context, not correctness.)
    """
    return max(block_size - max_new_tokens, block_size // 2, 1)


def build_prompt(mode: str, pairs: list[tuple[str, str]], message: str, budget: int) -> tuple[list[int], str, bool]:
    """(token ids, the exact text they spell, whether anything was dropped to fit ``budget`` tokens)."""
    enc = App.enc
    if mode == "continue":
        ids = enc.encode(message, disallowed_special=())
        cropped = len(ids) > budget
        ids = ids[-budget:]
        return ids, (enc.decode(ids) if cropped else message), cropped
    pairs = [(one_line(q), one_line(a)) for q, a in pairs if one_line(a)]
    question = one_line(message)
    dropped = False
    while True:
        prompt = "".join(f"Q: {q}\nA: {a}\n\n" for q, a in pairs) + f"Q: {question}\nA:"
        ids = enc.encode(prompt, disallowed_special=())
        if len(ids) <= budget or not pairs:
            break
        pairs.pop(0)  # forget the oldest turn first
        dropped = True
    if len(ids) > budget:
        ids = ids[-budget:]
        return ids, enc.decode(ids), True
    return ids, prompt, dropped


def sample_stream(ids: list[int], *, max_new_tokens: int, temperature: float, top_k: int,
                  stop_at_newline: bool) -> Iterator[str | dict]:
    """Yield pieces of text as they are sampled, then one summary dict.

    The sampling rule is GPT.generate's (temperature, top-k, no KV cache). The caller holds inference_mode.
    """
    model, enc, device = App.model, App.enc, App.device
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    new: list[int] = []
    shown = 0
    reason = "length"
    t0 = time.time()
    for _ in range(max_new_tokens):
        logits, _, _ = model(idx[:, -model.cfg.block_size:])
        logits = logits[:, -1, :].float() / max(temperature, 1e-6)
        if top_k:
            kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
            logits = logits.masked_fill(logits < kth, float("-inf"))
        nxt = torch.multinomial(F.softmax(logits, dim=-1).cpu(), num_samples=1)
        token = int(nxt)
        if token == enc.eot_token:
            reason = "end"
            break
        new.append(token)
        idx = torch.cat((idx, nxt.to(device)), dim=1)
        text = enc.decode(new)
        if text.endswith("�"):  # wait for the rest of a multi-byte character
            continue
        if stop_at_newline:
            text = text.lstrip()  # blank space before the answer is not the answer
            if "\n" in text:
                text, reason = text.split("\n", 1)[0], "stop"
        if len(text) > shown:
            yield text[shown:]
            shown = len(text)
        if reason == "stop":
            break
    yield {"tokens": len(new), "seconds": round(time.time() - t0, 3), "reason": reason}


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    server_version = "mgpt-demo"
    protocol_version = "HTTP/1.1"  # chunked streaming, which proxies (Cloud Run's included) pass through
    timeout = 75  # seconds an idle keep-alive connection may hold its thread

    def log_message(self, fmt: str, *args) -> None:  # quiet: one line per reply is logged below
        pass

    def _host_ok(self) -> bool:
        # On a laptop, a page on another site must not be able to reach this server through the browser.
        # Behind a public address the check has no meaning and the Host is the service's own name.
        if not App.local_only:
            return True
        return self.headers.get("Host", "") in {f"127.0.0.1:{App.port}", f"localhost:{App.port}"}

    def _send(self, code: int, body: bytes, content_type: str, *, close: bool = False) -> None:
        self.send_response(code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if close:  # the request body may be unread; do not reuse the connection
            self.send_header("Connection", "close")
            self.close_connection = True
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj: dict, *, close: bool = False) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json", close=close)

    def _chunk(self, obj: dict) -> None:
        data = json.dumps(obj).encode() + b"\n"
        self.wfile.write(b"%x\r\n%s\r\n" % (len(data), data))

    def do_GET(self) -> None:
        if not self._host_ok():
            return self._json(403, {"error": "unexpected Host header"})
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            return self._send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")
        if path == "/api/info":
            return self._json(200, {**App.info, "local": App.local_only})
        if path == "/favicon.ico":
            return self._send(204, b"", "image/x-icon")
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        if not self._host_ok():
            return self._json(403, {"error": "unexpected Host header"}, close=True)
        if self.path.split("?", 1)[0] != "/api/generate":
            return self._json(404, {"error": "not found"}, close=True)
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            return self._json(415, {"error": "send application/json"}, close=True)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            if not 0 < n <= MAX_BODY_BYTES:
                raise ValueError("the request is empty or too large")
            req = json.loads(self.rfile.read(n))
            mode = req.get("mode", "ask")
            if mode not in ("ask", "continue"):
                raise ValueError("mode must be 'ask' or 'continue'")
            message = req["message"]
            if not isinstance(message, str) or not message.strip():
                raise ValueError("the message is empty")
            pairs = [(str(t["q"]), str(t["a"])) for t in (req.get("history") or [])]
            temperature = min(max(float(req.get("temperature", 0.8)), 0.05), 2.0)
            max_new = min(max(int(req.get("max_new_tokens", 100)), 1), 400)
            top_k = min(max(int(req.get("top_k", 50)), 0), 1000)
        except (ValueError, TypeError, KeyError, AttributeError) as e:
            return self._json(400, {"error": f"bad request: {e}"}, close=True)

        ids, prompt, cropped = build_prompt(mode, pairs, message, prompt_budget(App.model.cfg.block_size, max_new))
        if not App.lock.acquire(timeout=15):
            return self._json(503, {"error": "The model is busy writing another reply. Try again in a moment."})
        try:
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
            self.send_header("Transfer-Encoding", "chunked")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.end_headers()
            self._chunk({"prompt": prompt, "prompt_tokens": len(ids), "cropped": cropped})
            with torch.inference_mode():
                for item in sample_stream(ids, max_new_tokens=max_new, temperature=temperature, top_k=top_k,
                                          stop_at_newline=(mode == "ask")):
                    if isinstance(item, str):
                        self._chunk({"text": item})
                    else:
                        self._chunk({"done": True, **item})
                        rate = item["tokens"] / max(item["seconds"], 1e-9)
                        log.info("%-8s %4d prompt tokens -> %3d new (%s), %.1f tok/s",
                                 mode, len(ids), item["tokens"], item["reason"], rate)
            self.wfile.write(b"0\r\n\r\n")
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
            log.info("%-8s stopped by the page", mode)
        except Exception as e:  # noqa: BLE001 - tell the page instead of dying silently
            log.exception("generation failed")
            self.close_connection = True
            try:
                self._chunk({"error": f"{type(e).__name__}: {e}"})
                self.wfile.write(b"0\r\n\r\n")
            except OSError:
                pass
        finally:
            App.lock.release()


def make_server(host: str, port: int) -> ThreadingHTTPServer:
    """Bind and return the server (port 0 picks a free one). App must already hold a model and a tokenizer."""
    httpd = ThreadingHTTPServer((host, port), Handler)
    httpd.daemon_threads = True
    App.port = httpd.server_address[1]
    App.local_only = host in LOOPBACK
    return httpd


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="r4-mla",
                   help="a run folder in results/: r0-baseline, r1-rope, r2-rmsnorm, r3-swiglu, r4-mla, x1-baseline-seed2")
    p.add_argument("--weights", default=os.environ.get("MGPT_WEIGHTS"),
                   help="an exported weights file; used instead of --run (default: $MGPT_WEIGHTS)")
    p.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to accept connections from outside this machine")
    p.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8765")), help="default: $PORT or 8765")
    p.add_argument("--device", default="auto", help="auto, mps, cpu, cuda")
    p.add_argument("--threads", type=int, default=int(os.environ.get("MGPT_THREADS", "0")),
                   help="CPU threads for torch; 0 leaves torch's default (default: $MGPT_THREADS or 0)")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")

    import tiktoken

    if args.threads > 0:
        torch.set_num_threads(args.threads)
    if args.device == "auto":
        name = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    else:
        name = args.device
    App.device = torch.device(name)
    App.enc = tiktoken.get_encoding("gpt2")
    state, cfg, meta = read_weights(Path(args.weights)) if args.weights else read_run(args.run)
    App.model, App.info = build_model(state, cfg, meta, App.device)
    del state  # the model holds its own copy now
    with torch.inference_mode():  # the first forward pass is slow; spend it here, not on the first visitor
        App.model(torch.zeros((1, 16), dtype=torch.long, device=App.device))

    httpd = make_server(args.host, args.port)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # what a container runtime sends to stop us
    where = f"http://127.0.0.1:{App.port}" if App.local_only else f"{args.host}:{App.port} (open to the network)"
    log.info("%s, step %s, on %s. Ready: %s   Ctrl-C stops it.", meta["run"], f"{meta['step']:,}", App.device, where)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
