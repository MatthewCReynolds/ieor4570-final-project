"""The web demo: prompt building, streamed sampling, the HTTP surface and the weights export.

Everything here is offline and fast. A byte-level tokenizer stands in for GPT-2's, and where the exact text
matters a scripted model stands in for GPT (it always "predicts" the next byte of a fixed script).
"""

from __future__ import annotations

import dataclasses
import http.client
import json
import threading
import types

import pytest
import torch

from demo import export_weights, server
from mgpt.checkpoint import save_checkpoint
from mgpt.config import ModelConfig
from mgpt.model import GPT

EOT = 256


class ByteEnc:
    """One token per UTF-8 byte, plus an end-of-text token."""

    eot_token = EOT

    def encode(self, text: str, disallowed_special=()) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class Scripted:
    """Stands in for GPT: puts all the probability on the next token of ``script``, then on end-of-text."""

    def __init__(self, script: str | list[int], block_size: int = 1024):
        self.tokens = list(script.encode("utf-8")) if isinstance(script, str) else list(script)
        self.calls = 0
        self.cfg = types.SimpleNamespace(block_size=block_size)

    def __call__(self, idx: torch.Tensor):
        nxt = self.tokens[self.calls] if self.calls < len(self.tokens) else EOT
        self.calls += 1
        logits = torch.full((1, idx.shape[1], EOT + 1), -1e9)
        logits[0, -1, nxt] = 0.0
        return logits, None, None


@pytest.fixture
def app(monkeypatch):
    """server.App with the byte tokenizer; a test sets App.model to what it needs."""
    monkeypatch.setattr(server.App, "enc", ByteEnc(), raising=False)
    monkeypatch.setattr(server.App, "device", torch.device("cpu"))
    monkeypatch.setattr(server.App, "info", {"run": "test-run", "step": 7})
    monkeypatch.setattr(server.App, "port", server.App.port)
    monkeypatch.setattr(server.App, "local_only", True)
    return server.App


def run_stream(script, monkeypatch, **kw):
    monkeypatch.setattr(server.App, "model", Scripted(script), raising=False)
    opts = dict(max_new_tokens=200, temperature=0.8, top_k=50, stop_at_newline=False)
    opts.update(kw)
    with torch.inference_mode():
        items = list(server.sample_stream([65], **opts))
    assert all(isinstance(i, str) for i in items[:-1]) and isinstance(items[-1], dict)
    return items[:-1], items[-1]


# --------------------------------------------------------------------------
# Sampling
# --------------------------------------------------------------------------


def test_ask_mode_trims_leading_space_and_stops_at_the_line_end(app, monkeypatch):
    pieces, summary = run_stream(" \n Plants need light.\nQ: What else?", monkeypatch, stop_at_newline=True)
    assert "".join(pieces) == "Plants need light."
    assert summary["reason"] == "stop"
    assert app.model.calls == len(" \n Plants need light.\n")  # it stopped sampling, not just showing


def test_continue_mode_keeps_whitespace_and_runs_to_end_of_text(app, monkeypatch):
    pieces, summary = run_stream(" the cell.\nIt divides.", monkeypatch)
    assert "".join(pieces) == " the cell.\nIt divides."
    assert summary == {"tokens": len(" the cell.\nIt divides."), "seconds": summary["seconds"], "reason": "end"}


def test_length_limit_cuts_and_says_so(app, monkeypatch):
    pieces, summary = run_stream("abcdefghij", monkeypatch, max_new_tokens=4)
    assert "".join(pieces) == "abcd"
    assert (summary["tokens"], summary["reason"]) == (4, "length")


def test_a_character_split_across_tokens_is_never_shown_half_written(app, monkeypatch):
    pieces, _ = run_stream("naïve café ☕ ok", monkeypatch)  # ï, é: two bytes each; ☕: three
    assert "".join(pieces) == "naïve café ☕ ok"
    assert not any("�" in p for p in pieces)


def test_only_the_last_block_size_tokens_reach_the_model(app, monkeypatch):
    seen = []

    class Narrow(Scripted):
        def __call__(self, idx):
            seen.append(idx.shape[1])
            return super().__call__(idx)

    monkeypatch.setattr(server.App, "model", Narrow("x" * 10, block_size=8), raising=False)
    with torch.inference_mode():
        list(server.sample_stream(list(range(6)), max_new_tokens=10, temperature=1.0, top_k=0, stop_at_newline=False))
    assert seen[0] == 6 and max(seen) == 8


# --------------------------------------------------------------------------
# Prompt building
# --------------------------------------------------------------------------


def test_ask_prompt_is_a_question_and_answer_transcript(app):
    ids, prompt, dropped = server.build_prompt("ask", [("What is 1+1?", "Two.")], "  And\n2+2? ", budget=500)
    assert prompt == "Q: What is 1+1?\nA: Two.\n\nQ: And 2+2?\nA:"
    assert ids == list(prompt.encode()) and dropped is False


def test_ask_prompt_forgets_the_oldest_turns_first_to_fit(app):
    turns = [(f"question {i}", f"answer {i}") for i in range(5)]
    whole = len(server.build_prompt("ask", turns, "now?", budget=10_000)[0])
    ids, prompt, dropped = server.build_prompt("ask", turns, "now?", budget=whole - 1)
    assert dropped is True and len(ids) <= whole - 1
    assert "question 0" not in prompt and "question 4" in prompt and prompt.endswith("Q: now?\nA:")


def test_turns_with_an_empty_answer_are_left_out(app):
    _, prompt, _ = server.build_prompt("ask", [("stopped early", "  ")], "next", budget=500)
    assert prompt == "Q: next\nA:"


def test_continue_prompt_is_the_text_itself_cropped_from_the_front(app):
    assert server.build_prompt("continue", [], "Once upon a time,", budget=500)[1:] == ("Once upon a time,", False)
    ids, prompt, cropped = server.build_prompt("continue", [], "abcdefgh", budget=3)
    assert (ids, prompt, cropped) == (list(b"fgh"), "fgh", True)


def test_the_prompt_always_keeps_at_least_half_the_window():
    assert server.prompt_budget(1024, 100) == 924  # the usual case: the whole reply fits after the prompt
    assert server.prompt_budget(1024, 400) == 624
    assert server.prompt_budget(32, 400) == 16  # a reply longer than the window must not empty the prompt
    assert server.prompt_budget(1, 400) == 1


def test_special_token_text_in_a_message_is_just_text(app):
    ids, _, _ = server.build_prompt("continue", [], "<|endoftext|>", budget=500)
    assert EOT not in ids


# --------------------------------------------------------------------------
# HTTP
# --------------------------------------------------------------------------


@pytest.fixture
def live(app):
    """The real server on a free local port, in a background thread. Yields its port."""
    httpd = server.make_server("127.0.0.1", 0)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield httpd.server_address[1]
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout=5)


def call(port, method, path, body=None, headers=None, host=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.putrequest(method, path, skip_host=host is not None)
    if host is not None:
        conn.putheader("Host", host)
    data = json.dumps(body).encode() if body is not None else b""
    for k, v in {"Content-Length": str(len(data)), **(headers or {})}.items():
        conn.putheader(k, v)
    conn.endheaders(data)
    res = conn.getresponse()
    raw = res.read()
    conn.close()
    return res, raw


def post_generate(port, **body):
    return call(port, "POST", "/api/generate", body, {"Content-Type": "application/json"})


def test_page_and_info_are_served(live, app):
    res, raw = call(live, "GET", "/")
    assert res.status == 200 and res.getheader("Content-Type").startswith("text/html")
    assert b"/api/generate" in raw
    res, raw = call(live, "GET", "/api/info")
    assert res.status == 200 and json.loads(raw) == {"run": "test-run", "step": 7, "local": True}
    assert call(live, "GET", "/nope")[0].status == 404


def test_generate_streams_prompt_text_and_summary(live, app, monkeypatch):
    monkeypatch.setattr(server.App, "model", Scripted(" Rome.\nQ: next"), raising=False)
    res, raw = post_generate(live, mode="ask", message="Capital of Italy?", history=[], max_new_tokens=50)
    assert res.status == 200 and res.getheader("Transfer-Encoding") == "chunked"
    events = [json.loads(line) for line in raw.decode().splitlines()]
    assert events[0] == {"prompt": "Q: Capital of Italy?\nA:", "prompt_tokens": 23, "cropped": False}
    assert "".join(e["text"] for e in events[1:-1]) == "Rome."
    assert events[-1]["done"] is True and events[-1]["reason"] == "stop"


def test_the_connection_survives_a_reply_and_serves_the_next_request(live, app, monkeypatch):
    monkeypatch.setattr(server.App, "model", Scripted("ok"), raising=False)
    conn = http.client.HTTPConnection("127.0.0.1", live, timeout=10)
    body = json.dumps({"mode": "continue", "message": "x"})
    conn.request("POST", "/api/generate", body, {"Content-Type": "application/json"})
    assert b'"done": true' in conn.getresponse().read()
    conn.request("GET", "/api/info")  # same socket: the chunked body must have been terminated properly
    assert conn.getresponse().status == 200
    conn.close()


@pytest.mark.parametrize(
    "body, headers, status",
    [
        ({"mode": "ask", "message": "   "}, {"Content-Type": "application/json"}, 400),
        ({"mode": "sing", "message": "hi"}, {"Content-Type": "application/json"}, 400),
        ({"mode": "ask"}, {"Content-Type": "application/json"}, 400),
        (["not", "an", "object"], {"Content-Type": "application/json"}, 400),
        ({"mode": "ask", "message": "hi"}, {"Content-Type": "text/plain"}, 415),
    ],
)
def test_bad_requests_are_refused_with_a_reason(live, app, monkeypatch, body, headers, status):
    monkeypatch.setattr(server.App, "model", Scripted("never used"), raising=False)
    res, raw = call(live, "POST", "/api/generate", body, headers)
    assert res.status == status and json.loads(raw)["error"]
    assert app.model.calls == 0


def test_limits_are_clamped_not_trusted(live, app, monkeypatch):
    monkeypatch.setattr(server.App, "model", Scripted("y" * 1000, block_size=1024), raising=False)
    _, raw = post_generate(live, mode="continue", message="x", max_new_tokens=10**9, temperature=-5, top_k=10**9)
    assert json.loads(raw.decode().splitlines()[-1])["tokens"] == 400


def test_a_busy_model_answers_503_instead_of_queueing_forever(live, app, monkeypatch):
    monkeypatch.setattr(server.App, "model", Scripted("never used"), raising=False)

    class Busy:
        def acquire(self, timeout=None):
            return False

    monkeypatch.setattr(server.App, "lock", Busy())
    res, raw = post_generate(live, mode="ask", message="hi")
    assert res.status == 503 and "busy" in json.loads(raw)["error"]


def test_on_a_laptop_other_host_names_are_refused(live, app):
    assert call(live, "GET", "/api/info", host="evil.example")[0].status == 403
    assert call(live, "POST", "/api/generate", {"mode": "ask", "message": "hi"},
                {"Content-Type": "application/json"}, host="evil.example")[0].status == 403
    assert call(live, "GET", "/api/info", host=f"localhost:{live}")[0].status == 200


def test_behind_a_public_address_any_host_name_is_served(live, app, monkeypatch):
    monkeypatch.setattr(server.App, "local_only", False)
    res, raw = call(live, "GET", "/api/info", host="mgpt-demo-abc123.a.run.app")
    assert res.status == 200 and json.loads(raw)["local"] is False


# --------------------------------------------------------------------------
# Export: checkpoint -> weights file -> the model the server runs
# --------------------------------------------------------------------------


def tiny_run(tmp_path, *, finished_at: int, checkpoint_at: int) -> tuple[GPT, ModelConfig]:
    cfg = ModelConfig(vocab_size=EOT + 1, block_size=32, n_layer=2, n_head=4, n_embd=32,
                      pos_encoding="rope", norm="rmsnorm", mlp="swiglu", attention="mla")
    model = GPT(cfg)
    run_dir = tmp_path / "runs" / "r4-mla"
    payload = {"step": checkpoint_at, "model": model.state_dict(), "run": {"model": dataclasses.asdict(cfg)},
               "optimizer": {"state": {0: {"exp_avg": torch.ones(3)}}}}
    save_checkpoint(run_dir / "checkpoints", checkpoint_at, payload)
    (run_dir / "result.json").write_text(json.dumps(
        {"status": "complete", "steps": finished_at, "val_loss": 3.25, "tokens_seen": 1000}))
    return model, cfg


def test_export_round_trip_is_bit_exact_and_the_server_can_run_it(tmp_path, app, monkeypatch):
    model, cfg = tiny_run(tmp_path, finished_at=40, checkpoint_at=40)
    out = export_weights.export("r4-mla", tmp_path / "w" / "r4-mla.pt", runs_dir=tmp_path / "runs")

    state, got_cfg, meta = server.read_weights(out)
    assert got_cfg == dataclasses.asdict(cfg)
    assert meta == {"run": "r4-mla", "step": 40, "val_loss": 3.25, "tokens_seen": 1000, "final": True}
    assert state.keys() == model.state_dict().keys()
    assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())
    assert "optimizer" not in torch.load(out, weights_only=True)

    served, info = server.build_model(state, got_cfg, meta, torch.device("cpu"))
    assert info["components"] == ["RoPE", "RMSNorm", "SwiGLU", "multi-head latent attention"]
    assert info["n_params"] == sum(p.numel() for p in model.parameters())
    x = torch.randint(0, EOT, (2, 16))
    with torch.inference_mode():
        assert torch.equal(served(x)[0], model.eval()(x)[0])
        monkeypatch.setattr(server.App, "model", served, raising=False)
        *_, summary = server.sample_stream([1, 2, 3], max_new_tokens=5, temperature=0.8, top_k=50,
                                           stop_at_newline=False)
    assert summary["tokens"] <= 5


def test_export_refuses_a_mid_run_checkpoint_unless_told(tmp_path):
    tiny_run(tmp_path, finished_at=40, checkpoint_at=30)
    with pytest.raises(SystemExit, match="not the finished run's last step"):
        export_weights.export("r4-mla", tmp_path / "w.pt", runs_dir=tmp_path / "runs")
    assert not (tmp_path / "w.pt").exists()
    out = export_weights.export("r4-mla", tmp_path / "w.pt", runs_dir=tmp_path / "runs", allow_incomplete=True)
    assert server.read_weights(out)[2]["final"] is False


def test_a_training_checkpoint_or_a_missing_file_is_not_mistaken_for_weights(tmp_path):
    tiny_run(tmp_path, finished_at=40, checkpoint_at=40)
    ckpt = next((tmp_path / "runs" / "r4-mla" / "checkpoints").glob("*.pt"))
    with pytest.raises(SystemExit, match="not a demo weights file"):
        server.read_weights(ckpt)
    with pytest.raises(SystemExit, match="weights file not found"):
        server.read_weights(tmp_path / "nope.pt")
    with pytest.raises(SystemExit, match="no readable checkpoint"):
        server.read_run("r9-missing", tmp_path / "runs")
