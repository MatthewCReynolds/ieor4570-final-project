"""Write one finished run's model as a single weights file for the demo.

    uv run python -m demo.export_weights                  # r4-mla -> demo/weights/r4-mla.pt
    uv run python -m demo.export_weights --run r1-rope

A training checkpoint is ~1.4 GB because it carries the optimizer state. This keeps only what generation needs
(the weights, the model config, a few facts for the page): ~475 MB. Like every checkpoint here it holds only
tensors and plain containers, so it loads with weights_only=True.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch

from demo.server import HERE, RUNS_DIR, WEIGHTS_FORMAT, read_run, read_weights
from mgpt.checkpoint import assert_loadable
from mgpt.utils import human_bytes, sha256_file


def export(run: str, out: Path, *, runs_dir: Path = RUNS_DIR, allow_incomplete: bool = False) -> Path:
    state, cfg, meta = read_run(run, runs_dir)
    if not meta["final"] and not allow_incomplete:
        raise SystemExit(f"{run}: the newest checkpoint (step {meta['step']:,}) is not the finished run's last step. "
                         "Refusing to export a mid-run model as the final one; pass --allow-incomplete to do it anyway.")
    blob = {"format": WEIGHTS_FORMAT, "model": state, "config": cfg, "meta": meta}
    assert_loadable(blob)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".tmp")
    try:
        with open(tmp, "wb") as f:
            torch.save(blob, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)

    # Read it back the way the server will, and compare every tensor with what came out of the checkpoint.
    back, back_cfg, back_meta = read_weights(out)
    assert back_cfg == cfg and back_meta == meta, "config or facts changed on the way to disk"
    assert back.keys() == state.keys(), "the set of tensors changed on the way to disk"
    for name, tensor in state.items():
        assert torch.equal(back[name], tensor), f"{name} changed on the way to disk"
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", default="r4-mla")
    p.add_argument("--out", default=None, help="default: demo/weights/<run>.pt")
    p.add_argument("--allow-incomplete", action="store_true", help="export even if the run did not finish")
    args = p.parse_args(argv)
    out = export(args.run, Path(args.out) if args.out else HERE / "weights" / f"{args.run}.pt",
                 allow_incomplete=args.allow_incomplete)
    print(f"wrote   {out}  ({human_bytes(out.stat().st_size)})")
    print(f"sha256  {sha256_file(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
