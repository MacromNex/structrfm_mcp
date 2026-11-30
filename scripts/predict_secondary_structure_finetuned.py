#!/usr/bin/env python
"""Predict RNA secondary structure with a fine-tuned structRFM checkpoint.

Thin wrapper around the upstream repo/structRFM/scripts/structRFM_SSP.py.
structRFM's secondary structure head (tasks/seqcls_ssp/ss_pred.py) imports a
compiled folding extension (interface.cpython-38-x86_64-linux-gnu.so) built
for Python 3.8, which cannot be imported from Python 3.10 (ABI mismatch) --
this is why this script needs the legacy env, not ./env, and why the repo's
own prepare_model/predict_SS/save_pred_results are reused as-is rather than
reimplemented: the compiled extension cannot be inlined.

Environment: ./env_py3.8 (Python 3.8, matches the shipped interface*.so)
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.path_utils import resolve_allowed_directory, resolve_allowed_path  # noqa: E402
from lib.structrfm_utils import (  # noqa: E402
    DEFAULT_SSP_CHECKPOINT,
    REPO_ROOT,
    check_installation,
    emit_result,
    resolve_device,
)
from lib.zeroshot_ss import connects2dbn  # noqa: E402

SSP_DIR = REPO_ROOT / "tasks" / "seqcls_ssp"
SCRIPTS_DIR = REPO_ROOT / "scripts"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="FASTA file with one or more RNA sequences")
    parser.add_argument("--output", required=True, help="directory to save the predicted structures")
    parser.add_argument("--checkpoint", default=str(DEFAULT_SSP_CHECKPOINT),
                        help="fine-tuned SSP checkpoint (e.g. structRFM_SSP_bpRNA1m.pt / _RNAStrAlign.pt)")
    parser.add_argument("--format", default="dbn", choices=["bpseq", "ct", "dbn", "csv"])
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--result-json", default=None, help="also write the JSON summary to this path")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    check_installation(require_base_checkpoint=False)
    if not Path(args.checkpoint).is_file():
        raise FileNotFoundError(f"SSP checkpoint not found: {args.checkpoint}")

    input_path = resolve_allowed_path(args.input, must_exist=True)
    out_dir = resolve_allowed_directory(args.output, create=True)
    # route through resolve_device so an unusable --gpu fails here rather than
    # leaving torch.cuda unavailable and the model silently running on CPU
    device = resolve_device(args.gpu)

    # the compiled `interface` extension lives alongside ss_pred.py and is
    # resolved via sys.path, exactly like the upstream scripts/structRFM_SSP.py
    sys.path.append(str(SSP_DIR))
    sys.path.insert(0, str(SCRIPTS_DIR))
    import structRFM_SSP as ssp  # upstream script, reused as a module

    started = time.time()
    model, tokenizer, pretrained_model = ssp.prepare_model(os.path.abspath(args.checkpoint))
    pred_results = ssp.predict_SS(model, tokenizer, pretrained_model, str(input_path))
    save_name = input_path.stem
    ssp.save_pred_results(pred_results, save_dir=str(out_dir), save_name=save_name, out_type=args.format)

    sequences = []
    for res in pred_results:
        out_file = (
            str(out_dir / f"{save_name}.csv") if args.format == "csv"
            else str(out_dir / f"{res['seq_name']}.{args.format}")
        )
        sequences.append({
            "name": res["seq_name"],
            "sequence": res["seq"],
            "length": len(res["seq"]),
            "dot_bracket": connects2dbn(res["connects"]),
            "output_file": out_file,
        })

    emit_result({
        "status": "success",
        "input_file": str(input_path),
        "output_dir": str(out_dir),
        "checkpoint": os.path.abspath(args.checkpoint),
        "format": args.format,
        "device": device,
        "n_sequences": len(sequences),
        "sequences": sequences,
        "processing_time": time.time() - started,
    }, args.result_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
