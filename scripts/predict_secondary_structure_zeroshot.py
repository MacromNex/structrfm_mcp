#!/usr/bin/env python
"""Zero-shot RNA secondary structure prediction from raw attention maps.

Derives a base-pairing prediction directly from the self-attention maps of
the *pretrained* structRFM model -- no task-specific fine-tuning required.
Follows the zero-shot evaluation in tasks/zeroshot/demo_task1.py, simplified
to run on arbitrary user-supplied sequences.

Pipeline: extract per-layer/head attention maps -> average heads of a chosen
layer -> symmetrize + APC (average product correction) + sigmoid -> threshold
-> greedy maximum-weight matching (single pairing per base) -> dot-bracket.

Environment: ./env (Python 3.10)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.fasta_utils import read_fasta, to_rna  # noqa: E402
from lib.path_utils import resolve_allowed_directory, resolve_allowed_path  # noqa: E402
from lib.structrfm_utils import (  # noqa: E402
    DEFAULT_BASE_CHECKPOINT,
    check_installation,
    emit_result,
    resolve_device,
)
from lib.zeroshot_ss import attnmap_to_cont, connects2dbn, mat2connects, write_dbn  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="FASTA file with one or more RNA sequences")
    parser.add_argument("--output", required=True, help="directory to save the predicted .dbn files")
    parser.add_argument("--checkpoint", default=str(DEFAULT_BASE_CHECKPOINT),
                        help="base pretrained structRFM checkpoint directory")
    parser.add_argument("--layer", type=int, default=-1,
                        help="attention layer index to use (0-11, or -1 for the last layer), averaged over all 12 heads")
    parser.add_argument("--threshold", type=float, default=0.5, help="contact-probability threshold in [0, 1]")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--result-json", default=None, help="also write the JSON summary to this path")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    check_installation()

    input_path = resolve_allowed_path(args.input, must_exist=True)
    out_dir = resolve_allowed_directory(args.output, create=True)
    device = resolve_device(args.gpu)

    from structRFM.infer import structRFM_infer

    started = time.time()
    model = structRFM_infer(from_pretrained=args.checkpoint, max_length=514, device=device)

    sequences = []
    for name, seq in read_fasta(input_path):
        seq = to_rna(seq)
        # attentions: tuple(layer=12), each batch x head(=12) x (L+2) x (L+2); strip [CLS]/[SEP]
        _, attentions = model.extract_raw_feature(seq, return_all=True, output_attentions=True)
        attentions = tuple(atten[:, :, 1:-1, 1:-1] for atten in attentions)
        layer_atten = attentions[args.layer][0]  # head x L x L
        pred_matrix = layer_atten.mean(dim=0)    # average over heads -> L x L

        contacts = attnmap_to_cont(pred_matrix).clone()
        contacts[contacts < args.threshold] = 0

        connects = mat2connects(contacts.detach().cpu().numpy())
        dbn = connects2dbn(connects)

        out_path = out_dir / f"{name}.dbn"
        write_dbn(str(out_path), seq, connects)
        sequences.append({
            "name": name,
            "sequence": seq,
            "length": len(seq),
            "dot_bracket": dbn,
            "output_file": str(out_path),
        })

    emit_result({
        "status": "success",
        "input_file": str(input_path),
        "output_dir": str(out_dir),
        "device": str(model.model.device),
        "layer": args.layer,
        "threshold": args.threshold,
        "n_sequences": len(sequences),
        "sequences": sequences,
        "processing_time": time.time() - started,
    }, args.result_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
