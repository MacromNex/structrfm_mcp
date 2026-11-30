#!/usr/bin/env python
"""ncRNA family classification (13-way, nRC benchmark).

Classifies an RNA sequence into one of the 13 non-coding RNA classes of the
nRC benchmark, using structRFM's sequence-classification head
(structRFM.model.structRFM_for_cls), the same architecture trained in
tasks/seqcls_ssp/run_seq_cls.py --dataset nRC.

Checkpoint note: this needs a FINE-TUNED classifier-head checkpoint, which is
not part of the small GitHub-release assets (those only carry the base
pretrained model and the SSP heads). The fine-tuned nRC head ships inside the
upstream checkpoints.tar.gz bundle on Zenodo (10.5281/zenodo.16754363, 2.2 GB,
bundles checkpoints for every downstream task together) -- it is not bundled
with this install. Without --checkpoint, this still builds the exact model
architecture and loads the pretrained backbone, but the classification head is
randomly initialized, so predictions are not meaningful; it only verifies the
pipeline runs end-to-end (useful as a smoke test; the result JSON marks this
with "head_finetuned": false).

Environment: ./env (Python 3.10)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.fasta_utils import read_fasta, to_rna  # noqa: E402
from lib.path_utils import resolve_allowed_path  # noqa: E402
from lib.structrfm_utils import (  # noqa: E402
    DEFAULT_BASE_CHECKPOINT,
    check_installation,
    emit_result,
    load_classifier_head,
    resolve_device,
)

LABEL2ID = {
    "5S_rRNA": 0, "5_8S_rRNA": 1, "tRNA": 2, "ribozyme": 3, "CD-box": 4,
    "Intron_gpI": 5, "Intron_gpII": 6, "riboswitch": 7, "IRES": 8,
    "HACA-box": 9, "scaRNA": 10, "leader": 11, "miRNA": 12,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="FASTA file with one or more RNA sequences")
    parser.add_argument("--base-checkpoint", default=str(DEFAULT_BASE_CHECKPOINT),
                        help="base pretrained structRFM backbone")
    parser.add_argument("--checkpoint", default=None,
                        help="fine-tuned nRC classifier-head state_dict (.pt/.pth); "
                             "if omitted the head is randomly initialized (smoke test only)")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--result-json", default=None, help="also write the JSON summary to this path")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    check_installation()

    input_path = resolve_allowed_path(args.input, must_exist=True)
    device = resolve_device(args.gpu)

    from transformers import AutoTokenizer
    import torch

    started = time.time()
    model, head_finetuned = load_classifier_head(
        len(LABEL2ID), args.base_checkpoint, args.checkpoint, device
    )
    tokenizer = AutoTokenizer.from_pretrained(args.base_checkpoint)

    predictions = []
    for name, seq in read_fasta(input_path):
        seq = to_rna(seq)
        inputs = tokenizer(seq, return_tensors="pt", truncation=True, max_length=514)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs)
        probs = torch.softmax(logits, dim=-1)[0]
        pred_id = int(probs.argmax())
        predictions.append({
            "name": name,
            "length": len(seq),
            "predicted_class": ID2LABEL[pred_id],
            "probability": float(probs[pred_id]),
        })

    emit_result({
        "status": "success",
        "input_file": str(input_path),
        "device": device,
        "head_finetuned": head_finetuned,
        "n_sequences": len(predictions),
        "predictions": predictions,
        "processing_time": time.time() - started,
    }, args.result_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
