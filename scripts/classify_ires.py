#!/usr/bin/env python
"""IRES (Internal Ribosome Entry Site) identification (binary).

Binary classifier (positive / negative) built on structRFM's sequence-
classification head (structRFM.model.structRFM_for_cls), the same
architecture + head trained in tasks/seqcls_ssp/run_seq_cls.py --dataset IRES
(LABEL2ID["IRES"] = {"negative": 0, "positive": 1}).

Note: the upstream repo also ships a second, considerably heavier IRES
pipeline at tasks/IRES/ (IreseekNet.py), combining a graph neural network
(DGL), a vision-transformer branch (timm) and structRFM embeddings into an
ensemble. That pipeline needs extra dependencies (dgl, timm, torchvision) and
the original IRES graph/sequence dataset, so it is out of scope here; this
script reuses structRFM's own simpler classification head instead (same code
path and checkpoint-loading as classify_ncrna_family.py).

Checkpoint note: this needs a FINE-TUNED IRES classifier-head checkpoint.
Like the nRC head, it ships inside the upstream checkpoints.tar.gz Zenodo
bundle (10.5281/zenodo.16754363, 2.2 GB, not bundled with this install).
Without --checkpoint, the head is randomly initialized (smoke test only; the
result JSON marks this with "head_finetuned": false).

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

ID2LABEL = {0: "negative", 1: "positive"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="FASTA file with one or more RNA sequences")
    parser.add_argument("--base-checkpoint", default=str(DEFAULT_BASE_CHECKPOINT),
                        help="base pretrained structRFM backbone")
    parser.add_argument("--checkpoint", default=None,
                        help="fine-tuned IRES classifier-head state_dict (.pt/.pth); "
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
        len(ID2LABEL), args.base_checkpoint, args.checkpoint, device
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
            "probability_positive": float(probs[1]),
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
