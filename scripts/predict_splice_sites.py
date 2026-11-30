#!/usr/bin/env python
"""Splice site prediction (per-nucleotide: non-site / acceptor / donor).

Runs structRFM's per-nucleotide classification head
(tasks/splice_site_prediction/model/structRFM/modeling_structRFM.py:
structRFMForNucleotideLevel), the same architecture fine-tuned in
tasks/splice_site_prediction/train.py / run_SPL.sh (--token_type single).

To build the input tensors exactly as the authors do (the model's 'single'
token-type branch multiplies hidden states by a weight_mask whose shape must
match the tokenizer's output, and this coupling is undocumented beyond the
training script), this reuses the authors' own SupervisedDataset /
DataCollatorForSupervisedDataset from train.py rather than re-deriving that
logic -- on a tiny one-row CSV built from the input sequence, with
placeholder (all "non-site") labels since we are not training. This is why
train.py stays a lazy repo import rather than being inlined.

Checkpoint note: this needs a FINE-TUNED splice-site head, which lives in the
upstream checkpoints.tar.gz Zenodo bundle (10.5281/zenodo.16754363, 2.2 GB,
not bundled with this install). Without --checkpoint, the classifier head is
randomly initialized: this only smoke-tests that the architecture and tensor
plumbing run end-to-end (the result JSON marks this with
"head_finetuned": false).

Environment: ./env (Python 3.10)
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.fasta_utils import read_fasta, to_rna  # noqa: E402
from lib.path_utils import resolve_allowed_path  # noqa: E402
from lib.structrfm_utils import (  # noqa: E402
    DEFAULT_BASE_CHECKPOINT,
    REPO_ROOT,
    check_installation,
    emit_result,
    resolve_device,
)

SPL_DIR = REPO_ROOT / "tasks" / "splice_site_prediction"
ID2LABEL = {0: "non-site", 1: "acceptor", 2: "donor"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="FASTA file with one or more RNA sequences")
    parser.add_argument("--base-checkpoint", default=str(DEFAULT_BASE_CHECKPOINT),
                        help="base pretrained structRFM backbone (also used as the tokenizer source)")
    parser.add_argument("--checkpoint", default=None,
                        help="fine-tuned splice-site head directory (HF-style, config.json + weights); "
                             "if omitted the head is randomly initialized (smoke test only)")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--result-json", default=None, help="also write the JSON summary to this path")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    check_installation()

    input_path = resolve_allowed_path(args.input, must_exist=True)
    device = resolve_device(args.gpu)
    os.environ["structRFM_checkpoint"] = os.path.abspath(args.base_checkpoint)

    sys.path.insert(0, str(SPL_DIR))
    import torch
    from transformers import AutoTokenizer
    import train as spl_train  # upstream training script, reused for dataset/collator construction
    from model.structRFM.configuration_structRFM import structRFMConfig
    from model.structRFM.modeling_structRFM import structRFMForNucleotideLevel

    started = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.base_checkpoint)

    head_finetuned = bool(args.checkpoint)
    if head_finetuned:
        model = structRFMForNucleotideLevel.from_pretrained(args.checkpoint, tokenizer=tokenizer)
    else:
        config = structRFMConfig(num_labels=3, token_type="single", problem_type="single_label_classification")
        model = structRFMForNucleotideLevel(config, tokenizer=tokenizer)
    model.to(device).eval()

    class DatasetArgs:
        token_type = "single"

    predictions = []
    for name, seq in read_fasta(input_path):
        seq = to_rna(seq)
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, "one_seq.csv")
            with open(csv_path, "w", newline="") as fp:
                writer = csv.writer(fp)
                writer.writerow(["sequence", "label"])
                writer.writerow([seq, "0" * len(seq)])  # placeholder labels, unused at inference

            dataset = spl_train.SupervisedDataset(
                data_path=csv_path, args=DatasetArgs(), tokenizer=tokenizer, kmer=-1, replace_T=False
            )
            collator = spl_train.DataCollatorForSupervisedDataset(tokenizer=tokenizer, args=DatasetArgs())
            batch = collator([dataset[0]])
            batch = {k: v.to(device) for k, v in batch.items() if k != "labels"}

            with torch.no_grad():
                logits = model(**batch).logits  # batch x seq_len x 3

        preds = logits[0].argmax(dim=-1).tolist()
        calls = [ID2LABEL[p] for p in preds]
        sites = [{"position": i + 1, "call": c} for i, c in enumerate(calls) if c != "non-site"]
        predictions.append({
            "name": name,
            "sequence": seq,
            "length": len(seq),
            "calls": calls,
            "predicted_sites": sites,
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
