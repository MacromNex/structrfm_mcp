#!/usr/bin/env python
"""Zero-shot RNA homology classification by nearest-neighbor embedding similarity.

Classifies each query RNA sequence into one of several reference families by
cosine similarity of pretrained structRFM embeddings -- no fine-tuning, no
labeled training set. Mirrors the embedding + cosine-similarity comparison in
tasks/zeroshot/demo_task2_rfam.py / demo_task3_archiveII.py, simplified to a
small, user-supplied reference set (headers "family|id").

Pipeline: extract_raw_feature (last-layer hidden states) -> fft_cal
(fixed-length FFT pooling) -> cosine similarity against every reference
sequence -> predicted family = best match.

Environment: ./env (Python 3.10)
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lib.fasta_utils import read_fasta, to_rna  # noqa: E402
from lib.homology_utils import cosine_similarity, fft_cal  # noqa: E402
from lib.path_utils import resolve_allowed_path  # noqa: E402
from lib.structrfm_utils import (  # noqa: E402
    DEFAULT_BASE_CHECKPOINT,
    check_installation,
    emit_result,
    resolve_device,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", required=True, help="FASTA file with one or more query RNA sequences")
    parser.add_argument("--reference", required=True,
                        help='FASTA with headers "family|id", one or more sequences per family')
    parser.add_argument("--checkpoint", default=str(DEFAULT_BASE_CHECKPOINT),
                        help="base pretrained structRFM checkpoint directory")
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--result-json", default=None, help="also write the JSON summary to this path")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    check_installation()

    query_path = resolve_allowed_path(args.query, must_exist=True)
    reference_path = resolve_allowed_path(args.reference, must_exist=True)
    device = resolve_device(args.gpu)

    import numpy as np
    from structRFM.infer import structRFM_infer

    started = time.time()
    model = structRFM_infer(from_pretrained=args.checkpoint, max_length=514, device=device)

    def embed(seq: str) -> np.ndarray:
        seq = to_rna(seq)
        feat = model.extract_raw_feature(seq, return_all=False, output_attentions=False)  # (L+2) x dim
        return fft_cal(feat.detach().cpu().numpy())  # 1 x outdim, fixed-length regardless of L

    ref_families, ref_embs = [], []
    for header, seq in read_fasta(reference_path):
        ref_families.append(header.split("|")[0])
        ref_embs.append(embed(seq))
    ref_embs = np.concatenate(ref_embs, axis=0)  # n_ref x outdim

    queries = []
    for name, seq in read_fasta(query_path):
        q_emb = embed(seq)  # 1 x outdim
        sims = cosine_similarity(np.repeat(q_emb, len(ref_families), axis=0), ref_embs)  # n_ref
        order = np.argsort(sims)[::-1]
        best = int(order[0])
        queries.append({
            "name": name,
            "length": len(to_rna(seq)),
            "predicted_family": ref_families[best],
            "similarity": float(sims[best]),
            "top_matches": [
                {"family": ref_families[i], "similarity": float(sims[i])} for i in order[:3]
            ],
        })

    emit_result({
        "status": "success",
        "query_file": str(query_path),
        "reference_file": str(reference_path),
        "device": str(model.model.device),
        "n_reference_sequences": len(ref_families),
        "n_queries": len(queries),
        "queries": queries,
        "processing_time": time.time() - started,
    }, args.result_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
