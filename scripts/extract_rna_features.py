#!/usr/bin/env python
"""Extract structRFM sequence features for one or more RNA sequences.

For each input sequence, saves an .npz with:
  - cls_feat:  dim            sequence-level (classification) embedding
  - seq_feat:  L x dim        per-nucleotide embeddings
  - mat_feat:  L x L          pairwise feature matrix (seq_feat @ seq_feat^T)
  - attn_feat: (layer*head) x L x L   raw attention maps from every layer/head
  - last_mean_attn_feat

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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="FASTA file with one or more RNA sequences")
    parser.add_argument("--output", required=True, help="directory to save the extracted .npz features")
    parser.add_argument("--checkpoint", default=str(DEFAULT_BASE_CHECKPOINT),
                        help="base pretrained structRFM checkpoint directory")
    parser.add_argument("--gpu", default="0", help='CUDA device index, or "cpu"')
    parser.add_argument("--result-json", default=None, help="also write the JSON summary to this path")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    check_installation()

    input_path = resolve_allowed_path(args.input, must_exist=True)
    out_dir = resolve_allowed_directory(args.output, create=True)
    device = resolve_device(args.gpu)

    import numpy as np
    from structRFM.infer import structRFM_infer

    started = time.time()
    model_paras = dict(max_length=514, dim=768, layer=12, num_attention_heads=12)
    model = structRFM_infer(from_pretrained=args.checkpoint, device=device, **model_paras)

    sequences = []
    for name, seq in read_fasta(input_path):
        seq = to_rna(seq)
        feat_dic = model.extract_feature(seq)
        save_path = out_dir / f"{name}.npz"
        np.savez(
            save_path,
            seq=seq,
            cls_feat=feat_dic["cls_feat"].cpu().numpy(),
            seq_feat=feat_dic["seq_feat"].cpu().numpy(),
            mat_feat=feat_dic["mat_feat"].cpu().numpy(),
            attn_feat=feat_dic["attn_feat"].cpu().numpy(),
            last_mean_attn_feat=feat_dic["last_mean_attn_feat"].cpu().numpy(),
        )
        sequences.append({
            "name": name,
            "length": len(seq),
            "npz_file": str(save_path),
            "shapes": {k: list(feat_dic[k].shape) for k in
                       ["cls_feat", "seq_feat", "mat_feat", "attn_feat", "last_mean_attn_feat"]},
        })

    emit_result({
        "status": "success",
        "input_file": str(input_path),
        "output_dir": str(out_dir),
        "device": str(model.model.device),
        "n_sequences": len(sequences),
        "sequences": sequences,
        "processing_time": time.time() - started,
    }, args.result_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
