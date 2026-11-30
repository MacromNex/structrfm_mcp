"""
UC-001: RNA sequence feature extraction (CLS, per-nucleotide, pairwise attention-map features)

Uses the pretrained structRFM checkpoint to extract three kinds of features for each
input RNA sequence:
  - cls_feat:  1 x dim          sequence-level (classification) embedding
  - seq_feat:  L x dim          per-nucleotide embeddings
  - mat_feat:  L x L            pairwise feature matrix (seq_feat @ seq_feat^T)
  - attn_feat: (layer*head) x L x L   raw attention maps from every layer/head

Environment: ./env (Python 3.10)
Checkpoint:  weights/structRFM_checkpoint (base pretrained model, ~320 MB,
             downloaded from the structRFM GitHub release)

Example:
    env/bin/python examples/use_case_1_feature_extraction.py \\
        --input_fasta examples/data/sample.fasta \\
        --checkpoint_path weights/structRFM_checkpoint \\
        --output_dir examples/outputs/feature_extraction
"""
import os
import argparse

import numpy as np


def read_fasta(path):
    name, seq = None, []
    with open(path) as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            if line.startswith('>'):
                if name is not None:
                    yield name, ''.join(seq)
                name, seq = line[1:], []
            else:
                seq.append(line)
    if name is not None:
        yield name, ''.join(seq)


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input_fasta', default='examples/data/sample.fasta', help='FASTA file with one or more RNA sequences')
    parser.add_argument('--checkpoint_path', default='weights/structRFM_checkpoint', help='Path to the base pretrained structRFM checkpoint directory')
    parser.add_argument('--output_dir', default='examples/outputs/feature_extraction', help='Directory to save the extracted .npz features')
    parser.add_argument('--gpu', default='0', help='CUDA device index, or "cpu"')
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    if args.gpu != 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    from structRFM.infer import structRFM_infer

    model_paras = dict(max_length=514, dim=768, layer=12, num_attention_heads=12)
    model = structRFM_infer(from_pretrained=args.checkpoint_path, **model_paras)

    os.makedirs(args.output_dir, exist_ok=True)
    for name, seq in read_fasta(args.input_fasta):
        seq = seq.upper().replace('T', 'U')
        print(f'>{name} (length {len(seq)})')
        feat_dic = model.extract_feature(seq)
        save_path = os.path.join(args.output_dir, f'{name}.npz')
        np.savez(
            save_path,
            seq=seq,
            cls_feat=feat_dic['cls_feat'].cpu().numpy(),
            seq_feat=feat_dic['seq_feat'].cpu().numpy(),
            mat_feat=feat_dic['mat_feat'].cpu().numpy(),
            attn_feat=feat_dic['attn_feat'].cpu().numpy(),
            last_mean_attn_feat=feat_dic['last_mean_attn_feat'].cpu().numpy(),
        )
        for k in ['cls_feat', 'seq_feat', 'mat_feat', 'attn_feat', 'last_mean_attn_feat']:
            print(f'  {k}: {tuple(feat_dic[k].shape)}')
        print(f'  saved -> {save_path}')


if __name__ == '__main__':
    main()
