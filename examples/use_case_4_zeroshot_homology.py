"""
UC-004: Zero-shot RNA homology classification

Classifies a query RNA sequence into one of several reference families by nearest-
neighbor cosine similarity of pretrained structRFM embeddings -- no fine-tuning,
no labeled training set. This mirrors the embedding + cosine-similarity comparison
used in `tasks/zeroshot/demo_task2_rfam.py` / `demo_task3_archiveII.py` (there run
at benchmark scale against the Rfam/ArchiveII zero-shot datasets from
https://zenodo.org/records/14430869; here simplified to a small, user-supplied
reference set so it runs standalone without that ~GB-scale download).

Pipeline: extract_raw_feature (last-layer hidden states) -> fftCal (fixed-length
FFT pooling, from tasks/zeroshot/extract_embs/tools.py) -> cosine similarity
against every reference sequence -> predicted family = best match.

Environment: ./env (Python 3.10)
Checkpoint:  weights/structRFM_checkpoint (base pretrained model)

Reference set: examples/data/homology_reference.fasta (headers "family|id")

Example:
    env/bin/python examples/use_case_4_zeroshot_homology.py \\
        --query_fasta examples/data/sample.fasta \\
        --reference_fasta examples/data/homology_reference.fasta \\
        --checkpoint_path weights/structRFM_checkpoint
"""
import os
import sys
import argparse

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'repo', 'structRFM')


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
    parser.add_argument('--query_fasta', default='examples/data/sample.fasta')
    parser.add_argument('--reference_fasta', default='examples/data/homology_reference.fasta', help='FASTA with headers "family|id", one or more sequences per family')
    parser.add_argument('--checkpoint_path', default='weights/structRFM_checkpoint')
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    if args.gpu != 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    sys.path.insert(0, os.path.join(REPO_ROOT, 'tasks', 'zeroshot', 'extract_embs'))

    import numpy as np
    from structRFM.infer import structRFM_infer
    from tools import fftCal, cosine_similarity

    model = structRFM_infer(from_pretrained=args.checkpoint_path, max_length=514)

    def embed(seq):
        seq = seq.upper().replace('T', 'U')
        feat = model.extract_raw_feature(seq, return_all=False, output_attentions=False)  # (L+2) x dim
        return fftCal(feat.detach().cpu().numpy())  # 1 x outdim, fixed-length regardless of L

    ref_families, ref_embs = [], []
    for header, seq in read_fasta(args.reference_fasta):
        family = header.split('|')[0]
        ref_families.append(family)
        ref_embs.append(embed(seq))
    ref_embs = np.concatenate(ref_embs, axis=0)  # n_ref x outdim

    for name, seq in read_fasta(args.query_fasta):
        q_emb = embed(seq)  # 1 x outdim
        sims = cosine_similarity(np.repeat(q_emb, len(ref_families), axis=0), ref_embs)  # n_ref
        order = np.argsort(sims)[::-1]
        best = order[0]
        print(f'>{name}')
        print(f'  predicted family: {ref_families[best]}  (cosine similarity={sims[best]:.4f})')
        print('  top matches:', ', '.join(f'{ref_families[i]}={sims[i]:.3f}' for i in order[:3]))


if __name__ == '__main__':
    main()
