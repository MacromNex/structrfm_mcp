"""
UC-003: Zero-shot RNA secondary structure prediction

Derives a base-pairing (secondary structure) prediction directly from the raw
self-attention maps of the *pretrained* structRFM model -- no task-specific
fine-tuning or labeled data required. This follows the zero-shot evaluation
in `tasks/zeroshot/demo_task1.py`, simplified to run on arbitrary user-supplied
sequences instead of the benchmark pickle files used in the paper.

Pipeline: extract per-layer/head attention maps -> average heads of a chosen
layer -> symmetrize + APC (average product correction) + sigmoid -> threshold
-> greedy maximum-weight matching (single pairing per base) -> dot-bracket (dbn).

Environment: ./env (Python 3.10)
Checkpoint:  weights/structRFM_checkpoint (base pretrained model)

Example:
    env/bin/python examples/use_case_3_zeroshot_ssp.py \\
        --input_fasta examples/data/sample.fasta \\
        --checkpoint_path weights/structRFM_checkpoint \\
        --layer -1 --threshold 0.5 \\
        --output_dir examples/outputs/zeroshot_ssp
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
    parser.add_argument('--input_fasta', default='examples/data/sample.fasta')
    parser.add_argument('--checkpoint_path', default='weights/structRFM_checkpoint')
    parser.add_argument('--layer', type=int, default=-1, help='Attention layer index to use (0-11, or -1 for the last layer), averaged over all 12 heads')
    parser.add_argument('--threshold', type=float, default=0.5, help='Contact-probability threshold in [0, 1]')
    parser.add_argument('--output_dir', default='examples/outputs/zeroshot_ssp')
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    if args.gpu != 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    sys.path.insert(0, os.path.join(REPO_ROOT, 'tasks', 'zeroshot'))

    import torch
    from structRFM.infer import structRFM_infer
    from task1_ss.evaluate_heatmap import attnmap_to_cont, mat2connects, connects2dbn, write_SS

    model = structRFM_infer(from_pretrained=args.checkpoint_path, max_length=514)
    os.makedirs(args.output_dir, exist_ok=True)

    for name, seq in read_fasta(args.input_fasta):
        seq = seq.upper().replace('T', 'U')
        # attentions: tuple(layer=12), each batch x head(=12) x (L+2) x (L+2); strip [CLS]/[SEP]
        _, attentions = model.extract_raw_feature(seq, return_all=True, output_attentions=True)
        attentions = tuple(atten[:, :, 1:-1, 1:-1] for atten in attentions)
        layer_atten = attentions[args.layer][0]  # head x L x L
        pred_matrix = layer_atten.mean(dim=0)    # average over heads -> L x L

        contacts = attnmap_to_cont(pred_matrix)  # symmetrize + APC + sigmoid
        contacts = contacts.clone()
        contacts[contacts < args.threshold] = 0

        connects = mat2connects(contacts.detach().cpu().numpy())
        dbn = connects2dbn(connects)

        print(f'>{name}\n{seq}\n{dbn}')
        out_path = os.path.join(args.output_dir, f'{name}.dbn')
        write_SS(out_path, seq, connects)
        print(f'  saved -> {out_path}')


if __name__ == '__main__':
    main()
