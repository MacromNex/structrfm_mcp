"""
UC-005: ncRNA family classification

Classifies an RNA sequence into one of the 13 non-coding RNA classes of the nRC
benchmark (5S_rRNA, 5_8S_rRNA, tRNA, ribozyme, CD-box, Intron_gpI, Intron_gpII,
riboswitch, IRES, HACA-box, scaRNA, leader, miRNA), using structRFM's
sequence-classification head (`structRFM.model.structRFM_for_cls`, same
architecture trained in `tasks/seqcls_ssp/run_seq_cls.py --dataset nRC`).

Checkpoint note: this needs a FINE-TUNED classifier-head checkpoint, which is
not part of the small GitHub-release assets (those only carry the base
pretrained model and the SSP heads). The fine-tuned nRC head ships inside the
upstream `checkpoints.tar.gz` bundle on Zenodo (10.5281/zenodo.16754363, 2.2 GB,
bundles checkpoints for every downstream task together) -- it was not
downloaded here. Without --checkpoint_path this script still builds the exact
model architecture and loads the pretrained backbone, but the classification
head is randomly initialized, so predictions are not meaningful; it only
verifies the pipeline runs end-to-end (useful as a smoke test).

Environment: ./env (Python 3.10)
Checkpoint:  weights/structRFM_checkpoint (base pretrained backbone, used always)
             --checkpoint_path <fine-tuned nRC head state_dict> (optional; see above)

Example:
    env/bin/python examples/use_case_5_ncrna_classification.py \\
        --input_fasta examples/data/sample.fasta \\
        --base_checkpoint weights/structRFM_checkpoint
"""
import os
import argparse

LABEL2ID = {
    "5S_rRNA": 0, "5_8S_rRNA": 1, "tRNA": 2, "ribozyme": 3, "CD-box": 4,
    "Intron_gpI": 5, "Intron_gpII": 6, "riboswitch": 7, "IRES": 8,
    "HACA-box": 9, "scaRNA": 10, "leader": 11, "miRNA": 12,
}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}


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
    parser.add_argument('--base_checkpoint', default='weights/structRFM_checkpoint', help='Base pretrained structRFM backbone')
    parser.add_argument('--checkpoint_path', default=None, help='Fine-tuned nRC classifier-head state_dict (.pt/.pth); if omitted the head is randomly initialized (smoke test only)')
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    device = f'cuda:{args.gpu}' if args.gpu != 'cpu' else 'cpu'

    import torch
    from transformers import AutoTokenizer
    from structRFM.model import structRFM_for_cls, get_model_scale

    model_paras = get_model_scale('base')
    model = structRFM_for_cls(num_class=len(LABEL2ID), from_pretrained=args.base_checkpoint, **model_paras)
    if args.checkpoint_path:
        state = torch.load(args.checkpoint_path, map_location='cpu')
        model.load_state_dict(state.get('model', state))
        print(f'Loaded fine-tuned nRC head from {args.checkpoint_path}')
    else:
        print('[Warning] No --checkpoint_path given: classifier head is randomly initialized, predictions are not meaningful (smoke test only).')
    model.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(args.base_checkpoint)

    for name, seq in read_fasta(args.input_fasta):
        seq = seq.upper().replace('T', 'U')
        inputs = tokenizer(seq, return_tensors='pt', truncation=True, max_length=514)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = model(**inputs)
        probs = torch.softmax(logits, dim=-1)[0]
        pred_id = int(probs.argmax())
        print(f'>{name}: predicted class = {ID2LABEL[pred_id]} (p={probs[pred_id]:.3f})')


if __name__ == '__main__':
    main()
