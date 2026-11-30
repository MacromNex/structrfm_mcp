"""
UC-007: IRES (Internal Ribosome Entry Site) identification

Binary classifier (positive / negative) built on structRFM's sequence-
classification head (`structRFM.model.structRFM_for_cls`), the same
architecture + head trained in `tasks/seqcls_ssp/run_seq_cls.py --dataset IRES`
(LABEL2ID["IRES"] = {"negative": 0, "positive": 1}).

Note: the upstream repo also ships a second, considerably heavier IRES pipeline
at `tasks/IRES/` (`IreseekNet.py`), which combines a graph neural network (DGL),
a vision-transformer branch (timm) and structRFM embeddings into an ensemble
(`ensemble_auc_pth.py`). That pipeline needs extra dependencies (dgl, timm,
torchvision) and the original IRES graph/sequence dataset that are not set up
here; it was judged out of scope for a standalone example script. This script
instead uses structRFM's own simpler classification head, reusing exactly the
same code path and checkpoint-loading as UC-005 ncRNA classification.

Checkpoint note: this needs a FINE-TUNED IRES classifier-head checkpoint. Like
the nRC head in UC-005, it ships inside the upstream `checkpoints.tar.gz`
Zenodo bundle (10.5281/zenodo.16754363, 2.2 GB, not downloaded here). Without
--checkpoint_path, the head is randomly initialized (smoke test only).

Environment: ./env (Python 3.10)
Checkpoint:  weights/structRFM_checkpoint (base pretrained backbone, used always)
             --checkpoint_path <fine-tuned IRES head state_dict> (optional; see above)

Example:
    env/bin/python examples/use_case_7_ires_identification.py \\
        --input_fasta examples/data/sample.fasta \\
        --base_checkpoint weights/structRFM_checkpoint
"""
import os
import argparse

ID2LABEL = {0: 'negative', 1: 'positive'}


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
    parser.add_argument('--checkpoint_path', default=None, help='Fine-tuned IRES classifier-head state_dict (.pt/.pth); if omitted the head is randomly initialized (smoke test only)')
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
    model = structRFM_for_cls(num_class=len(ID2LABEL), from_pretrained=args.base_checkpoint, **model_paras)
    if args.checkpoint_path:
        state = torch.load(args.checkpoint_path, map_location='cpu')
        model.load_state_dict(state.get('model', state))
        print(f'Loaded fine-tuned IRES head from {args.checkpoint_path}')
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
        print(f'>{name}: predicted = {ID2LABEL[pred_id]} (p_positive={probs[1]:.3f})')


if __name__ == '__main__':
    main()
