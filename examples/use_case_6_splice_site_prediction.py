"""
UC-006: Splice site prediction (per-nucleotide: non-site / acceptor / donor)

Runs structRFM's per-nucleotide classification head
(`tasks/splice_site_prediction/model/structRFM/modeling_structRFM.py:
structRFMForNucleotideLevel`), the same architecture fine-tuned in
`tasks/splice_site_prediction/train.py` / `run_SPL.sh` (--token_type single).

To build the input tensors exactly as the authors do (the model's 'single'
token-type branch multiplies hidden states by a `weight_mask` whose shape must
match the tokenizer's output, and this coupling is undocumented beyond the
training script), this example imports and reuses the authors' own
`SupervisedDataset` / `DataCollatorForSupervisedDataset` from train.py rather
than re-deriving that logic -- on a tiny one-row CSV built from the input
sequence, with placeholder (all "non-site") labels since we are not training.

Checkpoint note: this needs a FINE-TUNED splice-site head, which lives in the
upstream `checkpoints.tar.gz` Zenodo bundle (10.5281/zenodo.16754363, 2.2 GB,
not downloaded here -- see reports/step3_use_cases.md). Without
--checkpoint_path, the classifier head is randomly initialized: this only
smoke-tests that the architecture and tensor plumbing run end-to-end.

Environment: ./env (Python 3.10)
Checkpoint:  weights/structRFM_checkpoint (base pretrained backbone, used always)
             --checkpoint_path <fine-tuned splice-site head dir> (optional; see above)

Example:
    env/bin/python examples/use_case_6_splice_site_prediction.py \\
        --input_fasta examples/data/sample.fasta \\
        --base_checkpoint weights/structRFM_checkpoint
"""
import os
import sys
import csv
import argparse
import tempfile

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'repo', 'structRFM')
SPL_DIR = os.path.join(REPO_ROOT, 'tasks', 'splice_site_prediction')
ID2LABEL = {0: 'non-site', 1: 'acceptor', 2: 'donor'}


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
    parser.add_argument('--base_checkpoint', default='weights/structRFM_checkpoint', help='Base pretrained structRFM backbone (also used as the tokenizer source)')
    parser.add_argument('--checkpoint_path', default=None, help='Fine-tuned splice-site head directory (HF-style, config.json + weights); if omitted the head is randomly initialized (smoke test only)')
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    device = f'cuda:{args.gpu}' if args.gpu != 'cpu' else 'cpu'
    os.environ['structRFM_checkpoint'] = os.path.abspath(args.base_checkpoint)

    sys.path.insert(0, SPL_DIR)
    import torch
    from transformers import AutoTokenizer
    import train as spl_train  # upstream training script, reused for dataset/collator construction
    from model.structRFM.modeling_structRFM import structRFMForNucleotideLevel
    from model.structRFM.configuration_structRFM import structRFMConfig

    tokenizer = AutoTokenizer.from_pretrained(args.base_checkpoint)

    if args.checkpoint_path:
        model = structRFMForNucleotideLevel.from_pretrained(args.checkpoint_path, tokenizer=tokenizer)
        print(f'Loaded fine-tuned splice-site head from {args.checkpoint_path}')
    else:
        config = structRFMConfig(num_labels=3, token_type='single', problem_type='single_label_classification')
        model = structRFMForNucleotideLevel(config, tokenizer=tokenizer)
        print('[Warning] No --checkpoint_path given: classifier head is randomly initialized, predictions are not meaningful (smoke test only).')
    model.to(device).eval()

    class Args:
        token_type = 'single'

    for name, seq in read_fasta(args.input_fasta):
        seq = seq.upper().replace('T', 'U')
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, 'one_seq.csv')
            with open(csv_path, 'w', newline='') as fp:
                writer = csv.writer(fp)
                writer.writerow(['sequence', 'label'])
                writer.writerow([seq, '0' * len(seq)])  # placeholder labels, unused at inference

            dataset = spl_train.SupervisedDataset(data_path=csv_path, args=Args(), tokenizer=tokenizer, kmer=-1, replace_T=False)
            collator = spl_train.DataCollatorForSupervisedDataset(tokenizer=tokenizer, args=Args())
            batch = collator([dataset[0]])
            batch = {k: v.to(device) for k, v in batch.items() if k != 'labels'}

            with torch.no_grad():
                logits = model(**batch).logits  # batch x seq_len x 3

            preds = logits[0].argmax(dim=-1).tolist()
            calls = [ID2LABEL[p] for p in preds]
            print(f'>{name}')
            print('  ' + seq)
            print('  ' + ' '.join(c[0].upper() if c != 'non-site' else '.' for c in calls))
            sites = [(i + 1, c) for i, c in enumerate(calls) if c != 'non-site']
            print(f'  predicted sites (1-indexed): {sites if sites else "none"}')


if __name__ == '__main__':
    main()
