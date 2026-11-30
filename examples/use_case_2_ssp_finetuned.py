"""
UC-002: RNA secondary structure prediction with a fine-tuned structRFM checkpoint
         (bpseq / ct / dbn / csv output)

Thin wrapper around the upstream `scripts/structRFM_SSP.py`. structRFM's secondary
structure head (`tasks/seqcls_ssp/ss_pred.py`) imports a compiled folding extension
`interface.cpython-38-x86_64-linux-gnu.so` that was built for Python 3.8 and cannot
be imported from Python 3.10 (ABI mismatch) -- this is why this use case needs the
LEGACY environment, not ./env. A same-API cp310 rebuild (via the `mxfold2` PyPI
wheel) was tried first but its `interface` module has since diverged to a
class-based API (`ZukerMixedWrapper`, ...) instead of the expected
`interface.predict_mxfold(...)` function, so it is not a drop-in replacement.

Environment: ./env_py3.8 (Python 3.8, matches the shipped interface*.so)
Checkpoint:  weights/structRFM_SSP_bpRNA1m.pt (fine-tuned on bpRNA1m, ~350 MB,
             downloaded from the structRFM GitHub release)
             weights/structRFM_SSP_RNAStrAlign.pt is also available (fine-tuned on
             RNAStrAlign); pass it via --checkpoint_path to use it instead.

Example:
    env_py3.8/bin/python examples/use_case_2_ssp_finetuned.py \\
        --input_fasta examples/data/sample.fasta \\
        --checkpoint_path weights/structRFM_SSP_bpRNA1m.pt \\
        --output_format dbn \\
        --output_dir examples/outputs/ssp_finetuned
"""
import os
import sys
import argparse

REPO_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'repo', 'structRFM')
SSP_DIR = os.path.join(REPO_ROOT, 'tasks', 'seqcls_ssp')


def get_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--input_fasta', default='examples/data/sample.fasta')
    parser.add_argument('--checkpoint_path', default='weights/structRFM_SSP_bpRNA1m.pt')
    parser.add_argument('--output_dir', default='examples/outputs/ssp_finetuned')
    parser.add_argument('--output_format', default='dbn', choices=['bpseq', 'ct', 'dbn', 'csv'])
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()
    return args


def main():
    args = get_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    # the compiled `interface` extension lives alongside ss_pred.py and is
    # resolved via sys.path, exactly like the upstream scripts/structRFM_SSP.py
    sys.path.append(SSP_DIR)
    sys.path.insert(0, os.path.join(REPO_ROOT, 'scripts'))
    import structRFM_SSP as ssp  # upstream script, reused as a module

    model, tokenizer, pretrained_model = ssp.prepare_model(os.path.abspath(args.checkpoint_path))
    pred_results = ssp.predict_SS(model, tokenizer, pretrained_model, os.path.abspath(args.input_fasta))
    save_name = os.path.splitext(os.path.basename(args.input_fasta))[0]
    ssp.save_pred_results(pred_results, save_dir=args.output_dir, save_name=save_name, out_type=args.output_format)


if __name__ == '__main__':
    main()
