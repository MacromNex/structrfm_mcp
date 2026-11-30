# structRFM MCP Scripts

Clean, self-contained scripts extracted from `examples/` (Step 4, all 7 use
cases verified) for MCP tool wrapping (Step 6).

## Design Principles

1. **Minimal dependencies**: only essential packages imported; two small
   repo-task postprocessing functions are inlined instead of imported (see
   "Inlined vs. lazy-loaded" below).
2. **Self-contained CLI**: each script is a standalone `argparse` program
   that prints a JSON result to stdout (and optionally writes it to
   `--result-json` / `$STRUCTRFM_RESULT_PATH`), matching the convention used
   by the other MCPs in this repo (e.g. `trrosettarna2_mcp/scripts/`).
3. **Path-contained**: all file arguments are validated with
   `lib/path_utils.py` so a caller cannot read or write outside this MCP's
   install directory (widen with `$STRUCTRFM_ALLOWED_ROOTS`).
4. **MCP-ready**: no script takes no arguments or prompts; each is a single
   `subprocess`-able unit with a predictable JSON shape for Step 6 to wrap.

## Why scripts, not importable `run_*()` functions

Unlike some of the other MCPs in this repo, these scripts are invoked as
subprocesses rather than imported as library functions. This is a hard
requirement, not a style choice: `predict_secondary_structure_finetuned.py`
(UC-002) needs the **legacy `./env_py3.8` interpreter** (its folding
extension is a compiled `.so` built for Python 3.8's ABI), while every other
script needs `./env` (Python 3.10) — they cannot share one process. Step 6's
MCP server should shell out to `{env|env_py3.8}/bin/python scripts/<name>.py
...` and parse the JSON on stdout (or `--result-json`), exactly like
`trrosettarna2_mcp/src/server.py` already does for its own two-environment
script.

## Scripts

| Script | Use case | Environment | Repo-dependent |
|---|---|---|---|
| `extract_rna_features.py` | Sequence feature extraction (CLS / per-nucleotide / pairwise attention) | `../env` | No (installed `structRFM` package only) |
| `predict_secondary_structure_finetuned.py` | Fine-tuned secondary structure prediction (bpseq/ct/dbn/csv) | `../env_py3.8` | Yes — compiled folding extension, cannot be inlined |
| `predict_secondary_structure_zeroshot.py` | Zero-shot secondary structure prediction | `../env` | No (postprocessing inlined into `lib/zeroshot_ss.py`) |
| `classify_rna_homology.py` | Zero-shot RNA homology classification | `../env` | No (pooling inlined into `lib/homology_utils.py`) |
| `classify_ncrna_family.py` | ncRNA family classification (13-way, nRC) | `../env` | No (installed `structRFM` package only) |
| `predict_splice_sites.py` | Splice site prediction (per-nucleotide) | `../env` | Yes — undocumented dataset/collator coupling, cannot be inlined safely |
| `classify_ires.py` | IRES identification (binary) | `../env` | No (installed `structRFM` package only) |

All seven were re-verified in this step with
`examples/data/sample.fasta` (+ `homology_reference.fasta` for the homology
script); outputs are byte-identical to the Step 4 execution report.

## Inlined vs. lazy-loaded repo code

| Original repo dependency | Used by | Decision | Reason |
|---|---|---|---|
| `tasks/zeroshot/task1_ss/evaluate_heatmap.py` (`symmetrize`, `apc`, `attnmap_to_cont`, `mat2connects`, `greedy_max_weight_matching`, `connects2dbn`, `write_dbn`) | UC-003 | **Inlined** into `lib/zeroshot_ss.py` | All 7 functions total ~90 lines of pure `torch`/`numpy` math with no further repo deps — small enough to inline per the extraction guidelines, and removes the only repo-path dependency this script had. |
| `tasks/zeroshot/extract_embs/tools.py` (`fftCal`, `cosine_similarity`) | UC-004 | **Inlined** into `lib/homology_utils.py` | The two functions used are ~15 lines total, but the source module also imports `matplotlib`, `seaborn`, `pandas`, `scikit-learn` for unrelated plotting helpers. Inlining avoids adding those four heavy packages as dependencies of this MCP. |
| `scripts/structRFM_SSP.py` (`prepare_model`, `predict_SS`, `save_pred_results`) + compiled `interface*.so` | UC-002 | **Lazy repo import** (`sys.path` + `import structRFM_SSP`) | The folding head is a compiled Python-3.8 extension; there is nothing to "inline" — it must run in-process in the matching interpreter. |
| `tasks/splice_site_prediction/train.py` (`SupervisedDataset`, `DataCollatorForSupervisedDataset`) + `model/structRFM/modeling_structRFM.py` | UC-006 | **Lazy repo import** | The authors' own docstring and the Step 3/4 reports note an undocumented coupling between the tokenizer output shape and the model's internal `weight_mask`; re-deriving this was judged out of scope and risks a silent correctness bug. |
| `structRFM.infer.structRFM_infer`, `structRFM.model.structRFM_for_cls` | UC-001, 003, 004, 005, 007 | **Kept as package import** (not repo-path) | This is the pip-editable-installed `structRFM` library itself (`env/lib/python3.10/site-packages/__editable__.structrfm-0.0.9.pth`), not a loose repo script — it is the model, essential and already minimal. |

## Shared Library (`lib/`)

| Module | Contents |
|---|---|
| `fasta_utils.py` | `read_fasta`, `to_rna` — deduplicates the identical FASTA reader that was copy-pasted into all 7 original use-case scripts. |
| `path_utils.py` | `resolve_allowed_path`, `resolve_allowed_directory` — containment checks so scripts can't read/write outside the MCP install dir. Python-3.8-compatible (backports `Path.is_relative_to`, needed by `env_py3.8`). |
| `structrfm_utils.py` | `MCP_ROOT`/`REPO_ROOT`/checkpoint path constants, `check_installation`, `resolve_device`, `emit_result`, `load_classifier_head` (shared by the nRC and IRES classifiers). |
| `zeroshot_ss.py` | Inlined attention-map -> secondary-structure postprocessing (see table above). |
| `homology_utils.py` | Inlined FFT pooling + cosine similarity (see table above). |

## Usage

```bash
# Activate environment (prefer mamba over conda)
mamba activate ./env  # or: conda activate ./env

env/bin/python scripts/extract_rna_features.py \
    --input examples/data/sample.fasta \
    --output results/features \
    --checkpoint weights/structRFM_checkpoint

env/bin/python scripts/predict_secondary_structure_zeroshot.py \
    --input examples/data/sample.fasta \
    --output results/zeroshot_ssp \
    --checkpoint weights/structRFM_checkpoint

env/bin/python scripts/classify_rna_homology.py \
    --query examples/data/sample.fasta \
    --reference examples/data/homology_reference.fasta \
    --checkpoint weights/structRFM_checkpoint

env/bin/python scripts/classify_ncrna_family.py \
    --input examples/data/sample.fasta \
    --base-checkpoint weights/structRFM_checkpoint

env/bin/python scripts/predict_splice_sites.py \
    --input examples/data/sample.fasta \
    --base-checkpoint weights/structRFM_checkpoint

env/bin/python scripts/classify_ires.py \
    --input examples/data/sample.fasta \
    --base-checkpoint weights/structRFM_checkpoint

# needs the LEGACY environment (compiled Python-3.8 folding extension)
env_py3.8/bin/python scripts/predict_secondary_structure_finetuned.py \
    --input examples/data/sample.fasta \
    --output results/ssp_finetuned \
    --checkpoint weights/structRFM_SSP_bpRNA1m.pt \
    --format dbn
```

`classify_ncrna_family.py`, `predict_splice_sites.py` and `classify_ires.py`
accept an optional `--checkpoint` for the fine-tuned classifier head; without
it they run as a smoke test with a randomly-initialized head (the result JSON
marks this with `"head_finetuned": false`) — see Step 3/4 reports for why
those heads are not bundled with this install.

## No configuration files

Unlike some of this repo's other MCPs, this one has no `configs/*.json`
layer: every script's tunable parameter (checkpoint path, GPU index, SSP
output format, zero-shot layer/threshold) is already a documented CLI flag
with a sensible default, so a JSON config layer would only duplicate the
`argparse` definitions without adding real flexibility.

## For MCP Wrapping (Step 6)

Each script is a subprocess-able CLI unit with a JSON result on stdout. A
tool wrapper looks like:

```python
import json, subprocess

def predict_secondary_structure_zeroshot(input_file: str, output_dir: str, checkpoint: str = None):
    cmd = ["env/bin/python", "scripts/predict_secondary_structure_zeroshot.py",
           "--input", input_file, "--output", output_dir]
    if checkpoint:
        cmd += ["--checkpoint", checkpoint]
    result = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(result.stdout)
```
