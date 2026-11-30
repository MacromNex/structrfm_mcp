# structRFM MCP

Structure-guided RNA foundation model. Wraps
[structRFM](https://github.com/heqin-zhu/structRFM) (Zhu et al., *Nature*
2026), a BERT-style RNA language model pretrained with structure-guided masked
language modeling on 21M sequence-structure pairs. Provides: RNA sequence
feature extraction (CLS / per-nucleotide / pairwise attention features),
secondary structure prediction (both fine-tuned and zero-shot), zero-shot
homology classification, ncRNA family classification, splice site prediction,
and IRES identification.

## Quick Start

### Prerequisites

- Conda or Mamba (mamba recommended; used here)
- Python 3.10 for the main environment; Python 3.8 for one legacy environment
  (see "Why two environments" below)
- NVIDIA GPU + CUDA 12.1-compatible driver (CPU works too, just slower; pass
  `--gpu cpu` to any example script)

### Installation

The following commands were tested and verified to work on this machine
(2x NVIDIA A100-PCIE-40GB, driver supporting CUDA 12.1):

```bash
cd tool-mcps/structrfm_mcp

# --- Main environment (Python 3.10) ---
mamba create -p ./env python=3.10 -y

./env/bin/pip install numpy==1.24.3 pandas==2.0.3 pyyaml==6.0.1 \
    scikit-learn==1.3.0 tensorboard==2.14.0 tensorboardx==2.2 \
    transformers==4.45.1 safetensors==0.5.2 datasets==3.1.0 einops==0.7.0 \
    tqdm loguru click fastmcp

./env/bin/pip install "torch>=2.0.1" --index-url https://download.pytorch.org/whl/cu121
./env/bin/pip install BPfold "transformers[torch]"
./env/bin/pip install -e ./repo/structRFM
./env/bin/pip install --force-reinstall --no-cache-dir fastmcp
./env/bin/pip install matplotlib seaborn   # only to import tasks/zeroshot/extract_embs/tools.py (not used for plotting)

# Transitive deps that pip silently skipped in the block above: without
# PYTHONNOUSERSITE=1, pip treated these as already satisfied by this
# machine's global user site (~/.local/lib/python3.10/site-packages) and
# never installed them into ./env, which then breaks under the MCP job
# manager's isolation (see reports/step6_mcp_tools.md). mpmath is pinned to
# avoid a conflict with sympy==1.13.1's own `mpmath<1.4` requirement.
PYTHONNOUSERSITE=1 ./env/bin/pip install --no-user \
    "mpmath==1.3.0" joblib threadpoolctl pyarrow aiohttp

# --- Legacy environment (Python 3.8) --- needed for UC-002 only, see below
mamba create -p ./env_py3.8 python=3.8 -y
./env_py3.8/bin/pip install numpy==1.24.3 pandas==2.0.3 pyyaml==6.0.1 \
    scikit-learn==1.3.0 safetensors==0.5.2 einops==0.7.0 tqdm "transformers==4.45.1"
./env_py3.8/bin/pip install "torch>=2.0.1" --index-url https://download.pytorch.org/whl/cu121
./env_py3.8/bin/pip install BPfold
./env_py3.8/bin/pip install -e ./repo/structRFM
./env_py3.8/bin/pip install "datasets==3.1.0"
```

### Why two environments

`structRFM_environment.yaml` only requires `python>=3.8`, so a single modern
Python would normally suffice. One file breaks that: `tasks/seqcls_ssp/`
ships a precompiled folding extension,
`interface.cpython-38-x86_64-linux-gnu.so`, hard-locked to the CPython 3.8
ABI. It is imported by `ss_pred.py` → `scripts/structRFM_SSP.py`, which is the
only path used for **fine-tuned secondary structure prediction** (UC-002). A
matching-API `cp310` rebuild was attempted via the `mxfold2` PyPI wheel (which
does ship a `cp310` build of a module named `interface`) but that module has
since moved to a different, class-based API and isn't a drop-in replacement
(see `reports/step3_environment.md`, Known Issue 2, for the full story). The
pragmatic fix was a second, Python 3.8 environment that runs the original
`.so` unmodified. Every other use case runs fine under `./env` (Python 3.10).

### Checkpoints (`weights/`)

```bash
mkdir -p weights && cd weights

# base pretrained model (329 MB)
wget -O structRFM_checkpoint.tar.gz \
  https://github.com/heqin-zhu/structRFM/releases/latest/download/structRFM_checkpoint.tar.gz
tar -xzf structRFM_checkpoint.tar.gz && rm structRFM_checkpoint.tar.gz

# fine-tuned secondary-structure-prediction head, bpRNA1m (333 MB)
wget -O structRFM_SSP_bpRNA1m.pt \
  https://github.com/heqin-zhu/structRFM/releases/latest/download/structRFM_SSP_bpRNA1m.pt
```

`structRFM_SSP_RNAStrAlign.pt` (same release) can be fetched the same way for
the RNAStrAlign-trained head. Fine-tuned heads for ncRNA classification,
splice site prediction and IRES identification are **not** on the GitHub
release; they ship only inside a combined 2.24 GB bundle on Zenodo
(`10.5281/zenodo.16754363`, `checkpoints.tar.gz`) with no per-file selection.
See `reports/step3_use_cases.md` for the full reasoning; the corresponding
example scripts run as architecture smoke tests until a fine-tuned head is
supplied via `--checkpoint_path`.

### Running the examples

```bash
# real, checkpoint-backed predictions (base checkpoint only)
env/bin/python examples/use_case_1_feature_extraction.py \
    --input_fasta examples/data/sample.fasta --checkpoint_path weights/structRFM_checkpoint

env/bin/python examples/use_case_3_zeroshot_ssp.py \
    --input_fasta examples/data/sample.fasta --checkpoint_path weights/structRFM_checkpoint

env/bin/python examples/use_case_4_zeroshot_homology.py \
    --query_fasta examples/data/sample.fasta --reference_fasta examples/data/homology_reference.fasta \
    --checkpoint_path weights/structRFM_checkpoint

# fine-tuned SSP -- note env_py3.8, not env
env_py3.8/bin/python examples/use_case_2_ssp_finetuned.py \
    --input_fasta examples/data/sample.fasta --checkpoint_path weights/structRFM_SSP_bpRNA1m.pt --output_format dbn
```

See `examples/README.md` for all 7 scripts.

### Running the MCP server

```bash
./env/bin/python src/server.py
```

Registration with Claude Code (local scope):

```bash
claude mcp add structrfm -- \
  /home/xux/Desktop/AgentMCP/NucleicMCP/tool-mcps/structrfm_mcp/env/bin/python \
  /home/xux/Desktop/AgentMCP/NucleicMCP/tool-mcps/structrfm_mcp/src/server.py

# Verify
claude mcp list   # structrfm: ... - ✔ Connected
```

Registration with Gemini CLI — add to `~/.gemini/settings.json`:

```json
{
  "mcpServers": {
    "structrfm": {
      "command": "/home/xux/Desktop/AgentMCP/NucleicMCP/tool-mcps/structrfm_mcp/env/bin/python",
      "args": [
        "/home/xux/Desktop/AgentMCP/NucleicMCP/tool-mcps/structrfm_mcp/src/server.py"
      ],
      "env": {
        "PYTHONPATH": "/home/xux/Desktop/AgentMCP/NucleicMCP/tool-mcps/structrfm_mcp"
      }
    }
  }
}
```

```bash
gemini mcp list   # structrfm: ... - ✔ Connected
```

### Integration testing

```bash
PYTHONNOUSERSITE=1 env/bin/python tests/run_integration_tests.py
```

Runs an in-process `fastmcp.Client` through tool listing, representative
sync tools (including the `env_py3.8` fine-tuned SSP path), error handling,
the submit → status → result → log workflow, and job listing. See
`tests/test_prompts.md` for manual natural-language prompts to run inside a
live Claude Code or Gemini CLI session, and `reports/step7_integration.md`
for the latest results.

## MCP Tools

Seven use cases, each with a synchronous form and a `submit_*` form that
returns a job id, plus five job-management tools (19 in total).

| Tool | Use case | Form |
|------|----------|------|
| `extract_rna_features` | CLS / per-nucleotide / pairwise attention feature extraction | sync |
| `predict_secondary_structure_zeroshot` | Zero-shot secondary structure prediction | sync |
| `predict_secondary_structure_finetuned` | Fine-tuned secondary structure prediction (bpseq/ct/dbn/csv) | sync |
| `classify_rna_homology` | Zero-shot RNA homology classification | sync |
| `classify_ncrna_family` | ncRNA family classification (13-way, nRC) | sync |
| `predict_splice_sites` | Splice site prediction (per-nucleotide) | sync |
| `classify_ires` | IRES identification (binary) | sync |
| `submit_rna_feature_extraction`, `submit_secondary_structure_zeroshot`, `submit_secondary_structure_finetuned`, `submit_rna_homology_classification`, `submit_ncrna_family_classification`, `submit_splice_site_prediction`, `submit_ires_classification` | as above | async |
| `get_job_status`, `get_job_result`, `get_job_log`, `cancel_job`, `list_jobs` | job management | — |

All seven use cases run in 4-6s against the demo sequences (small-model,
single/few-sequence inference, not a search or folding pipeline), so every
sync tool carries a generous 600s ceiling rather than being submit-only.
Submit forms exist for longer FASTA batches or to run several jobs
concurrently without blocking the client. There is no separate "batch of
files" tool: every script already accepts a multi-sequence FASTA as its
input.

`predict_secondary_structure_finetuned` (and its submit form) runs under
the legacy `./env_py3.8` interpreter; every other tool runs under `./env`
(see "Why two environments" above) — this is handled internally by the job
manager and needs no special handling from the caller.

`classify_ncrna_family`, `predict_splice_sites` and `classify_ires` return
`"head_finetuned": false` and smoke-test-only predictions unless called
with a fine-tuned `checkpoint` (see "Checkpoints" above — those heads are
not bundled with this install).

## Path containment

`scripts/lib/path_utils.py` confines every input and output path to the MCP
installation directory, resolving symlinks before any `mkdir` so a symlink
cannot redirect a write. Widen it with `STRUCTRFM_ALLOWED_ROOTS` (an
`os.pathsep`-separated list) when inputs live elsewhere.

Relative paths are resolved against the **MCP install directory**, not the
client's working directory, because the job manager runs each script with
that as its cwd. Pass absolute paths to avoid surprises.

## Verified Use Cases

| Script | Description | Status |
|---|---|---|
| `examples/use_case_1_feature_extraction.py` | CLS / per-nucleotide / pairwise attention feature extraction | verified (real predictions) |
| `examples/use_case_2_ssp_finetuned.py` | Secondary structure prediction, fine-tuned (bpseq/ct/dbn/csv) | verified (real predictions, `env_py3.8`) |
| `examples/use_case_3_zeroshot_ssp.py` | Zero-shot secondary structure prediction | verified (real predictions) |
| `examples/use_case_4_zeroshot_homology.py` | Zero-shot RNA homology classification | verified (real predictions) |
| `examples/use_case_5_ncrna_classification.py` | ncRNA family classification (13-way) | smoke-tested (needs fine-tuned head) |
| `examples/use_case_6_splice_site_prediction.py` | Splice site prediction (per-nucleotide) | smoke-tested (needs fine-tuned head) |
| `examples/use_case_7_ires_identification.py` | IRES identification (binary) | smoke-tested (needs fine-tuned head) |

All 7 scripts were re-executed end-to-end (outputs saved under `results/`,
full log in `reports/step4_execution.md`); no bugs were found on re-run.

## Directory Structure

```
./
├── README.md
├── env/                    # main conda environment (Python 3.10)
├── env_py3.8/              # legacy environment (Python 3.8, UC-002 only)
├── weights/                # downloaded checkpoints
│   ├── structRFM_checkpoint/
│   └── structRFM_SSP_bpRNA1m.pt
├── src/
│   ├── server.py           # FastMCP server, 19 tools
│   └── jobs/manager.py     # durable background job manager
├── scripts/
│   ├── extract_rna_features.py
│   ├── predict_secondary_structure_zeroshot.py
│   ├── predict_secondary_structure_finetuned.py
│   ├── classify_rna_homology.py
│   ├── classify_ncrna_family.py
│   ├── predict_splice_sites.py
│   ├── classify_ires.py
│   └── lib/                # path containment + structRFM runtime helpers
├── examples/
│   ├── use_case_*.py       # standalone scripts the MCP tools were derived from
│   ├── data/
│   └── README.md
├── jobs/                   # per-job metadata, logs and results
├── results/                # script output (npz/dbn/bpseq/ct/csv)
├── tests/
│   ├── run_integration_tests.py
│   └── test_prompts.md
├── reports/
│   ├── step3_environment.md
│   ├── step3_use_cases.md
│   ├── step4_execution.md
│   ├── step5_scripts.md
│   ├── step6_mcp_tools.md
│   └── step7_integration.md
└── repo/structRFM/          # upstream clone
```

## Troubleshooting

### Known Issues

- **`ImportError` on `tasks/seqcls_ssp/interface...so` under Python 3.10** —
  expected; run that script under `./env_py3.8` instead (see "Why two
  environments" above).
- **Noisy `pip` dependency-conflict warnings** (`boltz requires ...`,
  `metagpt requires ...`) on every install — harmless; caused by ~500 unrelated
  packages in this machine's `~/.local/lib/python3.10/site-packages` (global
  user site), not by this MCP's dependencies. Verified none of
  numpy/pandas/torch/transformers are shadowed from there.
- **`pip install tokenizers` fails under Python 3.8** with a `puccinialin`
  / `Requires-Python >=3.9` error — don't pin `tokenizers` directly; let
  `transformers==4.45.1` pull a compatible version (0.20.3) automatically.
- **`ModuleNotFoundError: No module named 'mpmath'/'joblib'/'pyarrow'/...`
  under the MCP job manager** — `./env` was missing four transitive
  dependencies that the plain `pip install` block silently left satisfied
  by the global user site; see "Pipeline gap this step repaired" in
  `reports/step6_mcp_tools.md` and the `PYTHONNOUSERSITE=1 ... pip install`
  line in Installation above.
- **`Path is outside allowed roots`** — the input or output path resolves
  outside the MCP directory. Pass a path inside it, or set
  `STRUCTRFM_ALLOWED_ROOTS`.

## Notes

- GPUs available on this machine: 2x NVIDIA A100-PCIE-40GB (CUDA 12.1).
- `env/` and `env_py3.8/` are ~5.6 GB each on disk.
- Full setup narrative and every command executed:
  `reports/step3_environment.md`. Use case classification, verification
  status, and checkpoint-availability reasoning: `reports/step3_use_cases.md`.
