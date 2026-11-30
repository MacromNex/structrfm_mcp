# Step 3: Environment Setup Report

## Python Version Detection

- **Repo-declared version**: `structRFM_environment.yaml` pins `python>=3.8` (no
  upper bound); `pyproject.toml` also says `requires-python = ">=3.8"`.
- **Strategy**: Dual environment. A single Python 3.10 env satisfies the
  declared `>=3.8` requirement and is used for everything except one task.
  That one task (`tasks/seqcls_ssp/ss_pred.py`, used for fine-tuned secondary
  structure prediction) imports a compiled extension
  `interface.cpython-38-x86_64-linux-gnu.so` that is hard-ABI-locked to
  CPython 3.8 — see "Known issue" below. A second, Python 3.8 legacy
  environment was built specifically to run that one path.

## Main MCP Environment

- **Location**: `./env`
- **Python version**: 3.10.22 (mamba `python=3.10`)
- **Purpose**: MCP server + all use cases except fine-tuned SSP (UC-002)

## Legacy Build Environment

- **Location**: `./env_py3.8`
- **Python version**: 3.8 (mamba `python=3.8`)
- **Purpose**: Running `tasks/seqcls_ssp/ss_pred.py` / `scripts/structRFM_SSP.py`
  (UC-002, fine-tuned secondary structure prediction), the only path that needs
  the repo's precompiled `interface.cpython-38-...so` folding extension.

## Commands Executed (in order)

```bash
# package manager detection
which mamba   # -> available, used throughout
which conda

# --- main environment ---
mamba create -p ./env python=3.10 -y

./env/bin/pip install numpy==1.24.3 pandas==2.0.3 pyyaml==6.0.1 \
    scikit-learn==1.3.0 tensorboard==2.14.0 tensorboardx==2.2 \
    transformers==4.45.1 safetensors==0.5.2 datasets==3.1.0 einops==0.7.0 \
    tqdm loguru click fastmcp

./env/bin/pip install "torch>=2.0.1" --index-url https://download.pytorch.org/whl/cu121
./env/bin/pip install BPfold "transformers[torch]"
./env/bin/pip install -e ./repo/structRFM          # local package, editable install
./env/bin/pip install --force-reinstall --no-cache-dir fastmcp
./env/bin/pip install matplotlib seaborn            # needed by tasks/zeroshot/extract_embs/tools.py (UC-004)

# --- legacy environment (for UC-002 only) ---
mamba create -p ./env_py3.8 python=3.8 -y
./env_py3.8/bin/pip install numpy==1.24.3 pandas==2.0.3 pyyaml==6.0.1 \
    scikit-learn==1.3.0 safetensors==0.5.2 einops==0.7.0 tqdm \
    "transformers==4.45.1"   # tokenizers resolved automatically by pip (see Known issues)
./env_py3.8/bin/pip install "torch>=2.0.1" --index-url https://download.pytorch.org/whl/cu121
./env_py3.8/bin/pip install BPfold
./env_py3.8/bin/pip install -e ./repo/structRFM
./env_py3.8/bin/pip install "datasets==3.1.0"
```

## Dependencies Installed

### Main environment (`./env`, Python 3.10.22)

| Package | Version |
|---|---|
| torch | 2.5.1+cu121 |
| transformers | 4.45.1 |
| numpy | 1.24.3 |
| pandas | 2.0.3 |
| scikit-learn | 1.3.0 |
| datasets | 3.1.0 |
| safetensors | 0.5.2 |
| einops | 0.7.0 |
| BPfold | 0.3.1 |
| structRFM | 0.0.9 (editable install from `./repo/structRFM`) |
| fastmcp | 4.1.8 |
| matplotlib, seaborn | latest (only needed to import `tasks/zeroshot/extract_embs/tools.py`, not used for plotting here) |
| tensorboard, tensorboardx, pyyaml, tqdm, loguru, click | per `structRFM_environment.yaml` |

### Legacy environment (`./env_py3.8`, Python 3.8)

Same core stack, rebuilt for ABI compatibility with the shipped `interface`
extension: torch 2.4.1+cu121, transformers 4.45.1, numpy 1.24.3, pandas 2.0.3,
scikit-learn 1.3.0, datasets 3.1.0, safetensors 0.5.2, einops 0.7.0, tokenizers
0.20.3, BPfold 0.3.1, structRFM 0.0.9 (editable).

## Activation Commands

```bash
# Main MCP environment
mamba activate ./env         # or: ./env/bin/python ...

# Legacy environment (UC-002 only)
mamba activate ./env_py3.8   # or: ./env_py3.8/bin/python ...
```

## Checkpoints Downloaded (`weights/`)

| File | Size | Source | Used by |
|---|---|---|---|
| `structRFM_checkpoint/` | 329 MB | `wget https://github.com/heqin-zhu/structRFM/releases/latest/download/structRFM_checkpoint.tar.gz`, extracted | UC-001, 003, 004, 005 (backbone), 006 (backbone), 007 (backbone) |
| `structRFM_SSP_bpRNA1m.pt` | 333 MB | `wget https://github.com/heqin-zhu/structRFM/releases/latest/download/structRFM_SSP_bpRNA1m.pt` | UC-002 |

`structRFM_SSP_RNAStrAlign.pt` (same release, ~333 MB) was **not** downloaded
but can be fetched the same way and passed via `--checkpoint_path` to
`examples/use_case_2_ssp_finetuned.py` for the RNAStrAlign-trained head.

Fine-tuned heads for ncRNA classification (UC-005), splice site prediction
(UC-006) and IRES identification (UC-007) are **not** on the small GitHub
release; they ship only inside the combined
`checkpoints.tar.gz` bundle on Zenodo (10.5281/zenodo.16754363, 2.24 GB,
bundles every downstream task's checkpoints together with no per-file
selection available) and were not downloaded in this step — see
`reports/step3_use_cases.md` for the cost/benefit reasoning.

## Known Issues & Workarounds

1. **User site-packages contamination.** This machine has ~500 unrelated
   packages installed in `~/.local/lib/python3.10/site-packages` (global user
   site), which Python's `site` module adds to `sys.path` for *any* Python 3.10
   interpreter, including ones inside a fresh conda env. This produces a lot of
   pip dependency-conflict noise (`boltz requires X`, `metagpt requires Y`,
   etc.) on every install — all false positives from unrelated projects, not
   from this MCP's own dependency set. Verified numpy/pandas/torch/transformers
   are not duplicated there, so imports still resolve to the correct env
   copies; no `PYTHONNOUSERSITE` override was needed in the end, but if a
   package inside `./env` ever imports an unexpected version, check
   `~/.local/lib/python3.10/site-packages` first.

2. **`interface.cpython-38-x86_64-linux-gnu.so` ABI lock (Python 3.10
   incompatible).** `tasks/seqcls_ssp/interface.cpython-38-x86_64-linux-gnu.so`
   is a precompiled folding extension (used by `ss_pred.py`'s `MixedFold`,
   based on MXfold2) built only for CPython 3.8; importing it from Python 3.10
   fails immediately (`ImportError: ... undefined symbol` / ABI mismatch). A
   same-named `interface` module is importable from the `mxfold2` PyPI wheel
   (which does ship a `cp310` build), so that was tried first — but PyPI's
   `mxfold2==1.0.0` has since moved to a different, class-based API
   (`ZukerMixedWrapper`, `MixedLinFoldPositionalWrapper`, ...) instead of the
   function-style API the vendored binary exposes
   (`predict_mxfold`, `predict_zuker`, `predict_turner`), so it is **not** a
   drop-in replacement and was reverted. The only version-and-ABI-matching fix
   is the `./env_py3.8` legacy environment (see above), which runs the
   original `.so` unmodified and works correctly.
   (Installing the `mxfold2` wheel for this investigation also pulled an
   unpinned `numpy==2.2.6` into `./env`, breaking `pandas==2.0.3`'s C-extension
   ABI; this was corrected by reinstalling `numpy==1.24.3` per the pinned
   `structRFM_environment.yaml` version.)

3. **`pip install tokenizers` fails under Python 3.8** with
   `ERROR: ... puccinialin ... Requires-Python >=3.9`. The newest `tokenizers`
   release needs a Rust-bootstrap build backend that requires Python >= 3.9.
   Fix: don't pin/install `tokenizers` directly under `./env_py3.8`; let
   `pip install transformers==4.45.1` resolve a compatible older `tokenizers`
   wheel (0.20.3) automatically.

## Verification Status

- [x] Main environment (`./env`) functional — `structRFM.infer.structRFM_infer`
      imports and runs on GPU (`cuda:0`, NVIDIA A100-PCIE-40GB, confirmed via
      `torch.cuda.is_available()`).
- [x] Legacy environment (`./env_py3.8`) functional — fine-tuned SSP inference
      (`scripts/structRFM_SSP.py`) runs end-to-end and produces a valid
      dot-bracket structure.
- [x] Core imports working in both environments.
- [x] 4 of 7 use cases produce real (checkpoint-backed) predictions; 3 run as
      architecture smoke tests pending a fine-tuned checkpoint (see
      `step3_use_cases.md`).

## Notes

- GPUs available: 2x NVIDIA A100-PCIE-40GB. All scripts default to
  `--gpu 0`; pass `--gpu cpu` to force CPU.
- `env/` and `env_py3.8/` are each ~5.6 GB on disk (conda env + CUDA wheels).
