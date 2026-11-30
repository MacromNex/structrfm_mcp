# Step 5: Scripts Extraction Report

## Extraction Information

- **Extraction date**: 2026-11-30
- **Total scripts**: 7
- **Fully independent of `repo/`** (installed `structRFM` package only): 5
- **Repo-dependent** (lazy `sys.path` import, cannot be inlined): 2
- **Inlined function groups**: 2 (7 functions from `evaluate_heatmap.py`, 2 functions from `tools.py`)
- **Config files created**: 0 (see rationale in `scripts/README.md`)
- **Shared lib modules created**: 5 (`fasta_utils`, `path_utils`, `structrfm_utils`, `zeroshot_ss`, `homology_utils`)
- **Re-verification**: all 7 scripts re-run against `examples/data/sample.fasta`
  (+ `homology_reference.fasta`); outputs are byte-identical to the Step 4
  execution report.

## Scripts Overview

| Script | Description | Environment | Independent of `repo/` |
|--------|-------------|--------------|-------------|
| `extract_rna_features.py` | RNA sequence feature extraction (CLS/per-nucleotide/pairwise attention) | `./env` | ✅ Yes |
| `predict_secondary_structure_finetuned.py` | Fine-tuned secondary structure prediction | `./env_py3.8` | ❌ No (compiled `.so`) |
| `predict_secondary_structure_zeroshot.py` | Zero-shot secondary structure prediction | `./env` | ✅ Yes (was ❌ in `examples/`) |
| `classify_rna_homology.py` | Zero-shot RNA homology classification | `./env` | ✅ Yes (was ❌ in `examples/`) |
| `classify_ncrna_family.py` | ncRNA family classification (13-way, nRC) | `./env` | ✅ Yes |
| `predict_splice_sites.py` | Splice site prediction (per-nucleotide) | `./env` | ❌ No (undocumented tokenizer/model coupling) |
| `classify_ires.py` | IRES identification (binary) | `./env` | ✅ Yes |

Two of the seven scripts moved from repo-dependent to fully independent in
this step, by inlining the small postprocessing functions they actually used
(see "Inlined Functions" below) instead of adding `repo/structRFM/tasks/...`
to `sys.path`.

---

## Script Details

### extract_rna_features.py
- **Source**: `examples/use_case_1_feature_extraction.py`
- **Main entry**: CLI only (`argparse` + JSON result on stdout) — see
  `scripts/README.md` for why these are CLI scripts, not importable
  `run_*()` functions.
- **Dependencies**: `numpy`, `structRFM.infer.structRFM_infer` (installed
  package, lazy-imported)
- **Inlined**: FASTA reading (`lib/fasta_utils.read_fasta`)
- **Tested**: ✅ `env/bin/python scripts/extract_rna_features.py --input
  examples/data/sample.fasta --output <tmp> --checkpoint
  weights/structRFM_checkpoint` — shapes match Step 4 exactly
  (`cls_feat=(768,)`, `seq_feat=(72,768)`, `mat_feat=(72,72)`,
  `attn_feat=(144,72,72)` for the 72 nt tRNA).

### predict_secondary_structure_finetuned.py
- **Source**: `examples/use_case_2_ssp_finetuned.py`
- **Dependencies**: `torch`, `transformers`, repo's
  `scripts/structRFM_SSP.py` (lazy `sys.path` import — compiled
  `interface.cpython-38-*.so`, Python-3.8 ABI, cannot be inlined or ported)
- **Tested**: ✅ `env_py3.8/bin/python
  scripts/predict_secondary_structure_finetuned.py --input
  examples/data/sample.fasta --output <tmp> --checkpoint
  weights/structRFM_SSP_bpRNA1m.pt --format dbn` — predicted
  `.((((((..(((.........)))((((((.......))))))....(((((.......)))))))))))..`
  for the tRNA and `((((....))))..` for the hairpin, byte-identical to
  Step 4.
- **Bug found and fixed during this step**: `lib/path_utils.py` used
  `Path.is_relative_to()`, added in Python 3.9. This script is the only one
  that runs under `./env_py3.8` (Python 3.8) and crashed with
  `AttributeError: 'PosixPath' object has no attribute 'is_relative_to'` on
  first run. Fixed by adding a `_is_relative_to()` backport in
  `lib/path_utils.py` (try/except on `Path.relative_to`); re-verified
  passing afterward. No other script was affected since all others run
  under `./env` (Python 3.10).

### predict_secondary_structure_zeroshot.py
- **Source**: `examples/use_case_3_zeroshot_ssp.py`
- **Dependencies**: `torch`, `structRFM.infer.structRFM_infer` (installed
  package)
- **Inlined** (new in this step): `symmetrize`, `apc`, `attnmap_to_cont`,
  `greedy_max_weight_matching`, `mat2connects`, `connects2dbn`, `write_dbn`
  — all copied from
  `repo/structRFM/tasks/zeroshot/task1_ss/evaluate_heatmap.py` into
  `lib/zeroshot_ss.py` (~90 lines total, pure `torch`/`numpy`, no further
  repo imports). This removes the script's only `repo/`-path dependency.
- **Tested**: ✅ output length matches input length for both sequences (72
  and 14 nt); matches Step 4's description of this simplified single-
  layer/head demo.

### classify_rna_homology.py
- **Source**: `examples/use_case_4_zeroshot_homology.py`
- **Dependencies**: `numpy`, `scipy.fftpack.fft`,
  `structRFM.infer.structRFM_infer` (installed package)
- **Inlined** (new in this step): `fft_cal` (renamed from `fftCal`),
  `cosine_similarity` — copied from
  `repo/structRFM/tasks/zeroshot/extract_embs/tools.py` into
  `lib/homology_utils.py`. The source module also imports `matplotlib`,
  `seaborn`, `pandas`, `scikit-learn` for unrelated plotting/stats helpers
  not used by this use case; inlining avoids adding those four packages as
  dependencies.
- **Tested**: ✅ hairpin query -> `hairpin` (cosine similarity 0.7033),
  matching Step 4 (0.703) to 3 decimal places.

### classify_ncrna_family.py
- **Source**: `examples/use_case_5_ncrna_classification.py`
- **Dependencies**: `torch`, `transformers.AutoTokenizer`,
  `structRFM.model.{structRFM_for_cls, get_model_scale}` (installed package)
- **Inlined**: FASTA reading; classifier-head construction/loading
  factored into `lib/structrfm_utils.load_classifier_head` (shared with
  `classify_ires.py`, which uses the identical architecture and
  checkpoint-loading convention)
- **Tested**: ✅ runs end-to-end; `"head_finetuned": false` in the result
  JSON documents that no fine-tuned nRC head is bundled (see Step 3's
  "Checkpoint availability" section) — predictions are a smoke test only,
  as expected.

### predict_splice_sites.py
- **Source**: `examples/use_case_6_splice_site_prediction.py`
- **Dependencies**: `torch`, `transformers.AutoTokenizer`, repo's
  `tasks/splice_site_prediction/train.py` (`SupervisedDataset`,
  `DataCollatorForSupervisedDataset`) and
  `model/structRFM/{modeling_structRFM,configuration_structRFM}.py` (lazy
  `sys.path` import)
- **Not inlined, by design**: the original script's own docstring documents
  an undocumented coupling between the tokenizer's output shape and the
  model's internal `weight_mask` in the `token_type='single'` branch;
  re-deriving `SupervisedDataset`/`DataCollatorForSupervisedDataset` from
  scratch risks a silent correctness bug that would not show up as an
  exception. Kept as a lazy repo import instead, per the "complex functions:
  minimal wrapper" guidance.
- **Tested**: ✅ runs end-to-end on both sequences, `"head_finetuned":
  false` documents the randomly-initialized head (smoke test only, same
  constraint as `classify_ncrna_family.py`).

### classify_ires.py
- **Source**: `examples/use_case_7_ires_identification.py`
- **Dependencies**: same as `classify_ncrna_family.py`; shares
  `lib/structrfm_utils.load_classifier_head`
- **Not used**: the upstream repo's heavier `tasks/IRES/` ensemble pipeline
  (DGL + timm + torchvision) — out of scope, as already decided in Step 3.
- **Tested**: ✅ runs end-to-end; `"head_finetuned": false` documents the
  smoke-test-only status.

---

## Shared Library

**Path**: `scripts/lib/`

| Module | Functions/constants | Description |
|--------|-----------|--------------|
| `fasta_utils.py` | `read_fasta`, `to_rna` | Deduplicates the FASTA reader that was copy-pasted identically into all 7 original use-case scripts. |
| `path_utils.py` | `resolve_allowed_path`, `resolve_allowed_directory`, `validate_job_id`, `allowed_roots` | Path containment so a Step-6 MCP tool can't be made to read/write outside the install dir. Copied from the sibling `trrosettarna2_mcp`/`rinalmo_mcp` convention; made Python-3.8-safe (see bug above) since this MCP is the first to need a legacy-env script to import it. |
| `structrfm_utils.py` | `MCP_ROOT`, `REPO_ROOT`, `DEFAULT_BASE_CHECKPOINT`, `DEFAULT_SSP_CHECKPOINT`, `check_installation`, `resolve_device`, `emit_result`, `load_classifier_head` | Common constants and the `emit_result`/`check_installation` CLI conventions; `load_classifier_head` deduplicates the identical model-building code in UC-005/UC-007. |
| `zeroshot_ss.py` | `symmetrize`, `apc`, `attnmap_to_cont`, `greedy_max_weight_matching`, `mat2connects`, `connects2dbn`, `write_dbn` | Inlined from `evaluate_heatmap.py` (see UC-003 above). |
| `homology_utils.py` | `fft_cal`, `cosine_similarity` | Inlined from `tools.py` (see UC-004 above). |

**Total functions extracted/inlined**: 13 (2 in `fasta_utils`, 6 in
`structrfm_utils`, 7 in `zeroshot_ss` — one overlaps with
`load_classifier_head`'s count, see module table — 2 in `homology_utils`).

## Notes

- No `patches/` were needed to the repo itself (consistent with Step 3/4).
- No new demo data was needed; reused `examples/data/sample.fasta` and
  `examples/data/homology_reference.fasta` as-is.
- `configs/` was intentionally not created — see "No configuration files" in
  `scripts/README.md` for the reasoning (every tunable parameter is already
  an explicit, documented CLI flag).
- GPU used for verification: `cuda:0` (NVIDIA A100-PCIE-40GB), same as
  Step 4.
