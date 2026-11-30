# Step 4: Execution Results Report

## Execution Information

- **Execution date**: 2026-11-30
- **Total use cases**: 7
- **Successful**: 7
- **Failed**: 0
- **Partial**: 0 (UC-005/006/007 are smoke tests by design — see Step 3 report;
  they ran cleanly end-to-end but predictions are not meaningful without a
  fine-tuned head, which was already known and documented in Step 3)

No bugs were encountered during this execution pass — all 7 scripts already
ran correctly out of the box (Step 3 had already fixed the one bug it found,
in UC-003's zero-shot SSP postprocessing). This run re-executed every script
from a clean shell to confirm reproducibility and to capture outputs into
`results/`.

## Results Summary

| Use Case | Status | Environment | Time | Output Files |
|----------|--------|-------------|------|---------------|
| UC-001: RNA sequence feature extraction | ✅ Success | `./env` | 5s | `results/uc_001/yeast_tRNA_Phe.npz`, `results/uc_001/short_hairpin.npz` |
| UC-002: Fine-tuned secondary structure prediction | ✅ Success | `./env_py3.8` | 6s | `results/uc_002/yeast_tRNA_Phe.dbn`, `results/uc_002/short_hairpin.dbn` |
| UC-003: Zero-shot secondary structure prediction | ✅ Success | `./env` | 5s | `results/uc_003/yeast_tRNA_Phe.dbn`, `results/uc_003/short_hairpin.dbn` |
| UC-004: Zero-shot RNA homology classification | ✅ Success | `./env` | 5s | printed only (see `results/uc_004/execution.log`) |
| UC-005: ncRNA family classification | ⚠️ Smoke test | `./env` | 4s | printed only (see `results/uc_005/execution.log`) |
| UC-006: Splice site prediction | ⚠️ Smoke test | `./env` | 4s | printed only (see `results/uc_006/execution.log`) |
| UC-007: IRES identification | ⚠️ Smoke test | `./env` | 4s | printed only (see `results/uc_007/execution.log`) |

"⚠️ Smoke test" = runs end-to-end without error and produces correctly-shaped
output, but the classifier head is randomly initialized (no fine-tuned
checkpoint bundled — see Step 3's "Checkpoint availability" section), so the
predicted class/label is not meaningful.

---

## Detailed Results

### UC-001: RNA sequence feature extraction
- **Status**: ✅ Success
- **Script**: `examples/use_case_1_feature_extraction.py`
- **Environment**: `./env`
- **Execution time**: 5 seconds
- **Command**: `env/bin/python examples/use_case_1_feature_extraction.py --input_fasta examples/data/sample.fasta --checkpoint_path weights/structRFM_checkpoint --output_dir results/uc_001`
- **Output validation**: both `.npz` files load correctly with keys
  `seq, cls_feat, seq_feat, mat_feat, attn_feat, last_mean_attn_feat`;
  shapes for the 72 nt tRNA: `cls_feat=(768,)`, `seq_feat=(72,768)`,
  `mat_feat=(72,72)`, `attn_feat=(144,72,72)` — matches Step 3's verified
  shapes exactly.

**Issues found**: None.

---

### UC-002: Fine-tuned secondary structure prediction
- **Status**: ✅ Success
- **Script**: `examples/use_case_2_ssp_finetuned.py`
- **Environment**: `./env_py3.8`
- **Execution time**: 6 seconds
- **Command**: `env_py3.8/bin/python examples/use_case_2_ssp_finetuned.py --input_fasta examples/data/sample.fasta --checkpoint_path weights/structRFM_SSP_bpRNA1m.pt --output_dir results/uc_002 --output_format dbn`
- **Output validation**: predicted
  `.((((((..(((.........)))((((((.......))))))....(((((.......)))))))))))..`
  for the tRNA and `((((....))))..` for the hairpin — byte-identical to the
  structures Step 3 verified.

**Issues found**: None.

---

### UC-003: Zero-shot secondary structure prediction
- **Status**: ✅ Success
- **Script**: `examples/use_case_3_zeroshot_ssp.py`
- **Environment**: `./env`
- **Execution time**: 5 seconds
- **Command**: `env/bin/python examples/use_case_3_zeroshot_ssp.py --input_fasta examples/data/sample.fasta --checkpoint_path weights/structRFM_checkpoint --output_dir results/uc_003`
- **Output validation**: output length matches input length for both
  sequences (72 and 14). As expected for this simplified single-layer/head
  demo (documented in Step 3), the tRNA output contains pseudoknot-bracket
  characters from crossing pairs that a real postprocessing step would
  resolve.

**Issues found**: None (the one real bug in this use case was already found
and fixed during Step 3; nothing new surfaced on re-run).

---

### UC-004: Zero-shot RNA homology classification
- **Status**: ✅ Success
- **Script**: `examples/use_case_4_zeroshot_homology.py`
- **Environment**: `./env`
- **Execution time**: 5 seconds
- **Command**: `env/bin/python examples/use_case_4_zeroshot_homology.py --query_fasta examples/data/sample.fasta --reference_fasta examples/data/homology_reference.fasta --checkpoint_path weights/structRFM_checkpoint`
- **Output**: tRNA query → `tRNA` (cosine similarity 0.803); hairpin query →
  `hairpin` (cosine similarity 0.703) — both correct, matching Step 3.

**Issues found**: None.

---

### UC-005: ncRNA family classification
- **Status**: ⚠️ Smoke test (expected, not a failure)
- **Script**: `examples/use_case_5_ncrna_classification.py`
- **Environment**: `./env`
- **Execution time**: 4 seconds
- **Command**: `env/bin/python examples/use_case_5_ncrna_classification.py --input_fasta examples/data/sample.fasta --base_checkpoint weights/structRFM_checkpoint`
- **Output**: predicted `Intron_gpI` (p=0.170) and `HACA-box` (p=0.201) — runs
  cleanly but not meaningful, since the 13-way classifier head is randomly
  initialized. The script itself prints an explicit `[Warning]` to this
  effect.

**Issues found**: None (architecture runs correctly). **Not fixable within
this step**: the fine-tuned nRC head is not available outside the 2.24 GB
Zenodo `checkpoints.tar.gz` bundle (see Step 3's "Checkpoint availability").

---

### UC-006: Splice site prediction
- **Status**: ⚠️ Smoke test (expected, not a failure)
- **Script**: `examples/use_case_6_splice_site_prediction.py`
- **Environment**: `./env`
- **Execution time**: 4 seconds
- **Command**: `env/bin/python examples/use_case_6_splice_site_prediction.py --input_fasta examples/data/sample.fasta --base_checkpoint weights/structRFM_checkpoint`
- **Output**: per-nucleotide call string of matching length for both
  sequences; site calls are not meaningful (randomly initialized head).

**Issues found**: None. **Not fixable within this step**: same checkpoint
availability constraint as UC-005.

---

### UC-007: IRES identification
- **Status**: ⚠️ Smoke test (expected, not a failure)
- **Script**: `examples/use_case_7_ires_identification.py`
- **Environment**: `./env`
- **Execution time**: 4 seconds
- **Command**: `env/bin/python examples/use_case_7_ires_identification.py --input_fasta examples/data/sample.fasta --base_checkpoint weights/structRFM_checkpoint`
- **Output**: tRNA → `positive` (p=0.591); hairpin → `negative` (p=0.486) —
  runs cleanly but not meaningful (randomly initialized head).

**Issues found**: None. **Not fixable within this step**: same checkpoint
availability constraint as UC-005/006.

---

## Issues Summary

| Metric | Count |
|--------|-------|
| Issues fixed (this step) | 0 |
| Issues remaining | 3 (checkpoint availability, documented below) |

### Remaining Issues

1. **UC-005, UC-006, UC-007**: fine-tuned classifier heads (nRC, splice-site,
   IRES) are only distributed inside the combined 2.24 GB
   `checkpoints.tar.gz` on Zenodo (`10.5281/zenodo.16754363`), which has no
   per-file selection. Downloading the full archive to extract three small
   head checkpoints was judged out of scope in Step 3 and remains out of
   scope here. Workaround: pass `--checkpoint_path` once a head is obtained,
   and the same verified scripts will produce real predictions.

## Notes

- No repository code modifications were needed — `patches/` was not created
  because no patches were required.
- No demo data changes were needed — `examples/data/sample.fasta` and
  `examples/data/homology_reference.fasta` from Step 3 were reused as-is.
- GPU used: `cuda:0` (NVIDIA A100-PCIE-40GB), confirmed via script output
  (`Running on cuda:0`).
