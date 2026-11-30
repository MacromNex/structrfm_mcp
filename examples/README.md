# structRFM examples

Standalone, runnable scripts for structRFM use cases. See
`../reports/step3_use_cases.md` for the full classification (inputs, outputs,
priority, environment).

| Script | Use case | Environment | Needs |
|---|---|---|---|
| `use_case_1_feature_extraction.py` | RNA sequence feature extraction (CLS / per-nucleotide / pairwise attention) | `../env` | base checkpoint |
| `use_case_2_ssp_finetuned.py` | Secondary structure prediction, fine-tuned (bpseq/ct/dbn/csv) | `../env_py3.8` | SSP checkpoint |
| `use_case_3_zeroshot_ssp.py` | Zero-shot secondary structure prediction | `../env` | base checkpoint |
| `use_case_4_zeroshot_homology.py` | Zero-shot RNA homology classification | `../env` | base checkpoint |
| `use_case_5_ncrna_classification.py` | ncRNA family classification (13-way, nRC) | `../env` | base checkpoint (+ fine-tuned head for real predictions) |
| `use_case_6_splice_site_prediction.py` | Splice site prediction (per-nucleotide) | `../env` | base checkpoint (+ fine-tuned head for real predictions) |
| `use_case_7_ires_identification.py` | IRES identification (binary) | `../env` | base checkpoint (+ fine-tuned head for real predictions) |

Run from the MCP root, e.g.:

```bash
env/bin/python examples/use_case_1_feature_extraction.py \
    --input_fasta examples/data/sample.fasta \
    --checkpoint_path weights/structRFM_checkpoint

env_py3.8/bin/python examples/use_case_2_ssp_finetuned.py \
    --input_fasta examples/data/sample.fasta \
    --checkpoint_path weights/structRFM_SSP_bpRNA1m.pt \
    --output_format dbn
```

Use cases 5-7 need a fine-tuned classifier-head checkpoint that is not bundled
with this install (see `reports/step3_use_cases.md` for why); run without
`--checkpoint_path` to smoke-test the architecture with a randomly
initialized head (predictions are not meaningful in that mode).

## Demo data (`data/`)

| File | Description |
|---|---|
| `sample.fasta` | Two short RNA sequences: a yeast tRNA-Phe (72 nt, well-known clover-leaf structure) and a synthetic hairpin (14 nt), used as default input for all scripts. |
| `homology_reference.fasta` | Small reference set for UC-004 (zero-shot homology), 4 sequences across 3 illustrative families (`tRNA`, `5S_rRNA`, `hairpin`); headers are `family|id`. |
