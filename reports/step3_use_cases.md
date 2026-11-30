# Step 3: Use Cases Report

## Scan Information

- **Scan date**: 2026-11-30
- **Filter applied**: RNA sequence feature extraction (CLS, per-nucleotide, and
  pairwise attention-map features); RNA secondary structure prediction with
  fine-tuned checkpoints (bpseq/ct/dbn/csv output); zero-shot RNA secondary
  structure prediction; zero-shot RNA homology classification; ncRNA family
  classification; splice site prediction; IRES identification
- **Python version**: 3.10.22 (`./env`), 3.8 (`./env_py3.8`, UC-002 only)
- **Environment strategy**: dual (see `step3_environment.md`)

All 7 items in the filter map onto real, upstream code in the repo (no use
case was invented); all 7 got a standalone script. 4 of them (UC-001 through
UC-004) run with real checkpoint-backed predictions out of the box. The
remaining 3 (UC-005 through UC-007) need a fine-tuned classifier-head
checkpoint that is not on the small GitHub release — see "Checkpoint
availability" below for why those weren't downloaded, and each script's
docstring for the exact architecture it loads.

## Use Cases

### UC-001: RNA sequence feature extraction

- **Description**: Extracts CLS (sequence-level), per-nucleotide, and pairwise
  (attention-map and outer-product) features from the pretrained structRFM
  backbone, for use as input to any downstream model.
- **Script path**: `examples/use_case_1_feature_extraction.py`
- **Complexity**: simple
- **Priority**: high
- **Environment**: `./env`
- **Source**: `README.md` ("Wrapped features"), `src/structRFM/infer.py:extract_feature`, `demo.py`

**Inputs**

| Name | Type | Description | Parameter |
|---|---|---|---|
| input_fasta | file | One or more RNA sequences | `--input_fasta` |
| checkpoint_path | dir | Base pretrained structRFM checkpoint | `--checkpoint_path` |

**Outputs**

| Name | Type | Description |
|---|---|---|
| `<name>.npz` | file | `cls_feat` (dim), `seq_feat` (L x dim), `mat_feat` (L x L), `attn_feat` (layer*head x L x L), `last_mean_attn_feat` (L x L) |

**Example**: `env/bin/python examples/use_case_1_feature_extraction.py --input_fasta examples/data/sample.fasta --checkpoint_path weights/structRFM_checkpoint`

**Example data**: `examples/data/sample.fasta`

**Verified**: yes — ran on both demo sequences on GPU (`cuda:0`); shapes
`cls_feat=(768,)`, `seq_feat=(L,768)`, `mat_feat=(L,L)`, `attn_feat=(144,L,L)`
for L=72 and L=14.

---

### UC-002: RNA secondary structure prediction with fine-tuned checkpoints

- **Description**: Predicts base-pairing secondary structure using a
  fine-tuned structRFM + `MixedFold` (MXfold2-style) decoder head, output as
  bpseq / ct / dbn / csv.
- **Script path**: `examples/use_case_2_ssp_finetuned.py`
- **Complexity**: medium (wraps upstream `scripts/structRFM_SSP.py`)
- **Priority**: high
- **Environment**: `./env_py3.8` (**not** `./env` — see `step3_environment.md` Known Issue 2)
- **Source**: `scripts/structRFM_SSP.py`, `tasks/seqcls_ssp/ss_pred.py`, `README.md` ("structRFM for RNA secondary structure prediction")

**Inputs**

| Name | Type | Description | Parameter |
|---|---|---|---|
| input_fasta | file | One or more RNA sequences | `--input_fasta` |
| checkpoint_path | file | Fine-tuned SSP checkpoint (bpRNA1m or RNAStrAlign) | `--checkpoint_path` |
| output_format | str | `bpseq`, `ct`, `dbn`, or `csv` | `--output_format` |

**Outputs**

| Name | Type | Description |
|---|---|---|
| `<name>.<fmt>` | file | Predicted secondary structure in the requested format |

**Example**: `env_py3.8/bin/python examples/use_case_2_ssp_finetuned.py --input_fasta examples/data/sample.fasta --checkpoint_path weights/structRFM_SSP_bpRNA1m.pt --output_format dbn`

**Example data**: `examples/data/sample.fasta`

**Verified**: yes — predicted `.((((((..(((.........)))((((((.......))))))....(((((.......)))))))))))..`
for the 72 nt tRNA and `((((....))))..` for the 14 nt hairpin (lengths match
input, output is a valid nested dot-bracket).

---

### UC-003: Zero-shot RNA secondary structure prediction

- **Description**: Derives base pairs directly from the pretrained model's raw
  attention maps (symmetrize + average-product-correction + sigmoid +
  threshold + greedy max-weight matching), with no fine-tuning.
- **Script path**: `examples/use_case_3_zeroshot_ssp.py`
- **Complexity**: medium
- **Priority**: medium
- **Environment**: `./env`
- **Source**: `tasks/zeroshot/demo_task1.py`, `tasks/zeroshot/task1_ss/evaluate_heatmap.py` (simplified here to run on arbitrary sequences instead of the benchmark pickle files, which require a separate ~GB-scale download from https://zenodo.org/records/14430869)

**Inputs**

| Name | Type | Description | Parameter |
|---|---|---|---|
| input_fasta | file | One or more RNA sequences | `--input_fasta` |
| checkpoint_path | dir | Base pretrained structRFM checkpoint | `--checkpoint_path` |
| layer | int | Attention layer to use (averaged over heads) | `--layer` |
| threshold | float | Contact probability threshold | `--threshold` |

**Outputs**

| Name | Type | Description |
|---|---|---|
| `<name>.dbn` | file | Predicted structure (dot-bracket, may include pseudoknot letters) |

**Example**: `env/bin/python examples/use_case_3_zeroshot_ssp.py --input_fasta examples/data/sample.fasta --checkpoint_path weights/structRFM_checkpoint`

**Example data**: `examples/data/sample.fasta`

**Verified**: yes, after fixing a bug found during testing (see below) —
output length now matches input length for both demo sequences.
Note: this naive single-layer/head demo is **not** the paper's full zero-shot
evaluation protocol (which compares across all layers/heads against ground
truth to pick the best one); it is a simplified, standalone illustration of
the same idea and tends to produce some pseudoknot-like crossing pairs that a
real postprocessing step would resolve.

---

### UC-004: Zero-shot RNA homology classification

- **Description**: Classifies a query sequence into the closest of several
  reference RNA families by cosine similarity of FFT-pooled pretrained
  embeddings — no fine-tuning, no labeled training set.
- **Script path**: `examples/use_case_4_zeroshot_homology.py`
- **Complexity**: simple
- **Priority**: medium
- **Environment**: `./env`
- **Source**: `tasks/zeroshot/demo_task2_rfam.py`, `tasks/zeroshot/demo_task3_archiveII.py`, `tasks/zeroshot/extract_embs/tools.py:fftCal,cosine_similarity` (simplified to a small user-supplied reference set instead of the Rfam/ArchiveII zero-shot benchmark data)

**Inputs**

| Name | Type | Description | Parameter |
|---|---|---|---|
| query_fasta | file | Query RNA sequence(s) | `--query_fasta` |
| reference_fasta | file | Reference sequences, headers `family\|id` | `--reference_fasta` |
| checkpoint_path | dir | Base pretrained structRFM checkpoint | `--checkpoint_path` |

**Outputs**: printed prediction (predicted family + top-3 similarity scores) per query sequence.

**Example**: `env/bin/python examples/use_case_4_zeroshot_homology.py --query_fasta examples/data/sample.fasta --reference_fasta examples/data/homology_reference.fasta --checkpoint_path weights/structRFM_checkpoint`

**Example data**: `examples/data/sample.fasta`, `examples/data/homology_reference.fasta`

**Verified**: yes — both demo queries correctly matched their expected family
out of 3 reference families (tRNA sequence -> `tRNA`, p=0.803; hairpin -> `hairpin`, p=0.703).

---

### UC-005: ncRNA family classification

- **Description**: Classifies an RNA sequence into one of the 13 nRC
  benchmark classes (5S_rRNA, 5_8S_rRNA, tRNA, ribozyme, CD-box, Intron_gpI,
  Intron_gpII, riboswitch, IRES, HACA-box, scaRNA, leader, miRNA).
- **Script path**: `examples/use_case_5_ncrna_classification.py`
- **Complexity**: simple
- **Priority**: medium
- **Environment**: `./env`
- **Source**: `tasks/seqcls_ssp/run_seq_cls.py` (`--dataset nRC`), `src/structRFM/model/structRFM.py:structRFM_for_cls`

**Inputs**

| Name | Type | Description | Parameter |
|---|---|---|---|
| input_fasta | file | RNA sequence(s) | `--input_fasta` |
| base_checkpoint | dir | Base pretrained structRFM checkpoint | `--base_checkpoint` |
| checkpoint_path | file | **Fine-tuned nRC classifier head (not bundled, see below)** | `--checkpoint_path` |

**Outputs**: printed predicted class + probability per sequence.

**Example**: `env/bin/python examples/use_case_5_ncrna_classification.py --input_fasta examples/data/sample.fasta --base_checkpoint weights/structRFM_checkpoint`

**Example data**: `examples/data/sample.fasta`

**Verified**: smoke-tested only (runs end-to-end, correct shapes/softmax
output) — the classifier head is randomly initialized without
`--checkpoint_path`, so predictions are not meaningful until a fine-tuned
head is supplied (see "Checkpoint availability").

---

### UC-006: Splice site prediction

- **Description**: Per-nucleotide classification (non-site / acceptor /
  donor) along an RNA sequence.
- **Script path**: `examples/use_case_6_splice_site_prediction.py`
- **Complexity**: complex (reuses upstream `SupervisedDataset` /
  `DataCollatorForSupervisedDataset` tensor construction rather than
  re-deriving the undocumented `weight_mask`/token-mapping logic — see script docstring)
- **Priority**: medium
- **Environment**: `./env`
- **Source**: `tasks/splice_site_prediction/train.py`, `tasks/splice_site_prediction/run_SPL.sh` (`--token_type single`), `tasks/splice_site_prediction/model/structRFM/modeling_structRFM.py:structRFMForNucleotideLevel`

**Inputs**

| Name | Type | Description | Parameter |
|---|---|---|---|
| input_fasta | file | RNA sequence(s) | `--input_fasta` |
| base_checkpoint | dir | Base pretrained structRFM checkpoint (also used as tokenizer + backbone, always required by the model class itself via `structRFM_checkpoint` env var) | `--base_checkpoint` |
| checkpoint_path | dir | **Fine-tuned splice-site head (not bundled, see below)** | `--checkpoint_path` |

**Outputs**: printed per-nucleotide call string (`.`=non-site, `A`=acceptor, `D`=donor) + 1-indexed site list.

**Example**: `env/bin/python examples/use_case_6_splice_site_prediction.py --input_fasta examples/data/sample.fasta --base_checkpoint weights/structRFM_checkpoint`

**Example data**: `examples/data/sample.fasta`

**Verified**: smoke-tested only (runs end-to-end on both demo sequences,
output length matches input length) — classifier head is randomly
initialized without `--checkpoint_path`.

---

### UC-007: IRES identification

- **Description**: Binary classifier (positive/negative) for internal
  ribosome entry sites.
- **Script path**: `examples/use_case_7_ires_identification.py`
- **Complexity**: simple
- **Priority**: low (the upstream repo's dedicated, more accurate IRES
  pipeline is considerably heavier — see below)
- **Environment**: `./env`
- **Source**: `tasks/seqcls_ssp/run_seq_cls.py` (`--dataset IRES`), `src/structRFM/model/structRFM.py:structRFM_for_cls`

**Inputs**

| Name | Type | Description | Parameter |
|---|---|---|---|
| input_fasta | file | RNA sequence(s) | `--input_fasta` |
| base_checkpoint | dir | Base pretrained structRFM checkpoint | `--base_checkpoint` |
| checkpoint_path | file | **Fine-tuned IRES classifier head (not bundled, see below)** | `--checkpoint_path` |

**Outputs**: printed predicted label (positive/negative) + P(positive) per sequence.

**Example**: `env/bin/python examples/use_case_7_ires_identification.py --input_fasta examples/data/sample.fasta --base_checkpoint weights/structRFM_checkpoint`

**Example data**: `examples/data/sample.fasta`

**Verified**: smoke-tested only — classifier head is randomly initialized
without `--checkpoint_path`.

**Why the simpler path, not `tasks/IRES/`**: the repo also ships a second,
dedicated IRES pipeline (`tasks/IRES/model/IreseekNet.py`,
`ensemble_auc_pth.py`) that combines a graph neural network (`dgl`), a
vision-transformer branch (`timm`) and structRFM embeddings into an ensemble.
It needs extra dependencies (`dgl`, `timm`, `torchvision`) not installed here
and a graph-structured dataset (`data/RNAGraph.py`) not available in this
clone. Reusing structRFM's own plain sequence-classification head (same code
as UC-005) was judged the right standalone-script scope; the heavier ensemble
is noted here for anyone who wants higher accuracy and is willing to set up
`dgl`/`timm` and the graph dataset.

---

## Checkpoint availability (why UC-005/006/007 are smoke tests)

The base pretrained model and the two SSP heads are individually downloadable
from the structRFM GitHub release (`releases/latest/download/...`, ~320-350 MB
each) and were downloaded in this step (see `step3_environment.md`). The
ncRNA-classification, splice-site and IRES fine-tuned heads are **not** on
that release; they exist only inside the combined `checkpoints.tar.gz` on
Zenodo (record `10.5281/zenodo.16754363`), which bundles every downstream
task's checkpoints into one 2.24 GB archive with no per-file selection (the
record has exactly 3 files total: a 4.5 GB pretraining dataset, a 3.7 GB
`tasks_data.tar.gz`, and the 2.24 GB `checkpoints.tar.gz`). Downloading 2.24 GB
to extract 3 specific small head checkpoints was judged out of scope for this
step; the three scripts are written and verified to run correctly against a
randomly initialized head, so plugging in a real fine-tuned checkpoint (via
`--checkpoint_path`) is the only remaining step to get real predictions.

## Summary

| Metric | Count |
|---|---|
| Total found (matching filter) | 7 |
| Scripts created | 7 |
| Verified with real checkpoint-backed predictions | 4 (UC-001..004) |
| Verified as architecture smoke test only (checkpoint not bundled) | 3 (UC-005..007) |
| High priority | 2 |
| Medium priority | 4 |
| Low priority | 1 |
| Demo data copied | yes |

## Demo Data Index

| Source | Destination | Description |
|---|---|---|
| hand-written (yeast tRNA-Phe + synthetic hairpin) | `examples/data/sample.fasta` | Default input for all 7 scripts |
| hand-written (3 illustrative RNA families) | `examples/data/homology_reference.fasta` | Reference set for UC-004 zero-shot homology |

No test/demo data ships inside `repo/structRFM` itself (the task directories
reference external datasets such as nRC, SPL, Rfam/ArchiveII zero-shot pickles,
and the IRES graph dataset, none of which are included in the git clone), so
the FASTA files above were authored for this step rather than copied.
