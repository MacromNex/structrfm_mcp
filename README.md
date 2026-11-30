# structRFM MCP

**RNA foundation-model features, secondary structure, and homology classification via Docker**

An MCP (Model Context Protocol) server wrapping structRFM, a BERT-style RNA language model pretrained with structure-guided masked language modeling on 21M sequence-structure pairs. The base checkpoint and the fine-tuned secondary-structure head (bpRNA1m) are baked into the image:
- RNA sequence feature extraction (CLS, per-nucleotide, and pairwise attention features)
- Secondary structure prediction, fine-tuned (bpseq/ct/dbn/csv) or zero-shot from attention maps
- Zero-shot homology classification against reference families
- ncRNA family classification, splice site prediction, and IRES identification (need user-supplied fine-tuned heads)
- Background job versions of every use case, plus job tracking

## Quick Start with Docker

### Approach 1: Pull Pre-built Image from GitHub
```bash
docker pull ghcr.io/macromnex/structrfm_mcp:latest
claude mcp add structrfm -- docker run -i --rm --user `id -u`:`id -g` --gpus all --ipc=host -v `pwd`:`pwd` ghcr.io/macromnex/structrfm_mcp:latest
```

### Approach 2: Build Docker Image Locally
```bash
git clone https://github.com/MacromNex/structrfm_mcp.git
cd structrfm_mcp
docker build -t structrfm_mcp:latest .
claude mcp add structrfm -- docker run -i --rm --user `id -u`:`id -g` --gpus all --ipc=host -v `pwd`:`pwd` structrfm_mcp:latest
```

**Note:** Run from your project directory; `` `pwd` `` is mounted so the server can read your inputs and write outputs.
Use absolute paths under that directory for input and output files.
Requires Docker with the NVIDIA runtime. The structRFM base checkpoint and the fine-tuned SSP head (structRFM_SSP_bpRNA1m.pt, GitHub release v0.0.8) are baked into the image; both the Python 3.10 env and the legacy Python 3.8 env (for the fine-tuned SSP head) are included. The container sets `STRUCTRFM_ALLOWED_ROOTS=/` so scripts accept paths in your mounted directory.

**Requirements:**
- Docker with GPU support (`nvidia-docker` or Docker with NVIDIA runtime)
- Claude Code installed

**About the Docker Flags:**
- `-i` — Interactive mode for Claude Code
- `--rm` — Automatically remove container after exit
- `` --user `id -u`:`id -g` `` — Runs the container as your current user, so output files are owned by you (not root)
- `--gpus all` — Grants access to all available GPUs
- `--ipc=host` — Uses host IPC namespace for better performance
- `-v` — Mounts your project directory so the container can access your data

---

## Verify Installation

After adding the MCP server, you can verify it's working:

```bash
# List registered MCP servers
claude mcp list

# You should see 'structrfm' in the output
```

In Claude Code, you can now use all 19 structRFM tools:
- `extract_rna_features` — Extract structRFM sequence features for one or more RNA sequences
- `predict_secondary_structure_zeroshot` — Predict secondary structure directly from pretrained attention maps
- `predict_secondary_structure_finetuned` — Predict secondary structure with a fine-tuned structRFM checkpoint
- `classify_rna_homology` — Classify query sequences by zero-shot homology to reference families
- `classify_ncrna_family` — Classify an RNA sequence into one of the 13 nRC ncRNA classes
- `predict_splice_sites` — Predict per-nucleotide splice sites (non-site / acceptor / donor)
- `classify_ires` — Classify whether an RNA sequence is an IRES
- `submit_rna_feature_extraction` — Submit feature extraction as a background job
- `submit_secondary_structure_zeroshot` — Submit zero-shot secondary structure prediction as a background job
- `submit_secondary_structure_finetuned` — Submit fine-tuned secondary structure prediction as a background job
- `submit_rna_homology_classification` — Submit zero-shot homology classification as a background job
- `submit_ncrna_family_classification` — Submit ncRNA family classification as a background job
- `submit_splice_site_prediction` — Submit splice site prediction as a background job
- `submit_ires_classification` — Submit IRES identification as a background job
- `get_job_status` — Get the status of a submitted job
- `get_job_result` — Get the result of a finished job
- `get_job_log` — Get the tail of a job's log
- `cancel_job` — Request cancellation of a running job
- `list_jobs` — List submitted jobs, most recent first

---

## Next Steps

- **Detailed documentation**: See [detail.md](detail.md) for comprehensive guides on:
  - Local setup with the two conda environments (alternative to Docker)
  - MCP tool reference and how sync/submit forms map to scripts
  - Path containment rules (`STRUCTRFM_ALLOWED_ROOTS`)
  - Verified use cases and directory structure
  - Known installation issues

---

## Usage Examples

Once registered, you can use the structRFM tools directly in Claude Code. Here are some common workflows:

### Example 1: Fine-Tuned Secondary Structure Prediction

```
I have RNA sequences in /path/to/rnas.fasta. Use predict_secondary_structure_finetuned with format dbn and output_dir /path/to/results/ssp/ on GPU 0, then show me the dot-bracket structure for each sequence.
```

### Example 2: Zero-Shot Homology Classification

```
I have query sequences in /path/to/queries.fasta and a reference set in /path/to/references.fasta with headers like ">family|id". Use classify_rna_homology to assign each query to its most similar family and report the similarity scores.
```

### Example 3: Feature Extraction and Zero-Shot Structure

```
Use submit_rna_feature_extraction to extract structRFM embeddings for /path/to/rnas.fasta into /path/to/results/features/, and in parallel run predict_secondary_structure_zeroshot on the same file with output_dir /path/to/results/zeroshot/. Track the job until it completes and list the .npz files produced.
```

---

## Troubleshooting

**Docker not found?**
```bash
docker --version  # Install Docker if missing
```

**GPU not accessible?**
- Ensure NVIDIA Docker runtime is installed
- Check with `docker run --gpus all ubuntu nvidia-smi`

**Claude Code not found?**
```bash
# Install Claude Code
npm install -g @anthropic-ai/claude-code
```

**ncRNA family, splice site, or IRES predictions look random (`"head_finetuned": false`)?**
- These task heads are not bundled with the image. Without a fine-tuned `checkpoint` argument, `classify_ncrna_family`, `predict_splice_sites`, and `classify_ires` use a randomly initialised head and their outputs are not meaningful. Download the task checkpoints from the structRFM releases and pass the path under your mounted directory.

**Zero-shot structures contain many pseudoknot brackets?**
- Expected for attention-derived structure. Use `predict_secondary_structure_finetuned` for standard nested secondary structures.

**`get_job_status` says "success" but the job is still running?**
- The top-level `status` refers to the status call itself; check the `job_status` field and wait for `completed`.

---

## License

Based on [structRFM](https://github.com/heqin-zhu/structRFM) — MIT
