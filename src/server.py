"""MCP server for structRFM.

Exposes the seven verified use cases of structRFM, a structure-guided RNA
foundation model, each in a synchronous form (blocks until done) and a
``submit_*`` form that returns a job id, plus the usual job management
tools.

Six scripts run under the main ``env`` (Python 3.10). One,
``predict_secondary_structure_finetuned``, must run under the legacy
``env_py3.8`` interpreter -- its folding head imports a compiled Python-3.8
extension that cannot be loaded from Python 3.10 (see scripts/README.md).

Upstream: https://github.com/heqin-zhu/structRFM
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal, Optional

from fastmcp import FastMCP

SCRIPT_DIR = Path(__file__).resolve().parent
MCP_ROOT = SCRIPT_DIR.parent
SCRIPTS_DIR = MCP_ROOT / "scripts"
sys.path.insert(0, str(SCRIPT_DIR))
sys.path.insert(0, str(SCRIPTS_DIR))

from jobs.manager import job_manager  # noqa: E402

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    import logging

    logger = logging.getLogger(__name__)

logger.info(f"structRFM MCP server starting (scripts={SCRIPTS_DIR})")

mcp = FastMCP("structRFM")

SSPFormat = Literal["bpseq", "ct", "dbn", "csv"]
JobState = Literal["pending", "running", "completed", "failed", "cancelled"]

# All seven use cases were verified end-to-end in 4-6s on short demo
# sequences; this ceiling leaves generous headroom for larger FASTA inputs
# while staying inside the <10 min boundary that separates sync from submit.
SYNC_TIMEOUT = 600.0

# The fine-tuned SSP folding head needs the legacy Python-3.8 ABI the
# upstream compiled extension was built for; every other script runs under
# the main env.
PY38_INTERPRETER = str(MCP_ROOT / "env_py3.8" / "bin" / "python")


# ==============================================================================
# Job management
# ==============================================================================

@mcp.tool()
def get_job_status(job_id: str) -> dict:
    """Get the status of a submitted job.

    Args:
        job_id: Job ID returned by a submit_* tool.
    """
    return job_manager.get_job_status(job_id)


@mcp.tool()
def get_job_result(job_id: str) -> dict:
    """Get the result of a finished job.

    Args:
        job_id: Job ID of a completed job.
    """
    return job_manager.get_job_result(job_id)


@mcp.tool()
def get_job_log(job_id: str, tail: int = 50) -> dict:
    """Get the tail of a job's log.

    Args:
        job_id: Job ID to inspect.
        tail: Number of trailing lines to return (0 for the whole log).
    """
    return job_manager.get_job_log(job_id, tail=tail)


@mcp.tool()
def cancel_job(job_id: str) -> dict:
    """Request cancellation of a running job.

    Args:
        job_id: Job ID to cancel.
    """
    return job_manager.cancel_job(job_id)


@mcp.tool()
def list_jobs(status: Optional[JobState] = None) -> dict:
    """List submitted jobs, most recent first.

    Args:
        status: Optional filter: pending, running, completed, failed, cancelled.
    """
    return job_manager.list_jobs(status=status)


# ==============================================================================
# Synchronous tools
# ==============================================================================

@mcp.tool()
def extract_rna_features(
    input_file: str,
    output_dir: str,
    checkpoint: Optional[str] = None,
    gpu: str = "0",
) -> dict:
    """Extract structRFM sequence features for one or more RNA sequences.

    For each sequence, saves an .npz with the CLS (sequence-level) embedding,
    per-nucleotide embeddings, a pairwise feature matrix, and raw per-layer
    attention maps.

    Args:
        input_file: FASTA file with one or more RNA sequences.
        output_dir: Directory to save the extracted .npz features.
        checkpoint: Base pretrained structRFM checkpoint directory. Defaults
            to the installed base checkpoint.
        gpu: CUDA device index, or "cpu".
    """
    return job_manager.run_sync(
        "extract_rna_features.py",
        {"input": input_file, "output": output_dir, "checkpoint": checkpoint, "gpu": gpu},
        timeout_seconds=SYNC_TIMEOUT,
    )


@mcp.tool()
def predict_secondary_structure_zeroshot(
    input_file: str,
    output_dir: str,
    checkpoint: Optional[str] = None,
    layer: int = -1,
    threshold: float = 0.5,
    gpu: str = "0",
) -> dict:
    """Predict RNA secondary structure directly from pretrained attention maps.

    Zero-shot: derives base pairing from the self-attention of the
    *pretrained* structRFM model, no task-specific fine-tuning required.

    Args:
        input_file: FASTA file with one or more RNA sequences.
        output_dir: Directory to save the predicted .dbn files.
        checkpoint: Base pretrained structRFM checkpoint directory. Defaults
            to the installed base checkpoint.
        layer: Attention layer index to use (0-11, or -1 for the last),
            averaged over all 12 heads.
        threshold: Contact-probability threshold in [0, 1].
        gpu: CUDA device index, or "cpu".
    """
    return job_manager.run_sync(
        "predict_secondary_structure_zeroshot.py",
        {"input": input_file, "output": output_dir, "checkpoint": checkpoint,
         "layer": layer, "threshold": threshold, "gpu": gpu},
        timeout_seconds=SYNC_TIMEOUT,
    )


@mcp.tool()
def predict_secondary_structure_finetuned(
    input_file: str,
    output_dir: str,
    checkpoint: Optional[str] = None,
    format: SSPFormat = "dbn",
    gpu: str = "0",
) -> dict:
    """Predict RNA secondary structure with a fine-tuned structRFM checkpoint.

    Uses structRFM's dedicated SSP head (fine-tuned on bpRNA1m or
    RNAStrAlign), more accurate than the zero-shot form.

    Args:
        input_file: FASTA file with one or more RNA sequences.
        output_dir: Directory to save the predicted structures.
        checkpoint: Fine-tuned SSP checkpoint (e.g. structRFM_SSP_bpRNA1m.pt
            or structRFM_SSP_RNAStrAlign.pt). Defaults to the installed
            bpRNA1m checkpoint.
        format: Output format: bpseq, ct, dbn, or csv.
        gpu: CUDA device index, or "cpu".
    """
    return job_manager.run_sync(
        "predict_secondary_structure_finetuned.py",
        {"input": input_file, "output": output_dir, "checkpoint": checkpoint,
         "format": format, "gpu": gpu},
        python_exe=PY38_INTERPRETER,
        timeout_seconds=SYNC_TIMEOUT,
    )


@mcp.tool()
def classify_rna_homology(
    query_file: str,
    reference_file: str,
    checkpoint: Optional[str] = None,
    gpu: str = "0",
) -> dict:
    """Classify query RNA sequences by zero-shot homology to reference families.

    Embeds each query and reference sequence with the pretrained structRFM
    model and predicts the family of the best cosine-similarity match. No
    fine-tuning, no labeled training set.

    Args:
        query_file: FASTA file with one or more query RNA sequences.
        reference_file: FASTA file with headers "family|id", one or more
            sequences per family.
        checkpoint: Base pretrained structRFM checkpoint directory. Defaults
            to the installed base checkpoint.
        gpu: CUDA device index, or "cpu".
    """
    return job_manager.run_sync(
        "classify_rna_homology.py",
        {"query": query_file, "reference": reference_file, "checkpoint": checkpoint, "gpu": gpu},
        timeout_seconds=SYNC_TIMEOUT,
    )


@mcp.tool()
def classify_ncrna_family(
    input_file: str,
    base_checkpoint: Optional[str] = None,
    checkpoint: Optional[str] = None,
    gpu: str = "0",
) -> dict:
    """Classify an RNA sequence into one of the 13 nRC ncRNA classes.

    Without `checkpoint`, the classification head is randomly initialized
    (the installed base checkpoint only carries the pretrained backbone, not
    the fine-tuned nRC head) -- the result marks this with
    "head_finetuned": false and predictions are a smoke test only.

    Args:
        input_file: FASTA file with one or more RNA sequences.
        base_checkpoint: Base pretrained structRFM backbone. Defaults to the
            installed base checkpoint.
        checkpoint: Fine-tuned nRC classifier-head state_dict (.pt/.pth).
        gpu: CUDA device index, or "cpu".
    """
    return job_manager.run_sync(
        "classify_ncrna_family.py",
        {"input": input_file, "base_checkpoint": base_checkpoint, "checkpoint": checkpoint, "gpu": gpu},
        timeout_seconds=SYNC_TIMEOUT,
    )


@mcp.tool()
def predict_splice_sites(
    input_file: str,
    base_checkpoint: Optional[str] = None,
    checkpoint: Optional[str] = None,
    gpu: str = "0",
) -> dict:
    """Predict per-nucleotide splice sites (non-site / acceptor / donor).

    Without `checkpoint`, the classification head is randomly initialized --
    the result marks this with "head_finetuned": false and predictions are a
    smoke test only (verifies the architecture and tensor plumbing run
    end-to-end).

    Args:
        input_file: FASTA file with one or more RNA sequences.
        base_checkpoint: Base pretrained structRFM backbone, also used as
            the tokenizer source. Defaults to the installed base checkpoint.
        checkpoint: Fine-tuned splice-site head directory (HF-style,
            config.json + weights).
        gpu: CUDA device index, or "cpu".
    """
    return job_manager.run_sync(
        "predict_splice_sites.py",
        {"input": input_file, "base_checkpoint": base_checkpoint, "checkpoint": checkpoint, "gpu": gpu},
        timeout_seconds=SYNC_TIMEOUT,
    )


@mcp.tool()
def classify_ires(
    input_file: str,
    base_checkpoint: Optional[str] = None,
    checkpoint: Optional[str] = None,
    gpu: str = "0",
) -> dict:
    """Classify whether an RNA sequence is an IRES (Internal Ribosome Entry Site).

    Binary classifier (positive / negative). Without `checkpoint`, the
    classification head is randomly initialized -- the result marks this
    with "head_finetuned": false and predictions are a smoke test only.

    Args:
        input_file: FASTA file with one or more RNA sequences.
        base_checkpoint: Base pretrained structRFM backbone. Defaults to the
            installed base checkpoint.
        checkpoint: Fine-tuned IRES classifier-head state_dict (.pt/.pth).
        gpu: CUDA device index, or "cpu".
    """
    return job_manager.run_sync(
        "classify_ires.py",
        {"input": input_file, "base_checkpoint": base_checkpoint, "checkpoint": checkpoint, "gpu": gpu},
        timeout_seconds=SYNC_TIMEOUT,
    )


# ==============================================================================
# Asynchronous (submit) tools
# ==============================================================================

@mcp.tool()
def submit_rna_feature_extraction(
    input_file: str,
    output_dir: str,
    checkpoint: Optional[str] = None,
    gpu: str = "0",
    job_name: Optional[str] = None,
) -> dict:
    """Submit RNA sequence feature extraction as a background job.

    Args:
        input_file: FASTA file with one or more RNA sequences.
        output_dir: Directory to save the extracted .npz features.
        checkpoint: Base pretrained structRFM checkpoint directory.
        gpu: CUDA device index, or "cpu".
        job_name: Optional label for the job.
    """
    return job_manager.submit_job(
        "extract_rna_features.py",
        {"input": input_file, "output": output_dir, "checkpoint": checkpoint, "gpu": gpu},
        job_name,
    )


@mcp.tool()
def submit_secondary_structure_zeroshot(
    input_file: str,
    output_dir: str,
    checkpoint: Optional[str] = None,
    layer: int = -1,
    threshold: float = 0.5,
    gpu: str = "0",
    job_name: Optional[str] = None,
) -> dict:
    """Submit zero-shot secondary structure prediction as a background job.

    Args:
        input_file: FASTA file with one or more RNA sequences.
        output_dir: Directory to save the predicted .dbn files.
        checkpoint: Base pretrained structRFM checkpoint directory.
        layer: Attention layer index to use (0-11, or -1 for the last).
        threshold: Contact-probability threshold in [0, 1].
        gpu: CUDA device index, or "cpu".
        job_name: Optional label for the job.
    """
    return job_manager.submit_job(
        "predict_secondary_structure_zeroshot.py",
        {"input": input_file, "output": output_dir, "checkpoint": checkpoint,
         "layer": layer, "threshold": threshold, "gpu": gpu},
        job_name,
    )


@mcp.tool()
def submit_secondary_structure_finetuned(
    input_file: str,
    output_dir: str,
    checkpoint: Optional[str] = None,
    format: SSPFormat = "dbn",
    gpu: str = "0",
    job_name: Optional[str] = None,
) -> dict:
    """Submit fine-tuned secondary structure prediction as a background job.

    Args:
        input_file: FASTA file with one or more RNA sequences.
        output_dir: Directory to save the predicted structures.
        checkpoint: Fine-tuned SSP checkpoint. Defaults to the installed
            bpRNA1m checkpoint.
        format: Output format: bpseq, ct, dbn, or csv.
        gpu: CUDA device index, or "cpu".
        job_name: Optional label for the job.
    """
    return job_manager.submit_job(
        "predict_secondary_structure_finetuned.py",
        {"input": input_file, "output": output_dir, "checkpoint": checkpoint,
         "format": format, "gpu": gpu},
        job_name,
        python_exe=PY38_INTERPRETER,
    )


@mcp.tool()
def submit_rna_homology_classification(
    query_file: str,
    reference_file: str,
    checkpoint: Optional[str] = None,
    gpu: str = "0",
    job_name: Optional[str] = None,
) -> dict:
    """Submit zero-shot RNA homology classification as a background job.

    Args:
        query_file: FASTA file with one or more query RNA sequences.
        reference_file: FASTA file with headers "family|id".
        checkpoint: Base pretrained structRFM checkpoint directory.
        gpu: CUDA device index, or "cpu".
        job_name: Optional label for the job.
    """
    return job_manager.submit_job(
        "classify_rna_homology.py",
        {"query": query_file, "reference": reference_file, "checkpoint": checkpoint, "gpu": gpu},
        job_name,
    )


@mcp.tool()
def submit_ncrna_family_classification(
    input_file: str,
    base_checkpoint: Optional[str] = None,
    checkpoint: Optional[str] = None,
    gpu: str = "0",
    job_name: Optional[str] = None,
) -> dict:
    """Submit nRC ncRNA family classification as a background job.

    Without `checkpoint`, predictions are a smoke test only (see
    classify_ncrna_family).

    Args:
        input_file: FASTA file with one or more RNA sequences.
        base_checkpoint: Base pretrained structRFM backbone.
        checkpoint: Fine-tuned nRC classifier-head state_dict (.pt/.pth).
        gpu: CUDA device index, or "cpu".
        job_name: Optional label for the job.
    """
    return job_manager.submit_job(
        "classify_ncrna_family.py",
        {"input": input_file, "base_checkpoint": base_checkpoint, "checkpoint": checkpoint, "gpu": gpu},
        job_name,
    )


@mcp.tool()
def submit_splice_site_prediction(
    input_file: str,
    base_checkpoint: Optional[str] = None,
    checkpoint: Optional[str] = None,
    gpu: str = "0",
    job_name: Optional[str] = None,
) -> dict:
    """Submit splice site prediction as a background job.

    Without `checkpoint`, predictions are a smoke test only (see
    predict_splice_sites).

    Args:
        input_file: FASTA file with one or more RNA sequences.
        base_checkpoint: Base pretrained structRFM backbone.
        checkpoint: Fine-tuned splice-site head directory.
        gpu: CUDA device index, or "cpu".
        job_name: Optional label for the job.
    """
    return job_manager.submit_job(
        "predict_splice_sites.py",
        {"input": input_file, "base_checkpoint": base_checkpoint, "checkpoint": checkpoint, "gpu": gpu},
        job_name,
    )


@mcp.tool()
def submit_ires_classification(
    input_file: str,
    base_checkpoint: Optional[str] = None,
    checkpoint: Optional[str] = None,
    gpu: str = "0",
    job_name: Optional[str] = None,
) -> dict:
    """Submit IRES identification as a background job.

    Without `checkpoint`, predictions are a smoke test only (see
    classify_ires).

    Args:
        input_file: FASTA file with one or more RNA sequences.
        base_checkpoint: Base pretrained structRFM backbone.
        checkpoint: Fine-tuned IRES classifier-head state_dict (.pt/.pth).
        gpu: CUDA device index, or "cpu".
        job_name: Optional label for the job.
    """
    return job_manager.submit_job(
        "classify_ires.py",
        {"input": input_file, "base_checkpoint": base_checkpoint, "checkpoint": checkpoint, "gpu": gpu},
        job_name,
    )


if __name__ == "__main__":
    mcp.run()
