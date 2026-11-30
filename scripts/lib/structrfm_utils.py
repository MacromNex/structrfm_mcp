"""Shared runtime helpers for the structRFM MCP scripts."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

MCP_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = MCP_ROOT / "repo" / "structRFM"
WEIGHTS_DIR = MCP_ROOT / "weights"
DEFAULT_BASE_CHECKPOINT = WEIGHTS_DIR / "structRFM_checkpoint"
DEFAULT_SSP_CHECKPOINT = WEIGHTS_DIR / "structRFM_SSP_bpRNA1m.pt"


def check_installation(require_base_checkpoint: bool = True) -> None:
    if not (REPO_ROOT / "src" / "structRFM" / "infer.py").is_file():
        raise FileNotFoundError(f"structRFM repository not found at {REPO_ROOT}")
    if require_base_checkpoint and not DEFAULT_BASE_CHECKPOINT.is_dir():
        raise FileNotFoundError(
            f"Base pretrained checkpoint not found at {DEFAULT_BASE_CHECKPOINT}"
        )


def resolve_device(gpu: str) -> str:
    """Select a device and prove it exists.

    Masking with CUDA_VISIBLE_DEVICES only works before torch initialises
    CUDA, so this must be called before importing torch. An unusable request
    is raised here rather than left to degrade silently: without the check,
    a bad index leaves torch.cuda unavailable and callers that do not pass
    ``device=`` to the model fall back to CPU while still reporting a CUDA
    device.
    """
    if gpu == "cpu":
        return "cpu"
    if not gpu.isdigit():
        raise ValueError(
            f"--gpu must be a GPU index or 'cpu', got {gpu!r}"
        )
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError(
            f"GPU {gpu} is not available (CUDA_VISIBLE_DEVICES={gpu!r} exposes "
            f"no device). Pass a valid index or --gpu cpu."
        )
    return "cuda:0"


def emit_result(result: dict[str, Any], result_json: str | None) -> None:
    """Print the result as JSON and, if asked, persist it for the job manager."""
    text = json.dumps(result, indent=2)
    print(text)
    target = result_json or os.environ.get("STRUCTRFM_RESULT_PATH")
    if target:
        Path(target).parent.mkdir(parents=True, exist_ok=True)
        Path(target).write_text(text)


def load_classifier_head(num_classes: int, base_checkpoint: str, checkpoint_path: str | None, device: str):
    """Build structRFM's sequence-classification head, optionally loading a fine-tuned state_dict.

    Shared by the nRC (UC-005) and IRES (UC-007) use cases, which use the same
    `structRFM_for_cls` architecture and checkpoint-loading convention.
    """
    import torch
    from structRFM.model import get_model_scale, structRFM_for_cls

    model_paras = get_model_scale("base")
    model = structRFM_for_cls(num_class=num_classes, from_pretrained=base_checkpoint, **model_paras)
    loaded_finetuned_head = False
    if checkpoint_path:
        state = torch.load(checkpoint_path, map_location="cpu")
        model.load_state_dict(state.get("model", state))
        loaded_finetuned_head = True
    model.to(device).eval()
    return model, loaded_finetuned_head
