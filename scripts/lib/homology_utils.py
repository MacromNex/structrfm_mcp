"""Fixed-length embedding pooling and cosine similarity for zero-shot homology.

Inlined from repo/structRFM/tasks/zeroshot/extract_embs/tools.py (fftCal,
cosine_similarity only). That module pulls in matplotlib/seaborn/pandas/
sklearn for plotting helpers unrelated to these two functions, so inlining
avoids adding those as dependencies of this MCP.
"""

from __future__ import annotations

import numpy as np
from scipy.fftpack import fft


def fft_cal(x: np.ndarray, scaler: float = 10, outdim: int = 128) -> np.ndarray:
    """Fixed-length FFT pooling: variable-length embeddings -> 1 x outdim."""
    if x.ndim == 2:
        x = x.reshape(1, -1)
    elif x.ndim == 3:
        x = x.reshape(x.shape[0], -1)
    return fft(scaler * x, outdim).real


def cosine_similarity(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity between two [n, dim] arrays."""
    assert x1.shape == x2.shape
    norm = np.linalg.norm(x1, axis=1) * np.linalg.norm(x2, axis=1)
    if norm.all() == 0:
        return 1
    return np.sum(x1 * x2, axis=1) / norm
