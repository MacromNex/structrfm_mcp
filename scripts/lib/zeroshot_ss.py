"""Attention-map -> secondary-structure postprocessing.

Inlined from
repo/structRFM/tasks/zeroshot/task1_ss/evaluate_heatmap.py
(symmetrize, apc, attnmap_to_cont, greedy_max_weight_matching, mat2connects,
connects2dbn, write_dbn) to drop the zero-shot task's dependency on that
repo module and its own imports (torch/numpy only, already required anyway).
"""

from __future__ import annotations

import numpy as np
import torch


def symmetrize(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * (x + x.transpose(-1, -2))


def apc(x: torch.Tensor) -> torch.Tensor:
    """Average product correction."""
    a1 = x.sum(-1, keepdims=True)
    a2 = x.sum(-2, keepdims=True)
    a12 = x.sum((-1, -2), keepdims=True)
    avg = a1 * a2
    avg = avg / a12
    return x - avg


def attnmap_to_cont(pred_matrix: torch.Tensor, use_sigmoid: bool = True) -> torch.Tensor:
    contacts = apc(symmetrize(pred_matrix))
    return torch.sigmoid(contacts) if use_sigmoid else contacts


def greedy_max_weight_matching(mat: np.ndarray) -> np.ndarray:
    """Greedy max weight matching, fast, but may not be optimal; enforces single pairing."""
    n = len(mat)
    out = np.zeros((n, n), dtype=float)
    used: set[int] = set()

    pairs = [
        (mat[i][j], i, j)
        for i in range(n)
        for j in range(i + 1, n)
        if mat[i][j] > 0
    ]
    pairs.sort(reverse=True, key=lambda x: x[0])

    for score, i, j in pairs:
        if i not in used and j not in used:
            out[i][j] = score
            out[j][i] = score
            used.add(i)
            used.add(j)
    return out


def mat2connects(mat: np.ndarray, greedy_max_matching: bool = True) -> list[int]:
    """Convert an LxL contact map into connects (1-indexed partner per base, 0 = unpaired)."""
    if greedy_max_matching:
        mat = greedy_max_weight_matching(mat)
    connects = mat.argmax(axis=1)
    connects[connects != 0] += 1
    if connects[0] != 0:
        connects[connects[0] - 1] = 1
    return connects.tolist()


def connects2dbn(connects: list[int]) -> str:
    """Convert connects to dot-bracket notation. Cannot represent pseudoknots."""
    alphabet = "".join(chr(ord("A") + i) for i in range(26))
    syms = ("([{<" + alphabet)[::-1]
    syms_conj = (")]}>" + alphabet.lower())[::-1]
    syms_set, syms_conj_set = set(syms), set(syms_conj)
    ret = ["."] * len(connects)
    for i, conn in enumerate(connects):
        pi = conn - 1
        if pi != -1 and pi >= i:
            counts = [0] * len(syms)
            for j in range(i + 1, pi):
                sym = ret[j]
                if sym in syms_set:
                    counts[syms.index(sym)] += 1
                elif sym in syms_conj_set:
                    counts[syms_conj.index(sym)] -= 1
            for idx, ct in enumerate(counts):
                if ct == 0:
                    ret[i] = syms[idx]
                    ret[pi] = syms_conj[idx]
    return "".join(ret)


def write_dbn(path: str, seq: str, connects: list[int]) -> None:
    with open(path, "w") as f:
        f.write(f"{seq}\n{connects2dbn(connects)}\n")
