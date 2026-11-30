"""Minimal FASTA I/O shared by every structRFM MCP script."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator


def read_fasta(path: str | Path) -> Iterator[tuple[str, str]]:
    """Yield (name, sequence) pairs from a FASTA file."""
    name, seq = None, []
    with open(path) as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    yield name, "".join(seq)
                name, seq = line[1:], []
            else:
                seq.append(line)
    if name is not None:
        yield name, "".join(seq)


def to_rna(seq: str) -> str:
    """Upper-case and convert DNA-style 'T' to RNA-style 'U', as structRFM expects."""
    return seq.upper().replace("T", "U")
