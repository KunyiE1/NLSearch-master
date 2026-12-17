"""Common CPU-side residue vocabulary for MassNet pair caches and library search."""
from __future__ import annotations

import re
import numpy as np

# The order is part of the checkpoint. U is not unknown. I and L have identical
# canonical masses and intentionally share one ID. 0 is exclusively padding.
VOCABULARY = ("PAD", *"ACDEFGHIKMNPQRSTUVWY")
TOKEN_ID = {aa: i for i, aa in enumerate(VOCABULARY) if i}
TOKEN_ID["L"] = TOKEN_ID["I"]
RESIDUE_EMBEDDING_DIM = 8
_MASS_DELTA = re.compile(r"[+-](?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")


def encode_residues(annotated_sequence: str, max_pep_len: int) -> np.ndarray:
    """Tokenize signed-delta notation, without changing stored fragment masses.

    Leading terminal shifts and shifts on any residue are stripped. Like the
    mass encoder, align to the first max_pep_len residues, then pad on the right.
    """
    if max_pep_len <= 0:
        raise ValueError("max_pep_len must be positive")
    sequence = _MASS_DELTA.sub("", annotated_sequence)
    if not sequence:
        raise ValueError(f"No residues in {annotated_sequence!r}")
    try:
        values = [TOKEN_ID[aa] for aa in sequence]
    except KeyError as exc:
        raise ValueError(f"Unsupported token {exc.args[0]!r} in {annotated_sequence!r}") from exc
    out = np.zeros(max_pep_len, dtype=np.int64)
    n = min(len(values), max_pep_len)
    out[:n] = values[:n]
    return out
