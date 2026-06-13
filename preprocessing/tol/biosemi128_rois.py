"""BioSemi-128 channel groupings into language-network ROIs.
Channel assignments follow Nieto et al.'s preprocessing helper
(github.com/N-Nieto/Inner_Speech_Dataset, lib/utils.py).
"""
from __future__ import annotations
import numpy as np


# ---- Nieto's published groupings (verbatim from his lib/utils.py) ----
NIETO_GROUPS = {
    "OCC_L":   ["A10", "A8", "D30", "A9"],
    "OCC_Z":   ["A22", "A23", "A24", "A15", "A28"],
    "OCC_R":   ["B12", "B5", "B6", "B7"],
    "FRONT_L": ["D6", "D5", "C32", "C31"],
    "FRONT_Z": ["C18", "C20", "C27", "C14"],
    "FRONT_R": ["C9", "C6", "C10", "C5"],
    "CENT_L":  ["D26", "D21", "D10", "D19"],
    "CENT_Z":  ["D15", "A1", "B1", "A2"],
    "CENT_R":  ["B16", "B24", "B29", "B22"],
    "P_Z":     ["A4", "A19", "A20", "A32", "A5"],
    "OP_Z":    ["A17", "A30", "A20", "A21", "A22"],
}

# ---- Neurolinguistic groupings (Broca, Wernicke, etc.) ----
# Derived from Biosemi128 -> 10-10 conversion. Channels selected to span
# the major inner-speech regions.
LANGUAGE_GROUPS = {
    "BROCA_L":         ["D5", "D6", "D7", "D8", "C31", "C32"],     # left IFG
    "WERNICKE_L":      ["D24", "D23", "D22", "A6", "A7"],          # left STG / TPJ
    "PREMOTOR_BIL":    ["D19", "D10", "D26", "D27", "B16", "B22", "C24"],  # bilateral premotor
    "AUDITORY_BIL":    ["D23", "D24", "B14", "B15", "B16"],        # auditory cortex
    "PARIETAL_L":      ["A6", "A7", "A18", "A19", "D31", "D32"],   # inferior parietal
    "SMA_MIDLINE":     ["C20", "C21", "C22", "C23"],               # supplementary motor area
    "FRONTAL_MIDLINE": ["C17", "C18", "C19", "C20"],               # Fz / AFz region
    "OCCIPITAL":       ["A10", "A11", "A22", "A23", "A28", "B5", "B6"],  # visual cortex
}


def get_channel_index(channel_names, label):
    """Find index of `label` in channel_names list."""
    try:
        return channel_names.index(label)
    except ValueError:
        return None


def make_roi_index_map(channel_names, groups=None):
    """Return dict[roi_name -> list[int]] of channel indices in each ROI.

    Channels not in any ROI are placed in the "OTHER" group.

    Parameters
    ----------
    channel_names : list[str]
        Channel names in the order they appear in the data array.
    groups : dict, optional
        Group definitions. Defaults to LANGUAGE_GROUPS.
    """
    if groups is None:
        groups = LANGUAGE_GROUPS

    used = set()
    roi_map = {}
    for roi, labels in groups.items():
        ix = [i for i, l in enumerate(channel_names) if l in labels]
        if ix:
            roi_map[roi] = ix
            used.update(ix)

    others = [i for i in range(len(channel_names)) if i not in used]
    if others:
        roi_map["OTHER"] = others
    return roi_map


def biosemi128_channel_names():
    """Generate the default Biosemi-128 channel labels (A1..A32, B1..B32, C1..C32, D1..D32)."""
    return [f"{letter}{i}" for letter in "ABCD" for i in range(1, 33)]


if __name__ == "__main__":
    chs = biosemi128_channel_names()
    roi = make_roi_index_map(chs, LANGUAGE_GROUPS)
    print(f"Total channels: {len(chs)}")
    for r, ix in roi.items():
        print(f"  {r:18s} ({len(ix):3d} ch): {[chs[i] for i in ix[:8]]}{'...' if len(ix)>8 else ''}")
