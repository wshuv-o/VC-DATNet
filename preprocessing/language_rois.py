"""Shared language-network ROIs (Desikan-Killiany atlas labels).

Used by source_localize_{tol,bispeech,syncspeech}.py.
"""

LANGUAGE_ROIS = [
    # Broca's area - left inferior frontal gyrus
    "parsopercularis-lh", "parstriangularis-lh", "parsorbitalis-lh",
    # Wernicke / Auditory - left superior temporal
    "superiortemporal-lh", "bankssts-lh",
    "transversetemporal-lh", "transversetemporal-rh",
    # Right hemisphere homologues
    "parsopercularis-rh", "superiortemporal-rh",
    # Motor / Premotor
    "precentral-lh", "precentral-rh",
    "postcentral-lh", "postcentral-rh",
    # SMA / midline (frontal pole captures medial)
    "paracentral-lh", "paracentral-rh",
    # Parietal language areas
    "supramarginal-lh", "supramarginal-rh",
    "inferiorparietal-lh",
    # Middle temporal (semantic)
    "middletemporal-lh", "middletemporal-rh",
]
