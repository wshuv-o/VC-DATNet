"""Download EEG-only files from OpenNeuro ds004196 (BISpeech). Skips fMRI."""
import os as _os
import openneuro

TARGET = _os.environ.get("DS004196_DIR", "./data/ds004196")

# Include patterns: EEG files only + dataset-level metadata + subject-level eeg subdirs.
# Exclude pattern is what openneuro-py uses to skip; we approximate by including
# only what we want.
includes = []
# IMPORTANT: in ds004196, EEG lives under sub-XX/ses-EEG/eeg/ specifically.
# fMRI is in ses-01/ses-02 (func/ + anat/ + fmap/) — skip these to save 1+ GB per subject.
for sub in ["sub-02", "sub-03", "sub-05"]:
    includes.append(f"{sub}/ses-EEG/eeg/sub-*_task-inner_channels.tsv")
    includes.append(f"{sub}/ses-EEG/eeg/sub-*_task-inner_eeg.bdf")
    includes.append(f"{sub}/ses-EEG/eeg/sub-*_task-inner_eeg.json")
    includes.append(f"{sub}/ses-EEG/eeg/sub-*_task-inner_events.tsv")

print(f"[setup] target: {TARGET}")
print(f"[setup] includes ({len(includes)}):")
for inc in includes:
    print(f"  + {inc}")
print()

openneuro.download(
    dataset="ds004196",
    target_dir=TARGET,
    include=includes,
)
print("\n[done] ds004196 EEG-only download complete")
