"""Download EEG-only files from OpenNeuro ds006033 (SyncSpeech). Skips fMRI."""
import os as _os
import openneuro

TARGET = _os.environ.get("DS006033_DIR", "./data/ds006033")

import sys
SUBS = sys.argv[1:] if len(sys.argv) > 1 else ["sub-01"]
# In ds006033, EEG sits under ses-02/eeg/ only (ses-01 is fMRI-only for sub-01)
# Different subjects might use different session names — query metadata first
import openneuro._download as _D
_md = _D._get_download_metadata(dataset_id="ds006033", tag=None, max_retries=2)
includes = []
for f in _md.files:
    if not any(f.filename.startswith(s + "/") for s in SUBS):
        continue
    fn = f.filename
    if "/eeg/" in fn and (fn.endswith(".eeg") or fn.endswith(".vhdr")
                         or fn.endswith(".vmrk") or fn.endswith("_eeg.json")
                         or fn.endswith("_events.tsv")):
        includes.append(fn)
print(f"  -> {len(includes)} EEG files selected:")
for inc in includes: print(f"     {inc}")

print(f"[setup] target: {TARGET}")
print(f"[setup] {len(includes)} include patterns")

openneuro.download(
    dataset="ds006033",
    target_dir=TARGET,
    include=includes,
)
print("\n[done] ds006033 EEG-only download complete")
