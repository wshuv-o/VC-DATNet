"""Download more ToL derivatives subjects (02-10) in background."""
import os
import openneuro, sys

subs = sys.argv[1:] or ["sub-02", "sub-03", "sub-04", "sub-05",
                        "sub-06", "sub-07", "sub-08", "sub-09", "sub-10"]
for s in subs:
    print(f"=== {s} ===", flush=True)
    try:
        openneuro.download(
            dataset="ds003626", tag="2.1.2",
            target_dir=os.environ.get("DS003626_DIR", "./data/ds003626"),
            include=[f"derivatives/{s}"],
        )
    except Exception as e:
        print(f"  {s} failed: {e}", flush=True)
print("[done] all subjects requested")
