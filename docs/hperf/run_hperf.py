"""BW A/B runner for the hperf candidate set.

Thin wrapper: reuses compare_multi.py's A/B harness (5-group exact-mask validation + 8 balanced
new-process AB/BA timing pairs per candidate) with CANDIDATES taken from hperf_patches.py.

Usage: python -I -B run_hperf.py R15A.zip /path/to/data.npy new-report.json
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_ALT = os.path.normpath(os.path.join(HERE, "..", "next"))
if not os.path.exists(os.path.join(HERE, "compare_multi.py")) and os.path.isdir(_ALT):
    sys.path.insert(0, _ALT)

import compare_multi as cm  # noqa: E402
import hperf_patches as hp  # noqa: E402
import host_trim  # noqa: E402

CANDIDATES = [
    ("trim", host_trim.patch_trim),
    ("s1g", hp.patch_s1g),
    ("s2g", hp.patch_s2g),
    ("mhsa40", hp.patch_mhsa40),
    ("lin8", hp.patch_lin8),
]

if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("run_hperf.py R15A.zip official/data.npy new-report.json")
    cm.CANDIDATES = list(CANDIDATES)
    cm.run(*sys.argv[1:])