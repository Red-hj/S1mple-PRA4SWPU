"""BW A/B runner for hperf2: host-side slim candidates on top of host_trim.

Reuses compare_multi.py (same 5-case exact-mask validation + 8 balanced AB/BA pairs).
Candidates: trim_slim (drop unused kernel literal + skip explicit acc.free),
            trim_slim_all4 (trim_slim + the four hperf kernel patches).

Usage: python -I -B run_hperf2.py R15A.zip /path/to/data.npy new-report.json
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
_ALT = os.path.normpath(os.path.join(HERE, "..", "next"))
if not os.path.exists(os.path.join(HERE, "compare_multi.py")) and os.path.isdir(_ALT):
    sys.path.insert(0, _ALT)

import compare_multi as cm  # noqa: E402
import hperf_slim as hs  # noqa: E402

CANDIDATES = [
    ("trim_slim", hs.patch_trim_slim),
    ("trim_slim_all4", hs.patch_trim_slim_all4),
]

if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit("run_hperf2.py R15A.zip official/data.npy new-report.json")
    cm.CANDIDATES = list(CANDIDATES)
    cm.run(*sys.argv[1:])