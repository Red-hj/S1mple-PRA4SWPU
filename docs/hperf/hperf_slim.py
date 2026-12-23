"""Guarded wrappers around slim_entry.py (authored by the local-bench session) for BW A/B.

Why the guard: the BW A/B harness applies every candidate patch to BOTH submission/main.py
(runtime) and submission/build_kernel.py (build-time, holds its own copy of Q11_KERNEL_SRC).
`slim_entry.patch_drop_kernel_literal` would delete the kernel source from build_kernel.py
and break the AOT build, so it must only ever touch the runtime module (the one with
`def read_nhw(` / `def run_buffers(`).

Candidates exposed (all src -> src, idempotent):
  patch_nofree         : drop `acc.free(slab)` in run_buffers (main only)
  patch_trim_slim      : host_trim + drop literal + nofree (main); build_kernel untouched
  patch_trim_slim_all4 : trim + s1g + s2g + mhsa40 + lin8 + drop literal + nofree (main),
                         kernels still injected into build_kernel.py so device.bin has them
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import host_trim
import hperf_patches as hp
import slim_entry as sl


def _is_runtime_main(src):
    return ("def read_nhw(" in src) and ("def run_buffers(" in src)


def _once(s, a, b):
    n = s.count(a)
    if n != 1:
        raise ValueError("hperf_slim anchor count %d: %r" % (n, a[:80]))
    return s.replace(a, b)


def patch_lit(src):
    if not _is_runtime_main(src) or "Q11_KERNEL_SRC" not in src:
        return src
    return sl.patch_drop_kernel_literal(src)


def patch_nofree(src):
    if not _is_runtime_main(src):
        return src
    return sl.patch_nofree(src)


def patch_trim_slim(src):
    s = host_trim.patch_trim(src)
    s = patch_lit(s)
    s = patch_nofree(s)
    compile(s, "hperf_slim", "exec")
    return s


def patch_trim_slim_all4(src):
    s = host_trim.patch_trim(src)
    s = hp.patch_s1g(s)
    s = hp.patch_s2g(s)
    s = hp.patch_mhsa40(s)
    s = hp.patch_lin8(s)
    s = patch_lit(s)
    s = patch_nofree(s)
    compile(s, "hperf_slim_all4", "exec")
    return s


def self_test():
    if len(sys.argv) > 1:
        os.environ["R15A_ZIP"] = sys.argv[1]
    main = hp.load_r15a_src()
    bk = hp.load_r15a_src(member="submission/build_kernel.py")
    for name, fn in (("nofree", patch_nofree), ("trim_slim", patch_trim_slim),
                     ("trim_slim_all4", patch_trim_slim_all4)):
        m = fn(main)
        b = fn(bk)
        assert fn(m) == m and fn(b) == b, name + " not idempotent"
        compile(m, name, "exec")
        compile(b, name, "exec")
        if name == "nofree":
            assert "acc.free(slab)" not in m and b == bk
        if name == "trim_slim":
            assert b == bk and "Q11_KERNEL_SRC" not in m and "acc.free(slab)" not in m
        if name == "trim_slim_all4":
            assert "Q11_KERNEL_SRC" not in m and "acc.free(slab)" not in m
            for k in ("conv3x3_s1_relu_g_kernel", "conv3x3_s2_relu_g_kernel",
                      "mhsa_rel2d_hd40_kernel", "conv1x1_linear8_kernel"):
                assert k in b and k in m, k
        print("patch %-16s OK  main %d -> %d | build_kernel %d -> %d"
              % (name, len(main), len(m), len(bk), len(b)))


if __name__ == "__main__":
    self_test()