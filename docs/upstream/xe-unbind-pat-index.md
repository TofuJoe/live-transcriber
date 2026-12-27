# For the xe team: intel-compute-runtime never unmaps on Gen12 under xe

**Action:** carry `compute-runtime-262951d28c.patch` (next to this file) in the
`intel-compute-runtime` / `intel-opencl` package, or move to the first release
that contains it. **It is a userspace driver patch, not a kernel patch.** No xe
change is needed: the kernel is right to reject the call.

| | |
|---|---|
| Upstream fix | [intel/compute-runtime 262951d28c](https://github.com/intel/compute-runtime/commit/262951d28c), "fix: use bound PAT index for vm unbind", Mateusz Jablonski, 2026-11-10, NEO-11080 |
| Missing from | 26.44.40734.8 (newest release on 2026-12-26) and the installed 26.40.40196.17 |
| Applies to | both of those tags, offsets/fuzz only (`patch --dry-run`; not built or run here) |
| Seen on | Alder Lake-P Iris Xe `8086:46a6`, `xe.force_probe=46a6`, 7.4.0-rc3-gaecad1dd420b |

## Symptom

GPU memory (`GPUActive`) grows for as long as an OpenCL process runs and is freed
only when it exits. drm fdinfo does not show it, because the handles are closed.
Dictation leaked ~97 MB per phrase; on 2026-12-26 the total reached 12.4 GB of 15 GB
and gpu-oom-guard, seeing no owner, killed Teams and a container instead.

## Cause

1. `IoctlHelperXe::xeVmBind()` on unbind asks gmmlib for a PAT index:
   `cachePolicyGetPATIndex(nullptr, ...)`.
2. On Gen12 that is the base-class stub in `GmmCachePolicyCommon.cpp`, which always
   returns `GMM_PAT_ERROR`. It is cast unchecked to `pat_index = 0xffff`.
3. `vm_bind_ioctl_check_args()` returns `-EINVAL` (`pat_index >= xe->pat.n_entries`).
   Same check in v7.3, v7.4-rc3 and master.
4. The driver tries three times, then closes the GEM handle. The VMA still holds the
   buffer, so its pages stay allocated until the VM is destroyed.

## Evidence

- ioctl trace of one phrase: 100 GEM closes, 86 maps, 0 successful unmaps, 258
  (3 x 86) failed `VM_BIND`s. Failing call: `op=UNMAP pat_index=65535`, `EINVAL`.
- Rewriting only `pat_index` to 0 on those calls: no failures.
- Same with compute-runtime 26.35 and 26.40, and gmmlib 22.10.0, 22.10.2 and 22.11.0.

Quick check on any machine, while an OpenCL program is running:
`strace -f -e trace=ioctl -p PID 2>&1 | grep 'XE_VM_BIND.*EINVAL'`

## Until then

`src/xe-unbind-fix.c` is an `LD_PRELOAD` shim that does that rewrite, for the
dictation worker only. Other OpenCL programs on this machine still have the bug.
Once the driver is patched, delete the shim, `XE_FIX` in `src/dictate-server.py`
and its `gcc` line in `install.sh`.
