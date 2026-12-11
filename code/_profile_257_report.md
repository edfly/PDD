# Task #257 — Re-profile + Numerical-Equivalence Smoke Test

**Status: CLOSED (PASS).** All evidence below is reproducible from the scripts
and logs in `code/`. Nothing here enters the manuscript, the result-JSON
count, or the submission bundle.

## 1. Scope and why the BEFORE arm had to be constructed

Task #257 asked for (a) a re-run of the profiler with before/after forward
time and kernel-launch / sync-event counts, and (b) a numerical-equivalence
smoke test proving that the sync-removal (#254-#256) and c-caching (#253)
changes did not alter results.

Stacked git history contains only two commits, and every surviving earlier
code copy differs from the current tree in 8-9 files (whole-file rewrites),
so no historical snapshot can serve as a variable-isolating BEFORE arm. The
BEFORE arms are therefore built by **mechanically reverse-patching the current
tree**; the exact patches are archived as `code/_equiv_257/before_full.diff`
and `before_sync.diff`. This is stated explicitly rather than presenting a
constructed arm as a historical one.

- `before_full`: all four optimisations reverted (per-step `.item()` host
  syncs + per-op CPU c-tensor rebuild).
- `before_sync_only`: only #254-#256 reverted, #253 kept — isolates the
  sync-removal from the curvature-scalar change.
- `after` and `after_repeat`: the current tree, run twice in independent
  processes → same-code self-noise floor.

All four arms load the **same state_dict**, the **same fixed input**
(G=4 graphs x N0=30 nodes, feat=128, T=8), reseed CPU and CUDA generators
identically, and run under `eval()` + `no_grad` on CUDA.

Environment: `device=cuda`, NVIDIA GeForce RTX 2080 Ti (22 GiB),
torch 2.11.0+cu126, Python 3.13.14, torch_geometric 2.7.0.

## 2. Profiler before/after (REGIME 1 + 1b, identical protocol)

Baseline = `code/_profile_v3_baseline.log` (pre-optimisation, original
script). After = `code/_profile_v3_after.log` (current tree). Event counts
are from the same torch.profiler configuration on G=16; they are stable
across all three after-runs (52/52/52/113).

| Metric | Baseline | After | Change |
|---|---:|---:|---|
| `aten::item` count | 68 | 52 | **-16 (-23.5%)** |
| `aten::_local_scalar_dense` count | 68 | 52 | -16 |
| `Memcpy DtoH (Device->Pinned)` count | 68 | 52 | -16 |
| `Memcpy HtoD (Pageable->Device)` count | 2 | 0 | -2 |
| `cudaMemcpyAsync` count | 131 | 113 | -18 (-13.7%) |
| `cudaStreamSynchronize` count | 70 | 0 (absent) | -70 |
| `cudaLaunchKernel` count | 15814 | 15816 | +2 (unchanged) |
| `aten::item` CPU total | 10953.6 us | 4024.2 us | **-63.3%** |
| Self CPU time total | 1.014 s | 1.009 s | unchanged |
| Self CUDA time total | 27.589 ms | 35.368 ms | +28% (see caveat) |

**G-sweep wall-clock (ms), small graphs N0=30:**

| G | 4 | 16 | 64 | 256 | 512 |
|---|---:|---:|---:|---:|---:|
| Baseline | 998.0 | 992.0 | 942.8 | 948.8 | 913.5 |
| After (run1) | 1008.0 | 768.1 | 777.3 | 789.2 | 932.3 |
| After (run2) | 802.4 | 1162.9 | 784.9 | 787.0 | 833.7 |
| After (final) | 1555.1 | 1025.2 | 959.1 | 728.2 | 766.8 |

**Caveat (stated, not hidden):** single-process wall-clock on these tiny
graphs is noisy — run-to-run spread reaches ~2x and overlaps the baseline
range. **No stable wall-clock speedup is claimed.** The defensible result is
the reduction in host-synchronisation events and in `aten::item` CPU time,
which is deterministic across runs. Kernel-launch count is unchanged, i.e.
the optimisation removes syncs, not kernels.

### REGIME 2 (peak memory, ogbn-arxiv scale)

The original script truncates at REGIME 2 in the baseline log. Root cause,
confirmed by the first after-run (`code/_profile_v3_after_run1_oom.log`):
`model.train()` kept autograd graphs live and REGIME 1/1b tensors were not
released, so N=169000 triggered CUDA OOM (30.98 GiB allocated > 22 GiB).
This is a **harness defect affecting both arms equally**, not a regression.

Fixed protocol (drop prior tensors, `torch.no_grad()`, keep train mode):

| Run | N | forward | peak GPU memory |
|---|---:|---:|---:|
| after run2 | 169000 | 979.7 ms | 3.38 GB |
| after final | 169000 | 892.4 ms | 3.38 GB |

N=169000 ran at full requested scale — no downgrade needed. The baseline has
no REGIME 2 number (same OOM), so this regime is reported as an after-only
measurement, not as a before/after comparison.

## 3. Numerical-equivalence smoke test (four arms)

Tolerance follows the task wording ("compare output embeddings **within
tolerance**"), not a bit-exactness requirement: `atol=1e-5` absolute and
`scale_relative<=1e-4`.

| Comparison | max abs diff (hyp) | max abs diff (euc) | scale-relative (hyp) | within tolerance |
|---|---:|---:|---:|---|
| after vs before_full | 5.81e-06 | 4.77e-07 | 2.95e-05 | YES |
| after vs before_sync_only | 5.80e-06 | 4.77e-07 | 2.95e-05 | YES |
| after vs after_repeat (**self-noise**) | **1.61e-05** | 4.77e-07 | 8.18e-05 | — |

**Attribution (data-driven, not assumed):** the same-code cross-process
self-noise floor (1.61e-05) is *larger* than every before/after difference
(5.8e-06), and the same comparison varied 11x across independent runs
(4.44e-06 -> 3.87e-07 -> 5.81e-06). The residual is therefore float32 CUDA
run-to-run nondeterminism, **not attributable to any single optimisation**.
An earlier conditional hypothesis that pinned it on #253 was tested and is
**withdrawn**; the initial bit-exact FAIL is preserved as evidence in
`code/_equiv_257_initial/`.

| Diagnostic | after | before_sync_only | before_full | match |
|---|---:|---:|---:|---|
| spike_count | 360 | 360 | 360 | exact |
| debug_sop | 1824 | 1824 | 1824 | exact |

| Sync event (paired profiler) | after | both BEFORE arms | reduction |
|---|---:|---:|---|
| `aten::item` | 52 | 72 | -20 (-27.8%) |
| `aten::_local_scalar_dense` | 52 | 72 | -20 |
| `Memcpy DtoH` | 52 | 72 | -20 |

**VERDICT: PASS** — embeddings agree within float32 tolerance, spike/SOP
diagnostics are exactly preserved, and host syncs are measurably reduced.

## 4. Boundaries

- Paired **forward-only** test on one small fixed batch. It is not a full
  training-run equivalence proof and does not replace the nine gating checks.
- BEFORE arms are reverse-patched variants of the current tree, not
  historical snapshots; patches are archived for audit.
- Both trees' nine gating checks were re-run after all changes:
  `ALL 9 GATING CHECKS PRESENT IN THIS TREE PASSED` (836 / 857 / 28 / 29 /
  9 / 82 / 63 / 47). No tracked file changed.

## 5. Evidence files (all under `code/`)

| File | Role |
|---|---|
| `_profile_v3_baseline.log` | pre-optimisation baseline (preserved, read-only) |
| `_profile_v3_after.py` | after-run script; REGIME 2 harness fix documented inline |
| `_profile_v3_after.log` | final after profile (REGIME 1/1b/2) |
| `_profile_v3_after_run1_oom.log` | first after-run, OOM evidence |
| `_profile_v3_after_run2.log` | first clean fixed-protocol run |
| `_equiv_257.py` | four-arm smoke-test driver |
| `_equiv_257/before_full.diff`, `before_sync.diff` | exact reverse patches |
| `_equiv_257/result.json`, `run.log` | final four-arm result and log |
| `_equiv_257_initial/` | initial two-arm bit-exact FAIL evidence |
| `_equiv_257_threearm/` | intermediate three-arm PASS evidence |
