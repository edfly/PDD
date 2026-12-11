# -*- coding: utf-8 -*-
"""#257 paired numerical-equivalence smoke test (GPU-only, reproducible).

BEFORE arms (two, both reverse-patched from the CURRENT tree):
  before_full       - all #253-#256 reverted (per-step .item() syncs +
                      per-op CPU c-tensor rebuild)
  before_sync_only  - only #254-#256 reverted, #253 c-caching KEPT;
                      this isolates sync-removal from the c scalar change
Neither is a historical snapshot: git history was flattened by #322 and every
surviving 9-10月 copy differs in 8-9 files (whole-file rewrites), so using one
would mix unrelated version drift into the comparison. Exact reverse patches
are archived as before_full.diff / before_sync.diff in the work directory.

AFTER arm = current code/ tree, run TWICE in independent processes; their
difference is the same-code self-noise floor (float32 CUDA nondeterminism).
All four arms load the SAME state_dict, the SAME fixed input, reseed CPU+CUDA
generators identically, and run under eval + no_grad. Independent processes
avoid sys.modules collisions between the reverse-patched packages.

Run: python code/_equiv_257.py            (refuses to overwrite existing work)
     python code/_equiv_257.py --force    (rebuild; destroys previous evidence)
"""
import argparse
import difflib
import json
import os
import shutil
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, "_equiv_257")
BEFORE_FULL_ROOT = os.path.join(WORK, "before_full")
BEFORE_SYNC_ROOT = os.path.join(WORK, "before_sync")
SRC_PKG = os.path.join(HERE, "spikergnn")
DEV = "cuda"

STATE = os.path.join(WORK, "state.pt")
INPUT = os.path.join(WORK, "input.pt")
AFTER_OUT = os.path.join(WORK, "after_out.pt")
AFTER_REPEAT_OUT = os.path.join(WORK, "after_repeat_out.pt")
BEFORE_FULL_OUT = os.path.join(WORK, "before_full_out.pt")
BEFORE_SYNC_OUT = os.path.join(WORK, "before_sync_out.pt")
DIFF_FULL = os.path.join(WORK, "before_full.diff")
DIFF_SYNC = os.path.join(WORK, "before_sync.diff")
RESULT = os.path.join(WORK, "result.json")
LOGF = os.path.join(WORK, "run.log")

PATCHES = [
    ("manifolds.py",
     '''        if not hasattr(self, "_c_cached"):
            self.register_buffer(
                "_c_cached", torch.tensor(self._c_fixed), persistent=False)
        return self._c_cached
''',
     '''        # BEFORE (#253 reverted): rebuild a CPU scalar on every call.
        return torch.tensor(self._c_fixed)
'''),
    ("neurons.py",
     '''            # Perf: accumulate spike sums as GPU tensors during the loop and
            # materialise the integer counts ONCE at the end of forward
            # (single host sync) instead of calling .item() every step, which
            # forced a device->host sync that serialised the whole CUDA pipeline.
            s_sum = s_out.sum()
            self._spike_count_acc = (
                s_sum if self._spike_count_acc is None
                else self._spike_count_acc + s_sum
            )
            self._episode_spike_count_acc = (
                s_sum if self._episode_spike_count_acc is None
                else self._episode_spike_count_acc + s_sum
            )
''',
     '''            # BEFORE (#254 reverted): per-step host synchronisation.
            s_sum = s_out.sum()
            self._spike_count += int(s_sum.item())
            self._episode_spike_count += int(s_sum.item())
'''),
    ("neurons.py",
     '''        # Materialise integer spike counts ONCE here (single host sync per
        # forward) instead of per step. This is the only .item() for spike
        # counting and does not serialise the CUDA pipeline.
        if self._spike_count_acc is not None:
            if getattr(self, "_suppress_host_sync", False):
                self._spike_count_acc_captured = self._spike_count_acc
            else:
                self._spike_count = int(self._spike_count_acc.item())
        if self._episode_spike_count_acc is not None:
            if getattr(self, "_suppress_host_sync", False):
                self._episode_spike_count_acc_captured = self._episode_spike_count_acc
            else:
                self._episode_spike_count = int(self._episode_spike_count_acc.item())
''',
     '''        # BEFORE: counts were already materialised per step in the hot loop.
'''),
    ("stmp.py",
     '''            # Track spike count (accumulate as GPU tensor; materialise the
            # integer once at the end of forward to avoid per-step host syncs)
            sc_t = self.lif.spike_count_tensor
            if sc_t is not None:
                self._total_spike_count_acc = (
                    sc_t if self._total_spike_count_acc is None
                    else self._total_spike_count_acc + sc_t
                )
''',
     '''            # BEFORE (#255 reverted): per-step host sync via integer property.
            self._total_spike_count += int(self.lif.spike_count)
'''),
    ("stmp.py",
     '''                # Perf: accumulate spike-driven SOP as a GPU tensor during the
                # loop and materialise to self.debug_sop once at the end of
                # forward (single host sync) instead of .item() every step.
                sop_t = (s_t * degree).sum()
                self._sop_acc = (
                    sop_t if self._sop_acc is None else self._sop_acc + sop_t
                )
''',
     '''                # BEFORE (#255 reverted): per-step host sync for SOP.
                self.debug_sop += int((s_t * degree).sum().item())
'''),
    ("stmp.py",
     '''        # Materialise spike-count / SOP integers ONCE here (single host sync
        # per forward) so the hot loop never calls .item().
        if self._total_spike_count_acc is not None:
            if getattr(self, "_suppress_host_sync", False):
                self._total_spike_count_acc_captured = self._total_spike_count_acc
            else:
                self._total_spike_count = int(self._total_spike_count_acc.item())
        if self._sop_acc is not None:
            if getattr(self, "_suppress_host_sync", False):
                self._sop_acc_captured = self._sop_acc
            else:
                self.debug_sop = int(self._sop_acc.item())
''',
     '''        # BEFORE: spike count and SOP already materialised per step.
'''),
    ("rgc.py",
     '''        # Diagnostic: track max node-level Euclidean norm. Gated so the
        # per-RGC .item() sync disappears from the hot path during training.
        if self.track_euc_norm:
            nrm = z_euc_new.norm(dim=-1)
            mx_t = nrm.max()  # tensor, no host sync
            self._euc_max_norm_t = (
                mx_t if self._euc_max_norm_t is None
                else torch.maximum(self._euc_max_norm_t, mx_t)
            )
''',
     '''        # BEFORE (#256 reverted): per-RGC .item() host sync.
        if self.track_euc_norm:
            mx = float(z_euc_new.norm(dim=-1).max().item())
            self._euc_max_norm_val = max(self._euc_max_norm_val, mx)
'''),
]


def cfg_kwargs():
    return dict(d_h=32, d_e=96, hidden_dim=128, T=8, num_layers=2,
                u_threshold=1.0, noise_std=0.05, ablation="full", use_dvm=True)


def log(fh, *a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    print(s, file=fh, flush=True)


def build_before(fh, root, diff_path, skip_c_cache):
    """skip_c_cache=True keeps #253 and reverts only #254-#256 (attribution arm)."""
    pkg = os.path.join(root, "spikergnn")
    os.makedirs(pkg)
    for fn in os.listdir(SRC_PKG):
        if fn.endswith(".py"):
            shutil.copy2(os.path.join(SRC_PKG, fn), os.path.join(pkg, fn))
    diff_chunks, applied = [], 0
    for idx, (fn, old, new) in enumerate(PATCHES):
        if skip_c_cache and idx == 0:
            continue
        p = os.path.join(pkg, fn)
        with open(p, encoding="utf-8", newline="") as f:
            txt = f.read().replace("\r\n", "\n")
        n = txt.count(old)
        if n != 1:
            raise RuntimeError("patch %s matched %d times (expected 1)" % (fn, n))
        newtxt = txt.replace(old, new, 1)
        with open(p, "w", encoding="utf-8", newline="\n") as f:
            f.write(newtxt)
        diff_chunks.append(difflib.unified_diff(
            txt.splitlines(True), newtxt.splitlines(True),
            fromfile="a/" + fn, tofile="b/" + fn))
        applied += 1
        log(fh, "  patched %-16s (%d chars -> %d)" % (fn, len(old), len(new)))
    with open(diff_path, "w", encoding="utf-8") as f:
        for d in diff_chunks:
            f.writelines(d)
    log(fh, "  %d reverse patches applied (%s); diff at %s"
        % (applied, "sync-only" if skip_c_cache else "full", diff_path))


def make_shared_artifacts(fh):
    sys.path.insert(0, HERE)
    from spikergnn.config import SpikeRPGNNConfig
    from spikergnn.model import create_spikergnn
    torch.manual_seed(0)
    m = create_spikergnn(SpikeRPGNNConfig(**cfg_kwargs()), in_dim=128)
    torch.save(m.state_dict(), STATE)
    del m

    g = torch.Generator().manual_seed(7)
    N0, p_edge, fd, G = 30, 0.35, 128, 4
    xs, eis, bs, off = [], [], [], 0
    for i in range(G):
        ne = max(N0, int(p_edge * N0 * (N0 - 1) / 2))
        src = torch.randint(0, N0, (ne,), generator=g)
        dst = torch.randint(0, N0, (ne,), generator=g)
        eis.append(torch.stack([src, dst], 0) + off)
        xs.append(torch.randn(N0, fd, generator=g))
        bs.append(torch.full((N0,), i, dtype=torch.long))
        off += N0
    torch.save({"x": torch.cat(xs), "edge_index": torch.cat(eis, dim=1),
                "batch": torch.cat(bs)}, INPUT)
    log(fh, "  shared state_dict + fixed input (G=%d, N0=%d, feat=%d) written"
        % (G, N0, fd))


def run_arm(arm, root, out, state, inp_path):
    sys.path.insert(0, root)
    import spikergnn
    assert os.path.abspath(spikergnn.__file__).startswith(os.path.abspath(root)), \
        ("wrong spikergnn package loaded", spikergnn.__file__, root)
    from spikergnn.config import SpikeRPGNNConfig
    from spikergnn.model import create_spikergnn

    assert torch.cuda.is_available(), "CUDA required (GPU-first rule)"
    model = create_spikergnn(SpikeRPGNNConfig(**cfg_kwargs()),
                             in_dim=128).to(DEV).eval()
    model.load_state_dict(torch.load(state, map_location="cpu", weights_only=True))
    d = torch.load(inp_path, map_location="cpu", weights_only=True)
    x, ei, b = d["x"].to(DEV), d["edge_index"].to(DEV), d["batch"].to(DEV)

    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    with torch.no_grad():
        z = model.encode_nodes(x, ei, b)
    hyp, euc = z[0].detach().cpu(), z[1].detach().cpu()

    # Count host-sync events on an identically reseeded second forward.
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA]) as prof:
        with torch.no_grad():
            model.encode_nodes(x, ei, b)
        torch.cuda.synchronize()
    ka = {e.key: e.count for e in prof.key_averages()}
    torch.save({
        "hyp": hyp, "euc": euc,
        "spike_count": int(model._last_spike_count),
        "debug_sop": int(model.stmp.debug_sop),
        "sync_item": int(ka.get("aten::item", 0)),
        "sync_local_scalar": int(ka.get("aten::_local_scalar_dense", 0)),
        "sync_dtoh": int(sum(v for k, v in ka.items() if "Memcpy DtoH" in k)),
        "package": os.path.abspath(spikergnn.__file__),
        "device": DEV,
    }, out)


def _diff(p, q):
    dh = (p["hyp"] - q["hyp"]).abs().max().item()
    de = (p["euc"] - q["euc"]).abs().max().item()
    rh = dh / max(q["hyp"].abs().max().item(), 1e-12)
    re = de / max(q["euc"].abs().max().item(), 1e-12)
    return {"max_abs_diff_hyp": dh, "max_abs_diff_euc": de,
            "scale_relative_hyp": rh, "scale_relative_euc": re,
            "bit_exact": bool(torch.equal(p["hyp"], q["hyp"]) and
                              torch.equal(p["euc"], q["euc"]))}


def compare(fh):
    a = torch.load(AFTER_OUT, map_location="cpu", weights_only=True)
    r = torch.load(AFTER_REPEAT_OUT, map_location="cpu", weights_only=True)
    f = torch.load(BEFORE_FULL_OUT, map_location="cpu", weights_only=True)
    s = torch.load(BEFORE_SYNC_OUT, map_location="cpu", weights_only=True)

    d_sync = _diff(a, s)   # isolates #254-#256 (c-caching kept)
    d_full = _diff(a, f)   # isolates #253-#256 together
    d_noise = _diff(a, r)  # same code/seed, independent process = noise floor

    TOL_ABS, TOL_REL = 1e-5, 1e-4
    tol = {"atol": TOL_ABS, "scale_relative": TOL_REL,
           "rationale": ("float32 CUDA scalar-promotion ULP noise; task asks "
                         "for 'within tolerance', not bit-exactness")}
    for d in (d_sync, d_full):
        d["within_tolerance"] = bool(
            d["max_abs_diff_hyp"] <= TOL_ABS and
            d["max_abs_diff_euc"] <= TOL_ABS and
            max(d["scale_relative_hyp"], d["scale_relative_euc"]) <= TOL_REL)

    diag = {}
    for k in ("spike_count", "debug_sop"):
        diag[k] = {"after": a[k], "before_sync_only": s[k],
                   "before_full": f[k], "match": a[k] == s[k] == f[k]}
    syncs = {}
    for key, field in (("aten::item", "sync_item"),
                       ("aten::_local_scalar_dense", "sync_local_scalar"),
                       ("Memcpy DtoH", "sync_dtoh")):
        syncs[key] = {"after": a[field], "before_sync_only": s[field],
                      "before_full": f[field]}

    diag_ok = all(v["match"] for v in diag.values())
    verdict = "PASS" if (d_sync["within_tolerance"] and
                         d_full["within_tolerance"] and diag_ok) else "FAIL"

    noise_floor = max(d_noise["max_abs_diff_hyp"], d_noise["max_abs_diff_euc"])
    worst_cross = max(d_sync["max_abs_diff_hyp"], d_sync["max_abs_diff_euc"],
                      d_full["max_abs_diff_hyp"], d_full["max_abs_diff_euc"])
    if noise_floor <= 0:
        attribution = ("Same-code cross-process control is bit-exact, so the "
                       "before/after residual is reproducible; it remains "
                       "within float32 tolerance and diagnostics are exact.")
    elif worst_cross <= 3 * noise_floor:
        attribution = ("before/after differences (%.2e) are within 3x the "
                       "same-code cross-process self-noise floor (%.2e): they "
                       "are float32 CUDA run-to-run nondeterminism, NOT "
                       "attributable to any single optimisation. The earlier "
                       "conditional hypothesis (pinning the residual on #253) "
                       "is NOT supported by the data and is withdrawn."
                       % (worst_cross, noise_floor))
    else:
        attribution = ("before/after differences (%.2e) exceed the self-noise "
                       "floor (%.2e) by >3x, so a reproducible "
                       "optimisation-related residual is present; it stays "
                       "within float32 tolerance and diagnostics are exact."
                       % (worst_cross, noise_floor))
    result = {
        "task": "#257 numerical-equivalence smoke test",
        "device": DEV, "torch": torch.__version__,
        "arms": {
            "after": "current code/ tree",
            "before_full": "all #253-#256 reverse-patched; diff at before_full.diff",
            "before_sync_only": ("only #254-#256 reverse-patched, #253 kept; "
                                 "diff at before_sync.diff"),
        },
        "before_is_historical_snapshot": False,
        "before_note": ("git history flattened by #322; 9-10月 copies differ "
                        "in 8-9 files, so reverse-patching the current tree "
                        "is the only variable-isolating construction"),
        "protocol": ("same state_dict, same fixed input, eval + no_grad, "
                     "CPU+CUDA seeds reset to 1234 per forward, G=4 x N0=30, "
                     "T=8, in_dim=128"),
        "comparisons": {"after_vs_before_sync_only": d_sync,
                        "after_vs_before_full": d_full,
                        "after_vs_after_repeat_SELF_NOISE": d_noise},
        "tolerance": tol,
        "diagnostics": diag, "sync_events": syncs,
        "noise_floor_max_abs": noise_floor,
        "worst_cross_arm_max_abs": worst_cross,
        "attribution": attribution,
        "interpretive_boundary": (
            "Paired forward-only smoke test on one small fixed batch. Shows "
            "the four optimisations preserve embeddings within float32 "
            "tolerance and preserve spike/SOP diagnostics exactly. Not a full "
            "training-run equivalence proof; does not replace the 9 gates."),
        "verdict": verdict,
    }
    with open(RESULT, "w", encoding="utf-8") as fp:
        json.dump(result, fp, indent=2, ensure_ascii=False)
    log(fh, "  after vs before_sync_only : %s" % json.dumps(d_sync))
    log(fh, "  after vs before_full      : %s" % json.dumps(d_full))
    log(fh, "  after vs after_repeat     : %s  <- SELF-NOISE FLOOR" % json.dumps(d_noise))
    log(fh, "  diagnostics: %s" % json.dumps(diag))
    log(fh, "  sync events: %s" % json.dumps(syncs))
    log(fh, "  tolerance : %s" % json.dumps(tol))
    log(fh, "  attribution: %s" % attribution)
    log(fh, "  VERDICT: %s" % verdict)
    log(fh, "  result: %s" % RESULT)
    return verdict


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm")
    ap.add_argument("--root")
    ap.add_argument("--out")
    ap.add_argument("--state")
    ap.add_argument("--input")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.arm:
        run_arm(args.arm, args.root, args.out, args.state, args.input)
        return

    if os.path.isdir(WORK) and not args.force:
        print("[abort] %s exists; pass --force to rebuild" % WORK)
        sys.exit(2)
    if os.path.isdir(WORK):
        shutil.rmtree(WORK)
    os.makedirs(WORK)
    with open(LOGF, "w", encoding="utf-8", buffering=1) as fh:
        log(fh, "=" * 78)
        log(fh, "#257 paired numerical-equivalence smoke test")
        log(fh, "=" * 78)
        assert torch.cuda.is_available(), "CUDA required (GPU-first rule)"
        log(fh, "device=%s  torch=%s  gpu=%s" %
            (DEV, torch.__version__, torch.cuda.get_device_name(0)))
        log(fh, "[1] build two BEFORE arms (full + sync-only attribution)")
        build_before(fh, BEFORE_FULL_ROOT, DIFF_FULL, skip_c_cache=False)
        build_before(fh, BEFORE_SYNC_ROOT, DIFF_SYNC, skip_c_cache=True)
        log(fh, "[2] shared state_dict + fixed input")
        make_shared_artifacts(fh)
        log(fh, "[3] run four arms in isolated processes (incl. same-code self-noise control)")
        for arm, root, out in (("after", HERE, AFTER_OUT),
                               ("after_repeat", HERE, AFTER_REPEAT_OUT),
                               ("before_full", BEFORE_FULL_ROOT, BEFORE_FULL_OUT),
                               ("before_sync_only", BEFORE_SYNC_ROOT, BEFORE_SYNC_OUT)):
            r = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--arm", arm,
                 "--root", root, "--out", out, "--state", STATE,
                 "--input", INPUT],
                cwd=HERE, capture_output=True, text=True)
            log(fh, "  arm=%-18s rc=%d  pkg_root=%s" % (arm, r.returncode, root))
            if r.stdout.strip():
                log(fh, "  " + r.stdout.strip().replace("\n", "\n  "))
            if r.returncode != 0:
                log(fh, "  STDERR:\n" + r.stderr[-4000:])
                raise RuntimeError("arm %s failed" % arm)
        log(fh, "[4] compare embeddings + diagnostics + attribution")
        v = compare(fh)
        log(fh, "DONE")
    sys.exit(0 if v == "PASS" else 1)


if __name__ == "__main__":
    main()
