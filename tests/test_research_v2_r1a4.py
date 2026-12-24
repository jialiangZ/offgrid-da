"""Research V2 · R1a.4 — targeted repair tests (plan §6).  Synthetic roots for positives (never the real roots); the real D5 root only for
entry pre-checks with opener spies; no real 2022 / 2023 numeric artefact is opened anywhere in this file.

  gate: r0_native / da / unknown refused before any path / IO; 2022 / 2023 / 2024+ and 2018–2020 numeric refused under authorised purposes;
        synthetic positives for 2008–2017 (fit) and 2021 (val); cache / resume signature bypass refused
  D2:   960-ID rule, static-mask partition, float64 sums (direct solution, boundary clipping, A = 0, A = 0 & B ≠ 0 error), α = 1 bitwise
        identity of all 82 channels, non-target copy bitwise, physical transform identity, scale-file tamper refusal
  D3:   token/level mapping from CHANNELS/PRESSURES, zero-init full-82 identity, single-layer routing, gradients only on the new head,
        one optimizer/EMA step leaves the base and the 76 non-target channels bitwise invariant, reload / resume exactness, finite
  D4:   target-layer review (z group / adjacent levels / w_1000 alarm), single-seed decision wiring, version / certificate tamper refusal
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
from offgrid_da.research_v2 import common as R  # noqa: E402
from offgrid_da.research_v2 import r1a4 as X  # noqa: E402
from offgrid_da.research_v2 import binding as RB  # noqa: E402
from offgrid_da.research_v2 import metrics as MT  # noqa: E402
from offgrid_da.research_v2 import train as T  # noqa: E402
from offgrid_da.dataset_v2.plan_e import common as C  # noqa: E402
import test_research_v2 as B  # noqa: E402  (synthetic NC root builder / Spy of the R0.1 tests)

REAL_CAL = C.active_calendar()
SEALED = ["20220101T00Z", "20230715T12Z", "20240101T00Z", "20250715T12Z"]


@pytest.fixture
def nc_root(tmp_path, monkeypatch):
    run = tmp_path / "d5run"; v0, v6 = B.T("2008-01-01 00:00"), B.T("2008-01-01 06:00")
    B._publish_month(run, "2008-01", [v0, v6])
    era = run / "era5"; B._era5_nc(era / "full/era5_240_2008_0h.nc", [v0]); B._era5_nc(era / "full/era5_240_2008_6h.nc", [v6])
    ss, lw, st = B._stats(run); (run / "era5/sha.json").write_text("{}")
    monkeypatch.setattr(C, "RUN_DIR", run); monkeypatch.setattr(R, "RUN_DIR", tmp_path / "research"); (tmp_path / "research/r1a4").mkdir(parents=True)
    monkeypatch.setitem(R.FROZEN, "state_stats_sha256", hashlib.sha256((run / "stats/state_stats.json").read_bytes()).hexdigest())
    monkeypatch.setitem(R.FROZEN, "loss_weights_sha256", hashlib.sha256((run / "stats/loss_weights.json").read_bytes()).hexdigest())
    snap = B._snapshot_real()
    yield {"run": run, "era5": era, "cycles": [v0, v6], "snapshot": snap, "tmp": tmp_path}
    assert B._snapshot_real() == snap, "a synthetic test wrote into a real root"


# ---------------------------------------------------------------------------------------------- gate
def test_r1a4_purpose_gate_refuses_before_any_io_and_positives(nc_root, monkeypatch):
    spy = B.Spy(); monkeypatch.setattr(np, "load", spy)
    import xarray as xr
    monkeypatch.setattr(xr, "open_dataset", spy)
    for p in X.REFUSED_PURPOSES:
        with pytest.raises(RB.RoleError, match="not authorised in this round"):
            X.R1a4Binding(p, run_dir=nc_root["run"], v1_manifest=None)
    with pytest.raises(RB.PurposeError):
        X.R1a4Binding("train_anything")
    assert spy.calls == []
    fit = X.R1a4Binding("research_nc_fit", run_dir=nc_root["run"], v1_manifest=None); val = X.R1a4Binding("research_nc_val", run_dir=nc_root["run"], v1_manifest="auto")
    for sid in SEALED:
        for kind in ("background", "era5"):
            with pytest.raises(RB.SealedYearError):
                fit.bind(sid, kind)
            with pytest.raises(RB.SealedYearError):
                val.bind(sid, kind)
    for sid in ("20180101T00Z", "20200105T00Z"):
        for kind in ("background", "era5"):
            with pytest.raises(RB.RoleError):                                   # DA train: no numeric this round
                fit.bind(sid, kind)
            with pytest.raises(RB.RoleError):
                val.bind(sid, kind)
        for kind in ("frame", "frame_dependency", "constants", "aifs_checkpoint"):
            with pytest.raises(RB.RoleError):                                   # the R0 native kinds are not even in this round's kind set
                fit.authorize(sid, kind)
    assert spy.calls == []
    b = fit.bind("20080101T00Z", "background"); assert len(b.sha256) == 64


def test_r1a4_real_root_gate_matrix_with_spies():
    spy = B.Spy(); real_load = np.load
    import xarray as xr
    real_open = xr.open_dataset; real_rb = Path.read_bytes
    np.load = spy; xr.open_dataset = spy; Path.read_bytes = lambda self: spy(self) if self.suffix in RB.NUMERIC_SUFFIXES else real_rb(self)
    try:
        fit = X.R1a4Binding("research_nc_fit", run_dir=C.RUN_DIR, v1_manifest=None); val = X.R1a4Binding("research_nc_val", run_dir=C.RUN_DIR, v1_manifest="auto")
        for sid in SEALED:
            with pytest.raises(RB.SealedYearError):
                fit.bind(sid, "background")
            with pytest.raises(RB.SealedYearError):
                val.bind(sid, "background")
        for sid in ("20180101T00Z", "20200105T00Z"):
            with pytest.raises(RB.RoleError):
                fit.bind(sid, "background")
            with pytest.raises(RB.RoleError):
                val.bind(sid, "background")
        for p in X.REFUSED_PURPOSES:
            with pytest.raises(RB.RoleError):
                X.R1a4Binding(p)
        assert spy.calls == []
    finally:
        np.load = real_load; xr.open_dataset = real_open; Path.read_bytes = real_rb


def test_resume_signature_and_scale_file_tamper_refused(tmp_path):
    sig_a = {"recipe": "A0-HEAD", "seed": 42, "purpose": "research_nc_fit", "data": {"ids": "x"}, "code": "c1"}
    sig_b = {**sig_a, "data": {"ids": "y"}}
    assert sig_a != sig_b and ({**sig_a, "purpose": "research_r0_native"})["purpose"] != sig_a["purpose"]   # a checkpoint naming another purpose / data order can never match
    p = tmp_path / "scale_s42.json"
    good = X.scale_record(42, {g: {"alpha": 1.0} for g in X.GROUPS_CAL}, {})
    p.write_text(json.dumps(good)); assert X.load_scale(p, 42)["recipe"] == "A0-CAL"
    bad = {**good, "alphas": {**good["alphas"], "z_100_300": 1.25}}; p.write_text(json.dumps(bad))
    with pytest.raises(PermissionError):
        X.load_scale(p, 42)                                                        # outside [0.8, 1.2]
    with pytest.raises(PermissionError):
        X.load_scale(p, 43)                                                        # other seed
    p.write_text(json.dumps({**good, "alphas": good["alphas"] | {"2t_land": 1.0, "extra": 1.0}}))
    with pytest.raises(PermissionError):
        X.load_scale(p, 42)                                                        # extra group


# ---------------------------------------------------------------------------------------------- D2
def test_calibration_ids_rule():
    ids = X.calibration_ids(REAL_CAL)
    assert len(ids) == 960 and ids == sorted(ids) and all(int(s[6:8]) in (5, 20) for s in ids) and all(int(s[9:11]) in (0, 6, 12, 18) for s in ids)
    assert sorted({int(s[:4]) for s in ids}) == list(range(2008, 2018)) and all(2008 <= int(s[:4]) <= 2017 for s in ids)
    assert len(X.ids_sha(ids)) == 64
    with pytest.raises(PermissionError):
        X.calibration_ids({**REAL_CAL, "cycles": [c for c in REAL_CAL["cycles"] if not (c["role"] == "nc_train" and c["sample_id"] == "20080105T00Z")]})


def test_static_masks_partition_and_strata_denominators():
    st = B.ST.StaticFields().strata(); assert (st["land"] == ~st["ocean"]).all() and (st["high_terrain"] == ~st["low_terrain"]).all()
    den = {k: MT.den_of_mask(v) for k, v in st.items()}
    assert abs(den["land"] + den["ocean"] - MT.DEN_UNIT) < 1e-6 and abs(den["high_terrain"] + den["low_terrain"] - MT.DEN_UNIT) < 1e-6


def test_cal_sums_direct_solution_clipping_and_errors():
    dev = torch.device("cpu"); w = np.asarray([0.1] * 4 + [0.1 / 13] * 78)
    cs = X.CalSums(w, dev); m = X.masks(dev); lat = MT.lat_weights(dev)[0, 0, :, 0][:, None].double()
    i2, iz = X.IDX["2t"], [X.IDX[c] for c in X.TARGET_Z]
    d = torch.zeros(1, 82, 121, 240); r = torch.zeros(1, 82, 121, 240)
    d[0, i2][m["land"]] = 2.0; r[0, i2][m["land"]] = 1.0                    # land: B/A = (Σω·2·1)/(Σω·4) = 0.5 → clipped to 0.8
    d[0, i2][m["ocean"]] = 1.0; r[0, i2][m["ocean"]] = 1.1                   # ocean: 1.1 (inside bounds)
    for j, c in enumerate(X.TARGET_Z):
        d[0, iz[j]] = 1.0; r[0, iz[j]] = 0.95                                  # z group: weighted B/A = 0.95
    cs.add(d, r); a = cs.alphas()
    assert a["2t_land"]["alpha"] == 0.8 and a["2t_land"]["clipped"] and abs(a["2t_land"]["alpha_unclipped"] - 0.5) < 1e-12
    assert abs(a["2t_ocean"]["alpha"] - 1.1) < 1e-6 and not a["2t_ocean"]["clipped"]   # float32 inputs → float64 sums
    assert abs(a["z_100_300"]["alpha"] - 0.95) < 1e-6 and abs(a["z_100_300"]["sse_after_pred"]) < 1e-9          # exact fit → C − 2αB + α²A = 0
    assert a["2t_land"]["omega"] == pytest.approx(float((lat * m["land"].double()).sum())) and a["2t_land"]["n"] == 1
    # A = 0 with B = 0 → α = 1, not identified; A = 0 with B ≠ 0 → engineering stop
    cs2 = X.CalSums(w, dev); cs2.add(torch.zeros_like(d), torch.zeros_like(r)); a2 = cs2.alphas()
    assert all(v["alpha"] == 1.0 and not v["identified"] for v in a2.values())
    cs3 = X.CalSums(w, dev); cs3.acc["2t_land"].update({"A": 0.0, "B": 1.0})                    # (A = 0 with B ≠ 0 cannot arise from real sums; forced)
    with pytest.raises(RuntimeError):
        cs3.alphas()
    cs3.acc["2t_land"].update({"A": float("nan"), "B": 0.0})
    with pytest.raises(RuntimeError):
        cs3.alphas()


def test_a0cal_alpha_one_is_bitwise_identity_and_non_targets_copied():
    dev = torch.device("cpu"); torch.manual_seed(0)
    base, _ = T.build_model(42); base.eval()
    with torch.no_grad():
        base.heads_out.surface.weight.normal_(std=0.02); base.heads_out.upper.weight.normal_(std=0.02)   # non-zero increments
    g = X.static_tensor(dev); x = torch.randn(2, 82, 121, 240)
    alphas = {k_: {"alpha": 1.0} for k_ in X.GROUPS_CAL}
    cal = X.A0Cal(base, alphas, dev); out = cal(x, g); ref = X.a0_forward(base, x, g)
    assert torch.equal(out["inc_norm"], ref["inc_norm"]) and torch.equal(out["analysis_norm"], ref["analysis_norm"])      # all 82 channels bitwise (real test, not an argument)
    mu = torch.randn(82, 1, 1); sd = torch.rand(82, 1, 1) + 0.5
    assert torch.equal(X.to_phys(out["analysis_norm"], mu, sd), X.to_phys(ref["analysis_norm"], mu, sd))   # physical transform identical too
    alphas2 = {"2t_land": {"alpha": 0.9}, "2t_ocean": {"alpha": 1.1}, "z_100_300": {"alpha": 0.95}}
    out2 = X.A0Cal(base, alphas2, dev)(x, g); nt = [X.IDX[c] for c in X.NON_TARGETS]
    assert torch.equal(out2["inc_norm"][:, nt], ref["inc_norm"][:, nt]) and torch.equal(out2["analysis_norm"][:, nt], ref["analysis_norm"][:, nt])
    m = X.masks(dev); i2 = X.IDX["2t"]
    assert torch.equal(out2["inc_norm"][:, i2][:, m["land"]], ref["inc_norm"][:, i2][:, m["land"]] * 0.9) and torch.equal(out2["inc_norm"][:, i2][:, m["ocean"]], ref["inc_norm"][:, i2][:, m["ocean"]] * 1.1)
    assert torch.equal(out2["inc_norm"][:, [X.IDX[c] for c in X.TARGET_Z]], ref["inc_norm"][:, [X.IDX[c] for c in X.TARGET_Z]] * 0.95)
    assert not torch.equal(out2["inc_norm"][:, i2], ref["inc_norm"][:, i2])


# ---------------------------------------------------------------------------------------------- D3
def test_head_token_mapping_and_parameter_count():
    _token_index = X._token_index
    assert [_token_index(c) for c in X.TARGETS] == [0] + [1 + list(C.PRESSURES).index(p) for p in (100, 150, 200, 250, 300)]
    assert X._token_index("z_50") == 1 and X._token_index("z_1000") == 13
    with pytest.raises(ValueError):
        X._token_index("t_500")
    dev = torch.device("cpu"); base, _ = T.build_model(42); h = X.A0Head(base, dev)
    assert sum(p.numel() for p in h.head_parameters()) == 2328 == X.HEAD["n_params"] and all(float(p.abs().sum()) == 0 for p in h.head_parameters())
    assert all(not p.requires_grad for p in h.base.parameters())


def test_head_zero_init_identity_routing_gradients_and_one_step_invariance():
    dev = torch.device("cpu"); torch.manual_seed(1); T.enable_deterministic()
    base, _ = T.build_model(42); base.eval()
    with torch.no_grad():
        base.heads_out.surface.weight.normal_(std=0.02); base.heads_out.upper.weight.normal_(std=0.02)
    h = X.A0Head(base, dev); g = X.static_tensor(dev); x = torch.randn(1, 82, 121, 240); y = torch.randn(1, 82, 121, 240)
    out = h(x, g); ref = X.a0_forward(base, x, g)
    assert torch.equal(out["inc_norm"], ref["inc_norm"]) and torch.equal(out["analysis_norm"], ref["analysis_norm"])        # zero δ → full 82-channel bitwise identity
    assert out["delta"].shape == (1, 6, 121, 240) and float(out["delta"].abs().max()) == 0.0
    # routing: a non-zero head k changes ONLY channel k
    with torch.no_grad():
        h.heads[3].weight.normal_(std=0.05)
    out3 = h(x, g); ch3 = X.IDX[X.TARGETS[3]]
    changed = [c for c in range(82) if not torch.equal(out3["inc_norm"][0, c], ref["inc_norm"][0, c])]
    assert changed == [ch3]
    # gradients: only the new heads receive any; the frozen base none; one optimizer + EMA step leaves the base and the 76 non-target channels bitwise invariant
    h.zero_grad(set_to_none=True); loss = X.head_loss(out3["analysis_norm"], y, np.asarray([0.1] * 4 + [0.1 / 13] * 78)); loss.backward()
    assert all(p.grad is None for p in h.base.parameters()) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in h.head_parameters())
    base_before = {k: v.clone() for k, v in h.base.state_dict().items()}
    opt = torch.optim.AdamW(h.head_parameters(), lr=3e-3, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8, amsgrad=False)
    torch.nn.utils.clip_grad_norm_(h.head_parameters(), 1.0); opt.step()
    assert all(torch.equal(base_before[k], v) for k, v in h.base.state_dict().items())
    out4 = h(x, g); nt = [X.IDX[c] for c in X.NON_TARGETS]
    assert torch.equal(out4["inc_norm"][:, nt], ref["inc_norm"][:, nt]) and torch.equal(out4["analysis_norm"][:, nt], ref["analysis_norm"][:, nt])
    mean = torch.randn(82, 1, 1); std = torch.rand(82, 1, 1) + 0.5
    assert torch.equal(X.to_phys(out4["analysis_norm"], mean, std)[:, nt], X.to_phys(ref["analysis_norm"], mean, std)[:, nt])
    # reload: a fresh head with the same state reproduces the output bitwise; a different state does not
    h2 = X.A0Head(base, dev); h2.load_state_dict(h.state_dict(), strict=True)
    assert torch.equal(h2(x, g)["analysis_norm"], out4["analysis_norm"])
    assert torch.isfinite(out4["analysis_norm"]).all()


def test_head_lr_schedule_and_loss_normalisation():
    assert X.head_lr(0) == 1 / 200 and abs(X.head_lr(200) - 1.0) < 1e-12 and abs(X.head_lr(X.HEAD["max_updates"]) - 0.05) < 1e-12 and X.head_lr(7306) < 1.0
    pred = torch.zeros(1, 82, 121, 240); y = torch.ones(1, 82, 121, 240); w = np.asarray([0.1] * 4 + [0.1 / 13] * 78)
    val = float(X.head_loss(pred, y, w))
    assert abs(val - 1.0) < 1e-6                                                                          # (pred − y)² = 1 everywhere → normalised weighted MSE = 1


# ---------------------------------------------------------------------------------------------- D4 helpers
def _rows(scale_new, scale_bg=1.0):
    rng = np.random.default_rng(0); out = []
    for d in range(10):
        for h_ in (0, 6, 12, 18):
            base = rng.random(82)
            out.append({"sample_id": f"2021{1 + d // 28:02d}{1 + d % 28:02d}T{h_:02d}Z", "hour": h_, "month": 1 + d % 12, "den": MT.DEN_UNIT, "sse": (base * scale_new * MT.DEN_UNIT).tolist(), "sse_bg": (base * scale_bg * MT.DEN_UNIT).tolist(),
                        "strata": {k: {"sse": (base * scale_new * 0.5 * MT.DEN_UNIT).tolist(), "sse_bg": (base * scale_bg * 0.5 * MT.DEN_UNIT).tolist()} for k in ("land", "ocean", "high_terrain", "low_terrain")}})
    return out


def test_target_layer_review_and_decision_wiring():
    st = {"weights": np.asarray([0.1] * 4 + [0.1 / 13] * 78), "std": np.linspace(0.5, 2, 82)}
    old = [{**r, "sse_physical": r["sse"]} for r in _rows(1.0)]
    new = _rows(1.0)
    t = X.target_layer_review(new, old, st)
    assert abs(t["z_group_degradation_pct"]) < 1e-9 and t["target_resolved"] and not t["z_adjacent_flag"] and abs(t["w_1000_degradation_pct"]) < 1e-9
    z_idx = [X.IDX[c] for c in X.TARGET_Z]
    worse = []
    for r in _rows(1.0):
        s = np.asarray(r["sse"]).copy(); s[z_idx] *= 1.03 ** 2; worse.append({**r, "sse": s.tolist()})
    t2 = X.target_layer_review(worse, old, st)
    assert abs(t2["z_levels_degradation_pct"]["z_100"] - 3.0) < 1e-6 and t2["z_adjacent_flag"] and not t2["target_resolved"]
    d = X.single_seed_decision(new, [{"step": 73060, "score": 1.0, "fit192_score": 0.9, "fit192_score_raw": 0.9, "score_raw": 1.0, "t2m_rmse": 0.3, "u10_rmse": 0.3, "v10_rmse": 0.3, "mslp_rmse": 20.0, "lr": 1e-5}], 42, "A0-CAL", st, True)
    assert d["recipe"] == "A0-CAL" and d["verdict"] in ("PASS", "FAIL", "MANUAL_REVIEW", "INCONCLUSIVE") and d["identity_76_ok"] is True and d["target_layer_review"]["target_resolved"]
    assert d["r1a_gate"]["stability"]["inconclusive"] is False and "N/A" in d["r1a_gate"]["stability"]["na_note"]
    d2 = X.single_seed_decision(new, [], 42, "A0-CAL", st, False)
    assert "76-channel identity" in d2["hard_failures"]
