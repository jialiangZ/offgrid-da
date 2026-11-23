#!/usr/bin/env python3
"""Independent pyPDAF cross-check of the ensemble-space ETKF (stage 2).

Runs PDAF's global ETKF (filtertype=4, subtype=0, offline mode, diagonal R) on a
prepared fixture (see make_crosscheck_fixture.py) and compares the analysis with
our ensemble-space update. Both are the same estimator in the global
(no-localization) limit, so the expected agreement is round-off.

This script deliberately imports ONLY numpy and pyPDAF: the MPI process must not
load netCDF/HDF5/torch (not MPI-safe in this build).

Documented deviations required by the PDAF offline API:
- observations sit exactly at grid-point centres, so PDAF's `obs_op_gridpoint`
  and our periodic bilinear H are the same map;
- no localization (global ETKF), the regime where the two are algebraically equal.
The localized LETKF is instead cross-checked against the naive p x p formulation
and the analytic Kalman update in tests/test_traditional_da.py.

Run:
  export LD_LIBRARY_PATH=/tmp/opencode/mpi/lib:$LD_LIBRARY_PATH
  /tmp/opencode/pypdaf/venv/bin/python scripts/traditional_da/pypdaf_crosscheck.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

NLAT, NLON, NCH = 121, 240, 82
DIM = NCH * NLAT * NLON
FIX = Path(__file__).resolve().parents[2] / "outputs/traditional_da_v1/crosscheck/fixture.npz"
OUT = FIX.parent

import pyPDAF  # noqa: E402
from mpi4py import MPI  # noqa: E402


def main():
    if not FIX.exists():
        raise SystemExit(f"missing fixture: {FIX} (run make_crosscheck_fixture.py first)")
    z = np.load(FIX, allow_pickle=False)
    bg = z["background"].astype(np.float64)
    ensemble = z["ensemble"].astype(np.float64)
    xa_ours = z["xa_ours"].astype(np.float64)
    y = z["y"].astype(np.float64)
    r_diag = z["r_diag"].astype(np.float64)
    li = z["grid_i"].astype(np.int64)
    lj = z["grid_j"].astype(np.int64)
    variables = z["variables"].astype(np.int64)
    K = int(z["k"])
    p = len(y)
    # METAR variable ids are NOT state channel indices: 0=T2M->ch2, 1=U10->ch0,
    # 2=V10->ch1, 4=MSLP->ch3 (offgrid_da.data.metar_multivar.SPECS).
    CHANNEL_OF_VARIABLE = {0: 2, 1: 0, 2: 1, 4: 3}
    channels = np.array([CHANNEL_OF_VARIABLE[int(v)] for v in variables])
    flat_idx = channels * (NLAT * NLON) + li * NLON + lj

    ens_in = np.asfortranarray(ensemble.reshape(K, DIM).T.copy())
    state = {"post": None}

    def init_ens(_ft, dim_p, dim_ens, state_p, uinv, ens_p, status):
        ens_p[:, :] = ens_in
        return state_p, uinv, ens_p, status

    def init_dim_obs(step, dim_obs):
        o = 1
        pyPDAF.PDAFomi.set_doassim(o, 1)
        pyPDAF.PDAFomi.set_disttype(o, 0)
        pyPDAF.PDAFomi.set_ncoord(o, 2)
        icoord = np.zeros((2, p), order="F")
        icoord[0] = lj + 1.0
        icoord[1] = li + 1.0
        id_obs = np.asfortranarray((flat_idx + 1).reshape(1, p).astype(np.intc))
        pyPDAF.PDAFomi.set_id_obs_p(o, 1, p, id_obs)
        pyPDAF.PDAFomi.set_obs_err_type(o, 0)
        pyPDAF.PDAFomi.set_use_global_obs(o, 1)
        return pyPDAF.PDAFomi.gather_obs(o, p, np.asfortranarray(y),
                                         np.asfortranarray(1.0 / r_diag), icoord, 2, 0.0)

    def obs_op(step, dim_p, dim_obs_p, state_p, m_state_p):
        # identical to m_state_p = state_p[id_obs-1] but uses PDAF's own routine,
        # which handles the passed buffers correctly (a manual assignment here
        # corrupts the Fortran-side arrays in this pyPDAF build)
        return pyPDAF.PDAFomi.obs_op_gridpoint(1, state_p, m_state_p)

    def init_n_domains(step, n_domains):
        return 1

    def init_dim_l(step, domain, dim_l):
        return 1

    def init_dim_obs_l(domain, step, dim_obs_l):
        return p

    calls = {"n": 0}

    def prepost(step, dim_p, dim_ens, dim_ens_p, dim_obs_p, state_p, uinv, ens_p, flag):
        # keep the latest call: PDAF invokes this before and after the analysis,
        # and only the last call carries the analysed ensemble
        calls["n"] += 1
        state["post"] = np.array(ens_p, copy=True)
        state["last_call"] = calls["n"]
        return state_p, uinv, ens_p

    # PDAF must know the MPI layout before init; the offline example uses
    # set_parallel with the world communicator for a serial run, and without it
    # the analysis callbacks receive invalid state pointers (segfault).
    comm = MPI.COMM_WORLD
    par_status = pyPDAF.set_parallel(comm.py2f(), comm.py2f(), comm.py2f(), comm.py2f(),
                                     0, 1, True, 0)
    if par_status != 0:
        raise RuntimeError(f"PDAF set_parallel failed: {par_status}")
    param_int = np.array([DIM, K], dtype=np.intc)
    param_real = np.array([1.0], dtype=np.float64)
    _, _, status = pyPDAF.init(4, 0, 0, param_int, len(param_int), param_real, 1, init_ens, 2)
    if status != 0:
        raise RuntimeError(f"PDAF init failed: {status}")
    pyPDAF.PDAFomi.init(1)
    outflag = pyPDAF.assim_offline(init_dim_obs, obs_op, init_n_domains, init_dim_l,
                                   init_dim_obs_l, prepost, 0)
    pyPDAF.PDAF.deallocate()
    if outflag not in (0, 2):
        raise RuntimeError(f"PDAF outflag={outflag}")
    if state["post"] is None:
        raise RuntimeError("pyPDAF returned no analysis ensemble")
    xa_pdaf = state["post"].reshape(NCH, NLAT, NLON, K).mean(axis=3)

    diff = np.abs(xa_ours - xa_pdaf)
    report = {
        "note": "global ETKF (no localization) vs our ensemble-space update: same ensemble, "
                "same diagonal R, observations at grid-point centres. Algebraic equivalence is "
                "expected, so agreement is an implementation cross-check, not an independent method. "
                "p<=200 keeps PDAF's internal observation blocking (block size 200) inactive, which "
                "its callback layout requires for a single global vector.",
        "cycle": str(z["cycle"]), "k": K, "p": p, "paft_outflag": int(outflag),
        "max_abs_difference": float(diff.max()),
        "max_abs_difference_per_channel": {
            "t2m_K": float(diff[2].max()), "u10_ms": float(diff[0].max()),
            "v10_ms": float(diff[1].max()), "mslp_Pa": float(diff[3].max())},
        "rms_difference": float(np.sqrt((diff ** 2).mean())),
        "relative_to_field_rms": float(np.sqrt((diff ** 2).mean()) / np.sqrt((xa_ours ** 2).mean())),
        "ours_minus_background_rms_t2m": float(np.sqrt(((xa_ours - bg)[2] ** 2).mean())),
        "pdaf_minus_background_rms_t2m": float(np.sqrt(((xa_pdaf - bg)[2] ** 2).mean())),
        "ours_minus_background_rms_all": float(np.sqrt(((xa_ours - bg) ** 2).mean())),
        "pdaf_minus_background_rms_all": float(np.sqrt(((xa_pdaf - bg) ** 2).mean())),
        "t2m_ours_bg_corr": float(np.corrcoef((xa_ours - bg)[2].ravel(), (xa_pdaf - bg)[2].ravel())[0, 1]),
        "pdaf_version": "PDAF 3.1.2 via pyPDAF 1.1",
        # pass criterion is relative: absolute tolerances are meaningless across
        # channels whose physical amplitudes differ by five orders of magnitude
        "passed": bool(float(np.sqrt((diff ** 2).mean()) / np.sqrt((xa_ours ** 2).mean())) < 1e-6
                       and float(diff[2].max()) < 1e-3),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "pypdaf_global_etkf.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if not report["passed"]:
        raise SystemExit("pyPDAF cross-check FAILED")


if __name__ == "__main__":
    main()
