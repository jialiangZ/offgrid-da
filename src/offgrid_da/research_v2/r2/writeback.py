"""R2 native write-back (plan §3): explicit longitude coordinates.

The 1.5° increment [82,121,240] (lat 90..-90, lon 0..358.5) is bilinearly interpolated to the 0.25° target grid
[721,1440] (lat 90..-90 by 0.25, lon 0..359.75 by 0.25) with PERIODIC longitude:
  append the duplicate lon=360 column (= lon 0), interpolate 241 -> 1441 columns with exact endpoints
  (align_corners=True, scale 1/6), then drop the duplicate 360° column (target 0..359.75);
  latitude 121 -> 721 rows (scale 1/6), edge-clamped exactly at the poles by the endpoints.
This avoids the R0 trap (241 columns -> 1440 with align_corners=True gives the wrong longitude weights, including
at the dateline seam and every interior target point).  U != inverse of the frozen box-mean downsampler D.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from ...dataset_v2.plan_e import common as C

SURFACE = ["10u", "10v", "2t", "msl"]
LEVEL_VARS = ["z", "u", "v", "t", "q", "w"]
PRESSURES = list(C.PRESSURES)
LATITUDE = np.linspace(90, -90, 121)
LONGITUDE = np.arange(240) * 1.5
OUT_NAMES = SURFACE + [f"{b}_{lv}" for b in LEVEL_VARS for lv in PRESSURES]
NON_PROJECT_INPUTS = ("2d", "sp", "skt", "tcw", "stl1", "stl2", "swvl1", "swvl2")
CONSTANT_NAMES = ("lsm", "z", "slor", "sdor")
INPUT_NAMES = ["2t", "10u", "10v", "2d", "msl", "sp", "skt", "tcw", "stl1", "stl2", "swvl1", "swvl2"] + [
    f"{b}_{lv}" for b in ("u", "v", "t", "w", "z", "q") for lv in PRESSURES]
assert len(OUT_NAMES) == 82 and len(INPUT_NAMES) == 90 and len(set(OUT_NAMES)) == 82
assert set(OUT_NAMES) <= set(INPUT_NAMES) and not (set(OUT_NAMES) & set(NON_PROJECT_INPUTS))


def upsample_r2(field: np.ndarray, chunk: int = 16) -> np.ndarray:
    """[121,240] or [C,121,240] float32/float64 → [721,1440] or [C,721,1440] float32 (explicit periodic-longitude U)."""
    import torch
    import torch.nn.functional as F
    a = np.asarray(field)
    one = a.ndim == 2
    if one:
        a = a[None]
    if a.ndim != 3 or a.shape[1:] != (121, 240):
        raise ValueError(f"upsample_r2 expects [121,240] or [C,121,240], got {field.shape}")
    out = np.empty((a.shape[0], 721, 1440), dtype=np.float32)
    for s in range(0, a.shape[0], chunk):
        arr = torch.as_tensor(np.ascontiguousarray(a[s:s + chunk]), dtype=torch.float32)
        arr = torch.cat([arr, arr[..., :1]], dim=-1)                    # periodic longitude: append duplicate lon=360 (= lon 0)
        up = F.interpolate(arr[:, None], size=(721, 1441), mode="bilinear", align_corners=True)[:, 0]   # exact target coords 0.25° * i
        out[s:s + chunk] = up[..., :1440].numpy().astype(np.float32)    # drop the duplicate 360° column → 0..359.75
    return out[0] if one else out


def box7_stride6(a: np.ndarray) -> np.ndarray:
    """Frozen D: 7×7 box mean on 0.25° (721×1440), stride-6 sample → 121×240 float32 (verbatim production convention)."""
    x = np.asarray(a, dtype=np.float32)
    one = x.ndim == 2
    if one:
        x = x[None]
    if x.ndim != 3 or x.shape[1:] != (721, 1440):
        raise ValueError(f"box7_stride6 expects [721,1440] or [C,721,1440], got {a.shape}")
    p = np.pad(x, ((0, 0), (3, 3), (3, 3)), mode="edge")
    o = np.zeros((x.shape[0], 121, 240), dtype=np.float64)
    for di in range(7):
        for dj in range(7):
            o += p[:, di:di + 721:6, dj:dj + 1440:6]
    o = (o / 49.0).astype(np.float32)
    return o[0] if one else o


def save_state15(path: Path, grid: np.ndarray, meta: dict | None = None) -> str:
    """Write the [82,121,240] state in the frozen V1/CMP npz layout; returns the file sha256."""
    g = np.asarray(grid, dtype=np.float32)
    if g.shape != (82, 121, 240) or not np.isfinite(g).all():
        raise ValueError(f"state15 must be finite [82,121,240], got {g.shape}")
    import tempfile, os
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent); os.close(fd)
    try:
        with open(tmp, "wb") as f:
            np.savez_compressed(f, surface=g[:4].reshape(4, 1, 121, 240), level=g[4:].reshape(6, 13, 121, 240),
                                latitude=LATITUDE.astype(np.float64), longitude=LONGITUDE.astype(np.float64), pressure_hpa=np.asarray(PRESSURES, np.int64))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    return file_sha(path)


def load_state15(path: Path) -> tuple[np.ndarray, dict]:
    with np.load(path, allow_pickle=False) as z:
        if not {"surface", "level", "latitude", "longitude", "pressure_hpa"} <= set(z.files):
            raise ValueError(f"{path}: not a state15 file")
        s, l = z["surface"], z["level"]
        if s.shape != (4, 1, 121, 240) or l.shape != (6, 13, 121, 240):
            raise ValueError(f"{path}: unexpected shapes {s.shape} {l.shape}")
        a = np.concatenate([s[:, 0], l.reshape(78, 121, 240)]).astype(np.float64)
        meta = {"lat": np.array(z["latitude"]), "lon": np.array(z["longitude"]), "pressure": np.array(z["pressure_hpa"]), "dtype": str(s.dtype)}
    if meta["dtype"] != "float32":
        raise ValueError(f"{path}: expected float32 state, got {meta['dtype']}")
    if not (np.array_equal(meta["lat"], LATITUDE) and np.array_equal(meta["lon"], LONGITUDE) and meta["pressure"].tolist() == PRESSURES):
        raise ValueError(f"{path}: grid coordinates differ from the frozen 1.5° grid")
    return a, meta


def seam_pole_checks(g: np.ndarray) -> dict:
    """Output validity: finite poles and no gross longitude-wrap discontinuity.  The frozen box-7 downsampler uses
    edge padding in longitude (not periodic padding), so a natural non-periodic seam is allowed; a gross wrap/spike
    is flagged only when the seam jump exceeds 4× both the global interior adjacent-column jump and the adjacent
    jumps in the three columns next to the seam."""
    gl = g.astype(np.float64)
    adj = np.abs(np.diff(gl, axis=2))
    if gl.ndim == 3:
        interior_max = adj[:, :, :-1].max(axis=(1, 2))                      # exclude the last pair touching the seam (edge-padded D convention)
        near_max = np.maximum(adj[:, :, :3].max(axis=(1, 2)), adj[:, :, -4:-1].max(axis=(1, 2)))
        seam = np.abs(gl[:, :, 0] - gl[:, :, -1]).max(axis=1)
        ref = np.maximum(interior_max, near_max)
        ratios = seam / np.maximum(ref, 1e-12)
        bad = [c for i, c in enumerate(OUT_NAMES[:gl.shape[0]]) if seam[i] > 4.0 * ref[i] + 1e-9]
        ratio = float(ratios.max()) if len(ratios) else 0.0
    else:
        seam = np.abs(gl[:, 0] - gl[:, -1]).max(); interior_max = adj.max(); near_max = max(adj[:, :3].max(), adj[:, -3:].max()); ref = max(interior_max, near_max)
        bad = [] if seam <= 4.0 * ref + 1e-9 else ["field"]; ratio = float(seam / max(ref, 1e-12))
    return {"seam_exceeds_interior_max_channels": bad, "max_seam_over_reference_ratio": ratio, "polar_rows_finite": bool(np.isfinite(gl[:, 0]).all() and np.isfinite(gl[:, -1]).all()),
            "criterion": "finite poles; gross seam wrap flagged if seam max > 4 × max(global interior max adjacent-column jump, near-seam 3-column adjacent max)"}


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def ulp32(x: np.ndarray) -> np.ndarray:
    a = np.abs(np.asarray(x, dtype=np.float32))
    a = np.where(a == 0, np.float32(np.finfo(np.float32).tiny), a)
    return np.spacing(a).astype(np.float64)


def apply_increment(fields: dict, delta15: np.ndarray, z_in, names=None, chunk: int = 16) -> dict:
    """Apply the 1.5° delta [82,121,240] through corrected U and the frozen 0.25°→N320 sparse matrix to the CURRENT frame (index 1) only.

    ``fields``: {name: array [2, N320]} (all 90 input variables + constants).  Only the 82 project channel names are eligible;
    zero deltas leave every array bitwise identical (including signed zero).  Returns diagnostics/invariants.
    """
    names = list(names or OUT_NAMES)
    if len(names) != 82:
        raise ValueError("names must list the 82 project channels")
    delta15 = np.asarray(delta15, dtype=np.float32)
    if delta15.shape != (82, 121, 240) or not np.isfinite(delta15).all():
        raise ValueError(f"delta15 must be finite [82,121,240], got {delta15.shape}")
    before = {k: np.array(v, copy=True) for k, v in fields.items()}
    nz = [i for i in range(82) if np.any(delta15[i] != 0)]
    changed_by = {}
    conserv = {}
    for idxs in [nz[s:s + chunk] for s in range(0, len(nz), chunk)]:
        d = delta15[idxs].astype(np.float32)
        up = upsample_r2(d)                                            # [C,721,1440] float32
        d320 = (z_in @ up.reshape(len(idxs), -1).T).T                 # [C, N320] float64
        for row, i in enumerate(idxs):
            name = names[i]
            if name not in fields:
                continue
            post = fields[name][1].astype(np.float64); exact = post + d320[row]; new = exact.astype(np.float32)
            if not np.isfinite(new).all():
                raise ValueError(f"non-finite native field after writeback: {name}")
            err = np.abs(new.astype(np.float64) - exact); tol = 2.0 * ulp32(new)   # rounding of the exact float64 sum to float32 (≤0.5 ULP of result)
            di = delta15[i]
            const = bool(np.all(di == di[0, 0]))
            pre_err = float(np.abs(up[row].astype(np.float64) - di[0, 0]).max()) if const else None
            changed_by[name] = [1]
            conserv[name] = {
                "delta_value": float(di[0, 0]) if const else None, "delta_constant": const, "delta_rms": float(np.sqrt(np.mean(di.astype(np.float64) ** 2))),
                "delta_max_abs": float(np.abs(di).max()), "pre_constant_max_abs_err_vs_delta": pre_err,
                "post_max_abs_err": float(err.max()), "post_max_err_over_2ulp": float((err / tol).max()),
                "n_points_changed": int((new != fields[name][1]).sum()),
                "pre_ok": bool(pre_err is not None and pre_err <= 1e-6) if const else None,
                "post_ok": bool((err <= tol).all()),
                "changed": bool(np.any(new != fields[name][1])),
            }
            fields[name][1] = new
    changed_fields = sorted(k for k, f in changed_by.items() if 1 in f)
    changed_frame_index = sorted({f for f in changed_by.values() for f in f})
    untouched_ok = True
    for k in fields:
        for fr in (0, 1):
            if k in changed_by and fr in changed_by[k]:
                continue
            if not np.array_equal(before[k][fr], fields[k][fr]):
                untouched_ok = False
    return {"changed_fields": changed_fields, "changed_frame_index": changed_frame_index, "changed_by_field": changed_by,
            "all_untouched_bitwise_identical": untouched_ok,
            "non_project_inputs_untouched": all(np.array_equal(before[k], fields[k]) for k in NON_PROJECT_INPUTS if k in fields),
            "conservation": conserv}
