"""Static single-source-of-truth checks: constants that are defined in more than one module must agree.

These checks import the library modules without a GPU and without data (≈1 s) and compare the channel / variable / grid /
window / clamp / unit definitions that the data layer, the operators, the models, the metrics and the statistics each declare.
A mapping that drifts between modules is exactly the class of error that no shape check, no successful run and no falling loss
can reveal (see the skill's incident catalogue: variable-id mix-ups, local vs global identities, unit-mismatched innovations).

Every check returns a ``Check``; ``run_static_checks`` runs them all.  A failing check is a *scientific-consistency finding*
(the code disagrees with itself), never a tooling failure.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

LONG2SHORT_SURFACE = {"10m_u_component_of_wind": "10u", "10m_v_component_of_wind": "10v", "2m_temperature": "2t", "mean_sea_level_pressure": "msl"}
LONG2SHORT_LEVEL = {"geopotential": "z", "u_component_of_wind": "u", "v_component_of_wind": "v", "temperature": "t", "specific_humidity": "q", "vertical_velocity": "w"}
SPEC2SHORT = {"2m_temperature": "T2M", "10m_u_component_of_wind": "U10", "10m_v_component_of_wind": "V10", "2m_dewpoint_temperature": "Td", "mean_sea_level_pressure": "MSLP"}
EXPECTED_UNITS = {"T2M": "K", "U10": "m/s", "V10": "m/s", "Td": "K", "MSLP": "Pa"}
UNIT_SUFFIX = {"_k": "K", "_ms": "m/s", "_pa": "Pa", "_hpa": "hPa"}


@dataclass(frozen=True)
class Check:
    id: str
    ok: bool
    detail: str

    def as_dict(self) -> dict:
        return {"id": self.id, "ok": self.ok, "detail": self.detail}


def _fail(msg: str) -> Check:
    return Check("", False, msg)


class _Collector:
    """Accumulates every discrepancy of one check so the report names them all at once."""

    def __init__(self, check_id: str):
        self.id = check_id; self.problems: list[str] = []; self.n = 0

    def eq(self, what: str, a, b) -> None:
        self.n += 1
        if not _same(a, b):
            self.problems.append(f"{what}: {a!r} != {b!r}")

    def check(self) -> Check:
        if self.problems:
            return Check(self.id, False, "; ".join(self.problems))
        return Check(self.id, True, f"{self.n} equalities hold")


def _norm_unit(u: str) -> str:
    """Canonical spelling of a unit string across modules ('m s-1', 'ms-1', 'm/s' → 'm/s')."""
    u = u.strip().replace(" ", "")
    return {"ms-1": "m/s", "m·s-1": "m/s", "m2s-2": "m2/s2", "kgs-1": "kg/s"}.get(u, u)


def _same(a, b) -> bool:
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        return list(a) == list(b)
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(np.asarray(a), np.asarray(b))
    if isinstance(a, (float, np.floating)) or isinstance(b, (float, np.floating)):
        return bool(np.isclose(float(a), float(b), rtol=0, atol=1e-12))
    return a == b


# ---------------------------------------------------------------------------------------------- the checks
def check_channel_layout() -> Check:
    """Channel order / pressure levels / surface & level variable order agree across data, V1 io, V2 plan E, the models and the operator."""
    c = _Collector("channel_layout")
    try:
        from ..data import full_state_data as F
        from ..dataset_v2.plan_e import common as C
        from ..models import nc_static as N
        from ..dataset_v1 import operator as O
        from ..research_v2.r1b import model as RM
    except Exception as e:  # pragma: no cover - tooling failure
        return Check("channel_layout", False, f"import failed: {e!r}")
    c.eq("SURFACE order", F.SURFACE, list(LONG2SHORT_SURFACE))
    c.eq("LEVEL order", F.LEVEL, list(LONG2SHORT_LEVEL))
    c.eq("SURFACE_ORDER (plan E)", C.SURFACE_ORDER, [LONG2SHORT_SURFACE[s] for s in F.SURFACE])
    c.eq("LEVEL_ORDER (plan E)", C.LEVEL_ORDER, [LONG2SHORT_LEVEL[s] for s in F.LEVEL])
    c.eq("PRESSURE data vs plan E", list(F.PRESSURE), list(C.PRESSURES))
    c.eq("PRESSURE data vs model", list(F.PRESSURE), list(N.PRESSURE))
    c.eq("PRESSURE data vs operator", list(F.PRESSURE), list(O.PRESSURE))
    c.eq("13 levels top→bottom", list(F.PRESSURE), [50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000])
    expected_long = F.SURFACE + [f"{v}@{p}hPa" for v in F.LEVEL for p in F.PRESSURE]
    c.eq("CHANNELS = surface + variable-major/level-minor", list(F.CHANNELS), expected_long)
    c.eq("CHANNELS_SHORT = surface + variable-major/level-minor", list(C.CHANNELS_SHORT), [LONG2SHORT_SURFACE[F.SURFACE[i]] if i < 4 else f"{LONG2SHORT_LEVEL[F.LEVEL[(i - 4) // 13]]}_{F.PRESSURE[(i - 4) % 13]}" for i in range(82)])
    c.eq("82 channels", len(F.CHANNELS), 82); c.eq("82 short channels", len(C.CHANNELS_SHORT), 82)
    c.eq("model constants", (N.N_SURFACE, N.N_LEVEL_VARS, N.N_LEVELS), (4, 6, 13)); c.eq("14 tokens per column", N.N_TOKENS_PER_COLUMN, 14)
    c.eq("operator CH inverse of CHANNELS", [O.CH[n] for n in F.CHANNELS], list(range(82)))
    # surface channel index by observed quantity: operator (short names → long-name channel), model (short names), legacy METAR specs (by name)
    c.eq("surface index: operator vs model", dict(O.SURF_CH), dict(RM.SURF_CH))
    c.eq("surface index: documented", dict(RM.SURF_CH), {"T2M": 2, "U10": 0, "V10": 1, "MSLP": 3})
    try:
        from ..data import metar_multivar as MM
        for v, spec in MM.SPECS.items():
            if spec["name"] in LONG2SHORT_SURFACE:
                c.eq(f"background_channel of METAR var {v} ({SPEC2SHORT[spec['name']]})", spec["background_channel"], RM.SURF_CH[SPEC2SHORT[spec["name"]]])
    except Exception as e:  # pragma: no cover
        c.problems.append(f"metar_multivar.SPECS unreadable: {e!r}")
    # level channel index: operator LEVEL_CH[v][p] vs CHANNELS
    for v in F.LEVEL:
        short = LONG2SHORT_LEVEL[v]
        c.eq(f"LEVEL_VAR_IDX[{short}]", RM.LEVEL_VAR_IDX[short], F.LEVEL.index(v))
        for p in F.PRESSURE:
            c.eq(f"LEVEL_CH[{short}][{p}]", O.LEVEL_CH[v][int(p)], F.CHANNELS.index(f"{v}@{int(p)}hPa"))
    # torch / numpy layout helpers agree on the semantics (variable-major, level-minor)
    c.eq("log-p axis from PRESSURE", [float(x) for x in np.log(np.asarray(N.PRESSURE, np.float32))], [float(x) for x in N._LOGP])
    c.eq("ERA5 surface names (plan E)", list(C.ERA5_SURFACE), list(F.SURFACE)); c.eq("ERA5 level names (plan E)", list(C.ERA5_LEVEL), list(F.LEVEL))
    return c.check()


def check_variable_identity() -> Check:
    """Observation variable ids / names / support flags agree between the token builders, the operator and the canonical layer."""
    c = _Collector("variable_identity")
    try:
        from ..research_v2.r1b import obs as OB
        from ..dataset_v1 import operator as O, canonical as K
    except Exception as e:  # pragma: no cover
        return Check("variable_identity", False, f"import failed: {e!r}")
    c.eq("METAR variable ids", dict(OB.METAR_VARS), {0: "T2M", 1: "U10", 2: "V10", 3: "Td", 4: "MSLP"})
    c.eq("METAR vars: token builder vs operator", sorted(OB.METAR_VARS.values()), sorted(O.VARIABLES["metar"]))
    c.eq("ACARS vars: token builder vs operator", sorted(OB.ACARS_VARS), sorted(O.VARIABLES["aircraft"]))
    c.eq("drifter input vars ⊂ operator vars", set(OB.DRIFTER_VARS) <= set(O.VARIABLES["drifter"]), True)
    c.eq("drifter wind masked by decision (never an input)", set(OB.DRIFTER_VARS), {"T2M", "MSLP"})
    # support flags: a variable has an innovation only if the operator has a state counterpart (Td has none)
    for (src, var), sup in OB.SUPPORTED.items():
        c.eq(f"SUPPORTED[{src}/{var}] ↔ operator mapping", bool(sup), O.VARIABLES[src][var] is not None)
    c.eq("Td has no operator", O.VARIABLES["metar"]["Td"], None)
    # canonical validity bits used by the token builders
    c.eq("ACARS T bit", OB.ACARS_VARS["T"][1], K.V_T); c.eq("ACARS U bit", OB.ACARS_VARS["U"][1], K.V_UV); c.eq("ACARS V bit", OB.ACARS_VARS["V"][1], K.V_UV)
    c.eq("drifter T2M bit", OB.DRIFTER_VARS["T2M"][1], K.V_T); c.eq("drifter MSLP bit", OB.DRIFTER_VARS["MSLP"][1], K.V_PMSL)
    c.eq("validity bits are distinct powers of two", (K.V_T, K.V_UV, K.V_PMSL), (1, 2, 4))
    # column names of the canonical layer encode the unit (T_k, u_ms, v_ms, pmsl_pa)
    for (src, var), (col, _bit) in {**{("aircraft", k): v for k, v in OB.ACARS_VARS.items()}, **{("drifter", k): v for k, v in OB.DRIFTER_VARS.items()}}.items():
        expected = {"T": "K", "T2M": "K", "U": "m/s", "V": "m/s", "MSLP": "Pa"}[var]
        unit = next((u for s, u in UNIT_SUFFIX.items() if col.endswith(s)), None)
        c.eq(f"canonical column {col!r} unit for {src}/{var}", unit, expected)
    return c.check()


def check_grid() -> Check:
    """The 1.5° grid (121 × 240, lat 90→−90, lon 0→358.5) is the same object in the operator, the models and the metrics."""
    c = _Collector("grid")
    try:
        from ..research_v2.r1b import model as RM
        from ..research_v2 import metrics as M
        from ..models import nc_static as N
        from ..dataset_v1 import operator as O
    except Exception as e:  # pragma: no cover
        return Check("grid", False, f"import failed: {e!r}")
    lat = np.linspace(90, -90, 121); lon = np.arange(240) * 1.5
    c.eq("GRID_LAT", RM.GRID_LAT, lat); c.eq("GRID_LON", RM.GRID_LON, lon)
    c.eq("metrics LAT", M.LAT, lat); c.eq("metrics N_LON", M.N_LON, 240)
    c.eq("model GRID_H/W", (N.GRID_H, N.GRID_W), (121, 240))
    c.eq("patch grid 61 × 120", (N.PATCH_H, N.PATCH_W), (61, 120)); c.eq("patch size", N.PATCH, 2)
    c.eq("operator default lat axis", np.linspace(90, -90, 121), lat); c.eq("operator default lon axis", np.arange(240) * (360.0 / 240), lon)
    c.eq("cos-lat denominator of one cycle", M.DEN_UNIT, float(np.cos(np.deg2rad(lat)).clip(min=0).sum() * 240))
    c.eq("patch centres: first row", RM.patch_centres()[0][0, 0], 89.25); c.eq("patch centres: last row is the pole", RM.patch_centres()[0][-1, 0], -90.0)
    return c.check()


def check_window_receipt_clamp() -> Check:
    """Observation window (t−6h < obs ≤ t), receipt cutoff (≤ t+30 min) and the 1050 hPa surface clamp are the same rule everywhere."""
    c = _Collector("window_receipt_clamp")
    try:
        from ..dataset_v1 import common as V1, views as VW
        from ..research_v2.r1b import obs as OB, common as X
        from ..research_v2.r1b import model as RM
    except Exception as e:  # pragma: no cover
        return Check("window_receipt_clamp", False, f"import failed: {e!r}")
    c.eq("WINDOW_H", V1.WINDOW_H, 6); c.eq("LATENCY_MIN", V1.LATENCY_MIN, 30)
    c.eq("view lower bound", VW.VIEW_PARAMS["lower_bound"], "open"); c.eq("view upper bound", VW.VIEW_PARAMS["upper_bound"], "closed")
    c.eq("view window", VW.VIEW_PARAMS["window_h"], 6); c.eq("view latency", VW.VIEW_PARAMS["latency_min"], 30)
    c.eq("METAR slots = window", OB.METAR_SLOTS, 6); c.eq("model metar_slots", X.R1B["model"]["metar_slots"], 6)
    c.eq("model surface clamp (hPa)", X.R1B["model"]["surface_clamp_hpa"], 1050.0); c.eq("Points clamp", RM.SURFACE_CLAMP_HPA, 1050.0)
    c.eq("clamp level is the lowest model level", float(RM.PRESSURE[-1]), 1000.0)
    return c.check()


def check_units() -> Check:
    """Declared units of the 82 state channels and of the observed quantities (K, m/s, Pa) and the unit-encoded validity ranges of the canonical layer."""
    c = _Collector("units")
    try:
        from ..data import metar_multivar as MM, variables as LV
        from ..dataset_v1 import canonical as K
        from ..dataset_v2.plan_e import common as C
        from ..data import full_state_data as F
    except Exception as e:  # pragma: no cover
        return Check("units", False, f"import failed: {e!r}")
    # the authoritative unit table of the state (docs/FORECAST_INTERFACE.md): surface m/s, m/s, K, Pa; level m2/s2, m/s, m/s, K, kg/kg, Pa/s
    expected_state = {"10u": "m/s", "10v": "m/s", "2t": "K", "msl": "Pa", "z": "m2/s2", "u": "m/s", "v": "m/s", "t": "K", "q": "kg/kg", "w": "Pa/s"}
    c.eq("CHANNEL_UNITS covers every channel", sorted(C.CHANNEL_UNITS), sorted(C.CHANNELS_SHORT))
    for ch, unit in C.CHANNEL_UNITS.items():
        c.eq(f"unit of {ch}", unit, expected_state[ch.split("_")[0]])
    c.eq("geopotential stays m2/s2 (never height)", C.CHANNEL_UNITS["z_500"], "m2/s2"); c.eq("MSLP is Pa", C.CHANNEL_UNITS["msl"], "Pa")
    for v, spec in MM.SPECS.items():
        short = SPEC2SHORT.get(spec["name"])
        if short:
            c.eq(f"unit of METAR var {v} ({short})", spec["unit"], EXPECTED_UNITS[short])
    # legacy Round-1 registry: ids 0 / 1 / 2 are T2M / U10 / V10 (ids are NOT channel indices: T2M is channel 2, U10 channel 0)
    reg = LV.DEFAULT_REGISTRY
    for vid, name in ((0, "2m_temperature"), (1, "10m_u_component_of_wind"), (2, "10m_v_component_of_wind")):
        spec = reg.get(name)
        c.eq(f"legacy registry id of {name}", spec.variable_id, vid); c.eq(f"legacy registry unit of {name}", _norm_unit(spec.units), EXPECTED_UNITS[SPEC2SHORT[name]])
        c.eq(f"legacy id {vid} = METAR SPECS id", MM.SPECS[vid]["name"], name)
    c.eq("variable id 0 (T2M) is state channel 2, not 0", F.CHANNELS.index("2m_temperature"), 2)
    c.eq("PMSL range in Pa (not hPa)", tuple(K.PMSL_RANGE), (88000.0, 108000.0))
    c.eq("aircar T range in K", tuple(K.T_RANGE_AIRCAR), (180.0, 340.0)); c.eq("sfcship T range in K", tuple(K.T_RANGE_SFCSHIP), (230.0, 330.0))
    c.eq("g in m s⁻²", K.G0, 9.80665)
    return c.check()


CHECKS = (check_channel_layout, check_variable_identity, check_grid, check_window_receipt_clamp, check_units)


def run_static_checks() -> list[Check]:
    return [fn() for fn in CHECKS]


def all_pass(checks: list[Check]) -> bool:
    return all(c.ok for c in checks)


__all__ = ["Check", "CHECKS", "run_static_checks", "all_pass", "check_channel_layout", "check_variable_identity", "check_grid", "check_window_receipt_clamp", "check_units", "UNIT_SUFFIX"]
