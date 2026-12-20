"""D1 — the C+ time split as a pure, versioned calendar (no file I/O).

Roles by UTC valid-time year (plan §1):

    2008–2017  nc_train        AIFS background, ERA5, 8 static channels, no observations
    2018–2020  da_train        frozen new NC, METAR H6 + ACARS + drifting buoy update branch
    2021       validation      development / selection / ablation (repeated use, declared)
    2022       historical      historical reconciliation, no tuning
    2023       primary_test    full-system primary test
    2024       secondary_test  cross-year generalisation
    2025       extended_test   temporal generalisation, candidate external comparison

Every cycle is one 6-hourly UTC valid time in ``[Jan-1 00Z, next Jan-1 00Z)``; the whole calendar holds 26,300 cycles
(14,612 + 4,384 + 1,460 + 1,460 + 1,460 + 1,464 + 1,460).  The AIFS background valid at ``t`` needs the two 0.25° input frames
``t−12 h`` and ``t−6 h`` and is advanced 6 h from ``t−6 h``; the first cycle therefore needs 2007-12-31 12/18 UTC.  Observations
use the V1.0.1 window ``(t−6 h, t]`` (lower bound open) with receipt ``≤ t + 30 min`` (equality allowed).
"""
from __future__ import annotations

import calendar as _cal
from dataclasses import dataclass, asdict

import pandas as pd

from .common import sha256_text

SPLIT_VERSION = "cplus_v1"
PHASES_UTC = (0, 6, 12, 18)
STEP_H = 6
AIFS_HISTORY_H = 12                    # frames at t−12 h and t−6 h
OBS_WINDOW_H = 6
RECEIPT_CUTOFF_MIN = 30

ROLE_OF_YEAR: dict[int, str] = {}
for _y in range(2008, 2018):
    ROLE_OF_YEAR[_y] = "nc_train"
for _y in range(2018, 2021):
    ROLE_OF_YEAR[_y] = "da_train"
ROLE_OF_YEAR[2021] = "validation"
ROLE_OF_YEAR[2022] = "historical"
ROLE_OF_YEAR[2023] = "primary_test"
ROLE_OF_YEAR[2024] = "secondary_test"
ROLE_OF_YEAR[2025] = "extended_test"

ROLE_ORDER = ("nc_train", "da_train", "validation", "historical", "primary_test", "secondary_test", "extended_test")
ROLE_YEARS: dict[str, tuple[int, int]] = {}
for _y, _r in ROLE_OF_YEAR.items():
    a, b = ROLE_YEARS.get(_r, (_y, _y)); ROLE_YEARS[_r] = (min(a, _y), max(b, _y))
YEARS = tuple(range(min(ROLE_OF_YEAR), max(ROLE_OF_YEAR) + 1))

# numeric access in this round (plan §D2): only 2008–2021 artefacts may be read numerically by the audit / pilot; 2022–2025 are
# metadata-only.  The policy itself is in ``access.py``; this table only names the roles.
SEALED_ROLES = ("historical", "primary_test", "secondary_test", "extended_test")
OPEN_ROLES = ("nc_train", "da_train", "validation")

# roles whose data may be used to fit data-driven statistics for a given model (plan §D1: NC statistics only on 2008–2017,
# DA-specific statistics only on 2018–2020).  Anything fitted on another role is historical diagnosis only.
FIT_YEARS = {"nc": ("nc_train",), "da": ("da_train",), "selection": ("validation",)}


def theoretical_cycles(year: int) -> int:
    return _cal.isleap(year) and 1464 or 1460


THEORETICAL_CYCLES = {r: sum(theoretical_cycles(y) for y in YEARS if ROLE_OF_YEAR[y] == r) for r in ROLE_ORDER}
assert sum(THEORETICAL_CYCLES.values()) == 26300, THEORETICAL_CYCLES


def role_of_year(year: int) -> str:
    try:
        return ROLE_OF_YEAR[int(year)]
    except KeyError as e:
        raise ValueError(f"year {year} has no C+ role (expected {YEARS[0]}–{YEARS[-1]})") from e


def role_of_time(ts) -> str:
    return role_of_year(pd.Timestamp(ts).year)


def sample_id(valid) -> str:
    v = pd.Timestamp(valid)
    return f"{v:%Y%m%d}T{v.hour:02d}Z"


def shard_stamp(valid) -> str:
    """AIFS input shard name stem (``YYYYMMDDHH``) of one 0.25° frame."""
    v = pd.Timestamp(valid)
    return f"{v:%Y%m%d}{v.hour:02d}"


def background_name(valid) -> str:
    """Background file written by ``run_aifs_background.py`` for valid time ``t``."""
    v = pd.Timestamp(valid)
    return f"state_{v:%Y%m%d}T{v.hour:02d}.npz"


def cycles_of_year(year: int) -> list[pd.Timestamp]:
    """00/06/12/18 UTC of ``[year-01-01, year+1-01-01)`` — ``theoretical_cycles(year)`` stamps."""
    return list(pd.date_range(f"{year}-01-01 00:00", f"{year}-12-31 18:00", freq="6h"))


def _iso(ts) -> str:
    return pd.Timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class Cycle:
    sample_id: str
    valid_utc: str
    year: int
    month: int
    day: int
    hour: int
    role: str
    aifs_frames: tuple[str, str]          # shard stamps of t−12 h and t−6 h
    aifs_init_utc: str                    # t−6 h
    obs_window_utc: tuple[str, str]       # (t−6 h, t]  lower bound open
    obs_window_lower_open: bool
    receipt_deadline_utc: str             # t + 30 min, equality allowed
    obs_history_context_utc: tuple[str, str]  # METAR hourly history span t−6 h … t (context only, may cross a year boundary)

    def to_json(self) -> dict:
        d = asdict(self); d["aifs_frames"] = list(self.aifs_frames); d["obs_window_utc"] = list(self.obs_window_utc); d["obs_history_context_utc"] = list(self.obs_history_context_utc)
        return d


def make_cycle(valid) -> Cycle:
    v = pd.Timestamp(valid)
    if v.hour not in PHASES_UTC or v.minute or v.second or v.nanosecond:
        raise ValueError(f"cycle must be a 00/06/12/18 UTC valid time, got {v}")
    t6 = v - pd.Timedelta(hours=STEP_H); t12 = v - pd.Timedelta(hours=AIFS_HISTORY_H)
    return Cycle(sample_id=sample_id(v), valid_utc=_iso(v), year=v.year, month=v.month, day=v.day, hour=v.hour, role=role_of_year(v.year),
                 aifs_frames=(shard_stamp(t12), shard_stamp(t6)), aifs_init_utc=_iso(t6), obs_window_utc=(_iso(t6), _iso(v)), obs_window_lower_open=True,
                 receipt_deadline_utc=_iso(v + pd.Timedelta(minutes=RECEIPT_CUTOFF_MIN)),
                 obs_history_context_utc=(_iso(history_first_hour(v)), _iso(v)))


def build_calendar(years=YEARS) -> list[Cycle]:
    out: list[Cycle] = []
    for y in years:
        role_of_year(y)                                            # raises for unassigned years
        out.extend(make_cycle(v) for v in cycles_of_year(y))
    return out


def verify_calendar(cycles) -> dict:
    """Uniqueness, 6 h contiguity over the whole span, phase set, per-role theory totals, mutual exclusion (no stamp in two roles)."""
    rows = []
    for c in cycles:
        if isinstance(c, Cycle):
            rows.append(c)
        elif isinstance(c, dict) and "aifs_frames" in c:
            rows.append(_cycle_from_json(c))
        else:
            rows.append(make_cycle(pd.Timestamp(c["valid_utc"].replace("Z", ""))))
    ids = [c.sample_id for c in rows]
    times = [pd.Timestamp(c.valid_utc.replace("Z", "")) for c in rows]
    problems: list[str] = []
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1}); problems.append(f"duplicate sample ids: {dup[:5]} (+{max(len(dup) - 5, 0)})")
    srt = sorted(times)
    gaps = {(b - a) for a, b in zip(srt, srt[1:])}
    if gaps != {pd.Timedelta(hours=STEP_H)}:
        problems.append(f"calendar is not contiguous at 6 h: gaps {sorted({str(g) for g in gaps})}")
    bad_phase = [c.sample_id for c in rows if c.hour not in PHASES_UTC]
    if bad_phase:
        problems.append(f"non-synoptic phases: {bad_phase[:5]}")
    by_role: dict[str, list[Cycle]] = {r: [] for r in ROLE_ORDER}
    for c in rows:
        by_role[c.role].append(c)
    role_counts = {r: len(v) for r, v in by_role.items()}
    expected_span = {r: (len(range(*ROLE_YEARS[r])) ) for r in ROLE_ORDER}
    for r in ROLE_ORDER:
        ys = {c.year for c in by_role[r]}
        if ys and (min(ys), max(ys)) != ROLE_YEARS[r]:
            problems.append(f"role {r} has years {sorted(ys)}, expected {ROLE_YEARS[r]}")
        # contiguity inside a role: all cycles of its years present
        if by_role[r]:
            want = sum(theoretical_cycles(y) for y in range(ROLE_YEARS[r][0], ROLE_YEARS[r][1] + 1))
            if len(by_role[r]) != want:
                problems.append(f"role {r} has {len(by_role[r])} cycles, theory {want}")
    # mutual exclusion: a valid time maps to exactly one role
    seen: dict[str, str] = {}
    for c in rows:
        if c.sample_id in seen and seen[c.sample_id] != c.role:
            problems.append(f"{c.sample_id} claimed by {seen[c.sample_id]} and {c.role}")
        seen[c.sample_id] = c.role
    return {"ok": not problems, "problems": problems, "n": len(rows), "role_counts": role_counts, "theory": THEORETICAL_CYCLES,
            "theory_total": sum(THEORETICAL_CYCLES.values()), "first": _iso(srt[0]) if srt else None, "last": _iso(srt[-1]) if srt else None,
            "per_role_spans": {r: ([_iso(min(c.valid_utc for c in v)), _iso(max(c.valid_utc for c in v))] if v else None) for r, v in by_role.items()}}


def _cycle_from_json(c: dict) -> Cycle:
    """Rebuild a Cycle from a calendar / manifest row (lists or comma-joined strings), ignoring attached status columns."""
    d = {k: c[k] for k in Cycle.__dataclass_fields__}
    for k in ("aifs_frames", "obs_window_utc", "obs_history_context_utc"):
        v = d[k]; d[k] = tuple(v) if isinstance(v, list) else tuple(v.split(","))
    return Cycle(**d)


def calendar_signature(cycles) -> str:
    """Signature of the calendar content (version, every sample id with role, frames, window, deadline) — independent of row order."""
    rows = []
    for c in cycles:
        if isinstance(c, Cycle):
            rows.append(c)
        elif isinstance(c, dict) and "aifs_frames" in c:
            rows.append(_cycle_from_json(c))
        else:
            rows.append(make_cycle(pd.Timestamp(c["valid_utc"].replace("Z", ""))))
    rows = sorted(rows, key=lambda c: c.sample_id)
    lines = [SPLIT_VERSION] + [f"{c.sample_id}|{c.role}|{c.aifs_frames[0]}|{c.aifs_frames[1]}|{c.obs_window_utc[0]}|{c.obs_window_utc[1]}|{c.receipt_deadline_utc}" for c in rows]
    return sha256_text("\n".join(lines))


# ---------------------------------------------------------------------------------------------- observation window rules
def in_obs_window(obs_time, valid) -> bool:
    """V1.0.1: ``t − 6 h < obs_time ≤ t`` (lower bound open, upper closed)."""
    t = pd.Timestamp(valid); o = pd.Timestamp(obs_time)
    return (o > t - pd.Timedelta(hours=OBS_WINDOW_H)) and (o <= t)


def received_in_time(received, valid) -> bool:
    """``received ≤ t + 30 min``; equality is allowed; a missing receipt is not verifiable → False."""
    if received is None or (isinstance(received, float) and pd.isna(received)) or pd.isna(received):
        return False
    return pd.Timestamp(received) <= pd.Timestamp(valid) + pd.Timedelta(minutes=RECEIPT_CUTOFF_MIN)


def history_first_hour(valid) -> pd.Timestamp:
    """First hourly METAR partition that can hold timeObs in (t−6 h, t] (MADIS hourly files span [H−15, H+44] min): floor(t−6 h−45 min)."""
    return (pd.Timestamp(valid) - pd.Timedelta(hours=OBS_WINDOW_H) - pd.Timedelta(minutes=45)).floor("h")


def cross_year_context(valid) -> bool:
    """True when the hourly history span (first partition … t) or the (t−6 h, t] window crosses a 1 January boundary (context only, never a label)."""
    t = pd.Timestamp(valid)
    return (t - pd.Timedelta(hours=OBS_WINDOW_H)).year != t.year or history_first_hour(t).year != t.year


# ---------------------------------------------------------------------------------------------- forecast batches (grouped by init year)
def forecast_leads_within_partition(init, max_lead_h: int) -> list[int]:
    """Leads ``0 < lead ≤ max_lead_h`` (6-hourly) whose valid time stays inside the partition of the initial year.  Training /
    tuning must not reach into the next partition for labels; the denominator of the dropped leads is reported separately."""
    init = pd.Timestamp(init); end = pd.Timestamp(f"{init.year + 1}-01-01 00:00")
    return [L for L in range(STEP_H, max_lead_h + 1, STEP_H) if init + pd.Timedelta(hours=L) < end]


def _role_or_outside(valid) -> str:
    """Role of a valid time; years outside 2008–2025 (e.g. early 2026 reached by a +240 h forecast from late December 2025) are
    recorded as ``outside_split`` — listed as a reference-field need, never fetched or used as a label in this round."""
    y = pd.Timestamp(valid).year
    return ROLE_OF_YEAR.get(y, "outside_split")


def forecast_records(init_times, max_lead_h: int = 240) -> list[dict]:
    """One record per (init, lead): grouped by initial year (role by init), valid time and its role recorded, ``label_in_partition``
    flag.  A +240 h forecast from late December needs reference fields of the next year (early 2026 for 2025): listed, not fetched."""
    out = []
    for i in init_times:
        init = pd.Timestamp(i)
        if init.hour not in (0, 12):
            raise ValueError(f"forecast main table is 00/12 UTC only (plan §3): {init}")
        init_role = role_of_year(init.year)
        keep = set(forecast_leads_within_partition(init, max_lead_h))
        for L in range(STEP_H, max_lead_h + 1, STEP_H):
            v = init + pd.Timedelta(hours=L)
            out.append({"init_utc": _iso(init), "init_year": init.year, "init_role": init_role, "lead_h": L, "valid_utc": _iso(v), "valid_role": _role_or_outside(v),
                        "label_in_partition": L in keep, "reference_year_needed": v.year})
    return out


def forecast_denominator(init_times, max_lead_h: int = 240) -> dict:
    recs = forecast_records(init_times, max_lead_h)
    df = pd.DataFrame(recs)
    by_year = {str(y): {"inits": int(g.init_utc.nunique()), "records": int(len(g)), "label_in_partition": int(g.label_in_partition.sum()), "dropped_cross_partition": int((~g.label_in_partition).sum()),
                        "reference_years_needed": sorted({int(r) for r in g.reference_year_needed})} for y, g in df.groupby("init_year")}
    return {"max_lead_h": max_lead_h, "per_init_year": by_year, "total_records": int(len(df)), "total_dropped_cross_partition": int((~df.label_in_partition).sum())}
