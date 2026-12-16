"""B2 download driver: frozen sample plan (plan §B2.1), independent 4 GiB ledger, hard-link reuse of round-1 objects.
Priority: (1) S4 36 validation dates 2020, (2) S4 fit extension 2018–2019 same design, (3) S1/S2 sfcshp+adpsfc validation dates,
(4) S1/S2 fit subset (dates with (month_idx+day_idx) % 3 == 0, 12 per year), (5) extra S5 ascatw samples for the 2022 gap check."""
import sys, time
sys.path[:0] = ["src"]
import pandas as pd
from offgrid_da.obs_selection import b2 as B, common as C

ROUND1 = {"S4_aircar": C.RAW / "S4_aircar", "S4_aircft": C.RAW / "S4_aircft", "S5_ascatw": C.RAW / "S5_ascatw"}
STEM = {"S4_aircar": "aircar.bufr_d.nr", "S4_aircft": "aircft.bufr_d.nr", "S5_ascatw": "ascatw.bufr_d.nr"}


def fetch(stream, valid, note=""):
    v = pd.Timestamp(valid)
    fb = ROUND1.get(stream) / f"gdas.{v.strftime('%Y%m%d')}.t{v.hour:02d}z.{STEM[stream]}" if stream in ROUND1 else None
    try:
        t0 = time.time(); p = B.download(stream, v, round1_fallback=fb, note=note)
        return p, time.time() - t0
    except Exception as e:  # noqa: BLE001
        print("FAILED", stream, valid, type(e).__name__, str(e)[:120], flush=True)
        if "budget" in str(e):
            raise
        return None, 0.0


plan = []  # (priority, stream, valid, note)
val = B.validation_dates(2020)
for _, r in val.iterrows():
    for s in ("S4_aircar", "S4_aircft"):
        plan.append((1, s, r.cycle, f"validation month_idx={r.month_idx} day_idx={r.day_idx} season={r.season}"))
for y in (2018, 2019):
    for _, r in B.validation_dates(y).iterrows():
        for s in ("S4_aircar", "S4_aircft"):
            plan.append((2, s, r.cycle, f"fit-extension month_idx={r.month_idx} day_idx={r.day_idx}"))
for _, r in val.iterrows():
    for s in ("S1_sfcshp", "S2_adpsfc"):
        plan.append((3, s, r.cycle, f"validation month_idx={r.month_idx} day_idx={r.day_idx} season={r.season}"))
for y in (2018, 2019):
    for _, r in B.validation_dates(y).iterrows():
        if (r.month_idx + r.day_idx) % 3 != 0:
            continue
        for s in ("S1_sfcshp", "S2_adpsfc"):
            plan.append((4, s, r.cycle, f"fit-subset month_idx={r.month_idx} day_idx={r.day_idx}"))
# S5: 2022 gap check + one winter/summer sample for obs-time distribution (ascatw, no receipt)
for v in ("2022-03-15T00", "2022-09-15T12"):
    plan.append((5, "S5_ascatw", pd.Timestamp(v), "2022 sample (gap/obs-time check)"))

rows = []
for pr, s, v, note in plan:
    p, secs = fetch(s, v, note)
    rows.append({"priority": pr, "stream": s, "valid": v.isoformat(), "bytes": p.stat().st_size if p else None, "seconds": round(secs, 1), "note": note})
    print(f"[{pr}] {s} {v} {'ok ' + str(round(p.stat().st_size/2**20,1)) + ' MiB' if p else 'FAILED'} | B2 used {B.b2_used_bytes()/2**20:.0f} MiB", flush=True)
pd.DataFrame(rows).to_csv(B.B2_DIR / "download_plan_log.csv", index=False)
led = B.b2_ledger()
print("done; B2 used MiB", round(led["used_bytes"] / 2 ** 20, 1), "objects", len(led["files"]), "reused", sum(1 for f in led["files"] if f["reused"]), "cumulative with round1 MiB", round(led["cumulative_with_round1_bytes"] / 2 ** 20, 1))
