"""Dataset V1.0.1 — P1: derived-cache isolation across configurations (plan §P1).

v1.0 computed the derived-cache signature without ``sources`` / ``strict_sources`` / ``include_heldout`` and returned a cached
dict before the ``strict_sources`` check: a cache warmed by a single-source, non-strict dataset silently served a three-source or a
strict dataset (missing sources / archive gaps passed through).  These tests pin the fixed behaviour: order-equivalent source sets
share a signature, every configuration difference that changes the derived content changes the signature, cached and uncached
results are identical for all 7 non-empty source combinations, strict mode raises on archive gaps with and without a warm cache,
corrupt / stale files are rejected or rebuilt, concurrent writers and multi-worker loaders produce the same content, and held-out
records / targets never enter the model input.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")
from offgrid_da.dataset_v1.common import AUDIT  # noqa: E402

requires_data = pytest.mark.skipif(not (AUDIT / "availability.csv").exists(), reason="dataset_v1 products not built")
SOURCES = ("metar", "aircraft", "drifter")
COMBOS = sorted({tuple(s for s in SOURCES if (mask >> SOURCES.index(s)) & 1) for mask in range(1, 8)})


def _gap_cycle(split="test"):
    av = pd.read_csv(AUDIT / "availability.csv")
    g = av.loc[(av.split == split) & (av.aircraft_archive_status == "archive_missing")].sort_values("valid")
    return pd.Timestamp(g.valid.iloc[0])


def _first(x):
    return x[0]


def _arr(v):
    return v.numpy() if torch.is_tensor(v) else (np.asarray(v) if isinstance(v, np.ndarray) else None)


def _content(d):
    """Comparable content of a derived dict (or of a sample's observations): sources, n, status, arrays (numpy or torch, NaN-aware)."""
    out = {}
    for s, r in d["observations"].items():
        parts = {"n": int(r.get("n", 0)), "status": r.get("status")}
        for k in sorted(r):
            v = r[k]
            a = _arr(v)
            if a is not None and a.dtype.kind in "fbiu":
                if a.dtype.kind == "f":
                    a = np.where(np.isnan(a), 0.0, a)
                parts[k] = np.ascontiguousarray(a).astype(np.float64 if a.dtype.kind == "f" else a.dtype).tobytes()
            elif isinstance(v, dict):
                for kk in sorted(v):
                    a = _arr(v[kk])
                    if a is not None and a.dtype.kind in "fbiu":
                        if a.dtype.kind == "f":
                            a = np.where(np.isnan(a), 0.0, a)
                        parts[f"{k}.{kk}"] = np.ascontiguousarray(a).astype(np.float64 if a.dtype.kind == "f" else a.dtype).tobytes()
        out[s] = parts
    return out


@requires_data
def test_invalid_sources_rejected_and_order_equivalent_sets_share_signature(tmp_path):
    from offgrid_da.dataset_v1.dataset import OffgridDataset
    with pytest.raises(ValueError):
        OffgridDataset(split="val", limit=2, sources=("metar", "radar"))
    with pytest.raises(ValueError):
        OffgridDataset(split="val", limit=2, sources="metar")            # a bare string is not a source list
    a = OffgridDataset(split="val", limit=2, sources=("drifter", "metar", "aircraft"), derived_cache=tmp_path)
    b = OffgridDataset(split="val", limit=2, sources=("metar", "aircraft", "drifter"), derived_cache=tmp_path)
    c = OffgridDataset(split="val", limit=2, sources=("metar",), derived_cache=tmp_path)
    d = OffgridDataset(split="val", limit=2, sources=("metar", "aircraft", "drifter"), derived_cache=tmp_path, strict_sources=True)
    e = OffgridDataset(split="val", limit=2, sources=("metar", "aircraft", "drifter"), derived_cache=tmp_path, include_heldout=False)
    assert a.signature == b.signature and a.signature != c.signature and a.signature != d.signature and a.signature != e.signature
    a.derived(0); n = len(list(tmp_path.rglob("*.pt")))
    b.derived(0); assert len(list(tmp_path.rglob("*.pt"))) == n            # order-equivalent set reuses the file


@requires_data
@pytest.mark.parametrize("sources", COMBOS)
def test_cached_equals_uncached_for_all_source_combinations(sources, tmp_path):
    from offgrid_da.dataset_v1.dataset import OffgridDataset
    off = OffgridDataset(split="val", limit=3, sources=sources)
    on = OffgridDataset(split="val", limit=3, sources=sources, derived_cache=tmp_path)
    for i in range(3):
        u = off.derived(i); c = on.derived(i)
        expected_keys = set(sources) | ({"metar_heldout"} if "metar" in sources else set())
        assert set(c["observations"]) == set(u["observations"]) == expected_keys
        assert _content(c) == _content(u)
    cold = on.derived(0); f = next(tmp_path.rglob("20210101T00.pt")); mtime = f.stat().st_mtime_ns
    hot = on.derived(0); assert _content(hot) == _content(cold) and f.stat().st_mtime_ns == mtime        # served from disk, not rewritten


@requires_data
def test_strict_mode_raises_on_archive_gap_with_warm_and_cold_cache(tmp_path):
    from offgrid_da.dataset_v1.dataset import OffgridDataset
    gap = _gap_cycle("test")
    lax = OffgridDataset(split="test", limit=None, sources=("metar", "aircraft"), derived_cache=tmp_path)
    i = lax.valid_times.index(gap)
    d = lax.derived(i); assert d["observations"]["aircraft"]["status"] == "archive_missing"        # non-strict: explicit empty block
    strict = OffgridDataset(split="test", limit=None, sources=("metar", "aircraft"), derived_cache=tmp_path, strict_sources=True)
    assert strict.signature != lax.signature                                                      # strictness is part of the signature → no cross-config hit
    (tmp_path / strict.signature).mkdir(exist_ok=True)
    # a warm file under the STRICT signature but with lax content (the v1.0 failure mode) must not let the gap through
    lax_file = next((tmp_path / lax.signature).glob("*.pt")); forged = torch.load(lax_file, weights_only=False); forged["signature"] = strict.signature
    (tmp_path / strict.signature).mkdir(exist_ok=True); torch.save(forged, tmp_path / strict.signature / lax_file.name)
    with pytest.raises(RuntimeError):
        strict.derived(i)                                                                          # hit path
    (tmp_path / strict.signature / lax_file.name).unlink()
    with pytest.raises(RuntimeError):
        strict.derived(i)                                                                          # miss path
    with pytest.raises(RuntimeError):
        strict[i]                                                                                  # through __getitem__


@requires_data
def test_stale_or_corrupt_cache_is_rejected_or_rebuilt(tmp_path):
    from offgrid_da.dataset_v1.dataset import OffgridDataset
    ds = OffgridDataset(split="val", limit=2, sources=("metar",), derived_cache=tmp_path)
    ref = _content(ds.derived(0)); f = next(tmp_path.rglob("*.pt"))
    f.write_bytes(b"corrupt")
    with pytest.raises(Exception):
        ds.derived(0)
    f.unlink(); ds.derived(0); d = torch.load(f, weights_only=False); d["signature"] = "0" * 64; torch.save(d, f)
    with pytest.raises(ValueError):
        ds.derived(0)                                                                              # signature mismatch → refused, never served
    d["signature"] = ds.signature; d["derived"]["observations"] = {}; torch.save(d, f)
    again = ds.derived(0); assert _content(again) == ref                                           # inconsistent content → rebuilt


@requires_data
def test_concurrent_writers_and_multiworker_loader(tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from torch.utils.data import DataLoader
    from offgrid_da.dataset_v1.dataset import OffgridDataset
    ref = OffgridDataset(split="val", limit=4, sources=SOURCES, include_heldout=False)
    expected = [{k: v for k, v in _content(ref.derived(i)).items() if not k.endswith("_heldout")} for i in range(4)]     # samples never carry held-out records as model input
    cache = tmp_path / "c"; ds = OffgridDataset(split="val", limit=4, sources=SOURCES, derived_cache=cache, include_heldout=False)
    with ThreadPoolExecutor(max_workers=8) as ex:
        outs = list(ex.map(lambda k: ds.derived(k % 4), range(32)))
    assert all({k: v for k, v in _content(o).items() if not k.endswith("_heldout")} == expected[k % 4] for k, o in enumerate(outs)) and len(list(cache.rglob("*.pt"))) == 4
    cache2 = tmp_path / "w"; ds2 = OffgridDataset(split="val", limit=4, sources=SOURCES, derived_cache=cache2, include_heldout=False)
    dl = DataLoader(ds2, batch_size=1, num_workers=2, collate_fn=_first, multiprocessing_context="spawn")
    got = list(iter(dl))
    assert len(got) == 4 and len(list(cache2.rglob("*.pt"))) == 4
    for i, s in enumerate(got):
        assert s["sample_id"] == ref.sample_id(i) and _content({"observations": s["observations"]}) == expected[i]
        assert "evaluation" not in s and "target" not in s["observations"]
