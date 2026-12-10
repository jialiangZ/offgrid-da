from pathlib import Path

import pytest
import torch

from offgrid_da.data.arches_training import LazyArchesDataset, StationMembership
from offgrid_da.data.metar import MetarReader
from offgrid_da.data.stations import station_role

ROOT = Path(__file__).resolve().parents[1]

# The ArchesWeather line was archived on 2026-12-06 (docs/experiment_logs/2026-12-06_ArchesWeather线_归档记录.md),
# but its T2M train/val backgrounds are still regenerated (scripts/prepare_data_1p5.sh, stage `t2m`): the da_12
# dataset indexes them (docs/experiment_logs/2026-12-11_ArchesWeather归档范围更正_da12活依赖_复核记录.md).
# These two tests need them, so they skip until the data rebuild has produced the family.
NEEDS_T2M = pytest.mark.skipif(
    not (ROOT / "outputs/bg_t2m_train_2018_2020/manifest.json").is_file(),
    reason="ArchesWeather T2M training backgrounds absent (data rebuild: scripts/prepare_data_1p5.sh t2m)")


@NEEDS_T2M
def test_lazy_constructor_does_not_scan_observations(monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        raise AssertionError("Construction scanned observations")
    monkeypatch.setattr(MetarReader, "read_window", forbidden)
    ds = LazyArchesDataset(ROOT, "train", cache_root=tmp_path)
    assert len(ds) == 4384
    assert not list(tmp_path.rglob("*.pt"))


@NEEDS_T2M
def test_lazy_cache_uses_identical_normalized_sample(monkeypatch, tmp_path):
    ds = LazyArchesDataset(ROOT, "train", cache_root=tmp_path)
    first = ds[0]
    def forbidden(*args, **kwargs):
        raise AssertionError("Cache hit queried observations")
    monkeypatch.setattr(MetarReader, "read_window", forbidden)
    again = ds[0]
    torch.testing.assert_close(first["background_normalized"], again["background_normalized"], rtol=0, atol=0)
    assert first["context_station_ids"] == again["context_station_ids"]
    ds.validate_sample(again)


def test_hashed_membership_is_independent_of_time_window():
    context = StationMembership("context", "default", .2, 42)
    heldout = StationMembership("heldout", "default", .2, 42)
    for station in ("VHHH", "KJFK", "EGLL", "RJTT"):
        assert (station in context) == (station_role(station) == "context")
        assert (station in context) != (station in heldout)

