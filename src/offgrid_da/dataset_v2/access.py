"""D1 — access control: sealed-year guard (before any ``open``), partition / label isolation, fit-year scopes, cache signatures.

Default is deny.  A reader must hold an ``AccessPolicy`` that names the roles it is allowed to open numerically; metadata (listings,
manifests, coordinates) is always allowed.  Every check happens *before* a file is opened, so a sealed-year path that does not even
exist raises ``SealedAccessError`` (not ``FileNotFoundError``) — that is what the tests assert.  Tests never touch real sealed data.

Fit-year scopes (plan §D1): NC data-driven statistics may only be fitted on 2008–2017, DA-specific statistics only on 2018–2020;
anything fitted elsewhere (old da_09 loss weights, 2018–2020 input statistics) is *historical diagnosis only* and is rejected for a
strict NC fit or for model selection by ``assert_fit_scope``.  ``refit_loss_weights`` re-estimates the same error-balanced formula
(``scripts/error_balanced.fit_weights``, 10 groups × 0.1) on the errors of the declared scope and signs the result with its fit years.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .common import ROOT, sha256_text, sha256_file
from .split import ROLE_OF_YEAR, SEALED_ROLES, OPEN_ROLES, FIT_YEARS, role_of_time, ROLE_ORDER, SPLIT_VERSION

METADATA = "metadata"
NUMERIC = "numeric"


class AccessError(PermissionError):
    pass


class SealedAccessError(AccessError):
    """Numeric access to a role that the current policy does not authorise (2022–2025 are metadata-only in this round)."""


class PartitionError(AccessError):
    """Mixed-year / cross-partition label or unassigned year."""


class CacheSignatureError(AccessError):
    """Cache header does not match the current signature (manifest, role, fit scope, policy) — stale cache."""


@dataclass(frozen=True)
class AccessPolicy:
    purpose: str
    numeric_roles: frozenset
    split_signature: str | None = None

    @staticmethod
    def deny_all(purpose: str = "default") -> "AccessPolicy":
        return AccessPolicy(purpose=purpose, numeric_roles=frozenset())

    @staticmethod
    def for_purpose(purpose: str, roles, split_signature: str | None = None) -> "AccessPolicy":
        bad = set(roles) - set(ROLE_ORDER)
        if bad:
            raise AccessError(f"unknown roles {sorted(bad)}")
        return AccessPolicy(purpose=purpose, numeric_roles=frozenset(roles), split_signature=split_signature)

    def describe(self) -> dict:
        return {"purpose": self.purpose, "numeric_roles": sorted(self.numeric_roles), "metadata_roles": "all", "split_signature": self.split_signature}

    def authorize(self, valid, mode: str, what: str = "") -> str:
        """Return the role of ``valid`` if ``mode`` is permitted, else raise.  Must be called before opening any file."""
        try:
            role = role_of_time(valid)
        except ValueError as e:
            raise PartitionError(str(e)) from e
        if mode == METADATA:
            return role
        if mode != NUMERIC:
            raise AccessError(f"unknown access mode {mode!r}")
        if role not in self.numeric_roles:
            raise SealedAccessError(f"[{self.purpose}] numeric access to {pd.Timestamp(valid):%Y-%m-%dT%H:%MZ} (role={role}) is not authorised; "
                                    f"authorised roles: {sorted(self.numeric_roles) or 'none'}{' — ' + what if what else ''}")
        return role

    def open_numeric(self, valid, path, opener=None, **kw):
        """Guarded open: authorise, then ``opener(path, **kw)``.  The authorisation precedes any filesystem access to ``path``."""
        self.authorize(valid, NUMERIC, what=str(path))
        opener = opener or (lambda p, **k: __import__("numpy").load(p, **k))
        return opener(path, **kw)


# policies used by this round
POLICY_AUDIT_METADATA = AccessPolicy.deny_all("D2 audit: listings / manifests / coordinates only")
POLICY_PILOT = AccessPolicy.for_purpose("D3 pilot: replay 2019 + 2008/2012/2017 +6h backgrounds", OPEN_ROLES)


# ---------------------------------------------------------------------------------------------- partition / label isolation
def assert_same_partition(valid_times, role: str | None = None) -> str:
    """All stamps must belong to one role (optionally the given one); mixed years across partitions are rejected."""
    roles = {role_of_time(v) for v in valid_times}
    if len(roles) != 1:
        raise PartitionError(f"mixed partitions in one batch: {sorted(roles)}")
    r = roles.pop()
    if role is not None and r != role:
        raise PartitionError(f"batch role {r} but {role} expected")
    return r


def assert_label_in_partition(label_time, sample_time) -> None:
    """A label used for training / tuning must lie in the partition of its sample (the partition of the *label's* valid time)."""
    if role_of_time(label_time) != role_of_time(sample_time):
        raise PartitionError(f"label {pd.Timestamp(label_time)} is in partition {role_of_time(label_time)} but the sample is {role_of_time(sample_time)}")


def assert_role_override(requested_role: str, valid) -> None:
    """A caller that asks for a role explicitly (e.g. ``split='da_train'``) is refused when the stamp is not of that role."""
    actual = role_of_time(valid)
    if actual != requested_role:
        raise AccessError(f"role override refused: {pd.Timestamp(valid):%Y%m%dT%H%MZ} is {actual}, not {requested_role}")


# ---------------------------------------------------------------------------------------------- fit-year scopes
def fit_years_signature(model: str, years) -> str:
    return sha256_text(f"{SPLIT_VERSION}|fit|{model}|" + ",".join(str(y) for y in sorted(set(int(y) for y in years))))


def scope_years(model: str) -> tuple[int, ...]:
    roles = FIT_YEARS[model]
    return tuple(y for y in ROLE_OF_YEAR if ROLE_OF_YEAR[y] in roles)


def assert_fit_scope(model: str, years, what: str = "statistics") -> str:
    """Every year used to fit must be inside the model's declared scope; returns the fit-years signature."""
    allowed = set(scope_years(model)); used = {int(y) for y in years}
    if not used:
        raise PartitionError(f"{what}: no years")
    bad = sorted(used - allowed)
    if bad:
        raise PartitionError(f"{what} for {model} fitted on {sorted(used)} — outside the allowed scope {min(allowed)}–{max(allowed)} (years {bad})")
    return fit_years_signature(model, used)


def assert_stats_header(header: dict, model: str, what: str = "statistics") -> str:
    """A statistics / weights header must carry ``fit_years`` inside the model's scope; headers without a scope (old artefacts) are
    *historical only* and are rejected for strict use."""
    if header.get("fit_years") is None:
        raise PartitionError(f"{what} has no fit-years scope (historical artefact) — not admissible for {model}; re-estimate with refit_* on the declared scope")
    return assert_fit_scope(model, header["fit_years"], what)


def _fit_weights():
    spec = importlib.util.spec_from_file_location("error_balanced", ROOT / "scripts/error_balanced.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod.fit_weights


def refit_loss_weights(mse_by_cycle: dict, model: str, physical_std=None, channel_names=None) -> dict:
    """Re-estimate the frozen error-balanced loss weights with the *same formula* on errors of the declared scope only.
    ``mse_by_cycle``: {year or 'YYYY-MM-DDTHH': 82-vector of cos-lat pooled per-channel MSE of the training background}.  Returns a
    signed header (``fit_years``, ``fit_years_signature``, ``scope``, weights, scale) admissible for ``model``."""
    years = {int(str(k)[:4]) for k in mse_by_cycle}
    sig = assert_fit_scope(model, years, "loss weights")
    mse = np.mean(np.stack([np.asarray(v, dtype=np.float64) for v in mse_by_cycle.values()]), axis=0)
    weights, scale = _fit_weights()(mse)
    out = {"model": model, "scope": "error-balanced, 10 groups x 0.1 (scripts/error_balanced.fit_weights), floored per-channel scaling", "fit_years": sorted(years), "fit_years_signature": sig,
           "n_cycles": int(len(mse_by_cycle)), "loss_weights": weights.tolist(), "effective_normalized_error_scale": scale.tolist(), "split_version": SPLIT_VERSION}
    if physical_std is not None:
        out["physical_error_rms"] = (np.sqrt(mse) * np.asarray(physical_std)).tolist()
    if channel_names is not None:
        out["channel_names"] = list(channel_names)
    return out


# ---------------------------------------------------------------------------------------------- scales / units at the model boundary
def normalize(x, mean, std):
    return (np.asarray(x, dtype=np.float64) - np.asarray(mean, dtype=np.float64)) / np.asarray(std, dtype=np.float64)


def denormalize(z, mean, std):
    return np.asarray(z, dtype=np.float64) * np.asarray(std, dtype=np.float64) + np.asarray(mean, dtype=np.float64)


def round_trip_check(x, mean, std, rtol: float = 1e-9, atol: float = 1e-9) -> float:
    """Max |denorm(norm(x)) − x| in physical units (must be ≪ the channel's physical resolution)."""
    x = np.asarray(x, dtype=np.float64); back = denormalize(normalize(x, mean, std), mean, std)
    err = float(np.max(np.abs(back - x)))
    if not (err <= atol + rtol * float(np.max(np.abs(x)))):
        raise ValueError(f"normalisation round trip failed: max abs error {err}")
    return err


def reconcile_scales(new_stats: dict, old_stats: dict) -> dict:
    """Side-by-side of two state statistics (per channel: mean, std, ratio, physical RMSE of a normalised error under both).  The
    old scale is reported for historical diagnosis only — never used to weight or select under the new scope."""
    sn = np.asarray(new_stats["std"], dtype=np.float64); so = np.asarray(old_stats["std"], dtype=np.float64)
    mn = np.asarray(new_stats["mean"], dtype=np.float64); mo = np.asarray(old_stats["mean"], dtype=np.float64)
    return {"new_header": {k: new_stats.get(k) for k in ("fit_years", "fit_years_signature", "split_version")}, "old_header": {k: old_stats.get(k) for k in ("fit_years", "fit_years_signature", "split_version", "interval")},
            "per_channel": {"mean_new": mn.tolist(), "mean_old": mo.tolist(), "std_new": sn.tolist(), "std_old": so.tolist(), "std_ratio_new_over_old": (sn / so).tolist(), "mean_shift_in_old_std": ((mn - mo) / so).tolist()},
            "note": "physical RMSE = normalised RMSE x std of the statistics that produced the normalisation; mixing scales is a diagnostic, not a metric"}


def score_under_scale(normalized_rmse: np.ndarray, std) -> float:
    """Scalar score (plain mean of per-channel physical RMSE) under one scale — for old/new reconciliation tables only."""
    return float(np.mean(np.asarray(normalized_rmse, dtype=np.float64) * np.asarray(std, dtype=np.float64)))


# ---------------------------------------------------------------------------------------------- cache signatures
def cache_signature(split_signature: str, role: str, fit_scope_signature: str | None, purpose: str, *extra) -> str:
    return sha256_text("|".join([SPLIT_VERSION, "cache", split_signature, role, fit_scope_signature or "-", purpose, *map(str, extra)]))


def check_cache_header(header: dict, expected_signature: str, what: str = "cache") -> None:
    got = header.get("signature")
    if got != expected_signature:
        raise CacheSignatureError(f"{what}: signature {got!r} != expected {expected_signature!r} (stale / foreign cache) — rebuild into a new signature directory; the old one is left untouched")


def load_or_rebuild(header_path, expected_signature: str, rebuild, what: str = "cache"):
    """Idempotent resume: a header with the current signature → reuse; missing / stale → ``rebuild()`` writes a fresh header.  A stale
    cache is never overwritten in place (``rebuild`` must write under the new signature)."""
    header_path = Path(header_path)
    if header_path.exists():
        try:
            import json
            check_cache_header(json.loads(header_path.read_text()), expected_signature, what)
            return {"status": "reused", "header": str(header_path)}
        except CacheSignatureError:
            pass
    out = rebuild(expected_signature)
    return {"status": "rebuilt", "header": str(header_path), "result": out}


def file_sha(path) -> str:
    return sha256_file(path)
