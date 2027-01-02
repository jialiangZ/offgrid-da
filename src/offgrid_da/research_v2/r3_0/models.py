"""R3.0 frozen statistical models (plan §3): fold-internal standardisation, ridge value regression (intercept free), pairwise
ridge, calendar-only ridge, fc-fixed, out-of-fold decisions and the shared-cluster bootstrap refit.

Objective of every ridge: training mean squared error + 0.1·‖w‖² with the intercept unpenalised →
w = (ZᵀZ/n + λI)⁻¹ Zᵀ(y−ȳ)/n on standardised training features (mean and *population* std fitted on the training cycles only;
zero-variance columns are set to zero).  E1 (NC) has value exactly 0; the action with the largest predicted value wins, exact ties
resolved by the frozen action order E1,E2,E4,E5,E6,E7,E8,E9,P3.  Pairwise: 36 pairs, target 1/0/0.5 for V(a)>V(b) / < / =,
prediction clipped to [0,1], the reversed pair contributes the complement, action with the most expected wins wins.
The *fit* functions see only training rows; *predict* sees only the fitted model and held-out features.
"""
from __future__ import annotations

import numpy as np

from . import common as RX

ACTIONS = RX.ACTION_ORDER
NON_E1 = RX.NON_E1_ACTIONS                   # 8 fitted actions in frozen order
PAIRS = tuple((i, j) for i in range(len(ACTIONS)) for j in range(i + 1, len(ACTIONS)))   # 36
assert len(PAIRS) == 36 and len(NON_E1) == 8
CONST_VAR_REL = 1e-20


# ---------------------------------------------------------------------------------------------- single fits (fold role)
def standardize_fit(X: np.ndarray, w: np.ndarray | None = None) -> dict:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2:
        raise ValueError("X must be 2-D")
    w = np.ones(X.shape[0]) if w is None else np.asarray(w, dtype=np.float64)
    if w.shape != (X.shape[0],) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights malformed")
    sw = w.sum(); mu = (w @ X) / sw
    var = (w @ (X - mu) ** 2) / sw
    const = var <= CONST_VAR_REL * max(float(var.max()), 1e-300)
    sigma = np.sqrt(var); sigma[const] = 1.0
    return {"mu": mu, "sigma": sigma, "const": const}


def ridge_fit(Z: np.ndarray, Yc: np.ndarray, lam: float, w: np.ndarray | None = None) -> np.ndarray:
    """(Σ w Z Zᵀ/n + λI)⁻¹ (Σ w Z Yc/n) → [k, A]; Z, Yc centred (Z standardised, constant columns zero)."""
    Z = np.asarray(Z, dtype=np.float64); Yc = np.asarray(Yc, dtype=np.float64)
    w = np.ones(Z.shape[0]) if w is None else np.asarray(w, dtype=np.float64)
    n = w.sum()
    A = (Z * w[:, None]).T @ Z / n + lam * np.eye(Z.shape[1])
    b = (Z * w[:, None]).T @ Yc / n
    return np.linalg.solve(A, b)


def ridge_objective(Z, Y, W, b, lam, w=None) -> float:
    """mean squared error + λ‖W‖² (for the analytic test)."""
    w = np.ones(Z.shape[0]) if w is None else w
    res = Y - (Z @ W + b)
    return float((w @ (res ** 2).sum(1)) / w.sum() + lam * float((W ** 2).sum()))


def fit_value_model(X_tr: np.ndarray, Y_tr: np.ndarray, lam: float = RX.RIDGE_LAMBDA) -> dict:
    """Fit one ridge per column of Y_tr (training rows only)."""
    st = standardize_fit(X_tr)
    Z = (X_tr - st["mu"]) / st["sigma"]; Z[:, st["const"]] = 0.0
    mu_y = Y_tr.mean(axis=0)
    W = ridge_fit(Z, Y_tr - mu_y, lam)
    return {"mu": st["mu"], "sigma": st["sigma"], "const": st["const"], "mu_y": mu_y, "W": W, "lam": float(lam), "n_train": int(X_tr.shape[0])}


def predict_value_model(model: dict, X_te: np.ndarray) -> np.ndarray:
    Z = (np.asarray(X_te, dtype=np.float64) - model["mu"]) / model["sigma"]; Z[:, model["const"]] = 0.0
    return Z @ model["W"] + model["mu_y"]


def decide_from_values(Yhat: np.ndarray) -> np.ndarray:
    """E1 value ≡ 0 at index 0; argmax with the frozen order (first max) → action index [...]."""
    Yhat = np.asarray(Yhat, dtype=np.float64)
    if Yhat.shape[-1] != len(NON_E1):
        raise ValueError("need 8 predicted non-E1 values")
    return np.argmax(np.concatenate([np.zeros(Yhat.shape[:-1] + (1,)), Yhat], axis=-1), axis=-1)


def pairwise_targets(V: np.ndarray) -> np.ndarray:
    V = np.asarray(V, dtype=np.float64)
    if V.shape[-1] != len(ACTIONS):
        raise ValueError("V must have 9 action columns")
    out = np.empty(V.shape[:-1] + (len(PAIRS),))
    for p, (i, j) in enumerate(PAIRS):
        a, b = V[..., i], V[..., j]
        out[..., p] = np.where(a > b, 1.0, np.where(a < b, 0.0, 0.5))
    return out


def pairwise_decide(P: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    P = np.asarray(P, dtype=np.float64)
    if P.shape[-1] != len(PAIRS):
        raise ValueError("need 36 pairwise probabilities")
    P = np.clip(P, 0.0, 1.0)
    S = np.zeros(P.shape[:-1] + (len(ACTIONS),))
    for p, (i, j) in enumerate(PAIRS):
        S[..., i] += P[..., p]; S[..., j] += 1.0 - P[..., p]
    return np.argmax(S, axis=-1), S


def fc_fixed_select(L_tr: np.ndarray, w: np.ndarray | None = None) -> int:
    """Pooled +6h MSE per action on the training cycles → argmin with the frozen order."""
    L_tr = np.asarray(L_tr, dtype=np.float64)
    w = np.ones(L_tr.shape[0]) if w is None else np.asarray(w, dtype=np.float64)
    return int(np.argmin((w @ L_tr) / w.sum()))


def oracle_actions(L: np.ndarray) -> np.ndarray:
    """Post-hoc per-cycle argmin over actions (first min = frozen order); scoring role only."""
    return np.argmin(np.asarray(L, dtype=np.float64), axis=-1)


# ---------------------------------------------------------------------------------------------- leave-one-month-out (fit role / predict role)
def values_from_losses(L6: np.ndarray) -> np.ndarray:
    """V(a) = L(E1) − L(a) per seed/cycle (+6h global T2M MSE, K²); V(E1) ≡ 0 exactly."""
    L6 = np.asarray(L6, dtype=np.float64)
    return L6[..., :1] - L6


def lomo_fit(X_fs: dict[str, np.ndarray], L6: np.ndarray, clusters: np.ndarray, folds: list[dict], lam: float = RX.RIDGE_LAMBDA) -> dict:
    """Fit every (fold, seed, strategy) on the training cycles' +6h global T2M losses L6[seed, cycle, action] only.

    fc-fixed = argmin of the pooled training loss; value / pairwise models use V = L(E1) − L(a).
    Returns a models table with train / held-out id hashes; no held-out label enters any fitted quantity."""
    models = {"lam": lam, "folds": []}
    V6 = values_from_losses(L6)
    for fr in folds:
        m = fr["fold"]; tr = np.flatnonzero(clusters != m); te = np.flatnonzero(clusters == m)
        if len(tr) != 44 or len(te) != 4:
            raise ValueError("fold sizes must be 44 train / 4 held-out cycles")
        per_seed = {}
        for si, s in enumerate(RX.SEEDS):
            L_tr, V_tr = L6[si][tr], V6[si][tr]                        # [44, 9]
            entry = {"fc_fixed_action": ACTIONS[fc_fixed_select(L_tr)]}
            for fs in ("T", "Td", "TD"):
                X_tr = X_fs[fs][si][tr]                                # [44, k]
                entry[f"value_{fs}"] = fit_value_model(X_tr, V_tr[:, 1:], lam)   # 8 non-E1 values
            entry["pairwise"] = fit_value_model(X_fs["TD"][si][tr], pairwise_targets(V_tr), lam)
            per_seed[str(s)] = entry
        models["folds"].append({"fold": int(m), "train_ids_sha256": RX.sha_ids(RX.FIXED_IDS[i] for i in tr), "heldout_ids_sha256": RX.sha_ids(RX.FIXED_IDS[i] for i in te),
                                "n_train": int(len(tr)), "n_heldout": int(len(te)), "seeds": per_seed})
    return models


def lomo_predict(models: dict, X_fs: dict[str, np.ndarray], clusters: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Out-of-fold decisions action_idx[strategy][seed][cycle] from fitted models + held-out features only."""
    dec = {st: {str(s): np.full(RX.N_CYCLES, -1, dtype=np.int64) for s in RX.SEEDS} for st in RX.LEARNED + ("fc-fixed",)}
    detail = {st: {str(s): np.full((RX.N_CYCLES, 36 if st == "Pairwise" else 8), np.nan) for s in RX.SEEDS} for st in RX.LEARNED}
    for fr in models["folds"]:
        m = fr["fold"]; te = np.flatnonzero(clusters == m)
        for si, s in enumerate(RX.SEEDS):
            e = fr["seeds"][str(s)]
            dec["fc-fixed"][str(s)][te] = RX.ACTION_ORDER.index(e["fc_fixed_action"])
            for st, fs in (("Calendar", "T"), ("FVL-Ridge-Td", "Td"), ("FVL-Ridge", "TD")):
                yh = predict_value_model(e[f"value_{fs}"], X_fs[fs][si][te])
                dec[st][str(s)][te] = decide_from_values(yh); detail[st][str(s)][te] = yh
            pp = predict_value_model(e["pairwise"], X_fs["TD"][si][te])
            d, _score = pairwise_decide(pp)
            dec["Pairwise"][str(s)][te] = d; detail["Pairwise"][str(s)][te] = pp
    for st in dec:
        for s in dec[st]:
            if (dec[st][s] < 0).any():
                raise ValueError(f"out-of-fold decisions incomplete for {st}/{s}")
    return {"decisions": dec, "detail": detail}


# ---------------------------------------------------------------------------------------------- batched weighted refit (bootstrap / LOCO, scoring role)
def batched_fit_predict(X: np.ndarray, Y: np.ndarray, W: np.ndarray, test_idx: np.ndarray, lam: float = RX.RIDGE_LAMBDA) -> tuple[np.ndarray, dict]:
    """Weighted standardise + ridge for B weight vectors at once.

    X [n,k], Y [n,A], W [B,n] (training weights; 0 excludes a cycle, e.g. every copy of the held-out month), test_idx [B,t].
    Returns ŷ [B,t,A] and the per-batch statistics.  Rows with identical weights reduce exactly to the single-fit path."""
    X = np.asarray(X, dtype=np.float64); Y = np.asarray(Y, dtype=np.float64); W = np.asarray(W, dtype=np.float64)
    n, k = X.shape; B = W.shape[0]
    if Y.shape[0] != n or W.shape[1] != n or test_idx.shape[0] != B:
        raise ValueError("shape mismatch")
    sw = W.sum(1)                                                # [B]
    mu_x = (W @ X) / sw[:, None]; mu_y = (W @ Y) / sw[:, None]
    Xc = X[None] - mu_x[:, None, :]                              # [B,n,k]
    var = (W[:, :, None] * Xc ** 2).sum(1) / sw[:, None]         # [B,k]
    const = var <= CONST_VAR_REL * np.maximum(var.max(1, keepdims=True), 1e-300)
    sigma = np.sqrt(var); sigma[const] = 1.0
    Z = Xc / sigma[:, None, :]; Z = np.where(const[:, None, :], 0.0, Z)
    Yc = Y[None] - mu_y[:, None, :]                              # [B,n,A]
    WZ = W[:, :, None] * Z
    A = np.einsum("bni,bnj->bij", WZ, Z) / sw[:, None, None] + lam * np.eye(k)[None]
    b = np.einsum("bni,bna->bia", WZ, Yc) / sw[:, None, None]
    Wc = np.linalg.solve(A, b)                                   # [B,k,A]
    Xt = X[test_idx]                                             # [B,t,k]
    Zt = (Xt - mu_x[:, None, :]) / sigma[:, None, :]; Zt = np.where(const[:, None, :], 0.0, Zt)
    Yhat = np.einsum("btk,bka->bta", Zt, Wc) + mu_y[:, None, :]
    return Yhat, {"mu_x": mu_x, "sigma": sigma, "const": const, "mu_y": mu_y, "W": Wc}


def batched_fc_fixed(L: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Weighted pooled loss per action → argmin (first min = frozen order) → action index [B]."""
    return np.argmin((W @ np.asarray(L, dtype=np.float64)) / W.sum(1, keepdims=True), axis=1)


def refit_decisions(X_fs: dict[str, np.ndarray], L6: np.ndarray, W: dict[str, np.ndarray], test_idx: np.ndarray, lam: float = RX.RIDGE_LAMBDA) -> dict:
    """All strategies for one seed: L6 [n, 9] +6h losses; W maps feature-set name → [B,n] weights (same rows across sets);
    returns action_idx[strategy][B,t]."""
    B, t = test_idx.shape
    V6 = values_from_losses(L6)
    out = {}
    out["fc-fixed"] = batched_fc_fixed(L6, W["TD"])[:, None].repeat(t, axis=1)
    for st, fs in (("Calendar", "T"), ("FVL-Ridge-Td", "Td"), ("FVL-Ridge", "TD")):
        Yhat, _ = batched_fit_predict(X_fs[fs], V6[:, 1:], W[fs], test_idx, lam)
        out[st] = decide_from_values(Yhat)
    P, _ = batched_fit_predict(X_fs["TD"], pairwise_targets(V6), W["TD"], test_idx, lam)
    out["Pairwise"], _ = pairwise_decide(P)
    return out
