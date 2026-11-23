"""Torch/GPU LETKF analysis (same math as letkf.LETKF, batched on device).

Verified against the numpy implementation and the analytic Kalman update in
tests/test_traditional_da.py. The GPU path exists because the local solves are
small dense eigenproblems at ~29k grid points; batched on a GPU they are much
faster than the numpy chunk loop.

Numerics: float64 throughout (same as numpy); no approximations beyond the
documented local ETKF (GC R-localization, ensemble-space form).
"""
from __future__ import annotations

import time

import numpy as np
import torch

NLAT, NLON = 121, 240


class TorchLETKF:
    def __init__(self, neighborhood, obs_values, r_diag, device, chunk=512,
                 return_ensemble=False):
        self.nb = neighborhood
        self.p = len(obs_values)
        self.device = device
        self.chunk = int(chunk)
        self.return_ensemble = bool(return_ensemble)
        self.y = torch.as_tensor(np.asarray(obs_values), dtype=torch.float64, device=device)
        self.r_diag = torch.as_tensor(np.asarray(r_diag), dtype=torch.float64, device=device)
        if self.y.shape != (self.p,) or self.r_diag.shape != (self.p,):
            raise ValueError("observation/R dimension mismatch")
        counts = np.array([len(ix) for ix in neighborhood.indices])
        self.counts = counts
        self.order = np.argsort(-counts, kind="stable")
        self.pmax = int(counts.max()) if len(counts) else 0

    def _batches(self):
        for start in range(0, len(self.order), self.chunk):
            js = self.order[start:start + self.chunk]
            P = max(int(self.counts[j]) for j in js)
            if P == 0:
                continue
            G = len(js)
            idx = np.zeros((G, P), dtype=np.int64)
            rho = np.zeros((G, P))
            for a, j in enumerate(js):
                n = len(self.nb.indices[j])
                idx[a, :n] = self.nb.indices[j]
                rho[a, :n] = self.nb.weights[j]
            yield js, idx, rho

    def analyze(self, background, perturbations, obs_anomalies, h_background):
        """background [82,H,W]; perturbations [k,82,H,W] (centered on background).

        obs_anomalies [p,k] = H(x_b + X_m) - H(x_b) (centered perturbation response);
        h_background [p] = H(x_b). Innovation is y - H(x_b).
        Returns (analysis [82,H,W], analysis perturbations [k,82,H,W], diagnostics).
        """
        t0 = time.perf_counter()
        dev = self.device
        xb = np.asarray(background, dtype=np.float64)
        X = np.asarray(perturbations, dtype=np.float64)
        k = X.shape[0]
        Y = np.asarray(obs_anomalies, dtype=np.float64)
        diag = {"k": k, "local_obs_max": self.pmax, "termination": "ok", "wall_seconds": 0.0}
        if self.p == 0 or self.nb.p == 0:
            diag.update(termination="no_observations", wall_seconds=time.perf_counter() - t0)
            return xb.copy(), X.copy(), diag
        xb_t = torch.as_tensor(xb, dtype=torch.float64, device=dev)
        Y_t = torch.as_tensor(Y, dtype=torch.float64, device=dev)
        sigma = torch.sqrt(self.r_diag)
        Ys = Y_t / sigma[:, None]
        hb = torch.as_tensor(np.asarray(h_background), dtype=torch.float64, device=dev)
        ds = (self.y - hb) / sigma
        flat_inc = torch.zeros((82, NLAT * NLON), dtype=torch.float64, device=dev)
        # points with no local observations keep the prior perturbations
        Xa = torch.as_tensor(X.reshape(k, 82, -1), dtype=torch.float64, device=dev).clone()
        eye = torch.eye(k, dtype=torch.float64, device=dev)
        sqrt_k1 = float(np.sqrt(k - 1.0))
        X_t = torch.as_tensor(X.reshape(k, 82, -1), dtype=torch.float64, device=dev)
        for js, idx, rho in self._batches():
            idx_t = torch.as_tensor(idx, dtype=torch.long, device=dev)
            rho_t = torch.as_tensor(rho, dtype=torch.float64, device=dev)
            js_t = torch.as_tensor(js, dtype=torch.long, device=dev)
            Yl = Ys[idx_t] * rho_t[..., None]              # [G,P,k]
            dl = ds[idx_t] * rho_t                         # [G,P]
            A = (k - 1.0) * eye + torch.einsum("gpk,gpl->gkl", Yl, Yl)
            b = torch.einsum("gpk,gp->gk", Yl, dl)
            lam, U = torch.linalg.eigh(A)
            lam = lam.clamp_min(1e-12)
            Utb = torch.einsum("gkl,gk->gl", U, b)
            wmean = torch.einsum("gkl,gl->gk", U, Utb / lam)
            Wp = sqrt_k1 * torch.einsum("gkl,gl,gnl->gkn", U, 1.0 / torch.sqrt(lam), U)
            # gather ensemble anomalies at the batch's grid points: [G,82,k]
            Xloc = X_t[:, :, js_t].permute(2, 1, 0)
            inc = torch.einsum("gck,gk->gc", Xloc, wmean)
            flat_inc[:, js_t] = inc.T
            Xaloc = torch.einsum("gck,gkn->gcn", Xloc, Wp)
            Xa[:, :, js_t] = Xaloc.permute(2, 1, 0)
        analysis = (xb_t + flat_inc.reshape(82, NLAT, NLON)).cpu().numpy()
        ensemble = Xa.reshape(k, 82, NLAT, NLON).cpu().numpy()
        diag["wall_seconds"] = time.perf_counter() - t0
        return analysis, ensemble, diag
