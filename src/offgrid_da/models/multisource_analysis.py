"""Multi-source analysis model: the frozen ``CrossAttentionAnalysisModel`` (82-channel output, same static input,
same observation encoder and spatial attention) plus two OPTIONAL additive input modules:

  * temporal  — ``TemporalEncoder`` over per-(station, variable) METAR hour-bin sequences (arm H6); its output is
                added to the token of the latest report before the unchanged spatial attention.  L6/M1 samples
                simply carry no history, so M1, L6 and H6 share the encoder and parameter layout.
  * radiosonde — ``RadiosondeEncoder`` + an independent attention branch (own weights, radius 1000 km, at most
                ``max_sonde_tokens`` tokens per grid query) whose update is added to the grid features before
                the output convolution.  No valid segment within the radius -> update exactly zero.

  * source branches (plan obs_selection_h6 §C0) — one ``SourceBranch`` per additional observation source (``branches`` dict,
                e.g. ``{"aircraft": {...}, "drifter": {...}}``): own encoder, own radius-limited cross-attention with its own
                neighbour budget (``max_tokens`` per grid query), applied as a residual after the METAR path so the METAR 80
                neighbours are never shared.  Each source is passed in ``sources[name] = {features, mask, locations}`` and can be
                switched independently through ``source_modes[name]`` ∈ {off, meta, wind, full}; an empty or masked-out source
                contributes exactly zero.  Branches are created AFTER the base and temporal modules, so the paired initialisation
                of the shared modules is identical to the H6 model of the same seed.

The old path is untouched: with ``temporal=False, radiosonde=False, branches={}`` the module has exactly the base
parameters and a historical checkpoint loads with ``strict=True``; the forward is bitwise identical.
Construction keeps the paired-initialisation rule (``torch.manual_seed(seed)`` right before the base model;
new modules are created afterwards so they never perturb the base layers).
"""
from __future__ import annotations

import math

import torch
from torch import nn

from .analysis import CrossAttentionAnalysisModel
from .radiosonde_encoder import RadiosondeEncoder
from .source_branch import SourceBranch
from .temporal_encoder import TemporalEncoder

SOURCE_MODES = ("off", "meta", "wind", "full")


class MultisourceAnalysisModel(CrossAttentionAnalysisModel):
    def __init__(self, channels=82, dim=128, heads=8, depth=4, injection='layered', radius_km=1000., max_neighbors=80, query_chunk=1024,
                 temporal: bool = False, radiosonde: bool = False, max_steps: int = 24, max_sonde_tokens: int = 12, sonde_radius_km: float = 1000.,
                 num_variables: int = 32, branches: dict | None = None):
        super().__init__(channels=channels, dim=dim, heads=heads, depth=depth, injection=injection, radius_km=radius_km,
                         max_neighbors=max_neighbors, query_chunk=query_chunk)
        self.use_temporal = bool(temporal); self.use_radiosonde = bool(radiosonde)
        self.branch_names = tuple(sorted((branches or {}).keys()))
        self.max_sonde_tokens = int(max_sonde_tokens); self.sonde_radius_km = float(sonde_radius_km)
        if self.use_temporal:
            self.temporal = TemporalEncoder(dim, max_steps=max_steps, heads=max(1, heads // 2), num_variables=num_variables)
        if self.use_radiosonde:
            self.sonde_encoder = RadiosondeEncoder(dim)
            self.sonde_attention = nn.MultiheadAttention(dim, heads, batch_first=True)
            self.sonde_norm = nn.LayerNorm(dim)
        # additional source branches are created last (paired initialisation of base + temporal modules is unchanged)
        self.source_branches = nn.ModuleDict({name: SourceBranch(dim, heads, in_features=int(cfg["in_features"]), numeric_dims=cfg.get("numeric_dims", ()),
                                                                 wind_mask_dims=cfg.get("wind_mask_dims", ()), radius_km=float(cfg.get("radius_km", 1000.)),
                                                                 max_tokens=int(cfg.get("max_tokens", 12)), selection=cfg.get("selection", "nearest"),
                                                                 band_edges=cfg.get("band_edges")) for name, cfg in sorted((branches or {}).items())})

    # ------------------------------------------------------------------------------------------
    @classmethod
    def from_base_config(cls, config: dict, **extra) -> "MultisourceAnalysisModel":
        """Build from a Step 8.5 / da_12 ``config['model']`` dict (dim/heads/depth/injection/radius_km/max_neighbors/query_chunk)."""
        keys = {k: config[k] for k in ("dim", "heads", "depth", "injection", "radius_km", "max_neighbors", "query_chunk") if k in config}
        return cls(channels=config.get("channels", 82), **keys, **extra)

    @staticmethod
    def _select(sim, valid, cosine, k: int, selection: str = "nearest", bands=None):
        """Neighbour selection shared by the attention path and the audits.

        ``nearest``    : k highest cosine similarities, then the radius test (``good``).
        ``stratified`` : per pressure band the k nearest (by cosine) in-radius candidates; bands ordered by their nearest candidate
                         (nearest band first); round-robin over the non-empty bands (one candidate per band per round, nearest first)
                         until k slots are filled; the ordering covers every in-radius candidate, so leftover slots fall to the next
                         candidates in that order.  Ties are broken by the lower token index (stable id).  Returns idx [B, Q, k] and
                         good [B, Q, k] (False = padding slot, never used by the attention)."""
        r = sim.shape[-1]
        sim = sim.masked_fill(~valid[:, None, :], -2.)                                                    # invalid tokens can never be selected (idempotent)
        tie = torch.arange(r, device=sim.device, dtype=sim.dtype) * (1e-7 / max(r, 1))     # stable id: earlier index wins exact ties
        if selection == "nearest":
            dist, idx = (sim - tie).topk(k, dim=-1)
            return idx, dist >= cosine
        if selection != "stratified" or bands is None:
            raise ValueError("stratified selection needs bands [B, R]")
        b, q, _ = sim.shape
        dist_b, idx_b, good_b = [], [], []
        for band in range(int(bands.max().item()) + 1):
            inb = valid & (bands == band)
            d, i = (sim - tie).masked_fill(~inb[:, None, :], -2.).topk(k, dim=-1)
            dist_b.append(d); idx_b.append(i); good_b.append(d >= cosine)
        dist_b = torch.stack(dist_b, 2); idx_b = torch.stack(idx_b, 2); good_b = torch.stack(good_b, 2)        # [B, Q, bands, k]
        sortkey = torch.where(good_b[..., 0], -dist_b[..., 0], torch.full_like(dist_b[..., 0], 3.0))
        order = sortkey.argsort(dim=-1, stable=True)                                                         # non-empty bands by nearest candidate (ties: lower band), empty bands last
        dist_b = dist_b.gather(2, order[..., None].expand(-1, -1, -1, k)); idx_b = idx_b.gather(2, order[..., None].expand(-1, -1, -1, k))
        good_b = good_b.gather(2, order[..., None].expand(-1, -1, -1, k))
        seq_good = good_b.permute(0, 1, 3, 2).reshape(b, q, -1)                                            # round-major: band order inner, round outer
        seq_idx = idx_b.permute(0, 1, 3, 2).reshape(b, q, -1)
        rank = seq_good.long().cumsum(-1) - 1                                                               # 0..n-1 for in-radius candidates in order
        sel = seq_good & (rank < k)
        key = torch.where(sel, rank.float(), torch.full_like(rank.float(), float(k))) + torch.arange(seq_good.shape[-1], device=sim.device, dtype=torch.float32) * (1.0 / max(seq_good.shape[-1], 1))
        _, pos = key.sort(dim=-1, stable=True)
        idx = seq_idx.gather(-1, pos[..., :k]); good = sel.gather(-1, pos[..., :k])
        return idx, good

    def selected_neighbours(self, name: str, sources: dict, h: int = 121, w: int = 240):
        """Production neighbour selection of source ``name`` for every grid cell (no attention, mode independent): idx [B, N, k], good [B, N, k].
        Used by the C0+ neighbour audit and by the Meta/Full neighbour-identity checks.  Validity = token mask & finite features &
        finite in-range location (the same rule the attention applies); ``k`` = min(tokens, max_tokens)."""
        br = self.source_branches[name]; src = sources[name]
        feat, mask = src["features"].float(), src["mask"].bool() & torch.isfinite(src["features"]).all(-1)
        loc = src["locations"].float()
        valid = mask & torch.isfinite(loc).all(-1) & (loc[:, :, 0].abs() <= 90)
        return self._selection(valid, loc, br.radius_km, br.max_tokens, br.selection, br.bands(feat, valid) if br.selection == "stratified" else None, h, w)

    def _selection(self, valid, loc, radius_km, kn_max, selection, bands, h, w):
        b, r = valid.shape
        device = loc.device
        if r == 0:
            e = torch.empty(b, h * w, 0, dtype=torch.long, device=device)
            return e, e.bool()
        lat = torch.linspace(90, -90, h, device=device, dtype=torch.float32)
        lon = torch.arange(w, device=device, dtype=torch.float32) * (360. / w)
        glat, glon = torch.meshgrid(lat, lon, indexing='ij')
        grid = self._xyz(glat.reshape(-1), glon.reshape(-1))
        safe = torch.where(valid.unsqueeze(-1), loc, torch.zeros_like(loc))
        xyz = self._xyz(safe[:, :, 0], safe[:, :, 1])
        cosine = math.cos(min(radius_km / 6371.0, math.pi))
        k = min(r, int(kn_max)); idxs, goods = [], []
        for start in range(0, h * w, self.query_chunk):
            end = min(start + self.query_chunk, h * w)
            sim = torch.einsum('qd,bnd->bqn', grid[start:end], xyz).masked_fill(~valid[:, None, :], -2.)
            idx, good = self._select(sim, valid, cosine, k, selection, bands)
            idxs.append(idx); goods.append(good)
        return torch.cat(idxs, 1), torch.cat(goods, 1)

    def _attend(self, q, tokens, mask, locations, h, w, attention, norm, radius_km, kn_max, selection: str = "nearest", bands=None):
        """Radius-limited cross attention of grid queries ``q`` [B, N, d] to ``tokens`` [B, R, d] (explicit modules)."""
        b, n, d = tokens.shape
        if n == 0:
            return torch.zeros_like(q)
        lat = torch.linspace(90, -90, h, device=q.device, dtype=torch.float32)
        lon = torch.arange(w, device=q.device, dtype=torch.float32) * (360. / w)
        glat, glon = torch.meshgrid(lat, lon, indexing='ij')
        grid = self._xyz(glat.reshape(-1), glon.reshape(-1))
        loc = locations.float()
        valid = mask & torch.isfinite(loc).all(-1) & (loc[:, :, 0].abs() <= 90)
        safe = torch.where(valid.unsqueeze(-1), loc, torch.zeros_like(loc))
        xyz = self._xyz(safe[:, :, 0], safe[:, :, 1])
        cosine = math.cos(min(radius_km / 6371.0, math.pi))
        k = min(n, int(kn_max))
        chunks = []
        for start in range(0, h * w, self.query_chunk):
            end = min(start + self.query_chunk, h * w)
            sim = torch.einsum('qd,bnd->bqn', grid[start:end], xyz).masked_fill(~valid[:, None, :], -2.)
            idx, good = self._select(sim, valid, cosine, k, selection, bands)
            count = end - start
            chosen = tokens[torch.arange(b, device=tokens.device)[:, None, None], idx]
            anygood = good.any(-1)
            safe_mask = good.clone()
            safe_mask[..., 0] |= ~anygood
            chosen = chosen.reshape(b * count, k, d)
            safe_mask = safe_mask.reshape(b * count, k)
            query = norm(q[:, start:end]).reshape(b * count, 1, d)
            update, _ = attention(query, chosen, chosen, key_padding_mask=~safe_mask, need_weights=False)
            chunks.append(update.reshape(b, count, d).masked_fill(~anygood.unsqueeze(-1), 0))
        return torch.cat(chunks, dim=1)

    def forward(self, background, observations, history: dict | None = None, radiosonde: dict | None = None, sources: dict | None = None,
                source_modes: dict | None = None):
        encoded = self.observation_encoder(observations)
        tokens = encoded['tokens']; mask = encoded['observation_mask']
        if self.use_temporal and history is not None:
            t_out, t_valid = self.temporal(history['values'], history['mask'], history['age_hours'], history['variables'])
            tokens = tokens + t_out  # exactly zero for empty sequences
            encoded['temporal_valid'] = t_valid
        locations = observations['obs_locations']
        valid = mask & (locations[:, :, 0].abs() <= 90)
        x = self.input(background)
        b, d, h, w = x.shape
        for i, block in enumerate(self.blocks):
            x = x + block(x)
            if self.injection == 'layered' or i == 0:
                q = x.flatten(2).transpose(1, 2)
                update = self._local(q, tokens, valid, locations, h, w, i)
                x = x + update.transpose(1, 2).reshape(b, d, h, w)
        any_source = valid.any(dim=1)
        if self.use_radiosonde and radiosonde is not None:
            r_tokens, r_mask = self.sonde_encoder(radiosonde['features'], radiosonde['mask'])
            if r_tokens.shape[1] and r_mask.any():
                q = x.flatten(2).transpose(1, 2)
                r_update = self._attend(q, r_tokens, r_mask, radiosonde['locations'], h, w, self.sonde_attention, self.sonde_norm,
                                        self.sonde_radius_km, self.max_sonde_tokens)
                x = x + r_update.transpose(1, 2).reshape(b, d, h, w)
                any_source = any_source | (r_update.abs().sum(-1) > 0).any(dim=1)
                if not self.training:
                    encoded['sonde_active_queries_fraction'] = float((r_update.abs().sum(-1) > 0).float().mean())
        # independent source branches (own budgets; empty or switched-off source -> exactly zero contribution)
        for name in self.branch_names:
            mode = (source_modes or {}).get(name, "off")
            if mode == "off":
                encoded[f"source_{name}_active_queries_fraction"] = 0.0; continue
            src = (sources or {}).get(name)
            if src is None or src["mask"].shape[1] == 0:
                encoded[f"source_{name}_active_queries_fraction"] = 0.0; continue
            s_tokens, s_mask = self.source_branches[name].encode(src["features"], src["mask"], mode)
            if s_tokens.shape[1] and s_mask.any():
                q = x.flatten(2).transpose(1, 2)
                br = self.source_branches[name]
                s_update = self._attend(q, s_tokens, s_mask, src["locations"], h, w, br.attention, br.norm, br.radius_km, br.max_tokens, br.selection,
                                        br.bands(src["features"].float(), s_mask) if br.selection == "stratified" else None)
                x = x + s_update.transpose(1, 2).reshape(b, d, h, w)
                active = (s_update.abs().sum(-1) > 0)
                any_source = any_source | active.any(dim=1)
                encoded[f"source_{name}_active_queries_fraction"] = float(active.float().mean())
                encoded[f"source_{name}_tokens"] = int(s_mask.sum())
            else:
                encoded[f"source_{name}_active_queries_fraction"] = 0.0; encoded[f"source_{name}_tokens"] = 0
        # with every source empty the increment is exactly zero (analysis == background), as in the frozen model
        increment = self.output(x).masked_fill(~any_source[:, None, None, None], 0)
        return {'analysis': background + increment, **encoded}

    # ------------------------------------------------------------------------------------------
    def base_state_dict_keys(self):
        return set(super().state_dict().keys())

    def load_base_state_dict(self, state_dict, strict: bool = True):
        """Load a historical checkpoint into the base layers; only keys of the new modules may be missing."""
        own = self.state_dict()
        new_modules = {k for k in own if k not in self.base_state_dict_keys()}
        sd = {k: v for k, v in state_dict.items() if k in own}
        missing = [k for k in own if k not in sd]
        unexpected = [k for k in sd if k not in own]
        if unexpected:
            raise ValueError(f"unexpected keys in checkpoint: {unexpected[:5]}")
        if strict and any(not k.split('.')[0] in ('temporal', 'sonde_encoder', 'sonde_attention', 'sonde_norm', 'source_branches') for k in missing):
            raise ValueError(f"base layers missing from checkpoint: {[k for k in missing if k not in new_modules][:5]}")
        super().load_state_dict(sd, strict=False)
        return {"missing_new_module_keys": len(missing), "loaded_base_keys": len(sd)}
