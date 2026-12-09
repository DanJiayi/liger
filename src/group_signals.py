"""Population ("group") signal modelling for LIGER — optional, pluggable.

Ported from ``SCRec/genrec/models/CSA`` (``model_csa.py`` + ``attention.py``)
onto LIGER's T5 encoder-decoder.  Three independent pieces, all gated by a
single switch (``method.group_signals.enable``):

1. **MLoRA** — per-crowd low-rank adapters on top of the shared Q/K/V
   projections.  A crowd is the first digit of the user's Semantic ID, i.e. the
   level-0 code of the balanced RQ-VAE user codebook (``num_crowds`` = 32).
   ``A ~ N(0, 0.01)`` and ``B = 0``, so the delta is exactly zero at init.

2. **Global user K/V** — the user's 6-digit SID codebook embeddings, the raw
   user representation and the same-crowd mean representation are projected
   *once per forward* (shared by every attention layer) and appended to the
   local key/value sequence.  They are visible to all query positions and are
   never stored in the KV cache.  Users without an artefact are masked out.

3. **Differentiable crowd extraction** — the user representation is scored
   against a learnable prototype matrix :math:`K`, turned into an assignment
   vector :math:`w` by a softmax, mapped to a crowd vector
   :math:`d = w V`, and passed through ``2 * sigmoid(Linear(d))`` to rescale the
   encoder's last hidden layer.  ``Linear`` is zero-initialised so the gate is
   exactly ``1.0`` at init.  Auxiliary losses: marginal-entropy balance,
   prototype orthogonality and a supervised InfoNCE that pulls together users
   sharing the same level-0 crowd code.

Everything here is a no-op unless the module is constructed, which only happens
when ``method.group_signals.enable`` is true; see ``src/training.py``.
"""

import json
import math
import os

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# SCRec default user-SID layout (balanced RQ-VAE, Sinkhorn assignment).
DEFAULT_SID_SIZES = [32, 64, 128, 128, 256, 256]


def _as_bool(value, default=True):
    """Normalise config values that may arrive as 'false'/'0'/'no' strings."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() not in {"false", "0", "no", "off", "none", ""}


def _as_int(value, default):
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _as_float(value, default):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_list(value, default):
    if value is None:
        return list(default)
    if isinstance(value, str):
        items = [x for x in value.replace(" ", "").split(",") if x]
        return [int(x) for x in items] if items else list(default)
    return [int(x) for x in value]


class GroupSignalModule(nn.Module):
    """Owns the population parameters and the per-batch runtime context."""

    def __init__(self, gs_config, d_model, inner_dim, asset_dir, logger=None):
        super().__init__()
        self.log = logger or print
        cfg = dict(gs_config or {})

        self.d_model = int(d_model)
        self.inner_dim = int(inner_dim)

        # ---- switches -----------------------------------------------------
        self.use_mlora = _as_bool(cfg.get("use_mlora", True))
        self.use_user_kv = _as_bool(cfg.get("use_user_kv", True))
        self.use_crowd_cluster = _as_bool(cfg.get("use_crowd_cluster", True))
        self.use_user_vec_global = _as_bool(cfg.get("use_user_vec_global", True))
        self.use_group_vec_global = _as_bool(cfg.get("use_group_vec_global", True))

        # ---- MLoRA --------------------------------------------------------
        self.num_crowds = _as_int(cfg.get("num_crowds"), 32)
        self.adapter_rank = _as_int(cfg.get("adapter_rank"), 4)
        self.adapter_alpha = _as_float(cfg.get("adapter_alpha"), 8.0)
        # MLoRA placement / target config (mirrored here for checkpoint fingerprint)
        self.mlora_decoder_only = _as_bool(cfg.get("mlora_decoder_only", True))
        self.mlora_last_layer_only = _as_bool(cfg.get("mlora_last_layer_only", False))
        self.mlora_num_layers = (
            1
            if self.mlora_last_layer_only
            else max(1, _as_int(cfg.get("mlora_num_layers"), 2))
        )
        self.mlora_targets = str(cfg.get("mlora_targets") or "qv").lower()

        # ---- user SID layout ---------------------------------------------
        self.sid_sizes = _as_list(cfg.get("sid_sizes"), DEFAULT_SID_SIZES)
        self.n_sid = len(self.sid_sizes)
        self.sid_offsets = [0]
        for size in self.sid_sizes:
            self.sid_offsets.append(self.sid_offsets[-1] + int(size))
        self.total_sid_slots = self.sid_offsets[-1]
        # level-0 offset is 0, so a flat level-0 token id equals the raw code
        self._sid_offset_d1 = self.sid_sizes[0]
        if self.n_sid < 2:
            raise ValueError(
                "group_signals.sid_sizes must have at least 2 digits "
                f"(got {self.sid_sizes})"
            )

        # ---- crowd clustering --------------------------------------------
        self.n_crowd_protos = _as_int(cfg.get("n_crowd_protos"), 128)
        self.d_crowd = _as_int(cfg.get("d_crowd"), 128)
        self.crowd_bal_weight = _as_float(cfg.get("crowd_bal_weight"), 0.01)
        self.crowd_orth_weight = _as_float(cfg.get("crowd_orth_weight"), 0.1)
        self.crowd_info_weight = _as_float(cfg.get("crowd_info_weight"), 0.03)
        self.crowd_bal_ema = _as_float(cfg.get("crowd_bal_ema"), 0.99)
        self.crowd_orth_margin = _as_float(cfg.get("crowd_orth_margin"), 0.1)
        self.crowd_info_tau = _as_float(cfg.get("crowd_info_tau"), 0.2)
        self.crowd_warmup_steps = _as_int(cfg.get("crowd_warmup_steps"), 1000)
        self._crowd_step = 0

        # ---- user artefacts ----------------------------------------------
        arrays = self._load_asset_arrays(asset_dir, cfg)
        self.d_user = int(arrays["user_vecs"].shape[1])
        self.n_users = int(arrays["user_vecs"].shape[0])
        self.n_group = int(arrays["group_vecs"].shape[0])

        # Non-persistent: these are data lookups, not learned state.  Keeping
        # them out of `state_dict` avoids bloating every checkpoint and keeps
        # `load_state_dict(..., strict=True)` independent of the user count.
        self.register_buffer(
            "user_vecs", torch.from_numpy(arrays["user_vecs"]), persistent=False
        )
        self.register_buffer(
            "user_sid_tokens",
            torch.from_numpy(arrays["user_sid_tokens"]).long(),
            persistent=False,
        )
        self.register_buffer(
            "user_sid_valid",
            torch.from_numpy(arrays["user_sid_valid"]).bool(),
            persistent=False,
        )
        self.register_buffer(
            "group_vecs", torch.from_numpy(arrays["group_vecs"]), persistent=False
        )

        # ---- global K/V projections --------------------------------------
        if self.use_user_kv:
            # +1 slot so `padding_idx` exists, mirroring SCRec.
            self.user_code_emb = nn.Embedding(
                self.total_sid_slots + 1,
                self.inner_dim,
                padding_idx=self.total_sid_slots,
            )
            self.k_proj_u = nn.Linear(self.inner_dim, self.inner_dim, bias=False)
            self.v_proj_u = nn.Linear(self.inner_dim, self.inner_dim, bias=False)
        else:
            self.user_code_emb = None
            self.k_proj_u = None
            self.v_proj_u = None

        if self.use_user_kv and self.use_user_vec_global:
            self.user_vec_k_proj = nn.Linear(self.d_user, self.inner_dim, bias=False)
            self.user_vec_v_proj = nn.Linear(self.d_user, self.inner_dim, bias=False)
        else:
            self.user_vec_k_proj = None
            self.user_vec_v_proj = None

        if self.use_user_kv and self.use_group_vec_global:
            self.group_vec_k_proj = nn.Linear(self.d_user, self.inner_dim, bias=False)
            self.group_vec_v_proj = nn.Linear(self.d_user, self.inner_dim, bias=False)
        else:
            self.group_vec_k_proj = None
            self.group_vec_v_proj = None

        # ---- differentiable crowd extraction -----------------------------
        if self.use_crowd_cluster:
            self.crowd_q_proj = nn.Linear(self.d_user, self.d_crowd, bias=False)
            # std = 1/sqrt(d) keeps the initial assignment moderately spread
            # instead of near-uniform (which would learn very slowly).
            k_init = 1.0 / math.sqrt(self.d_crowd)
            self.crowd_K = nn.Parameter(
                torch.randn(self.n_crowd_protos, self.d_crowd) * k_init
            )
            self.crowd_V = nn.Parameter(
                torch.randn(self.n_crowd_protos, self.d_crowd) * k_init
            )
            # d_crowd -> d_model, then 2*sigmoid so the gate starts at 1.0
            self.crowd_gate_proj = nn.Linear(self.d_crowd, self.d_model)
            nn.init.zeros_(self.crowd_gate_proj.weight)
            nn.init.zeros_(self.crowd_gate_proj.bias)
            self.register_buffer(
                "crowd_w_ema",
                torch.full((self.n_crowd_protos,), 1.0 / self.n_crowd_protos),
                persistent=False,
            )
        else:
            self.crowd_q_proj = None
            self.crowd_K = None
            self.crowd_V = None
            self.crowd_gate_proj = None

        # ---- runtime context (plain attributes: not buffers, not params) --
        self.last_gate = None
        self.last_user_kv = None
        self.last_user_kv_valid = None
        self.last_crowd = None
        self.last_losses = {}
        self.last_stats = {}
        self._attention_modules = []

        self.log(
            "[GS] population module: "
            f"n_users={self.n_users} d_user={self.d_user} n_group={self.n_group} "
            f"n_sid={self.n_sid} mlora={self.use_mlora}"
            f"({self.num_crowds} crowds, r={self.adapter_rank}) "
            f"user_kv={self.use_user_kv} crowd={self.use_crowd_cluster}"
            f"({self.n_crowd_protos} protos, d={self.d_crowd})"
        )

    # ------------------------------------------------------------------
    # asset loading
    # ------------------------------------------------------------------
    def _load_asset_arrays(self, asset_dir, cfg):
        if asset_dir is None or not os.path.isdir(asset_dir):
            raise FileNotFoundError(
                f"[GS] group_signals asset directory not found: {asset_dir}. "
                f"Run `python scripts/align_user_assets.py --dataset <name>` first."
            )

        user_vec_dim = _as_int(cfg.get("d_user"), 512)
        n_group = _as_int(cfg.get("n_group"), 2048)

        def _first(names, what):
            for name in names:
                path = os.path.join(asset_dir, name)
                if os.path.exists(path):
                    return np.load(path), path
            raise FileNotFoundError(
                f"[GS] cannot find the {what} in {asset_dir}; tried {names}"
            )

        # Prefer the aligned bundle produced by scripts/align_user_assets.py,
        # then fall back to the raw SCRec filenames so a hand-assembled
        # directory also works.
        pca_candidates = ["user_vecs.npy", f"user_pca_embeddings_{user_vec_dim}d.npy"]
        group_candidates = [
            "group_vecs.npy",
            f"user_group_embeddings_{n_group}x{user_vec_dim}.npy",
        ]
        if os.path.isdir(asset_dir):
            entries = sorted(os.listdir(asset_dir))
            pca_candidates += [
                n
                for n in entries
                if n.startswith("user_pca_embeddings_") and n.endswith(".npy")
            ]
            group_candidates += [
                n
                for n in entries
                if n.startswith(f"user_group_embeddings_{n_group}x") and n.endswith(".npy")
            ]
        user_vecs, user_vec_path = _first(pca_candidates, "user vector matrix")
        group_vecs, group_vec_path = _first(group_candidates, "group vector matrix")

        sid_path = os.path.join(asset_dir, "user_sid_tokens.npy")
        valid_path = os.path.join(asset_dir, "user_sid_valid.npy")
        if not os.path.exists(sid_path):
            raise FileNotFoundError(
                f"[GS] missing {sid_path}. The aligned asset bundle must be "
                f"produced by scripts/align_user_assets.py."
            )
        user_sid_tokens = np.load(sid_path).astype(np.int64)
        if os.path.exists(valid_path):
            user_sid_valid = np.load(valid_path).astype(bool)
        else:
            user_sid_valid = (user_sid_tokens.abs().sum(axis=1) > 0)

        user_vecs = np.asarray(user_vecs, dtype=np.float32)
        group_vecs = np.asarray(group_vecs, dtype=np.float32)
        if user_vecs.ndim != 2 or group_vecs.ndim != 2:
            raise ValueError(
                f"[GS] asset shapes must be 2-D, got user={user_vecs.shape} "
                f"group={group_vecs.shape}"
            )
        if user_vecs.shape[1] != group_vecs.shape[1]:
            raise ValueError(
                f"[GS] user vectors are {user_vecs.shape[1]}-d but group vectors "
                f"are {group_vecs.shape[1]}-d; they must share the space."
            )
        if user_sid_tokens.shape[0] != user_vecs.shape[0]:
            raise ValueError(
                f"[GS] user_sid_tokens has {user_sid_tokens.shape[0]} rows but "
                f"user_vecs has {user_vecs.shape[0]}; re-run align_user_assets.py."
            )
        if user_sid_tokens.shape[1] != self.n_sid:
            raise ValueError(
                f"[GS] user_sid_tokens has {user_sid_tokens.shape[1]} digits but "
                f"group_signals.sid_sizes implies {self.n_sid}."
            )

        meta_path = os.path.join(asset_dir, "meta.json")
        meta = {}
        if os.path.exists(meta_path):
            with open(meta_path, "r") as handle:
                meta = json.load(handle)
        self.log(
            f"[GS] assets from {asset_dir}: user_vecs={user_vecs.shape} "
            f"({os.path.basename(user_vec_path)}), "
            f"group_vecs={group_vecs.shape} "
            f"({os.path.basename(group_vec_path)}), "
            f"user_sid={user_sid_tokens.shape}, "
            f"valid={int(user_sid_valid.sum())}/{user_sid_valid.shape[0]}"
            + (
                f", coverage_user_vecs={meta.get('coverage_user_vecs'):.3f}"
                if isinstance(meta.get("coverage_user_vecs"), float)
                else ""
            )
        )
        return {
            "user_vecs": user_vecs,
            "group_vecs": group_vecs,
            "user_sid_tokens": user_sid_tokens,
            "user_sid_valid": user_sid_valid,
        }

    # ------------------------------------------------------------------
    # wiring
    # ------------------------------------------------------------------
    def register_attention(self, attention_modules):
        """Called once by the installer; keeps the list out of `_modules`."""
        self._attention_modules = list(attention_modules)

    def extra_parameter_count(self):
        return sum(p.numel() for p in self.parameters())

    # ------------------------------------------------------------------
    # per-batch context
    # ------------------------------------------------------------------
    def clear_batch(self):
        self.last_gate = None
        self.last_user_kv = None
        self.last_user_kv_valid = None
        self.last_crowd = None
        self.last_losses = {}
        self.last_stats = {}
        self._push_context()

    def _push_context(self):
        # Compute the "all users have artefacts" flag once per batch instead of
        # once per attention layer (each check is a GPU sync).
        valid_all = (
            True
            if self.last_user_kv_valid is None
            else bool(self.last_user_kv_valid.all())
        )
        for attn in self._attention_modules:
            attn.set_group_context(
                crowd=self.last_crowd,
                user_kv=self.last_user_kv,
                user_kv_valid=self.last_user_kv_valid,
                valid_all=valid_all,
            )

    def prepare_batch(self, batch, device):
        """Compute the per-batch crowd context and push it to the attention.

        Runs on every forward (train *and* eval) because ``model.generate()``
        reuses whatever context the last ``model_forward`` installed.  Losses
        are only built when gradients are enabled, so evaluation is unaffected.
        """
        self.clear_batch()
        if not isinstance(batch, dict):
            return
        user_idx = batch.get("user_idx")
        if user_idx is None:
            return

        user_idx = user_idx.to(device).long()
        if user_idx.numel() == 0:
            return
        user_idx = user_idx.clamp(0, self.n_users - 1)

        sid_tokens = self.user_sid_tokens.to(device)[user_idx]  # [B, n_sid]
        sid_valid = self.user_sid_valid.to(device)[user_idx]  # [B]
        # level-0 code == crowd id (offset 0), exactly as in SCRec
        crowd_ids = sid_tokens[:, 0].long()

        if self.use_mlora:
            self.last_crowd = crowd_ids

        if self.use_user_kv and self.user_code_emb is not None:
            self._build_global_kv(user_idx, sid_tokens, sid_valid, device)

        if self.use_crowd_cluster:
            self._build_crowd(user_idx, crowd_ids, device)

        self._push_context()

    def _build_global_kv(self, user_idx, sid_tokens, sid_valid, device):
        u_emb = self.user_code_emb(sid_tokens)  # [B, n_sid, inner_dim]
        k_parts = [self.k_proj_u(u_emb)]
        v_parts = [self.v_proj_u(u_emb)]
        valid_parts = [
            sid_valid.unsqueeze(1).expand(-1, self.n_sid).bool()  # [B, n_sid]
        ]

        if self.user_vec_k_proj is not None:
            vec = self.user_vecs.to(device)[user_idx]  # [B, d_user]
            vec_valid = vec.abs().sum(dim=-1) > 1e-8
            k_parts.append(self.user_vec_k_proj(vec).unsqueeze(1))
            v_parts.append(self.user_vec_v_proj(vec).unsqueeze(1))
            valid_parts.append(vec_valid.unsqueeze(1))

        if self.group_vec_k_proj is not None:
            group_id = (
                sid_tokens[:, 0].long() * self.sid_sizes[1]
                + (sid_tokens[:, 1].long() - self._sid_offset_d1)
            ).clamp(0, self.n_group - 1)
            g_vec = self.group_vecs.to(device)[group_id]  # [B, d_user]
            g_valid = g_vec.abs().sum(dim=-1) > 1e-8
            k_parts.append(self.group_vec_k_proj(g_vec).unsqueeze(1))
            v_parts.append(self.group_vec_v_proj(g_vec).unsqueeze(1))
            valid_parts.append(g_valid.unsqueeze(1))

        self.last_user_kv = (torch.cat(k_parts, dim=1), torch.cat(v_parts, dim=1))
        self.last_user_kv_valid = torch.cat(valid_parts, dim=1)  # [B, n_glob]

    def _build_crowd(self, user_idx, crowd_ids, device):
        """Soft prototype assignment -> crowd vector d -> identity-init gate."""
        vec = self.user_vecs.to(device)[user_idx]  # [B, d_user]
        valid = vec.abs().sum(dim=-1) > 1e-8

        q = self.crowd_q_proj(vec)  # [B, d_crowd]
        logits = q @ self.crowd_K.t()  # [B, n_protos]
        w = F.softmax(logits, dim=-1)  # [B, n_protos]
        d = w @ self.crowd_V  # [B, d_crowd]

        # 2*sigmoid(zero-init Linear(d)) == 1.0 at init -> strict no-op start
        self.last_gate = 2.0 * torch.sigmoid(self.crowd_gate_proj(d))  # [B, d_model]

        # Objectives only make sense with gradients; eval() short-circuits here.
        if self.training and torch.is_grad_enabled():
            loss, stats = self._crowd_losses(w, d, valid, crowd_ids)
            if torch.isfinite(loss):
                self.last_losses = {"total": loss}
                self.last_stats = stats

    # ------------------------------------------------------------------
    # auxiliary objectives (faithful port of SCRec `_crowd_losses`)
    # ------------------------------------------------------------------
    def _crowd_losses(self, w, d, valid, pos_ids):
        device = w.device
        n_protos = self.n_crowd_protos
        stats = {}
        loss = w.new_zeros(())

        # (a) marginal entropy balance: KL(uniform || w_bar)
        w_bar = w.mean(dim=0).clamp_min(1e-8)  # differentiable
        l_bal = (w_bar * (w_bar.log() + math.log(n_protos))).sum()
        with torch.no_grad():
            self.crowd_w_ema.mul_(self.crowd_bal_ema).add_(
                w.detach().mean(dim=0), alpha=1.0 - self.crowd_bal_ema
            )
            ema = self.crowd_w_ema.clamp_min(1e-8)
            stats["crowd_bal"] = (ema * (ema.log() + math.log(n_protos))).sum()
            stats["crowd_usage_max"] = ema.max() * n_protos
            stats["crowd_entropy"] = -(
                w.detach() * w.detach().clamp_min(1e-8).log()
            ).sum(-1).mean()

        # (b) prototype orthogonality (hinge on cosine)
        if self.crowd_orth_weight > 0:
            k_n = F.normalize(self.crowd_K, dim=-1)
            cos = k_n @ k_n.t()
            eye = torch.eye(n_protos, device=device, dtype=cos.dtype)
            off = cos - eye
            l_orth = F.relu(off - self.crowd_orth_margin).pow(2).mean()
            stats["crowd_orth"] = l_orth.detach()
            loss = loss + self.crowd_orth_weight * l_orth

        # (c) InfoNCE on d: pull together users sharing the level-0 crowd code
        if (
            self.crowd_info_weight > 0
            and pos_ids is not None
            and w.shape[0] > 1
        ):
            pid = pos_ids if valid is None else pos_ids[valid]
            # A single distinct id would make every pair "positive" and
            # collapse d onto one point; skip the term in that case.
            if pid.numel() > 1 and torch.unique(pid).numel() > 1:
                d_n = F.normalize(d, dim=-1)
                sim = (d_n @ d_n.t()) / self.crowd_info_tau
                eye = torch.eye(sim.shape[0], device=device, dtype=torch.bool)
                sim = sim.masked_fill(eye, -1e4)
                same = pos_ids.view(-1, 1) == pos_ids.view(1, -1)
                pos = same & ~eye
                if valid is not None:
                    vm = valid.view(-1, 1) & valid.view(1, -1)
                    pos = pos & vm
                n_pos = pos.sum(dim=1)
                has_pos = n_pos > 0
                if has_pos.any():
                    logp = sim - torch.logsumexp(sim, dim=1, keepdim=True)
                    per = -(logp * pos.float()).sum(dim=1) / n_pos.clamp_min(1)
                    l_info = per[has_pos].mean()
                    stats["crowd_info"] = l_info.detach()
                    stats["crowd_pos_ratio"] = has_pos.float().mean().detach()
                    loss = loss + self.crowd_info_weight * l_info

        loss = loss + self.crowd_bal_weight * l_bal
        return loss, stats

    # ------------------------------------------------------------------
    # ramp / read-out used by the training loop
    # ------------------------------------------------------------------
    def ramp_factor(self):
        if self.crowd_warmup_steps <= 0:
            return 1.0
        return min(1.0, float(self._crowd_step) / float(self.crowd_warmup_steps))

    def training_loss(self):
        """Auxiliary loss for the current batch (already ramped), or None."""
        loss = self.last_losses.get("total")
        if loss is None:
            return None
        # Ramp uses the step count *before* the increment, mirroring SCRec.
        ramp = self.ramp_factor()
        self._crowd_step += 1
        if ramp <= 0.0:
            # Still inside the warm-up: return nothing so the optimiser step is
            # identical to the unmodified model instead of adding a zero term.
            return None
        return loss if ramp >= 1.0 else loss * ramp
