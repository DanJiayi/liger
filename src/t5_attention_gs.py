"""T5 self-attention with optional population signals (MLoRA + global K/V).

Subclass of ``transformers.models.t5.modeling_t5.T5Attention``.  When no
population context has been pushed (the default, and always the case when
``method.group_signals.enable`` is false), ``forward`` delegates to the parent
implementation *verbatim*, so the numerics are bit-identical to stock T5.

When a context *is* present the self-attention becomes::

    q = W_q x + LoRA_crowd(x)            # per-crowd low-rank adapter
    k = W_k x + LoRA_crowd(x)
    v = W_v x + LoRA_crowd(x)
    K = [k_local | K_user]               # K_user: [B, l0, inner], shared layers
    V = [v_local | V_user]

    scores = q K^T / sqrt(d_kv) + position_bias (zero-padded over K_user)
    attn   = softmax(scores)
    out    = W_o(attn V)

Design notes (parity with ``SCRec/genrec/models/CSA/attention.py``):

* ``A ~ N(0, 0.01)`` and ``B = 0`` make the adapter delta exactly zero at init,
  so enabling MLoRA does not perturb a freshly initialised model.
* The global tokens are appended **after** the KV cache has been assembled and
  they are never written into ``present_key_value_state``, so incremental
  decoding stays consistent (generation steps 1..n see the same globals).
* ``position_bias`` is zero-padded on its last axis for the global positions and
  the padding is idempotent (guarded on the current key length), so it does not
  matter whether ``T5Stack`` pre-computes the bias or every layer computes it.
* Users without a user-SID / user vector get their global tokens masked out
  with an additive ``-inf``-style bias instead of being silently attended to.
"""

import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.t5.modeling_t5 import T5Attention

from .group_signals import _as_bool, _as_float, _as_int

# `T5Attention.__init__` gained keyword arguments over time (e.g.
# `is_cross_attention`).  Introspect it instead of hard-coding a signature so
# the subclass keeps working across transformers releases.
_T5ATTN_INIT_PARAMS = set(
    inspect.signature(T5Attention.__init__).parameters
) - {"self"}


class T5AttentionGS(T5Attention):
    """``T5Attention`` + per-crowd MLoRA + shared global user K/V."""

    def __init__(self, config, has_relative_attention_bias=False, gs_config=None,
                 is_cross_attention=False, use_mlora=None):
        extra = {}
        if "is_cross_attention" in _T5ATTN_INIT_PARAMS:
            extra["is_cross_attention"] = is_cross_attention
        super().__init__(
            config,
            has_relative_attention_bias=has_relative_attention_bias,
            **extra,
        )
        cfg = dict(gs_config or {})
        # `use_mlora` can be overridden per-module by the installer (e.g. to
        # limit adapters to decoder self-attention only).  When not overridden
        # the global config value is used as the default.
        if use_mlora is None:
            self.use_mlora = _as_bool(cfg.get("use_mlora", True))
        else:
            self.use_mlora = bool(use_mlora)
        self.num_crowds = _as_int(cfg.get("num_crowds"), 32)
        self.adapter_rank = _as_int(cfg.get("adapter_rank"), 4)
        self.adapter_alpha = _as_float(cfg.get("adapter_alpha"), 8.0)
        # effective scale alpha / rank, exactly as in MLoRA/SCRec
        self.adapter_scale = self.adapter_alpha / float(max(self.adapter_rank, 1))

        # Which projections carry an adapter.  SCRec uses Q+V only (K stays
        # crowd-independent), which is the default (mlora_targets="qv").
        targets = str(cfg.get("mlora_targets") or "qv").lower()
        self.lora_on_q = self.use_mlora and ("q" in targets)
        self.lora_on_k = self.use_mlora and ("k" in targets)
        self.lora_on_v = self.use_mlora and ("v" in targets)

        if self.use_mlora and not (self.lora_on_q or self.lora_on_k or self.lora_on_v):
            raise ValueError(
                f"group_signals.mlora_targets={targets!r} selects no projection"
            )

        r = self.adapter_rank
        # A ~ N(0, 0.01); B = 0  =>  delta == 0 at init (strict no-op start)
        for _name, _enabled in (("q", self.lora_on_q),
                                ("k", self.lora_on_k),
                                ("v", self.lora_on_v)):
            if not _enabled:
                continue
            setattr(self, f"lora_{_name}_A",
                    nn.Parameter(torch.randn(self.num_crowds, self.d_model, r) * 0.01))
            setattr(self, f"lora_{_name}_B",
                    nn.Parameter(torch.zeros(self.num_crowds, r, self.inner_dim)))

        # runtime context; plain attributes (never registered as submodules)
        self._gs_crowd = None
        self._gs_user_kv = None
        self._gs_user_kv_valid = None
        self._gs_valid_all = True

    # ------------------------------------------------------------------
    # context
    # ------------------------------------------------------------------
    def set_group_context(
        self, crowd=None, user_kv=None, user_kv_valid=None, valid_all=None
    ):
        self._gs_crowd = crowd
        self._gs_user_kv = user_kv
        self._gs_user_kv_valid = user_kv_valid
        # "Every user in this batch has artefacts" is computed once per batch by
        # the owning module; falling back to a local check costs one GPU sync.
        if valid_all is None:
            valid_all = True if user_kv_valid is None else bool(user_kv_valid.all())
        self._gs_valid_all = valid_all

    def clear_group_context(self):
        self._gs_crowd = None
        self._gs_user_kv = None
        self._gs_user_kv_valid = None
        self._gs_valid_all = True

    # ------------------------------------------------------------------
    # MLoRA
    # ------------------------------------------------------------------
    def _lora_delta(self, x, A, B, crowd):
        """x: [B, T, D]; A: [C, D, r]; B: [C, r, out] -> [B, T, out]."""
        A_sel = A.index_select(0, crowd)
        B_sel = B.index_select(0, crowd)
        if A_sel.dtype != x.dtype:
            A_sel = A_sel.to(x.dtype)
        if B_sel.dtype != x.dtype:
            B_sel = B_sel.to(x.dtype)
        return torch.bmm(torch.bmm(x, A_sel), B_sel) * self.adapter_scale

    def _q(self, x, crowd):
        out = self.q(x)
        if self.lora_on_q and crowd is not None:
            out = out + self._lora_delta(x, self.lora_q_A, self.lora_q_B, crowd)
        return out

    def _k(self, x, crowd):
        # K has no adapter by default (SCRec style): stays crowd-independent.
        out = self.k(x)
        if self.lora_on_k and crowd is not None:
            out = out + self._lora_delta(x, self.lora_k_A, self.lora_k_B, crowd)
        return out

    def _v(self, x, crowd):
        out = self.v(x)
        if self.lora_on_v and crowd is not None:
            out = out + self._lora_delta(x, self.lora_v_A, self.lora_v_B, crowd)
        return out

    def _aligned_context(self, batch_size):
        """Broadcast the context when beam search expands the decoder batch.

        ``generate()`` expands the encoder output with
        ``repeat_interleave(num_beams)``, so the decoder self-attention sees
        ``B * num_beams`` rows while the population context still describes
        ``B`` users.  Mirror that expansion exactly (same ordering).
        """
        crowd = self._gs_crowd
        user_kv = self._gs_user_kv
        user_kv_valid = self._gs_user_kv_valid

        reference = crowd
        if reference is None and user_kv is not None:
            reference = user_kv[0]
        if reference is None:
            return crowd, user_kv, user_kv_valid

        n_context = reference.shape[0]
        if n_context == batch_size:
            return crowd, user_kv, user_kv_valid
        if n_context <= 0 or batch_size % n_context != 0:
            raise RuntimeError(
                "group_signals: cannot align the population context with the "
                f"batch: context rows={n_context}, batch={batch_size}. "
                "This usually means beam search expanded the batch in a way "
                "that does not match repeat_interleave(num_beams)."
            )
        repeats = batch_size // n_context
        if crowd is not None:
            crowd = crowd.repeat_interleave(repeats, dim=0)
        if user_kv is not None:
            user_kv = (
                user_kv[0].repeat_interleave(repeats, dim=0),
                user_kv[1].repeat_interleave(repeats, dim=0),
            )
        if user_kv_valid is not None:
            user_kv_valid = user_kv_valid.repeat_interleave(repeats, dim=0)
        return crowd, user_kv, user_kv_valid

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def forward(
        self,
        hidden_states,
        mask=None,
        key_value_states=None,
        position_bias=None,
        past_key_value=None,
        layer_head_mask=None,
        query_length=None,
        use_cache=False,
        output_attentions=False,
    ):
        if key_value_states is not None or getattr(self, "is_cross_attention", False):
            # Cross-attention never carries population signals.
            return super().forward(
                hidden_states,
                mask=mask,
                key_value_states=key_value_states,
                position_bias=position_bias,
                past_key_value=past_key_value,
                layer_head_mask=layer_head_mask,
                query_length=query_length,
                use_cache=use_cache,
                output_attentions=output_attentions,
            )

        batch_size, seq_length = hidden_states.shape[:2]
        crowd, user_kv, user_kv_valid = self._aligned_context(batch_size)
        has_context = crowd is not None or user_kv is not None
        if not has_context:
            # No population context: defer to stock T5 so the disabled path is
            # exactly upstream, with no re-implementation risk.
            return super().forward(
                hidden_states,
                mask=mask,
                key_value_states=None,
                position_bias=position_bias,
                past_key_value=past_key_value,
                layer_head_mask=layer_head_mask,
                query_length=query_length,
                use_cache=use_cache,
                output_attentions=output_attentions,
            )

        real_seq_length = seq_length
        if past_key_value is not None:
            if len(past_key_value) != 2:
                raise ValueError(
                    f"Expected `past_key_value` length 2 (key, value), got "
                    f"{len(past_key_value)}"
                )
            real_seq_length += (
                past_key_value[0].shape[2] if query_length is None else query_length
            )
        local_key_length = real_seq_length

        def shape(states):
            return states.view(
                batch_size, -1, self.n_heads, self.key_value_proj_dim
            ).transpose(1, 2)

        def unshape(states):
            return (
                states.transpose(1, 2)
                .contiguous()
                .view(batch_size, -1, self.inner_dim)
            )

        # ---- projections (+ per-crowd MLoRA) ---------------------------
        query_states = shape(self._q(hidden_states, crowd))  # [B, H, T, dh]
        key_states = shape(self._k(hidden_states, crowd))
        value_states = shape(self._v(hidden_states, crowd))

        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
        local_key_length = key_states.shape[2]

        # The KV cache must never contain the global tokens.
        present_key_value_state = (
            (key_states, value_states) if (self.is_decoder and use_cache) else None
        )

        # ---- append shared global user K/V -----------------------------
        n_global = 0
        if user_kv is not None:
            k_user, v_user = user_kv
            n_global = k_user.shape[1]
            if n_global > 0:
                k_user = shape(k_user.to(key_states.dtype))
                v_user = shape(v_user.to(value_states.dtype))
                key_states = torch.cat([key_states, k_user], dim=2)
                value_states = torch.cat([value_states, v_user], dim=2)

        # ---- scores ----------------------------------------------------
        scores = torch.matmul(query_states, key_states.transpose(3, 2))

        # ---- relative position bias (same code path as upstream) -------
        if position_bias is None:
            if not self.has_relative_attention_bias:
                position_bias = torch.zeros(
                    (1, self.n_heads, real_seq_length, local_key_length),
                    device=scores.device,
                    dtype=scores.dtype,
                )
                if self.gradient_checkpointing and self.training:
                    position_bias.requires_grad = True
            else:
                position_bias = self.compute_bias(
                    real_seq_length, local_key_length, device=scores.device
                )

            if past_key_value is not None:
                position_bias = position_bias[:, :, -hidden_states.size(1) :, :]

            if mask is not None:
                position_bias = position_bias + mask

        # Align the bias with the augmented key axis.  The global slots carry no
        # relative-position penalty (zero padding) and must be visible to every
        # query, so the pad is zeros.  The returned tensor keeps the width the
        # caller handed us, which makes the operation idempotent no matter
        # whether T5Stack threads the bias between layers.
        scoring_bias = position_bias
        target_key_length = key_states.shape[2]
        if scoring_bias.shape[-1] != target_key_length:
            delta = target_key_length - scoring_bias.shape[-1]
            if delta > 0:
                scoring_bias = F.pad(scoring_bias, (0, delta))
            else:
                scoring_bias = scoring_bias[..., :target_key_length]

        # Mask out global slots belonging to users without an artefact.
        if (
            n_global > 0
            and not self._gs_valid_all
            and scoring_bias.shape[-1] == local_key_length + n_global
        ):
            valid = user_kv_valid
            if valid is not None and valid.shape[-1] == n_global:
                total = local_key_length + n_global
                key_ok = torch.ones(
                    (valid.shape[0], 1, 1, total),
                    device=scores.device,
                    dtype=torch.bool,
                )
                key_ok[..., local_key_length:] = valid.to(torch.bool).view(
                    valid.shape[0], 1, 1, n_global
                )
                key_bias = torch.zeros(
                    key_ok.shape, device=scores.device, dtype=scoring_bias.dtype
                ).masked_fill(~key_ok, torch.finfo(scoring_bias.dtype).min)
                scoring_bias = scoring_bias + key_bias

        if self.pruned_heads:
            head_mask = torch.ones(scoring_bias.shape[1])
            head_mask[list(self.pruned_heads)] = 0
            position_bias_masked = scoring_bias[:, head_mask.bool()]
        else:
            position_bias_masked = scoring_bias

        scores = scores + position_bias_masked
        attn_weights = nn.functional.softmax(scores.float(), dim=-1).type_as(scores)
        attn_weights = nn.functional.dropout(
            attn_weights, p=self.dropout, training=self.training
        )

        if layer_head_mask is not None:
            attn_weights = attn_weights * layer_head_mask

        attn_output = unshape(torch.matmul(attn_weights, value_states))
        attn_output = self.o(attn_output)

        outputs = (attn_output,) + (present_key_value_state,) + (position_bias,)
        if output_attentions:
            outputs = outputs + (attn_weights,)
        return outputs

    # ------------------------------------------------------------------
    # construction from an existing attention module
    # ------------------------------------------------------------------
    @classmethod
    def from_attention(cls, attention, config, gs_config, use_mlora=None):
        new = cls(
            config,
            has_relative_attention_bias=attention.has_relative_attention_bias,
            gs_config=gs_config,
            is_cross_attention=bool(getattr(attention, "is_cross_attention", False)),
            use_mlora=use_mlora,
        )
        # `T5ForConditionalGeneration` builds the encoder and the decoder from
        # *deep copies* of the top-level config (is_decoder flipped), and
        # `T5Attention` does not keep a reference to it, so the decoder flag must
        # be copied explicitly.  Without it the decoder would never emit a KV
        # cache and `generate()` would silently stop caching.
        new.is_decoder = bool(getattr(attention, "is_decoder", False))
        # copy the shared base projections; the MLoRA tensors keep their init
        new.q.load_state_dict(attention.q.state_dict())
        new.k.load_state_dict(attention.k.state_dict())
        new.v.load_state_dict(attention.v.state_dict())
        new.o.load_state_dict(attention.o.state_dict())
        if hasattr(attention, "relative_attention_bias") and hasattr(
            new, "relative_attention_bias"
        ):
            new.relative_attention_bias.load_state_dict(
                attention.relative_attention_bias.state_dict()
            )
        new.pruned_heads = set(attention.pruned_heads)
        new.gradient_checkpointing = attention.gradient_checkpointing
        return new


import re as _re

# `T5Stack` names decoder blocks `decoder.block.{i}.layer.0.SelfAttention`
_BLOCK_IDX_RE = _re.compile(r"block\.(\d+)\.")


def install_group_signal_attention(model, gs_module, gs_config):
    """Swap every self-attention ``T5Attention`` for a ``T5AttentionGS``.

    Must be called **before** ``model.to(device)`` so the copied weights stay
    on the CPU and the whole module is moved afterwards.  The replacement keeps
    the module path (and therefore every ``state_dict`` key prefix) intact.

    Cross-attention modules (``EncDecAttention``) are left untouched.

    Layer selection (``mlora_decoder_only=True`` default):
    - Only decoder self-attention modules get MLoRA adapters.
    - ``mlora_last_layer_only=True``  -> only the final decoder block.
    - ``mlora_last_layer_only=False`` -> last ``mlora_num_layers`` decoder blocks.
    - Encoder modules are still *replaced* (for the global K/V path) but keep
      ``use_mlora=False``.
    """
    cfg = dict(gs_config) if gs_config is not None else {}
    mlora_decoder_only = _as_bool(cfg.get("mlora_decoder_only", True))
    last_layer_only = _as_bool(cfg.get("mlora_last_layer_only", False))
    num_layers = (
        1 if last_layer_only else max(1, _as_int(cfg.get("mlora_num_layers"), 2))
    )

    # ---- pass 1: collect self-attention modules with block indices ----------
    entries = []  # (name, is_decoder, block_idx)
    for name, module in model.named_modules():
        if not isinstance(module, T5Attention) or isinstance(module, T5AttentionGS):
            continue
        if getattr(module, "is_cross_attention", False):
            continue
        if name.split(".")[-1] == "EncDecAttention":
            continue
        match = _BLOCK_IDX_RE.search(name)
        entries.append((
            name,
            bool(getattr(module, "is_decoder", False)),
            int(match.group(1)) if match else -1,
        ))

    # ---- determine which block indices are eligible for MLoRA ---------------
    dec_blocks = sorted({b for _, is_dec, b in entries if is_dec})
    enc_blocks = sorted({b for _, is_dec, b in entries if not is_dec})
    eligible_dec = set(dec_blocks[-num_layers:]) if dec_blocks else set()
    eligible_enc = set(enc_blocks[-num_layers:]) if enc_blocks else set()

    # ---- pass 2: install ----------------------------------------------------
    installed = []
    for name, is_dec, block_idx in entries:
        if mlora_decoder_only:
            allow_mlora = is_dec and (block_idx in eligible_dec)
        else:
            eligible = eligible_dec if is_dec else eligible_enc
            allow_mlora = block_idx in eligible
        parent_name, _, attr = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        old = getattr(parent, attr)
        new = T5AttentionGS.from_attention(
            old, model.config, gs_config, use_mlora=allow_mlora
        )
        setattr(parent, attr, new)
        installed.append(new)

    gs_module.register_attention(installed)
    return installed


def install_encoder_gate_hook(model, gs_module):
    """Scale the encoder's final hidden state by the crowd gate ``2*sigmoid(.)``.

    A forward hook is used (instead of editing ``TIGER.forward``) so the gate
    also reaches the decoder cross-attention and ``model.generate()``, which is
    what SCRec's "rescale the last hidden layer" actually means.  Because the
    hook runs on the encoder *output*, ``TIGER.forward``'s
    ``encoder_last_hidden_state`` -- and therefore the gathered
    ``predicted_embedding`` used by the dense head -- is already gated.
    """
    encoder = model.get_encoder() if hasattr(model, "get_encoder") else model.encoder

    def _hook(module, args, output):
        gate = gs_module.last_gate
        if gate is None:
            return None  # nothing to do -> leave the output untouched

        def _scale(hidden):
            if hidden is None:
                return None
            return hidden * gate.to(hidden.dtype).unsqueeze(1)

        if hasattr(output, "last_hidden_state"):
            scaled = _scale(output.last_hidden_state)
            if scaled is None:
                return None
            # ModelOutput mirrors its fields in the underlying dict as well as in
            # `__dict__`; assigning both keeps the attribute and the tuple view
            # (`encoder_outputs[0]`, used by T5ForConditionalGeneration) in sync.
            try:
                output["last_hidden_state"] = scaled
            except Exception:
                pass
            try:
                output.last_hidden_state = scaled
            except Exception:
                pass
            return output

        if isinstance(output, tuple) and output:
            items = list(output)
            items[0] = _scale(items[0])
            return tuple(items)
        return None

    return encoder.register_forward_hook(_hook)
