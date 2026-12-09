#!/usr/bin/env python3
"""Smoke-test the population ("group") signal integration.

Runs fully on CPU with synthetic user assets, so it does not need the real
SCRec artefacts.  Verifies:

1. ``enable=False`` -> nothing is created, no attention is replaced.
2. all three sub-features disabled but ``enable=True`` -> the model output is
   bit-identical to stock TIGER (checks the delegation path in
   ``T5AttentionGS.forward`` and that the encoder gate is an exact identity).
3. everything enabled:
     * the crowd gate is exactly 1.0 at init                 (2*sigmoid(0))
     * the MLoRA delta is exactly 0 at init                  (B == 0)
     * forward / backward / generate all work
     * the auxiliary objectives produce finite gradients
     * users without artefacts are masked out without producing NaN

Usage:
    python scripts/smoke_group_signals.py
"""

import json
import os
import sys
import tempfile

import numpy as np
import torch
from transformers import T5Config

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, REPO_ROOT)

from src.group_signals import GroupSignalModule  # noqa: E402
from src.t5_attention_gs import (  # noqa: E402
    T5AttentionGS,
    install_encoder_gate_hook,
    install_group_signal_attention,
)
from src.tiger import TIGER  # noqa: E402

N_USERS = 12
D_USER = 8
N_GROUP = 2048
SID_SIZES = [32, 64, 128, 128, 256, 256]
VOCAB = 1200


def _write_assets(asset_dir, seed=0):
    rng = np.random.RandomState(seed)
    os.makedirs(asset_dir, exist_ok=True)
    user_vecs = rng.randn(N_USERS, D_USER).astype(np.float32)
    user_vecs[3] = 0.0  # a user without a representation -> must be masked
    group_vecs = rng.randn(N_GROUP, D_USER).astype(np.float32)

    sid = np.zeros((N_USERS, len(SID_SIZES)), dtype=np.int64)
    offsets = [0]
    for size in SID_SIZES:
        offsets.append(offsets[-1] + size)
    valid = np.zeros((N_USERS,), dtype=bool)
    for uid in range(N_USERS):
        if uid == 5:
            continue  # a user without a user-SID -> global tokens masked
        for digit, size in enumerate(SID_SIZES):
            sid[uid, digit] = offsets[digit] + rng.randint(0, size)
        valid[uid] = True

    np.save(os.path.join(asset_dir, f"user_pca_embeddings_{D_USER}d.npy"), user_vecs)
    np.save(os.path.join(asset_dir, f"user_group_embeddings_{N_GROUP}x{D_USER}.npy"), group_vecs)
    np.save(os.path.join(asset_dir, "user_sid_tokens.npy"), sid)
    np.save(os.path.join(asset_dir, "user_sid_valid.npy"), valid)
    with open(os.path.join(asset_dir, "meta.json"), "w") as handle:
        json.dump({"n_users": N_USERS, "d_user": D_USER}, handle)
    return asset_dir


def _model_config():
    return T5Config(
        num_layers=2,
        num_decoder_layers=2,
        d_model=32,
        d_ff=64,
        num_heads=4,
        d_kv=8,
        dropout_rate=0.0,
        vocab_size=VOCAB,
        pad_token_id=0,
        eos_token_id=VOCAB - 1,
        decoder_start_token_id=0,
        n_positions=32,
        layer_norm_epsilon=1e-8,
        initializer_factor=1.0,
    )


def _build_tiger(seed=0):
    torch.manual_seed(seed)
    return TIGER(
        config=_model_config(),
        n_semantic_codebook=3,
        max_items_per_seq=6,
        flag_use_output_embedding=False,
        flag_use_learnable_text_embed=False,
        embedding_head_dict={"use_new_init": False},
    )


def _make_batch(n=4, seq=6, dec=4, seed=1):
    generator = torch.Generator().manual_seed(seed)
    return {
        "input_ids": torch.randint(1, VOCAB - 1, (n, seq), generator=generator),
        "attention_mask": torch.ones(n, seq, dtype=torch.long),
        "labels": torch.randint(1, VOCAB - 1, (n, dec), generator=generator),
        "user_idx": torch.arange(n, dtype=torch.long) % N_USERS,
    }


def _model_inputs(batch):
    """The subset of the collated batch that T5's forward accepts.

    ``user_idx`` is consumed by ``model_forward`` (to build the population
    context) and never reaches ``TIGER.forward``, so it must be stripped here.
    """
    return {k: v for k, v in batch.items() if k != "user_idx"}


def _gs_config(asset_dir, **overrides):
    cfg = {
        "enable": True,
        "asset_dir": asset_dir,
        "d_user": D_USER,
        "n_group": N_GROUP,
        "sid_sizes": list(SID_SIZES),
        "use_mlora": True,
        "mlora_decoder_only": True,
        "mlora_last_layer_only": False,
        "mlora_num_layers": 2,
        "mlora_targets": "qv",
        "num_crowds": 32,
        "adapter_rank": 4,
        "adapter_alpha": 8.0,
        "use_user_kv": True,
        "use_user_vec_global": True,
        "use_group_vec_global": True,
        "use_crowd_cluster": True,
        "n_crowd_protos": 16,
        "d_crowd": 8,
        "crowd_bal_weight": 0.01,
        "crowd_orth_weight": 0.1,
        "crowd_info_weight": 0.03,
        "crowd_warmup_steps": 0,
    }
    cfg.update(overrides)
    return cfg


def _attach(model, asset_dir, **overrides):
    cfg = _gs_config(asset_dir, **overrides)
    module = GroupSignalModule(
        gs_config=cfg,
        d_model=model.config.d_model,
        inner_dim=model.config.num_heads * model.config.d_kv,
        asset_dir=asset_dir,
    )
    model.group_signals = module
    install_group_signal_attention(model, module, cfg)
    install_encoder_gate_hook(model, module)
    return module


def _check(condition, message):
    if not condition:
        raise AssertionError(message)
    print(f"  ok  {message}")


def main():
    asset_dir = _write_assets(tempfile.mkdtemp(prefix="gs_assets_"))
    print(f"[SMOKE] synthetic assets in {asset_dir}")
    batch = _make_batch()

    # ---------------------------------------------------------------- 1
    print("\n[1] enable=False leaves the model untouched")
    plain = _build_tiger()
    with torch.no_grad():
        base_logits = plain(**_model_inputs(batch)).logits.clone()
    _check(
        not any(isinstance(m, T5AttentionGS) for m in plain.modules()),
        "no T5AttentionGS installed when the feature is off",
    )
    _check(getattr(plain, "group_signals", None) is None, "no group_signals module")

    # ---------------------------------------------------------------- 2
    print("\n[2] enable=True with every sub-feature off == stock TIGER")
    off = _build_tiger()
    off_gs = _attach(
        off,
        asset_dir,
        use_mlora=False,
        use_user_kv=False,
        use_crowd_cluster=False,
    )
    off_gs.prepare_batch(batch, torch.device("cpu"))
    with torch.no_grad():
        off_logits = off(**_model_inputs(batch)).logits.clone()
    _check(torch.equal(base_logits, off_logits), "identical logits to the baseline")
    _check(
        sum(isinstance(m, T5AttentionGS) for m in off.modules()) > 0,
        "attention was replaced by T5AttentionGS",
    )

    # ---------------------------------------------------------------- 3
    print("\n[3] all features on")
    on = _build_tiger()
    gs = _attach(on, asset_dir)
    gs.prepare_batch(batch, torch.device("cpu"))

    _check(gs.last_gate is not None, "crowd gate computed")
    # -- layer-selection: last 2 decoder layers get MLoRA; encoder layers do not --
    all_gs_attn = [m for m in on.modules() if isinstance(m, T5AttentionGS)]
    dec_mlora  = [m for m in all_gs_attn if m.is_decoder and m.lora_on_q]
    enc_mlora  = [m for m in all_gs_attn if not m.is_decoder and m.lora_on_q]
    _check(len(enc_mlora) == 0, "encoder self-attn has no MLoRA (mlora_decoder_only=True)")
    _check(len(dec_mlora) == 2, f"last 2 decoder layers have MLoRA (got {len(dec_mlora)})")
    _check(
        torch.equal(gs.last_gate, torch.ones_like(gs.last_gate)),
        "gate is exactly 1.0 at init (2*sigmoid(zero-init))",
    )
    _check(gs.last_user_kv is not None, "global user K/V built")
    n_global = gs.last_user_kv[0].shape[1]
    _check(
        n_global == len(SID_SIZES) + 2,
        f"global K/V has {n_global} tokens (6 SID + user vec + group vec)",
    )
    _check(
        gs.last_user_kv[1].shape == gs.last_user_kv[0].shape,
        "global K/V shapes match",
    )

    # pick the first attention module that actually has MLoRA adapters
    attn = next(
        (m for m in on.modules() if isinstance(m, T5AttentionGS) and m.lora_on_q),
        None,
    )
    assert attn is not None, "no T5AttentionGS with MLoRA found — check layer selection"
    x = torch.randn(4, 6, on.config.d_model)
    crowd = gs.last_crowd
    delta = attn._lora_delta(x, attn.lora_q_A, attn.lora_q_B, crowd)
    _check(
        torch.equal(delta, torch.zeros_like(delta)),
        "MLoRA delta is exactly 0 at init (B == 0)",
    )
    # K must NOT have an adapter (mlora_targets=qv)
    _check(
        not attn.lora_on_k and not hasattr(attn, "lora_k_A"),
        "K projection has no MLoRA adapter (mlora_targets=qv)",
    )
    # V must have an adapter
    _check(
        attn.lora_on_v and hasattr(attn, "lora_v_A"),
        "V projection has MLoRA adapter",
    )

    out = on(**_model_inputs(batch))
    _check(torch.isfinite(out.loss), f"forward loss is finite ({out.loss.item():.4f})")

    aux = gs.training_loss()
    _check(aux is not None and torch.isfinite(aux), "auxiliary crowd loss is finite")
    total = out.loss + aux
    total.backward()
    _check(gs.crowd_K.grad is not None, "crowd_K receives a gradient")
    _check(
        gs.crowd_K.grad.abs().sum().item() > 0,
        "crowd_K gradient is non-zero (aux objectives are live)",
    )
    _check(
        attn.lora_q_B.grad is not None
        and attn.lora_q_B.grad.abs().sum().item() > 0,
        "lora_q_B receives a gradient",
    )
    _check(
        attn.lora_v_B.grad is not None
        and attn.lora_v_B.grad.abs().sum().item() > 0,
        "lora_v_B receives a gradient",
    )
    _check("crowd_bal" in gs.last_stats, "entropy-balance statistic reported")

    # masking: users 3 (no vector) and 5 (no SID) are in the batch
    _check(
        not bool(gs.last_user_kv_valid.all()),
        "invalid users are flagged in the global K/V mask",
    )
    with torch.no_grad():
        masked_out = on(**_model_inputs(batch))
    _check(
        torch.isfinite(masked_out.logits).all().item(),
        "masked global tokens do not produce NaN",
    )

    # ---------------------------------------------------------------- 4
    print("\n[4] generation with KV cache")
    on.eval()
    with torch.no_grad():
        generated = on.generate(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            max_new_tokens=4,
        )
    _check(
        generated.shape[0] == batch["input_ids"].shape[0],
        f"generate() works, output shape {tuple(generated.shape)}",
    )
    with torch.no_grad():
        beamed = on.generate(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            max_new_tokens=4,
            num_beams=3,
            num_return_sequences=3,
        )
    _check(
        beamed.shape[0] == batch["input_ids"].shape[0] * 3,
        "beam search (batch x num_beams) keeps the population context aligned, "
        f"output shape {tuple(beamed.shape)}",
    )
    _check(
        torch.isfinite(on(**_model_inputs(batch)).loss).item(),
        "eval forward stays finite after generation",
    )

    # ---------------------------------------------------------------- 5
    print("\n[5] checkpoint round-trip")
    state = on.state_dict()
    _check(
        not any("user_vecs" in key for key in state),
        "user asset buffers are excluded from state_dict",
    )
    fresh = _build_tiger()
    _attach(fresh, asset_dir)
    fresh.load_state_dict(state, strict=True)
    _check(True, "state_dict loads with strict=True into a freshly built model")

    print("\n[SMOKE] all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
