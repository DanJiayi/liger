"""
Copyright (c) Meta Platforms, Inc. and affiliates.
All rights reserved.

This source code is licensed under the license found in the
LICENSE file in the root directory of this source tree.
"""

import os

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from tqdm import tqdm
from transformers import T5Config
from transformers.optimization import get_scheduler

from utils import CustomDataset, get_lr, setup_logging

from .csa_module import CSAModule
from .evaluation import (
    evaluate,
    evaluate_dense_ids,
    evaluate_dense_sids,
    generate_then_dense,
    get_target_embed,
    model_forward,
)
from .load_data import load_data
from .tiger import TIGER


def build_resume_fingerprint(orig_config, method_config, item_embedding, use_csa):
    """Collect the settings that must match for a `ckpt.pt` to be resumable.

    Resuming a checkpoint produced with different text embeddings, a different
    semantic-ID vocabulary or a different model layout silently corrupts the run
    (e.g. NaN retrieval scores), so this fingerprint is stored in `ckpt.pt` and
    compared on resume.
    """
    dataset_config = orig_config["dataset"]
    # `max_items_per_seq` / `RQ-VAE` live under `dataset` in the Hydra config,
    # but callers may also pass a flattened config (dataset merged at top
    # level), so accept both shapes.
    rqvae_config = dataset_config.get("RQ-VAE") or orig_config.get("RQ-VAE") or {}
    return {
        "dataset_name": str(dataset_config.get("name")),
        "content_model": str(dataset_config.get("content_model")),
        "embedding_suffix": str(dataset_config.get("embedding_suffix", "")),
        "embedding_file_model": str(
            dataset_config.get("embedding_file_model") or ""
        ),
        "use_id": str(method_config.get("use_id")),
        "include_user_id": bool(method_config.get("include_user_id")),
        "use_csa": bool(use_csa),
        "n_items": int(item_embedding.shape[0]),
        "embedding_dim": int(item_embedding.shape[1]),
        "code_book_size": int(rqvae_config.get("code_book_size", -1)),
        "max_items_per_seq": int(
            dataset_config.get(
                "max_items_per_seq", orig_config.get("max_items_per_seq", -1)
            )
        ),
    }


def evaluate_helper(
    model,
    device,
    val_dataloader_dict,
    val_unseen_semantic_ids,
    all_semantic_ids,
    item2sid,
    item_embedding,
    method_config,
    keyword="eval",
    KEYS=[5,10],  # recall@k, k list
    RETRIEVE_KEY=[20],  # retrieve then rank , 40, 60, 80, 100
):
    """
    :param KEYS: the keys for the recall@k
    :param RETRIEVE_KEY: the keys for the retrieve then rank, only used for liger
    """

    model.eval()
    logs = {}

    def add_log(logs, result_dict, result_name, prefix):
        logs[f"{prefix}/{result_name}"] = torch.tensor(result_dict).mean()
        return logs

    def _evaluate(logs, dataloader, name):
        if method_config["sid_loss_weight"] > 0:
            recall_dict, ndcg_dict, returned_cand, returned_embd = evaluate(
                model,
                dataloader,
                all_semantic_ids,
                device,
                method_config=method_config,
                KEYS=KEYS,
                RETRIEVE_KEY=RETRIEVE_KEY,
            )
            for key in recall_dict.keys():
                logs = add_log(logs, recall_dict[key], f"Recall@{key}", name)
                logs = add_log(logs, ndcg_dict[key], f"NDCG@{key}", name)
        else:
            returned_cand = None
            returned_embd = None
        return logs, returned_cand, returned_embd

    def _dense_evaluate(logs, dataloader, name):
        if method_config["embedding_loss_weight"] > 0:
            if method_config["use_id"] == "item_id":
                recall_dict, ndcg_dict = evaluate_dense_ids(
                    model,
                    dataloader,
                    device,
                    item2sid,
                    item_embedding=item_embedding,
                    method_config=method_config,
                    KEYS=KEYS,
                )
            else:
                recall_dict, ndcg_dict = evaluate_dense_sids(
                    model,
                    dataloader,
                    device,
                    item2sid,
                    item_embedding=item_embedding,
                    method_config=method_config,
                    KEYS=KEYS,
                )
            for key in recall_dict.keys():
                logs = add_log(logs, recall_dict[key], f"Recall@{key}", name)
                logs = add_log(logs, ndcg_dict[key], f"NDCG@{key}", name)
        return logs

    def _unified_evaluate(logs, dataloader, returned_cand, returned_embd, name):
        if (
            method_config["embedding_loss_weight"] > 0
            and method_config["sid_loss_weight"] > 0
        ):
            recall_dict, ndcg_dict = generate_then_dense(
                model,
                dataloader,
                val_unseen_semantic_ids,
                device,
                method_config=method_config,
                returned_cand=returned_cand,
                returned_embd=returned_embd,
                item2sid=item2sid,
                item_embedding=item_embedding,
                KEYS=KEYS,
                RETRIEVE_KEY=RETRIEVE_KEY,
            )
            for _retrieve_key in recall_dict.keys():
                for key in recall_dict[_retrieve_key].keys():
                    logs = add_log(
                        logs,
                        recall_dict[_retrieve_key][key],
                        f"Gen{_retrieve_key}_Recall@{key}",
                        name,
                    )
                    logs = add_log(
                        logs,
                        ndcg_dict[_retrieve_key][key],
                        f"Gen{_retrieve_key}_NDCG@{key}",
                        name,
                    )
        return logs

    if "test" in keyword:
        logs, returned_cand_in, returned_embd_in = _evaluate(
            logs, val_dataloader_dict["in_set"], f"genret_in_{keyword}"
        )
        logs, returned_cand_cold, returned_embd_cold = _evaluate(
            logs, val_dataloader_dict["cold_start"], f"genret_cold_{keyword}"
        )

        if method_config["flag_use_output_embedding"]:
            logs = _dense_evaluate(
                logs, val_dataloader_dict["in_set_embd"], f"dense_in_{keyword}"
            )
    else:  # during training, do selected eval
        logs, returned_cand_in, returned_embd_in = _evaluate(
            logs, val_dataloader_dict["in_set"], f"genret_in_{keyword}"
        )
        if method_config["flag_use_output_embedding"]:
            logs = _dense_evaluate(
                logs, val_dataloader_dict["in_set_embd"], f"dense_in_{keyword}"
            )

    if method_config["flag_use_output_embedding"] and "test" in keyword:
        logs = _dense_evaluate(
            logs, val_dataloader_dict["cold_start_embd"], f"dense_cold_{keyword}"
        )
        logs = _unified_evaluate(
            logs,
            val_dataloader_dict["in_set"],
            returned_cand_in,
            returned_embd_in,
            f"uni_in_{keyword}",
        )
        logs = _unified_evaluate(
            logs,
            val_dataloader_dict["cold_start"],
            returned_cand_cold,
            returned_embd_cold,
            f"uni_cold_{keyword}",
        )

    if (
        method_config["evaluation_method"] == "dense"
        and method_config["embedding_loss_weight"] > 0
    ):
        ndcg_at_10 = logs[f"dense_in_{keyword}/NDCG@10"]
    else:
        if method_config["sid_loss_weight"] == 0:
            ndcg_at_10 = logs[f"dense_in_{keyword}/NDCG@10"]
        else:
            ndcg_at_10 = logs[f"genret_in_{keyword}/NDCG@10"]

    return logs, ndcg_at_10


def train_epoch(
    epoch,
    train_dataloader,
    model,
    optimizer,
    device,
    scaler,
    scheduler,
    writer,
    seen_ids,
    n_semantic_codebook,
    n_codebook,
    method_config,
    item2sid,
    item_embedding,
    max_items_per_seq,
    csa_module=None,
):
    # progress_bar = tqdm(range(len(train_dataloader)))
    progress_bar = tqdm(
    train_dataloader,
    desc=f"Epoch {epoch + 1}",
    leave=True,
    ncols=100,
)
    model.train()
    all_ids = np.arange(item2sid.shape[0]) + 1
    unseen_ids = np.setdiff1d(all_ids, seen_ids)

    # for batch in train_dataloader:
    for batch in progress_bar:
        optimizer.zero_grad()

        outputs, _ = model_forward(
            model,
            batch,
            device,
            n_codebook,
            method_config,
        )

        # Calculating the base TIGER / LIGER loss
        loss = 0
        hard_loss = outputs.loss
        loss += hard_loss * method_config["sid_loss_weight"]

        embedding_loss = 0
        if method_config["flag_use_output_embedding"]:
            predicted_embedding = (
                model.predicted_embedding
            )  # [batch_size, (n_tokens), n_embd]
            _, logits = get_target_embed(
                predicted_embedding, model, method_config, item_embedding
            )
            logits_label = batch["labels_ids"][:, 0].to(device) - 1
            supposed_sid_label = item2sid[logits_label.cpu()]  # [batch_size, n_code]
            assert (
                supposed_sid_label == batch["labels_sids"][:, :n_codebook].numpy()
            ).all()
            # do not update the embedding for the unseen items
            logits[:, unseen_ids - 1] = -100
            embedding_loss = F.cross_entropy(logits, logits_label)
        loss += embedding_loss * method_config["embedding_loss_weight"]

        # ================= Optional CSA module =================
        # When enabled, we aggregate the code sequence embeddings into
        # item-level ID embeddings using learnable weights (stored in
        # CSAModule.code_weights), then compute the CSA losses and add
        # them to the main loss. The default path (no CSA) is kept
        # identical to the original implementation.
        csa_total_loss = 0.0
        if csa_module is not None and method_config["use_id"] == "sid":
            # input_sids: [B, seq_len]
            input_sids = batch["input_sids"].to(device)

            # Code tokens start after the (optional) user id.
            item_idx_start = 1 if method_config["include_user_id"] else 0
            seq_len = input_sids.size(1)

            if (
                csa_module.n_codebook is not None
                and item_idx_start + csa_module.n_codebook * max_items_per_seq <= seq_len
            ):
                # Obtain raw code-level token embeddings from the shared
                # embedding matrix: [B, seq_len, D]
                token_embeds = model.shared(input_sids)

                # Slice out the region that corresponds to item semantic IDs
                # and reshape to [B, max_items_per_seq, n_codebook, D].
                code_region = token_embeds[
                    :,
                    item_idx_start : item_idx_start
                    + csa_module.n_codebook * max_items_per_seq,
                    :,
                ]
                B, _, D = code_region.shape
                code_region = code_region.view(
                    B, max_items_per_seq, csa_module.n_codebook, D
                )

                # Learnable weights over code positions, following the CSA
                # implementation in the generative retrieval repo.
                weights = torch.softmax(
                    csa_module.code_weights.to(code_region.device)
                    / csa_module.code_weight_tau,
                    dim=0,
                )  # [L]
                id_embeddings = (code_region * weights.view(1, 1, -1, 1)).sum(
                    dim=2
                )  # [B, max_items_per_seq, D]

                # Build a batch view for CSA: we align item_ids with the
                # aggregated item-level embeddings (length = max_items_per_seq).
                batch_for_csa = dict(batch)
                full_input_ids = batch_for_csa["input_ids"].to(device)
                if method_config["include_user_id"]:
                    # Skip the user-id position when present.
                    item_ids = full_input_ids[:, 1 : 1 + max_items_per_seq]
                else:
                    item_ids = full_input_ids[:, :max_items_per_seq]
                # If for any reason the sequence is shorter, pad with zeros.
                if item_ids.size(1) < max_items_per_seq:
                    pad_cols = max_items_per_seq - item_ids.size(1)
                    pad = torch.zeros(
                        item_ids.size(0),
                        pad_cols,
                        dtype=item_ids.dtype,
                        device=item_ids.device,
                    )
                    item_ids = torch.cat([item_ids, pad], dim=1)

                batch_for_csa["input_ids"] = item_ids

                _, csa_losses = csa_module(id_embeddings, batch_for_csa)
                csa_total_loss = csa_losses.get("total", 0.0)
                loss = loss + csa_total_loss

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if scheduler is not None:
            scheduler.step()

        progress_bar.set_postfix(
        loss=f"{loss.item():.4f}",
        lr=f"{get_lr(optimizer):.2e}",
        )

    progress_bar.close()

    logs = {
        "train/loss": loss.item(),
        "train/epoch": epoch + 1,
        "train/lr": get_lr(optimizer),
        "train/grad_norm": grad_norm,
    }
    logs["train/sid_loss"] = hard_loss
    logs["train/embedding_loss"] = embedding_loss
    if csa_module is not None:
        logs["train/csa_loss"] = (
            csa_total_loss if isinstance(csa_total_loss, torch.Tensor) else 0.0
        )

    writer.log(logs)

    return model


def train_tiger(
    orig_config,
    config,
    method_config,
    id_split,
    user_sequence,
    item_embedding,
    id_save_location,
    device,
    use_csa=False,
):

    output_path = config["output_path"]
    codebook_size = config["RQ-VAE"]["code_book_size"]
    max_items_per_seq = config["max_items_per_seq"]

    writer = setup_logging(orig_config)

    ######### NOW RE-WRITE CONFIGS ###########
    config = config["TIGER"]
    unseen_val, unseen_test, seen = (
        id_split["unseen_val"],
        id_split["unseen_test"],
        id_split["seen"],
    )

    (
        training_data,
        val_data,
        test_data,
        unseen_val_data,
        unseen_test_data,
        seen_semantic_ids,
        val_unseen_semantic_ids,
        test_unseen_semantic_ids,
        max_last_semantic_ids,
        n_semantic_codebook,
        n_codebook,
        item2sid,
    ) = load_data(
        id_save_location,
        user_sequence,
        unseen_val,
        unseen_test,
        seen,
        item_embedding,
        method_config,
        max_length=config["n_positions"],
        codebook_size=codebook_size,
        max_items_per_seq=max_items_per_seq,
    )
    all_semantic_ids = np.unique(
        np.concatenate(
            [seen_semantic_ids, val_unseen_semantic_ids, test_unseen_semantic_ids],
            axis=0,
        ),
        axis=0,
    )  # [n_items, n_code]
    unseen_semantic_ids = np.unique(
        np.concatenate([val_unseen_semantic_ids, test_unseen_semantic_ids], axis=0),
        axis=0,
    )  # [n_items, n_code]

    # deal with the output embedding
    if method_config["flag_use_output_embedding"]:
        item_embedding = item_embedding.to(device)

    unseen_val_dataset = CustomDataset(unseen_val_data)
    unseen_test_dataset = CustomDataset(unseen_test_data)
    train_dataset = CustomDataset(training_data)
    val_dataset = CustomDataset(val_data)
    test_dataset = CustomDataset(test_data)

    seen_semantic_ids = torch.from_numpy(seen_semantic_ids)
    val_unseen_semantic_ids = torch.from_numpy(val_unseen_semantic_ids)
    test_unseen_semantic_ids = torch.from_numpy(test_unseen_semantic_ids)
    all_semantic_ids = torch.from_numpy(all_semantic_ids)
    unseen_semantic_ids = torch.from_numpy(unseen_semantic_ids)

    # Check the fourth semantic ID size
    last_codebook_size = max(max_last_semantic_ids, codebook_size)
    if method_config["include_user_id"]:
        this_vocab_size = (
            2000 + codebook_size * n_semantic_codebook + last_codebook_size + 2
        )  # by default this is 3026
        # 2000 for user
    else:
        this_vocab_size = codebook_size * n_semantic_codebook + last_codebook_size + 2

    if method_config["use_id"] == "item_id":
        this_vocab_size = item_embedding.shape[0] + 2

    t5_config = config["T5"]
    trainer_config = config["trainer"]
    model_config = T5Config(
        num_layers=t5_config["encoder_layers"],
        num_decoder_layers=t5_config["decoder_layers"],
        d_model=t5_config["d_model"],
        d_ff=t5_config["d_ff"],
        num_heads=t5_config["num_heads"],
        d_kv=t5_config["d_kv"],
        dropout_rate=t5_config["dropout_rate"],
        vocab_size=this_vocab_size,
        pad_token_id=0,
        eos_token_id=int(this_vocab_size - 1),
        decoder_start_token_id=0,
        feed_forward_proj=t5_config["feed_forward_proj"],
        n_positions=config["n_positions"],
        layer_norm_epsilon=1e-8,
        initializer_factor=t5_config["initializer_factor"],
    )

    os.makedirs(f"{output_path}/logs", exist_ok=True)
    os.makedirs(f"{output_path}/results", exist_ok=True)

    # Initialize the model with the custom configuration
    model = TIGER(
        config=model_config,
        n_semantic_codebook=n_semantic_codebook,
        max_items_per_seq=max_items_per_seq,
        flag_use_output_embedding=method_config["flag_use_output_embedding"],
        flag_use_learnable_text_embed=method_config["flag_add_input_embedding"],
        embedding_head_dict=method_config["embedding_head_dict"],
    ).to(device)

    # Optional CSA module (disabled by default). We only instantiate it
    # when explicitly requested via the `use_csa` flag from run.py
    # (e.g., `python run.py --use_csa=True`). This guarantees that the
    # original behavior is unchanged when `use_csa=False`.
    csa_module = None
    if use_csa and method_config["use_id"] == "sid":
        # Pad item-level text embeddings with a zero row at index 0 so
        # that padding / user-id positions can safely map to 0.
        with torch.no_grad():
            if item_embedding.device != torch.device("cpu"):
                text_embeddings_cpu = item_embedding.detach().cpu()
            else:
                text_embeddings_cpu = item_embedding
            pad_row = torch.zeros(
                1, text_embeddings_cpu.size(1), dtype=text_embeddings_cpu.dtype
            )
            text_embeddings_with_pad = torch.cat([pad_row, text_embeddings_cpu], dim=0)

        csa_module = CSAModule(
            hidden_dim=t5_config["d_model"],
            text_embeddings=text_embeddings_with_pad,
            dataset=orig_config["dataset"]["name"],
            contrastive_alpha=method_config.get("csa_contrastive_alpha", 0.5),
            contrastive_tau=method_config.get("csa_contrastive_tau", 0.07),
            manifold_beta=method_config.get("csa_manifold_beta", 0.2),
            manifold_c=method_config.get("csa_manifold_c", 0.2),
            n_codebook=n_codebook,
            code_weight_tau=method_config.get("code_weight_tau", 1.0),
        ).to(device)

    total_steps = trainer_config["steps"]
    batch_size = trainer_config["batch_size"]
    eval_batch_size = trainer_config["eval_batch_size"]

    train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_dataloader = DataLoader(val_dataset, batch_size=eval_batch_size, shuffle=False)
    val_dataloader_embedding = DataLoader(
        val_dataset, batch_size=eval_batch_size, shuffle=False
    )
    test_dataloader = DataLoader(
        test_dataset, batch_size=eval_batch_size, shuffle=False
    )
    test_dataloader_embedding = DataLoader(
        test_dataset, batch_size=eval_batch_size, shuffle=False
    )

    unseen_val_dataloader = DataLoader(
        unseen_val_dataset, batch_size=eval_batch_size, shuffle=False
    )
    unseen_val_dataloader_embedding = DataLoader(
        unseen_val_dataset, batch_size=eval_batch_size, shuffle=False
    )
    unseen_test_dataloader = DataLoader(
        unseen_test_dataset, batch_size=eval_batch_size, shuffle=False
    )
    unseen_test_dataloader_embedding = DataLoader(
        unseen_test_dataset, batch_size=eval_batch_size, shuffle=False
    )

    val_dataloader_dict = {
        "in_set": val_dataloader,
        "in_set_embd": val_dataloader_embedding,
        "cold_start": unseen_val_dataloader,
        "cold_start_embd": unseen_val_dataloader_embedding,
    }
    test_dataloader_dict = {
        "in_set": test_dataloader,
        "in_set_embd": test_dataloader_embedding,
        "cold_start": unseen_test_dataloader,
        "cold_start_embd": unseen_test_dataloader_embedding,
    }

    model.train()
    total_params = sum(p.numel() for p in model.parameters())
    writer.log({"total_param": total_params})

    print(f"Total number of parameters: {total_params}")
    print(
        f"Total number of epochs: {int(np.ceil(total_steps / len(train_dataloader)))}"
    )

    if (
        method_config["embedding_loss_weight"] > 0
        and method_config["sid_loss_weight"] > 0
    ):
        # then this is the liger method
        RETRIEVE_KEY = [20] #, 40, 60, 80, 100
    else:
        # then this could be TIGER or dense method only
        RETRIEVE_KEY = [5,10]

    best_ndcg_10 = -0.01
    global_step = 0
    best_epoch = 0
    start_epoch = -1
    num_evals = 0
    state_path = output_path + "/ckpt.pt"
    best_state_path = output_path + "/results/ckpt_best.pt"

    if csa_module is not None:
        optimizer_params = list(model.parameters()) + list(csa_module.parameters())
    else:
        optimizer_params = model.parameters()

    optimizer = AdamW(
        optimizer_params,
        lr=trainer_config["lr"],
        weight_decay=trainer_config["weight_decay"],
    )

    if hasattr(torch.amp, "GradScaler"):
        scaler = torch.amp.GradScaler("cuda")
    elif hasattr(torch.cuda, "amp"):
        scaler = torch.cuda.amp.GradScaler()
    else:
        scaler = None

    scheduler = None
    if trainer_config["scheduler"] != "none":
        scheduler = get_scheduler(
            name=trainer_config["scheduler"],
            optimizer=optimizer,
            num_warmup_steps=trainer_config["warmup_steps"],
            num_training_steps=total_steps,
        )

    # Fingerprint of the settings that must match for the checkpoint to be
    # resumable (text embeddings, ID vocabulary, model layout, ...).
    resume_fingerprint = build_resume_fingerprint(
        orig_config, method_config, item_embedding, use_csa
    )

    training_state = None
    if os.path.exists(state_path): # and not use_csa:
        training_state = torch.load(
            state_path, map_location=device, weights_only=False
        )  # NOTE: change to cpu if OOM
        required_keys = {
            "model_state_dict",
            "optimizer_state_dict",
            "train_step",
            "best_ndcg_10",
            "global_step",
            "best_epoch",
        }
        missing_keys = required_keys - set(training_state.keys())
        if missing_keys:
            print(
                f"[WARN] Ignoring {state_path}: missing keys "
                f"{sorted(missing_keys)}; it is not a valid training checkpoint. "
                f"Training from scratch."
            )
            training_state = None

    if training_state is not None:
        saved_fingerprint = training_state.get("config_fingerprint")
        if saved_fingerprint is None:
            print(
                f"[WARN] {state_path} has no config fingerprint (checkpoint from "
                f"an older run); resuming without verifying that the embeddings "
                f"and data config match."
            )
        elif saved_fingerprint != resume_fingerprint:
            diff = {
                key: (saved_fingerprint.get(key), resume_fingerprint.get(key))
                for key in resume_fingerprint
                if saved_fingerprint.get(key) != resume_fingerprint.get(key)
            }
            message = (
                f"Refusing to resume {state_path}: it was created with a "
                f"different configuration. Mismatched fields "
                f"(saved, current): {diff}. Rename or delete "
                f"'{output_path}' to train from scratch, or pass "
                f"+allow_resume_mismatch=True to resume anyway."
            )
            if not orig_config.get("allow_resume_mismatch", False):
                raise RuntimeError(message)
            print(f"[WARN] {message}")

        state_dict = training_state["model_state_dict"]
        model.load_state_dict(state_dict, strict=True)
        optimizer.load_state_dict(training_state["optimizer_state_dict"])
        if csa_module is not None and "csa_state_dict" in training_state:
            csa_module.load_state_dict(training_state["csa_state_dict"], strict=True)
        best_ndcg_10 = training_state["best_ndcg_10"]
        global_step = training_state["global_step"]
        best_epoch = training_state["best_epoch"]
        start_epoch = training_state["train_step"]
        if scheduler is not None:
            for _ in range(global_step):
                scheduler.step()
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
        print("Load the model from: ", state_path)

    for epoch in range(
        start_epoch + 1, int(np.ceil(total_steps / len(train_dataloader)))
    ):
        model = train_epoch(
            epoch,
            train_dataloader,
            model,
            optimizer,
            device,
            scaler,
            scheduler,
            writer,
            seen,
            n_semantic_codebook,
            n_codebook,
            method_config,
            item2sid,
            item_embedding,
            max_items_per_seq,
            csa_module=csa_module,
        )
        global_step += len(train_dataloader)

        if (epoch + 1) % trainer_config["eval_frequence"] == 0:

            logs, ndcg_at_10 = evaluate_helper(
                model,
                device,
                val_dataloader_dict,
                unseen_semantic_ids,
                all_semantic_ids,
                item2sid,
                item_embedding,
                method_config,
                keyword="val",
                RETRIEVE_KEY=RETRIEVE_KEY,
            )
            logs["train/step"] = global_step
            num_evals += 1

            ndcg_value = (
                ndcg_at_10.item()
                if hasattr(ndcg_at_10, "item")
                else float(ndcg_at_10)
            )
            if np.isnan(ndcg_value):
                print(
                    f"[WARN] validation NDCG@10 is NaN at epoch {epoch + 1} "
                    f"(step {global_step}); the checkpoint will not be promoted "
                    f"to best. Check the eval subsets and input embeddings."
                )

            is_new_best = ndcg_value > float(best_ndcg_10)
            # Make sure a "best" checkpoint always exists once evaluation has
            # run, otherwise the final test stage has no weights to load.
            if is_new_best or not os.path.exists(best_state_path):
                if is_new_best:
                    best_ndcg_10 = ndcg_value
                    best_epoch = epoch
                else:
                    print(
                        f"[WARN] NDCG@10={ndcg_value:.4f} did not improve on "
                        f"best={float(best_ndcg_10):.4f}; saving the current "
                        f"model as the initial {best_state_path} anyway."
                    )
                model.cpu()
                torch.save(model.state_dict(), best_state_path)
                model.to(device)

            writer.log(logs)

            # save from time to time
            training_state = {
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_step": epoch,
                "best_ndcg_10": best_ndcg_10,
                "global_step": global_step,
                "best_epoch": best_epoch,
                "config_fingerprint": resume_fingerprint,
            }
            if csa_module is not None:
                training_state["csa_state_dict"] = csa_module.state_dict()
            torch.save(training_state, state_path)

        if (
            best_epoch + trainer_config["patience"] < epoch
        ) and global_step > trainer_config["warmup_steps"]:
            print("Finish because the patience run out.")
            break

    total_epochs = int(np.ceil(total_steps / len(train_dataloader)))
    if num_evals == 0:
        print(
            f"[WARN] Validation never ran: this run trains {total_epochs} epoch(s) "
            f"while trainer.eval_frequence={trainer_config['eval_frequence']}. "
            f"Increase dataset.TIGER.trainer.steps or lower "
            f"dataset.TIGER.trainer.eval_frequence to get eval metrics."
        )

    # Guarantee the test stage has weights: if no checkpoint was ever written
    # (e.g. evaluation never triggered), persist the final in-memory model.
    if not os.path.exists(best_state_path) and not os.path.exists(state_path):
        print(
            f"[WARN] No checkpoint was written to {output_path}; using the "
            f"final in-memory weights for testing."
        )
        model.cpu()
        torch.save(model.state_dict(), best_state_path)
        model.to(device)

    print("Testing...")

    model = TIGER(
        config=model_config,
        n_semantic_codebook=n_semantic_codebook,
        max_items_per_seq=max_items_per_seq,
        flag_use_output_embedding=method_config["flag_use_output_embedding"],
        flag_use_learnable_text_embed=method_config["flag_add_input_embedding"],
        embedding_head_dict=method_config["embedding_head_dict"],
    ).to(device)

    # Load the best checkpoint for testing. Fall back to the latest checkpoint
    # (and finally to a clear error) so a missing "best" file cannot happen
    # silently after a resumed run that never improved on the initial score.
    if os.path.exists(best_state_path):
        best_weights = torch.load(best_state_path, map_location=device)
    elif os.path.exists(state_path):
        print(
            f"[WARN] best checkpoint not found at {best_state_path}; "
            f"falling back to the latest checkpoint {state_path} for testing."
        )
        best_weights = torch.load(
            state_path, map_location=device, weights_only=False
        )["model_state_dict"]
    else:
        raise FileNotFoundError(
            f"Neither {best_state_path} nor {state_path} exists, cannot run the "
            f"test stage. Re-run training or check the configured output path."
        )

    model.load_state_dict(best_weights, strict=True)

    logs, _ = evaluate_helper(
        model,
        device,
        test_dataloader_dict,
        unseen_semantic_ids,
        all_semantic_ids,
        item2sid,
        item_embedding,
        method_config,
        keyword="test",
        RETRIEVE_KEY=RETRIEVE_KEY,
    )

    writer.log(logs)
    writer.finish()

    return
