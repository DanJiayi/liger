#!/usr/bin/env python3
"""Align SCRec population assets onto LIGER's user indexing.

LIGER (``ID_generation/preprocessing/data_process.py``) numbers users by the
insertion order of ``id_map()`` and writes them to ``{dataset}.txt``; SCRec
numbers users independently and stores its per-user artefacts keyed by
**reviewerID**.  The two index spaces are almost never identical (different
K-core order, different rating filters), so the population vectors cannot be
concatenated directly onto LIGER's user rows.

This script rebuilds the bridge:

    LIGER user index i  --(processed/{ds}_id2user.json)-->  reviewerID
    reviewerID          --(assets/{ds}/id_mapping.json)-->  SCRec user index

and then materialises the arrays LIGER's ``GroupSignalModule`` expects, in
LIGER's own row order:

    processed/{ds}_user_assets/
        user_vecs.npy       [n_liger_users, d_user]  float32   (zeros = missing)
        user_sid_tokens.npy [n_liger_users, n_sid]   int64     (flat global ids)
        user_sid_valid.npy  [n_liger_users]          bool
        group_vecs.npy      [n_group, d_user]        float32
        meta.json

Inputs (``--assets-dir``, default ``ID_generation/preprocessing/assets/{ds}``):
    user_pca_embeddings_512d.npy      [n_screc_users, d_user]
    user_group_embeddings_2048x512.npy[n_group, d_user]
    codebook-user-sinkhorn.json       {reviewerID: [c0, ..., c5]} (0-based codes)
    id_mapping.json                   {'id2user': {str(uid): reviewerID}, ...}

Prerequisites:
    ``processed/{ds}_id2user.json`` — written by the preprocessing step.  If it
    is missing, run the pipeline once (``python run.py ...``) so that
    ``preprocessing_each_dataset`` regenerates it, then re-run this script.

Usage:
    python scripts/align_user_assets.py --dataset Beauty
    python scripts/align_user_assets.py --dataset Beauty \
        --assets-dir ID_generation/preprocessing/assets/Beauty \
        --out-dir ID_generation/preprocessing/processed/Beauty_user_assets
"""

import argparse
import json
import os
import sys

import numpy as np

# SCRec default user-SID layout: 6 digits, codebook sizes [32, 64, 128, 128, 256, 256].
# Digit d is stored as a *flat* global id: code_d + sum(sizes[:d]).
DEFAULT_USER_SID_SIZES = [32, 64, 128, 128, 256, 256]


def _parse_sizes(value):
    if not value:
        return list(DEFAULT_USER_SID_SIZES)
    return [int(x) for x in value.replace(" ", "").split(",") if x]


def _load_json(path):
    with open(path, "r") as handle:
        return json.load(handle)


def _pick_first(asset_dir, candidates, required=True, what="asset"):
    """Return (npy-array, path) for the first existing candidate file."""
    for name in candidates:
        path = os.path.join(asset_dir, name)
        if os.path.exists(path):
            return np.load(path), path
    if required:
        raise FileNotFoundError(
            f"[ALIGN] Cannot find the {what} in {asset_dir}. Tried: {candidates}"
        )
    return None, None


def build_reviewer_to_screc_uid(id_mapping):
    """reviewerID -> SCRec user index (int), excluding the [PAD] row."""
    if "user2id" in id_mapping and isinstance(id_mapping["user2id"], dict):
        out = {}
        for reviewer, uid in id_mapping["user2id"].items():
            uid = int(uid)
            if uid != 0:
                out[str(reviewer)] = uid
        if out:
            return out
    if "id2user" in id_mapping and isinstance(id_mapping["id2user"], dict):
        out = {}
        for uid, reviewer in id_mapping["id2user"].items():
            uid = int(uid)
            # index 0 is the [PAD] user in SCRec's convention
            if uid == 0 or reviewer in (None, "", "[PAD]", "PAD", "<pad>"):
                continue
            out[str(reviewer)] = uid
        if out:
            return out
    raise KeyError(
        "[ALIGN] id_mapping.json has neither a usable 'user2id' nor 'id2user' map."
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Align SCRec population assets onto LIGER user indices."
    )
    parser.add_argument("--dataset", default="Beauty", help="dataset name, e.g. Beauty")
    parser.add_argument(
        "--assets-dir",
        default=None,
        help="directory holding the 4 SCRec artefacts "
        "(default: ID_generation/preprocessing/assets/{dataset})",
    )
    parser.add_argument(
        "--processed-dir",
        default=None,
        help="directory holding {dataset}_id2user.json "
        "(default: ID_generation/preprocessing/processed)",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="output directory "
        "(default: ID_generation/preprocessing/processed/{dataset}_user_assets)",
    )
    parser.add_argument(
        "--user-vec-dim", type=int, default=512, help="expected user vector width"
    )
    parser.add_argument(
        "--n-group", type=int, default=2048, help="expected number of group rows"
    )
    parser.add_argument(
        "--sid-sizes",
        default="",
        help="comma separated user SID codebook sizes "
        f"(default: {','.join(str(s) for s in DEFAULT_USER_SID_SIZES)})",
    )
    parser.add_argument(
        "--allow-low-coverage",
        action="store_true",
        help="do not fail when fewer than 50%% of LIGER users are matched",
    )
    args = parser.parse_args(argv)

    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    assets_dir = args.assets_dir or os.path.join(
        repo_root, "ID_generation", "preprocessing", "assets", args.dataset
    )
    processed_dir = args.processed_dir or os.path.join(
        repo_root, "ID_generation", "preprocessing", "processed"
    )
    out_dir = args.out_dir or os.path.join(
        processed_dir, f"{args.dataset}_user_assets"
    )

    sid_sizes = _parse_sizes(args.sid_sizes)
    n_sid = len(sid_sizes)
    sid_offsets = [0]
    for size in sid_sizes:
        sid_offsets.append(sid_offsets[-1] + size)

    print(f"[ALIGN] dataset      = {args.dataset}")
    print(f"[ALIGN] assets dir   = {assets_dir}")
    print(f"[ALIGN] processed dir= {processed_dir}")
    print(f"[ALIGN] out dir      = {out_dir}")

    # ---------------------------------------------------------------- inputs
    id2user_path = os.path.join(processed_dir, f"{args.dataset}_id2user.json")
    if not os.path.exists(id2user_path):
        raise FileNotFoundError(
            f"[ALIGN] Missing {id2user_path}.\n"
            f"        LIGER only started exporting this map recently; run the\n"
            f"        pipeline once (e.g. `python run.py ...`) to regenerate it,\n"
            f"        then re-run this script."
        )
    liger_id2user = _load_json(id2user_path)
    # LIGER user index (1-based) -> reviewerID
    liger_uid_to_reviewer = {int(uid): str(rev) for uid, rev in liger_id2user.items()}
    n_liger_users = max(liger_uid_to_reviewer) if liger_uid_to_reviewer else 0
    print(f"[ALIGN] LIGER users  = {n_liger_users} (from {id2user_path})")

    user_pca, pca_path = _pick_first(
        assets_dir,
        [f"user_pca_embeddings_{args.user_vec_dim}d.npy"]
        + _glob_user_pca(assets_dir, args.user_vec_dim),
        what="user PCA embedding matrix",
    )
    group_vecs, group_path = _pick_first(
        assets_dir,
        [f"user_group_embeddings_{args.n_group}x{args.user_vec_dim}.npy"]
        + _glob_group(assets_dir, args.n_group),
        what="group embedding matrix",
    )
    codebook_path = os.path.join(assets_dir, "codebook-user-sinkhorn.json")
    if not os.path.exists(codebook_path):
        raise FileNotFoundError(f"[ALIGN] Missing {codebook_path}")
    mapping_path = os.path.join(assets_dir, "id_mapping.json")
    if not os.path.exists(mapping_path):
        raise FileNotFoundError(f"[ALIGN] Missing {mapping_path}")

    user_codes = _load_json(codebook_path)
    id_mapping = _load_json(mapping_path)

    print(f"[ALIGN] user vectors  = {user_pca.shape} ({os.path.basename(pca_path)})")
    print(f"[ALIGN] group vectors = {group_vecs.shape} ({os.path.basename(group_path)})")
    print(f"[ALIGN] user SIDs     = {len(user_codes)} reviewerIDs")

    if user_pca.ndim != 2:
        raise ValueError(f"[ALIGN] user vector matrix must be 2-D, got {user_pca.shape}")
    d_user = int(user_pca.shape[1])
    if d_user != args.user_vec_dim:
        print(
            f"[ALIGN] WARNING: user vectors are {d_user}-d but "
            f"--user-vec-dim={args.user_vec_dim}; using {d_user}-d."
        )
        args.user_vec_dim = d_user
    if group_vecs.ndim != 2 or group_vecs.shape[1] != d_user:
        raise ValueError(
            f"[ALIGN] group matrix {group_vecs.shape} is incompatible with "
            f"user vectors of width {d_user}."
        )
    if group_vecs.shape[0] != args.n_group:
        print(
            f"[ALIGN] WARNING: group matrix has {group_vecs.shape[0]} rows, "
            f"expected {args.n_group}."
        )
        args.n_group = int(group_vecs.shape[0])

    reviewer_to_screc = build_reviewer_to_screc_uid(id_mapping)
    print(f"[ALIGN] SCRec users   = {len(reviewer_to_screc)} reviewerIDs in id_mapping")

    # --------------------------------------------------------------- alignment
    user_vecs = np.zeros((n_liger_users, d_user), dtype=np.float32)
    user_sid = np.zeros((n_liger_users, n_sid), dtype=np.int64)
    user_sid_valid = np.zeros((n_liger_users,), dtype=bool)

    n_match_user = 0
    n_match_sid = 0
    n_ofs_dim = 0
    missing_user = []
    missing_sid = []

    for liger_uid, reviewer in liger_uid_to_reviewer.items():
        row = liger_uid - 1
        if row < 0 or row >= n_liger_users:
            continue
        screc_uid = reviewer_to_screc.get(reviewer)
        if screc_uid is None:
            missing_user.append(reviewer)
            continue
        if 0 <= screc_uid < user_pca.shape[0]:
            vec = user_pca[screc_uid]
            if vec.shape[0] == d_user:
                user_vecs[row] = vec.astype(np.float32)
                n_match_user += 1
            else:
                n_ofs_dim += 1
        else:
            missing_user.append(reviewer)

        codes = user_codes.get(reviewer)
        if codes is None:
            missing_sid.append(reviewer)
            continue
        if len(codes) != n_sid:
            missing_sid.append(reviewer)
            continue
        flat = []
        bad = False
        for digit, code in enumerate(codes):
            code = int(code)
            if code < 0 or code >= sid_sizes[digit]:
                bad = True
                break
            flat.append(code + sid_offsets[digit])
        if bad:
            missing_sid.append(reviewer)
            continue
        user_sid[row] = np.asarray(flat, dtype=np.int64)
        user_sid_valid[row] = True
        n_match_sid += 1

    cov_user = n_match_user / max(n_liger_users, 1)
    cov_sid = n_match_sid / max(n_liger_users, 1)
    print(
        f"[ALIGN] user vectors : {n_match_user}/{n_liger_users} "
        f"({cov_user:.1%}) matched"
    )
    print(
        f"[ALIGN] user SIDs    : {n_match_sid}/{n_liger_users} "
        f"({cov_sid:.1%}) matched"
    )
    if missing_user:
        print(
            f"[ALIGN] {len(missing_user)} users have no SCRec vector "
            f"(e.g. {missing_user[:3]}); they stay zero / invalid and are masked."
        )
    if missing_sid:
        print(
            f"[ALIGN] {len(missing_sid)} users have no valid user SID "
            f"(e.g. {missing_sid[:3]})."
        )
    if n_ofs_dim:
        print(f"[ALIGN] {n_ofs_dim} users had a row of unexpected width; skipped.")

    if cov_user < 0.5 and not args.allow_low_coverage:
        raise SystemExit(
            f"[ALIGN] Only {cov_user:.1%} of LIGER users could be matched to a "
            f"SCRec user vector. This almost always means the two pipelines used "
            f"different raw data or K-core settings. Refusing to emit assets that "
            f"would silently degrade to the identity model; investigate first, or "
            f"re-run with --allow-low-coverage."
        )

    # ------------------------------------------------------------------ output
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "user_vecs.npy"), user_vecs)
    np.save(os.path.join(out_dir, "user_sid_tokens.npy"), user_sid)
    np.save(os.path.join(out_dir, "user_sid_valid.npy"), user_sid_valid)
    np.save(os.path.join(out_dir, "group_vecs.npy"), group_vecs.astype(np.float32))
    meta = {
        "dataset": args.dataset,
        "n_liger_users": int(n_liger_users),
        "n_screc_users": int(user_pca.shape[0]),
        "d_user": int(d_user),
        "n_group": int(args.n_group),
        "n_sid": int(n_sid),
        "sid_sizes": sid_sizes,
        "sid_offsets": sid_offsets,
        "matched_user_vecs": int(n_match_user),
        "matched_user_sids": int(n_match_sid),
        "coverage_user_vecs": float(cov_user),
        "coverage_user_sids": float(cov_sid),
        "source_user_vecs": os.path.basename(pca_path),
        "source_group_vecs": os.path.basename(group_path),
        "source_codebook": os.path.basename(codebook_path),
        "source_id_mapping": os.path.basename(mapping_path),
    }
    with open(os.path.join(out_dir, "meta.json"), "w") as handle:
        json.dump(meta, handle, indent=2)

    print(f"[ALIGN] wrote 5 files to {out_dir}")
    print(
        f"[ALIGN] point method.group_signals.asset_dir at this directory "
        f"(or leave it empty: the default is "
        f"ID_generation/preprocessing/processed/{{dataset}}_user_assets)."
    )
    return 0


def _glob_user_pca(asset_dir, preferred_dim):
    if not os.path.isdir(asset_dir):
        return []
    names = sorted(
        n
        for n in os.listdir(asset_dir)
        if n.startswith("user_pca_embeddings_") and n.endswith(".npy")
    )
    preferred = f"user_pca_embeddings_{preferred_dim}d.npy"
    return [n for n in names if n != preferred]


def _glob_group(asset_dir, n_group):
    if not os.path.isdir(asset_dir):
        return []
    names = sorted(
        n
        for n in os.listdir(asset_dir)
        if n.startswith(f"user_group_embeddings_{n_group}x") and n.endswith(".npy")
    )
    return [n for n in names]


if __name__ == "__main__":
    sys.exit(main())
