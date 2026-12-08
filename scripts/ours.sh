# Copyright (c) Meta Platforms, Inc. and affiliates.

# liger
# for dataset_name in Beauty Toys_and_Games Sports_and_Outdoors
# do
#     python run.py \
#         dataset=amazon \
#         dataset.name=$dataset_name \
#         seed=42 \
#         device_id=0 \
#         method=setting \
#         test_method=liger \
#         experiment_id="liger_$dataset_name"
# done


# for dataset_name in steam
# do
#     python run.py \
#         dataset=steam \
#         dataset.name=$dataset_name \
#         seed=42 \
#         device_id=0 \
#         method=setting \
#         test_method=liger \
#         experiment_id="liger_$dataset_name"
# done

# python run.py \
#     dataset=amazon \
#     dataset.name=Beauty \
#     seed=42 \
#     device_id=0 \
#     method=setting \
#     test_method=liger \
#     experiment_id="liger_Beauty"

python run.py \
    dataset=amazon \
    dataset.name=Beauty \
    +dataset.embedding_suffix="_new" \
    +dataset.embedding_file_model=sentence-t5-base \
    seed=42 \
    device_id=0 \
    method=setting \
    test_method=liger \
    experiment_id="liger_Beauty_new"

# ---------------------------------------------------------------------------
# Population ("group") signals, ported from SCRec.  Off by default; the run is
# identical to plain LIGER unless you turn it on.
#
# One-time setup for every dataset you enable:
#   1. copy the 4 SCRec artefacts to
#        ID_generation/preprocessing/assets/{dataset}/
#          user_pca_embeddings_512d.npy
#          user_group_embeddings_2048x512.npy
#          codebook-user-sinkhorn.json
#          id_mapping.json
#   2. build the aligned bundle (LIGER user row -> reviewerID -> SCRec user):
#        python scripts/align_user_assets.py --dataset Beauty
#      -> ID_generation/preprocessing/processed/Beauty_user_assets/
#   3. run with `method.group_signals.enable=True`.
#
# The first run after step 1 regenerates {dataset}_id2user.json as part of the
# normal preprocessing step; if align_user_assets.py complains that the file is
# missing, run the pipeline once and re-run it.
# ---------------------------------------------------------------------------
# python run.py \
#     dataset=amazon \
#     dataset.name=Beauty \
#     +dataset.embedding_suffix="_new" \
#     +dataset.embedding_file_model=sentence-t5-base \
#     seed=42 \
#     device_id=0 \
#     method=setting \
#     method.group_signals.enable=True \
#     test_method=liger \
#     experiment_id="liger_Beauty_new_gs"

# Ablation knobs (all default true, combine freely):
#   method.group_signals.use_mlora=False          # no per-crowd MLoRA
#   method.group_signals.use_user_kv=False        # no global user K/V
#   method.group_signals.use_crowd_cluster=False  # no crowd gate / aux losses
#   method.group_signals.use_group_vec_global=False
#   method.group_signals.use_user_vec_global=False
#   method.group_signals.crowd_warmup_steps=0     # apply aux losses immediately
#   method.group_signals.asset_dir=/abs/path/to/Beauty_user_assets

# python run.py \
#     dataset=amazon \
#     dataset.name=Toys_and_Games \
#     +dataset.embedding_suffix="_new" \
#     +dataset.embedding_file_model=sentence-t5-base \
#     seed=42 \
#     device_id=0 \
#     method=setting \
#     test_method=liger \
#     experiment_id="liger_Toys_and_Games_new"

# python run.py \
#     dataset=amazon \
#     dataset.name=Sports_and_Outdoors \
#     +dataset.embedding_suffix="_new" \
#     +dataset.embedding_file_model=sentence-t5-base \
#     seed=42 \
#     device_id=0 \
#     method=setting \
#     test_method=liger \
#     experiment_id="liger_Sports_and_Outdoors_new"


# python scripts/convert_embeddings_to_liger.py \
# --dataset Toys_and_Games \
# --embeddings /root/test/gr/cache/AmazonReviews2014/Toys_and_Games/processed/embeddings.json \
# --output ./ID_generation/preprocessing/processed/Toys_and_Games_sentence-t5-base_embeddings_new.pt

# python scripts/convert_embeddings_to_liger.py \
# --dataset Sports_and_Outdoors \
# --embeddings /root/test/gr/cache/AmazonReviews2014/Sports_and_Outdoors/processed/embeddings.json \
# --output ./ID_generation/preprocessing/processed/Sports_and_Outdoors_sentence-t5-base_embeddings_new.pt
