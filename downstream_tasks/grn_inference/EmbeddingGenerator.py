#!/usr/bin/env python
# coding: utf-8
"""
EmbeddingGenerator.py（方案 B：直接读取 get_embedding.py 生成的 HDF5）

旧版逻辑是：
    HuggingFace Dataset -> 逐细胞 GeneCompass forward -> 按位置平均 -> 余弦 top 500000 pairs

现在改为：
    HDF5（/embeddings, /token_ids, /offsets, /groups）
    -> 按 token id 聚合，得到每个基因在指定 group 内的平均 embedding
    -> 余弦相似度矩阵
    -> 保留全局 top N pairs（默认 500000）
    -> 返回 gene_names, binary top-pair matrix, final_emb

注意：
    - 这里不再加载 GeneCompass 模型，也不需要 checkpoint；
      checkpoint_path / prior_embedding_path 参数只是为了兼容旧调用，实际不使用。
    - 返回的基因名是 mouse gene symbol，和 h5ad / DeepSEM 的 var_names 对齐。
    - 默认使用 prior_knowledge/human_mouse_tokens.pickle 和
      scdata/Gene_id_name_dict1_mouse.pickle 做 token id <-> symbol 映射。
"""

import pickle
from pathlib import Path as PathLib

import h5py
import numpy as np
from tqdm import tqdm


# 文件位置：GeneCompass-main/downstream_tasks/grn_inference/EmbeddingGenerator.py
REPO_ROOT = PathLib(__file__).resolve().parents[2]
DEFAULT_TOKEN_DICT = REPO_ROOT / "prior_knowledge" / "human_mouse_tokens.pickle"
DEFAULT_NAME_DICT = REPO_ROOT / "scdata" / "Gene_id_name_dict1_mouse.pickle"


def _load_token_and_symbol_maps(token_dict_path=None, name_dict_path=None):
    token_dict_path = PathLib(token_dict_path) if token_dict_path else DEFAULT_TOKEN_DICT
    name_dict_path = PathLib(name_dict_path) if name_dict_path else DEFAULT_NAME_DICT

    with open(token_dict_path, "rb") as f:
        token_dict = pickle.load(f)          # Ensembl ID -> token id
    with open(name_dict_path, "rb") as f:
        name2id = pickle.load(f)             # gene symbol -> Ensembl ID

    id2token = {int(v): k for k, v in token_dict.items()}
    id2symbol = {v: k for k, v in name2id.items()}
    return id2token, id2symbol


def get_h5_gene_map(h5_path, token_dict_path=None, name_dict_path=None):
    """
    从 HDF5 的 token_ids 推出该文件里实际存在的基因：
        token_id -> mouse gene symbol
        mouse gene symbol -> token_id
    """
    id2token, id2symbol = _load_token_and_symbol_maps(
        token_dict_path, name_dict_path
    )

    with h5py.File(str(h5_path), "r") as f:
        if "token_ids" not in f:
            raise KeyError("HDF5 缺少 token_ids: %s" % h5_path)
        token_ids = np.unique(f["token_ids"][:])

    token_to_symbol = {}
    symbol_to_token = {}

    for tid in token_ids:
        tid = int(tid)
        ensembl = id2token.get(tid)
        if ensembl is None:
            continue
        symbol = id2symbol.get(ensembl)
        if symbol is None:
            continue
        token_to_symbol[tid] = symbol
        if symbol not in symbol_to_token:
            symbol_to_token[symbol] = tid

    return token_to_symbol, symbol_to_token


def get_genecompass_h5_embedding(
    h5_path,
    group=None,
    genes=None,
    top_pairs=500000,
    cosine_threshold=None,
    get_emb=False,
    emb_file_path=None,
    token_dict_path=None,
    name_dict_path=None,
    batch_cells=64,
):
    """
    方案 B 核心函数。

    参数
    ----
    h5_path : str or Path
        get_embedding.py 生成的 HDF5，例如 mywork/embeddings/Colon.h5
    group : str or None
        只使用 HDF5 /groups == group 的细胞；None 表示所有细胞
    genes : list[str] or None
        要计算的 gene symbol 列表（例如 TF + HVG）；None 表示 H5 中所有基因
    top_pairs : int
        余弦相似度全局 top pairs 数量，默认 500000（和作者代码一致）
    cosine_threshold : float or None
        如果设置（例如 0.4），则改用余弦相似度阈值建边：
            result = (sim >= cosine_threshold)
        此时忽略 top_pairs。
    get_emb : bool
        是否保存 final_emb 到 emb_file_path
    emb_file_path : str or None
        保存 final_emb 的 .npy 路径

    返回
    ----
    gene_names : list[str]
        参与计算的基因 symbol
    result : np.ndarray [n_genes, n_genes]
        0/1 的 GeneCompass top-pair 边先验矩阵
    final_emb : np.ndarray [n_genes, 768]
        每个基因在指定 group 内的平均 embedding
    """
    h5_path = PathLib(h5_path)
    if h5_path.suffix.lower() not in (".h5", ".hdf5"):
        raise ValueError(
            "方案 B 需要 HDF5 文件（.h5/.hdf5），当前得到: %s" % h5_path
        )

    token_to_symbol, symbol_to_token = get_h5_gene_map(
        h5_path, token_dict_path, name_dict_path
    )

    if genes is None:
        selected_symbols = sorted(symbol_to_token.keys())
    else:
        selected_symbols = []
        seen = set()
        for g in genes:
            g = str(g)
            if g in seen:
                continue
            if g not in symbol_to_token:
                continue
            seen.add(g)
            selected_symbols.append(g)

    if not selected_symbols:
        raise ValueError("没有基因能同时出现在输入 genes 和 HDF5 中")

    with h5py.File(str(h5_path), "r") as f:
        for key in ["embeddings", "token_ids", "offsets", "groups"]:
            if key not in f:
                raise KeyError("HDF5 缺少 dataset: %s" % key)

        offsets = f["offsets"][:]
        token_ids = f["token_ids"][:]
        group_labels = f["groups"].asstr()[:]

        n_cells = len(offsets) - 1
        if len(group_labels) != n_cells:
            raise ValueError("groups 长度和 offsets 不一致")

        if group is None:
            cell_mask = np.ones(n_cells, dtype=bool)
        else:
            cell_mask = group_labels == group
            if not np.any(cell_mask):
                raise ValueError(
                    "HDF5 中找不到 group=%s；可选: %s"
                    % (group, sorted(set(group_labels.tolist())))
                )

        lengths = np.diff(offsets).astype(np.int64)
        if int(lengths.sum()) != len(token_ids):
            raise ValueError("offsets 和 token_ids 长度不一致")

        if batch_cells <= 0:
            batch_cells = 64

        hidden_size = int(f["embeddings"].shape[1])
        selected_token_ids = [int(symbol_to_token[s]) for s in selected_symbols]
        n_selected = len(selected_symbols)

        # token id -> selected gene 下标；-1 表示不是我们要的基因
        max_token_id = max(int(token_ids.max()), max(selected_token_ids))
        lookup = np.full(max_token_id + 1, -1, dtype=np.int64)
        for i, tid in enumerate(selected_token_ids):
            lookup[tid] = i

        sums = np.zeros((n_selected, hidden_size), dtype=np.float32)
        counts = np.zeros(n_selected, dtype=np.int64)

        # 按细胞顺序流式读 HDF5：只顺序读一遍 /embeddings，避免逐基因随机读
        starts_iter = range(0, n_cells, batch_cells)
        for start in tqdm(starts_iter, desc="GeneCompass H5 stream"):
            end = min(start + batch_cells, n_cells)
            if group is not None and not np.any(cell_mask[start:end]):
                continue

            p0 = int(offsets[start])
            p1 = int(offsets[end])
            block_ids = token_ids[p0:p1]
            block_emb = f["embeddings"][p0:p1]  # float16，尽量省内存

            for i in range(start, end):
                if not cell_mask[i]:
                    continue

                a = int(offsets[i]) - p0
                b = int(offsets[i + 1]) - p0
                ids = block_ids[a:b]
                idxs = lookup[ids]
                valid = idxs >= 0
                if not np.any(valid):
                    continue

                emb = block_emb[a:b][valid].astype(np.float32, copy=False)
                np.add.at(sums, idxs[valid], emb)
                np.add.at(counts, idxs[valid], 1)

        keep_idx = np.flatnonzero(counts > 0)
        if len(keep_idx) == 0:
            raise ValueError(
                "group=%s 中没有基因有可用 embedding" % group
            )

        gene_names = [selected_symbols[i] for i in keep_idx]
        final_emb = (
            sums[keep_idx] / counts[keep_idx, None].astype(np.float32)
        ).astype(np.float32)

    # 基因间余弦相似度
    norms = np.linalg.norm(final_emb, axis=1, keepdims=True)
    X = final_emb / np.maximum(norms, 1e-8)
    sim = X @ X.T
    np.fill_diagonal(sim, 1.0)

    n = len(gene_names)
    total = n * n
    k = min(int(top_pairs), total)

    if cosine_threshold is not None:
        # 论文阈值方式：余弦相似度 >= threshold 的边保留
        result = (sim >= float(cosine_threshold)).astype(np.float32)
        rule_desc = "cosine_threshold=%.4f" % float(cosine_threshold)
    elif k <= 0:
        result = np.zeros((n, n), dtype=np.float32)
        rule_desc = "top_pairs=%d" % k
    elif k >= total:
        result = np.ones((n, n), dtype=np.float32)
        rule_desc = "top_pairs=%d (>= all pairs)" % k
    else:
        flat = sim.ravel()
        # 第 k 大的值：升序 partition 后位于 total-k 的位置
        threshold = np.partition(flat, total - k)[total - k]
        result = (sim >= threshold).astype(np.float32)
        rule_desc = "top_pairs=%d" % k

    if get_emb and emb_file_path:
        np.save(str(emb_file_path), final_emb, allow_pickle=True)

    print(
        "GeneCompass H5 embedding: group=%s, genes=%d, %s, "
        "binary_edges=%d"
        % (group, n, rule_desc, int(result.sum()))
    )

    return gene_names, result, final_emb


def get_GeneCompass_cls_new_embedding(
    Path,
    dataset_path,
    checkpoint_path=None,
    get_emb=False,
    emb_file_path=None,
    prior_embedding_path=None,
    group=None,
    genes=None,
    top_pairs=500000,
    cosine_threshold=None,
    token_dict_path=None,
    name_dict_path=None,
):
    """
    兼容 DeepSEM 原代码的入口。

    DeepSEM 原来调用：
        get_GeneCompass_cls_new_embedding(Path, dataset_path, checkpoint_path,
                                          get_emb, emb_file_path, prior_embedding_path)

    现在 dataset_path 传 HDF5 路径（方案 B）。
    checkpoint_path / prior_embedding_path 不再使用，仅保留参数兼容。
    """
    return get_genecompass_h5_embedding(
        h5_path=dataset_path,
        group=group,
        genes=genes,
        top_pairs=top_pairs,
        cosine_threshold=cosine_threshold,
        get_emb=get_emb,
        emb_file_path=emb_file_path,
        token_dict_path=token_dict_path,
        name_dict_path=name_dict_path,
    )
