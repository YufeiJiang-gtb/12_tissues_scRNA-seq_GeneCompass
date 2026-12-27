#!/usr/bin/env python
# coding: utf-8
"""
基因网络拓扑属性组间比较脚本。

目标：
    对每个组织，分别构建 Young / Aged / sEV 三个网络，
    计算每个基因的：
        - 度中心性（degree）
        - 介数中心性（betweenness）
        - 所在模块（module）
        - 加权度/强度（strength）
    然后比较组间变化，并计算 sEV 是否把 Aged 的拓扑属性“拉回” Young。

网络来源有三种：
    1. --network_source embedding
       直接用 GeneCompass 的 gene mean embedding 计算余弦相似度，
       默认按作者思路保留全局 top N 对（默认 500000 对）作为边。

    2. --network_source deepsem
       读取已经跑好的 DeepSEM 边文件：
           <deepsem_dir>/<tissue>_<group>.tsv
       文件至少包含：
           Gene1   Gene2   EdgeWeight
       其中 Gene1 通常是 TF，Gene2 是 target；脚本会构建有向网络。

    3. --network_source both（默认）
       按作者的 GeneCompass + DeepSEM 思路：
           - GeneCompass：取余弦相似度全局 top N 对（默认 500000），
             作为“边是否存在”的先验；
           - DeepSEM：提供有向边和 EdgeWeight；
           - 只保留同时出现在 GeneCompass top pairs 和 DeepSEM 边表中的边；
           - 边权默认使用 DeepSEM 的 EdgeWeight。
       如果 both 但没有 --deepsem_dir，会自动退回 embedding-only 网络。

    top N 对的取法：
        --edge_mode top_pairs     全局 top N 对（默认，对应作者代码）
        --edge_top_pairs 500000   默认 500000
        --edge_pair_mode full     在完整相似度矩阵上取 top N（更接近作者）
        --edge_pair_mode upper    只在上三角取，避免对称重复

输入：
    scdata/output/embeddings/*.h5
    HDF5 需要包含：
        /embeddings, /token_ids, /offsets
        /groups, /abbreviations

输出（默认 scdata/output/network_topology/）：
    gene_topology_long.csv
    gene_topology_wide.csv
    network_summary.csv
    module_summary.csv
    module_preservation.csv
    manifest.json

用法：
    # 作者思路：GeneCompass top pairs 决定边存在，DeepSEM 提供边权
    python network_topology_diff.py \
      --young Young --aged Aged --sev sEV \
      --network_source both \
      --deepsem_dir path/to/deepsem_edges \
      --edge_mode top_pairs \
      --edge_top_pairs 500000

    # 只用 GeneCompass embedding 相似性网络（也是 top-pair 方式）
    python network_topology_diff.py \
      --young Young --aged Aged --sev sEV \
      --network_source embedding \
      --edge_mode top_pairs \
      --edge_top_pairs 500000

    # 只用 DeepSEM 边
    python network_topology_diff.py \
      --network_source deepsem \
      --deepsem_dir path/to/deepsem_edges

    # 在作者思路基础上，再用余弦阈值/余弦权重加强过滤
    python network_topology_diff.py \
      --network_source both \
      --deepsem_dir path/to/deepsem_edges \
      --deepsem_min_cosine 0.2 \
      --deepsem_weight_mode product

注意：
    - 本脚本不会自动训练 DeepSEM，只读取 DeepSEM 输出；
    - 每个组织每个组目前通常只有一个样本，结果应作为候选排序；
    - 三个网络必须使用同一套基因、相同或接近的边密度，否则拓扑差异会受网络规模影响；
    - DeepSEM 边权保留正负号：strength/in_strength/out_strength 为带符号加权度；
      介数中心性和模块检测使用 |weight|；
    - 组间模块不直接比较 module 数字，而是先匹配最相似模块；
    - 多指标 rescue/change score 先在各 tissue×celltype 内对每个指标做 z-score 再取 max。
"""

import argparse
import json
import pickle
import sys
import time
from collections import defaultdict
from pathlib import Path

import h5py
import networkx as nx
import numpy as np
import pandas as pd
from networkx.algorithms.community import louvain_communities, modularity
from sklearn.metrics import adjusted_rand_score
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_H5_DIR = REPO_ROOT / "mywork" / "embeddings"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "mywork" / "deepsem" / "network_topology"
DEFAULT_TOKEN_DICT = REPO_ROOT / "prior_knowledge" / "human_mouse_tokens.pickle"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare gene network topology between Young/Aged/sEV"
    )
    parser.add_argument("--h5_dir", default=str(DEFAULT_H5_DIR))
    parser.add_argument("--output_dir", default=str(DEFAULT_OUTPUT_DIR))
    parser.add_argument("--token_dict", default=str(DEFAULT_TOKEN_DICT))
    parser.add_argument(
        "--name_dict",
        default=str(REPO_ROOT / "scdata" / "Gene_id_name_dict1_mouse.pickle"),
        help="gene symbol -> Ensembl ID 的字典（小鼠）",
    )
    parser.add_argument(
        "--node_list",
        default=None,
        help=(
            "可选：额外加入的节点列表（每行一个 gene symbol 或 Ensembl ID）；"
            "DeepSEM 零权边被去掉后，可用它保留所有 target/TF 节点"
        ),
    )
    parser.add_argument(
        "--names",
        default=None,
        help="只处理指定组织，逗号分隔，例如 Colon,Fat；默认全部 .h5",
    )
    parser.add_argument("--young", default="Young")
    parser.add_argument("--aged", default="Aged")
    parser.add_argument("--sev", default="sEV")

    parser.add_argument(
        "--celltype_field",
        default="abbreviations",
        choices=["abbreviations", "clusters"],
    )
    parser.add_argument(
        "--celltype",
        default=None,
        help="只分析某个细胞类型；默认 None 表示所有细胞",
    )
    parser.add_argument(
        "--min_cells",
        type=int,
        default=20,
        help="每个基因在每组至少检测到多少细胞；默认 20",
    )
    parser.add_argument(
        "--normalize_cells",
        action="store_true",
        help="先对每个细胞的 embedding 做 L2 归一化，再求 gene mean",
    )

    parser.add_argument(
        "--network_source",
        default="both",
        choices=["embedding", "deepsem", "both"],
        help=(
            "网络来源：embedding=只用 GeneCompass 相似性；"
            "deepsem=只用 DeepSEM 边；both=作者思路，"
            "GeneCompass top pairs 决定边是否存在，DeepSEM 提供边权。"
            "如果 both 但没有 --deepsem_dir，会自动退回 embedding。"
        ),
    )
    parser.add_argument(
        "--edge_mode",
        default="top_pairs",
        choices=["top_pairs", "topk", "quantile"],
        help=(
            "GeneCompass 相似性建边方式：top_pairs=全局保留 top N 对"
            "（默认，对应作者 top 500000 的做法）；"
            "topk=每个节点 top-k；quantile=全局 top 比例"
        ),
    )
    parser.add_argument(
        "--edge_top_pairs",
        type=int,
        default=500000,
        help="top_pairs 模式保留的基因对数量，默认 500000（和作者代码一致）",
    )
    parser.add_argument(
        "--edge_pair_mode",
        default="full",
        choices=["full", "upper"],
        help=(
            "top_pairs 模式在全矩阵还是上三角取 top pairs；"
            "full 更接近作者代码，upper 避免对称重复"
        ),
    )
    parser.add_argument("--edge_topk", type=int, default=10)
    parser.add_argument(
        "--edge_quantile",
        type=float,
        default=0.01,
        help="quantile 模式下保留相似度最高的比例，例如 0.01=top 1%",
    )
    parser.add_argument(
        "--min_edge_weight",
        type=float,
        default=0.0,
        help=(
            "保留边的最小 |weight|；embedding 网络默认只保留正余弦，"
            "DeepSEM 网络保留正负号但按绝对值过滤"
        ),
    )

    parser.add_argument(
        "--deepsem_dir",
        default=None,
        help="DeepSEM 边文件目录；文件名为 <tissue>_<group>.tsv",
    )
    parser.add_argument(
        "--deepsem_pattern",
        default="{tissue}_{group}.tsv",
        help="DeepSEM 文件名模板，默认 {tissue}_{group}.tsv",
    )
    parser.add_argument(
        "--deepsem_sep",
        default="\t",
        help="DeepSEM 文件分隔符，默认 tab；CSV 用 ','",
    )
    parser.add_argument(
        "--deepsem_topk",
        type=int,
        default=10,
        help="每个 source gene 保留 top-k 条出边；<=0 表示不截断",
    )
    parser.add_argument(
        "--deepsem_min_cosine",
        type=float,
        default=-1.0,
        help="both 模式中保留的 GeneCompass 余弦下限；-1 表示不过滤",
    )
    parser.add_argument(
        "--deepsem_weight_mode",
        default="deepsem",
        choices=["deepsem", "cosine", "product"],
        help="both 模式中边权使用 DeepSEM 权重 / 余弦 / 两者乘积",
    )

    parser.add_argument("--module_resolution", type=float, default=1.0)
    parser.add_argument(
        "--module_match_metric",
        default="jaccard",
        choices=["jaccard", "overlap"],
        help="组间模块相似度：jaccard 或 overlap coefficient",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--gene_list",
        default=None,
        help="只分析文件中的基因；每行一个 gene symbol 或 token id",
    )
    parser.add_argument(
        "--max_genes",
        type=int,
        default=None,
        help="只分析检测位置最多的前 N 个基因；用于快速测试",
    )
    parser.add_argument(
        "--in_memory",
        action="store_true",
        help="把 /embeddings 读进内存；更快但占 RAM",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已有输出文件",
    )
    return parser.parse_args()


def load_token_dict(path):
    with open(path, "rb") as f:
        token_dict = pickle.load(f)
    id2token = {int(v): k for k, v in token_dict.items()}
    return token_dict, id2token


def discover_h5(h5_dir, names=None):
    if not h5_dir.exists():
        raise FileNotFoundError("h5_dir 不存在: %s" % h5_dir)

    if names:
        wanted = [x.strip() for x in names.split(",") if x.strip()]
        result = []
        for name in wanted:
            if name.endswith(".h5"):
                name = name[:-3]
            path = h5_dir / (name + ".h5")
            if not path.exists():
                raise FileNotFoundError("HDF5 不存在: %s" % path)
            result.append((name, path))
        return result

    return [(path.stem, path) for path in sorted(h5_dir.glob("*.h5"))]


def load_gene_list(path, token_dict):
    allowed = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            x = line.strip()
            if not x or x.startswith("#"):
                continue
            if x in token_dict:
                allowed.add(int(token_dict[x]))
            else:
                try:
                    allowed.add(int(x))
                except ValueError:
                    continue
    return allowed


def build_gene_index(token_ids, offsets):
    n_cells = len(offsets) - 1
    lengths = np.diff(offsets).astype(np.int64)
    if int(lengths.sum()) != len(token_ids):
        raise ValueError("offsets 和 token_ids 长度不一致")

    cell_of_pos = np.repeat(np.arange(n_cells, dtype=np.int32), lengths)
    order = np.argsort(token_ids, kind="stable")
    sorted_tokens = token_ids[order]
    unique_tokens, starts = np.unique(sorted_tokens, return_index=True)
    ends = np.r_[starts[1:], len(sorted_tokens)]

    return unique_tokens, starts, ends, order, cell_of_pos


def load_gene_means(
    h5_path,
    groups,
    min_cells,
    celltype_field="abbreviations",
    celltype=None,
    in_memory=False,
    allowed_tokens=None,
    max_genes=None,
    normalize_cells=False,
):
    """返回 means[group][token_id] = mean embedding; counts[group][token_id]。"""
    means = {g: {} for g in groups}
    counts = {g: {} for g in groups}

    with h5py.File(str(h5_path), "r") as f:
        required = ["embeddings", "token_ids", "offsets", "groups"]
        if celltype is not None:
            required.append(celltype_field)
        for key in required:
            if key not in f:
                raise KeyError("HDF5 缺少 dataset: %s" % key)

        offsets = f["offsets"][:]
        token_ids = f["token_ids"][:]
        group_labels = f["groups"].asstr()[:]
        if celltype is not None:
            celltypes = f[celltype_field].asstr()[:]
        else:
            celltypes = None

        n_cells = len(offsets) - 1
        unique_tokens, starts, ends, order, cell_of_pos = build_gene_index(
            token_ids, offsets
        )

        gene_indices = np.arange(len(unique_tokens))
        if allowed_tokens is not None:
            mask = np.isin(
                unique_tokens, np.fromiter(allowed_tokens, dtype=np.int64)
            )
            gene_indices = gene_indices[mask]

        if max_genes is not None and len(gene_indices) > max_genes:
            detection = ends[gene_indices] - starts[gene_indices]
            gene_indices = gene_indices[np.argsort(-detection)[:max_genes]]

        print("genes to process :", len(gene_indices))
        if celltype is not None:
            print("celltype filter  :", celltype)

        emb_all = None
        if in_memory:
            print("loading /embeddings into RAM ...")
            emb_all = f["embeddings"][:]

        for g in tqdm(gene_indices, desc="gene means"):
            token = int(unique_tokens[g])
            positions = order[starts[g]:ends[g]]
            cells = cell_of_pos[positions]

            if celltypes is not None:
                keep = celltypes[cells] == celltype
                if not np.any(keep):
                    continue
                positions = positions[keep]
                cells = cells[keep]

            if len(cells) == 0:
                continue

            if emb_all is not None:
                emb = emb_all[positions]
            else:
                emb = f["embeddings"][positions]
            emb = emb.astype(np.float32, copy=False)

            if normalize_cells:
                norm = np.linalg.norm(emb, axis=1, keepdims=True)
                emb = emb / np.maximum(norm, 1e-8)

            cell_groups = group_labels[cells]

            for group in groups:
                m = cell_groups == group
                n = int(m.sum())
                if n >= min_cells:
                    means[group][token] = emb[m].mean(axis=0)
                    counts[group][token] = n

        # 简单统计
        for group in groups:
            print("  %s: %d genes pass min_cells" % (group, len(means[group])))

    return means, counts


def build_embedding_graphs(
    means,
    genes,
    groups,
    edge_mode,
    edge_top_pairs,
    edge_pair_mode,
    edge_topk,
    edge_quantile,
    min_edge_weight,
    id2token,
):
    """
    每个组构建 GeneCompass embedding 余弦相似度网络。

    返回：
        graphs    : group -> nx.Graph
        pair_sets : group -> set((gene1, gene2))，包含双向 pair
        names     : gene names
    """
    names = [id2token.get(int(t), str(t)) for t in genes]
    graphs = {}
    pair_sets = {}

    for group in groups:
        X = np.stack([means[group][t] for t in genes]).astype(np.float32)
        norm = np.linalg.norm(X, axis=1, keepdims=True)
        X = X / np.maximum(norm, 1e-8)

        sim = X @ X.T
        np.fill_diagonal(sim, -np.inf)

        G = nx.Graph()
        G.add_nodes_from(names)
        pairs = set()
        n = len(names)

        if edge_mode == "top_pairs":
            # 对应作者代码：对相似度矩阵取全局 top N 对
            if edge_pair_mode == "upper":
                iu = np.triu_indices(n, 1)
                vals = sim[iu]
                k = min(max(edge_top_pairs, 0), len(vals))
                if k > 0:
                    idx = np.argpartition(-vals, k - 1)[:k]
                    for a, b in zip(iu[0][idx], iu[1][idx]):
                        w = float(sim[a, b])
                        if np.isfinite(w) and w >= min_edge_weight:
                            pairs.add((names[a], names[b]))
                            pairs.add((names[b], names[a]))
                            G.add_edge(names[a], names[b], weight=w)
            else:
                flat = sim.ravel()
                k = min(max(edge_top_pairs, 0), flat.size)
                if k > 0:
                    idx = np.argpartition(-flat, k - 1)[:k]
                    rows, cols = np.unravel_index(idx, sim.shape)
                    for a, b in zip(rows, cols):
                        if a == b:
                            continue
                        w = float(sim[a, b])
                        if np.isfinite(w) and w >= min_edge_weight:
                            pairs.add((names[a], names[b]))
                            pairs.add((names[b], names[a]))
                            G.add_edge(names[a], names[b], weight=w)

        elif edge_mode == "topk":
            k = min(max(edge_topk, 0), max(n - 1, 0))
            for i in range(n):
                if k <= 0:
                    break
                if n - 1 <= k:
                    idx = np.arange(n)
                else:
                    idx = np.argpartition(-sim[i], k)[:k]
                for j in idx:
                    if i == j:
                        continue
                    w = float(sim[i, j])
                    if np.isfinite(w) and w >= min_edge_weight:
                        pairs.add((names[i], names[j]))
                        pairs.add((names[j], names[i]))
                        G.add_edge(names[i], names[j], weight=w)

        else:
            vals = sim[np.triu_indices(n, 1)]
            vals = vals[np.isfinite(vals)]
            if len(vals) > 0 and n > 1:
                q = min(max(edge_quantile, 0.0), 1.0)
                threshold = float(np.quantile(vals, 1.0 - q))
                threshold = max(threshold, min_edge_weight)
                rows, cols = np.where(np.triu(sim >= threshold, 1))
                for i, j in zip(rows, cols):
                    w = float(sim[i, j])
                    if np.isfinite(w):
                        pairs.add((names[i], names[j]))
                        pairs.add((names[j], names[i]))
                        G.add_edge(names[i], names[j], weight=w)

        graphs[group] = G
        pair_sets[group] = pairs
        print("  %s embedding network: nodes=%d edges=%d pairs=%d" % (
            group, G.number_of_nodes(), G.number_of_edges(), len(pairs)))

    return graphs, pair_sets, names


def read_deepsem_edges(path, sep):
    df = pd.read_csv(path, sep=sep)
    colmap = {}
    for c in df.columns:
        lc = str(c).strip().lower()
        if lc in ("gene1", "tf", "source"):
            colmap["Gene1"] = c
        elif lc in ("gene2", "target", "destination"):
            colmap["Gene2"] = c
        elif lc in ("edgeweight", "weight", "edge_weight"):
            colmap["EdgeWeight"] = c
    missing = {"Gene1", "Gene2", "EdgeWeight"} - set(colmap)
    if missing:
        raise ValueError(
            "DeepSEM 文件 %s 缺少列: %s；实际列: %s" % (
                path, missing, list(df.columns))
        )
    return df, colmap


def load_deepsem_graph(
    path,
    group,
    common_tokens,
    means_group,
    token_dict,
    id2token,
    name2id,
    topk,
    min_edge_weight,
    min_cosine,
    weight_mode,
    sep,
    allowed_pairs=None,
):
    """读取 DeepSEM 边，构建有向图。"""
    df, colmap = read_deepsem_edges(path, sep)

    common_names = {id2token.get(int(t), str(t)) for t in common_tokens}
    edges = []
    edge_nodes = set()

    def to_ensembl(g):
        """DeepSEM 文件里通常是 gene symbol；映射成 H5 里的 Ensembl ID。"""
        g = str(g)
        if g in common_names:
            return g
        ens = name2id.get(g)
        if ens in common_names:
            return ens
        return None

    for _, row in df.iterrows():
        raw_g1 = str(row[colmap["Gene1"]])
        raw_g2 = str(row[colmap["Gene2"]])
        g1 = to_ensembl(raw_g1)
        g2 = to_ensembl(raw_g2)
        if g1 is None or g2 is None or g1 == g2:
            continue

        # 记录该组 DeepSEM 文件中出现的节点，后面用这些节点建图
        edge_nodes.add(g1)
        edge_nodes.add(g2)

        if allowed_pairs is not None and (g1, g2) not in allowed_pairs:
            continue

        try:
            w = float(row[colmap["EdgeWeight"]])
        except (TypeError, ValueError):
            continue
        # 保留 DeepSEM 权重的正负号；min_edge_weight 按绝对值过滤
        if not np.isfinite(w) or abs(w) < min_edge_weight:
            continue

        t1 = token_dict.get(g1)
        t2 = token_dict.get(g2)
        if t1 is None or t2 is None:
            continue
        t1, t2 = int(t1), int(t2)

        if t1 not in means_group or t2 not in means_group:
            continue

        cos = None
        if min_cosine > -1.0 or weight_mode in ("cosine", "product"):
            v1 = means_group[t1]
            v2 = means_group[t2]
            denom = float(np.linalg.norm(v1) * np.linalg.norm(v2))
            cos = float(np.dot(v1, v2) / (denom + 1e-8))

        if min_cosine > -1.0 and cos is not None and cos < min_cosine:
            continue

        if weight_mode == "cosine":
            w = cos if cos is not None else 0.0
        elif weight_mode == "product":
            w = w * cos if cos is not None else 0.0
        # weight_mode == "deepsem": 保持原权重（保留正负号）

        if abs(w) <= 0:
            continue
        edges.append((g1, g2, w))

    # 每个 source gene 保留 top-k 出边
    if topk > 0:
        by_source = defaultdict(list)
        for g1, g2, w in edges:
            by_source[g1].append((g2, w))
        kept = []
        for g1, items in by_source.items():
            # 按权重绝对值取 top-k，保留原始正负号
            items.sort(key=lambda x: abs(x[1]), reverse=True)
            for g2, w in items[:topk]:
                kept.append((g1, g2, w))
        edges = kept

    G = nx.DiGraph()
    # 只加入 DeepSEM 文件中出现的节点，避免把 H5 里所有基因都当成孤立节点
    G.add_nodes_from(edge_nodes)
    for g1, g2, w in edges:
        G.add_edge(g1, g2, weight=w)

    print("  %s DeepSEM network: nodes=%d edges=%d" % (
        group, G.number_of_nodes(), G.number_of_edges()))
    return G


def graph_topology_metrics(
    G,
    tissue,
    group,
    celltype_label,
    module_resolution,
    seed,
    token_dict,
    id2token,
):
    """计算一个网络的基因级拓扑指标。"""
    directed = G.is_directed()

    # 模块检测用无向图，权重取绝对值
    G_u = G.to_undirected()
    for u, v, d in G_u.edges(data=True):
        d["weight"] = abs(float(d.get("weight", 1.0)))

    if G_u.number_of_edges() > 0:
        try:
            communities = louvain_communities(
                G_u,
                weight="weight",
                resolution=module_resolution,
                seed=seed,
            )
        except Exception:
            # 很小的网络可能让 modularity 除零；退化成每个节点一个模块
            communities = [{n} for n in G_u.nodes()]
    else:
        communities = [{n} for n in G_u.nodes()]

    module_map = {}
    module_sizes = {}
    for mid, community in enumerate(communities):
        module_sizes[mid] = len(community)
        for node in community:
            module_map[node] = mid

    if G_u.number_of_edges() > 0:
        try:
            modularity_value = float(
                modularity(G_u, communities, weight="weight")
            )
        except Exception:
            modularity_value = 0.0
    else:
        modularity_value = 0.0

    # 介数中心性：权重转成距离
    for u, v, d in G.edges(data=True):
        d["distance"] = 1.0 / (abs(float(d.get("weight", 1.0))) + 1e-8)

    betweenness = nx.betweenness_centrality(
        G, weight="distance", normalized=True
    )

    degree = dict(G.degree())
    degree_cent = nx.degree_centrality(G)
    # strength 使用带符号权重；权重为负时表示抑制方向
    strength = dict(G.degree(weight="weight"))

    if directed:
        in_degree = dict(G.in_degree())
        out_degree = dict(G.out_degree())
        in_cent = nx.in_degree_centrality(G)
        out_cent = nx.out_degree_centrality(G)
        in_strength = dict(G.in_degree(weight="weight"))
        out_strength = dict(G.out_degree(weight="weight"))
    else:
        in_degree = {n: np.nan for n in G.nodes()}
        out_degree = {n: np.nan for n in G.nodes()}
        in_cent = {n: np.nan for n in G.nodes()}
        out_cent = {n: np.nan for n in G.nodes()}
        in_strength = {n: np.nan for n in G.nodes()}
        out_strength = {n: np.nan for n in G.nodes()}

    rows = []
    for node in G.nodes():
        token = token_dict.get(node)
        rows.append({
            "tissue": tissue,
            "celltype": celltype_label,
            "group": group,
            "gene": node,
            "token_id": int(token) if token is not None else np.nan,
            "directed": bool(directed),
            "degree": degree.get(node, 0),
            "degree_cent": degree_cent.get(node, 0.0),
            "in_degree": in_degree.get(node, np.nan),
            "out_degree": out_degree.get(node, np.nan),
            "in_degree_cent": in_cent.get(node, np.nan),
            "out_degree_cent": out_cent.get(node, np.nan),
            "strength": strength.get(node, 0.0),
            "in_strength": in_strength.get(node, np.nan),
            "out_strength": out_strength.get(node, np.nan),
            "betweenness": betweenness.get(node, 0.0),
            "module": module_map.get(node, -1),
            "module_size": module_sizes.get(module_map.get(node, -1), 0),
        })

    summary = {
        "tissue": tissue,
        "celltype": celltype_label,
        "group": group,
        "directed": bool(directed),
        "nodes": G.number_of_nodes(),
        "edges": G.number_of_edges(),
        "density": nx.density(G) if G.number_of_nodes() > 1 else 0.0,
        "avg_degree": float(np.mean(list(degree.values()))) if degree else 0.0,
        "avg_betweenness": float(np.mean(list(betweenness.values()))) if betweenness else 0.0,
        "modularity": modularity_value,
        "n_modules": len(communities),
        "largest_module": max(module_sizes.values()) if module_sizes else 0,
    }

    return rows, summary, communities


def module_match_flags(long_df, groups, match_metric="jaccard"):
    """
    先找组间最相似的模块，再判断每个基因是否仍在这个匹配模块里。

    对每个模块 m1（g1 中），在 g2 中找相似度最高的模块 m2；
    如果基因在 g1 属于 m1，并且在 g2 属于 m2，则 flag=True。
    """
    young, aged, sev = groups
    pairs = [
        (young, aged, "module_same_young_aged"),
        (young, sev, "module_same_young_sev"),
        (aged, sev, "module_same_aged_sev"),
    ]
    rows = []

    def sim(a, b):
        inter = len(a & b)
        if match_metric == "overlap":
            denom = min(len(a), len(b))
        else:
            denom = len(a | b)
        return float(inter / denom) if denom else 0.0

    for (tissue, celltype), sub in long_df.groupby(["tissue", "celltype"]):
        modules = {}
        gene_module = {}
        for g in groups:
            sg = sub[sub["group"] == g]
            modules[g] = {
                m: set(x.astype(str))
                for m, x in sg.groupby("module")["gene"]
            }
            gene_module[g] = dict(zip(
                sg["gene"].astype(str), sg["module"]
            ))

        flags_by_gene = {}
        for g1, g2, flag_name in pairs:
            s1 = modules.get(g1, {})
            s2 = modules.get(g2, {})
            matched_genes_by_m1 = {}

            for m1, genes1 in s1.items():
                best_score = -1.0
                best_mods = []
                for m2, genes2 in s2.items():
                    score = sim(genes1, genes2)
                    if score > best_score:
                        best_score = score
                        best_mods = [m2]
                    elif score == best_score:
                        best_mods.append(m2)

                if best_score <= 0 or not best_mods:
                    matched_genes = set()
                else:
                    matched_genes = set().union(
                        *[s2[m] for m in best_mods]
                    )
                matched_genes_by_m1[m1] = matched_genes

            for gene, m1 in gene_module.get(g1, {}).items():
                flags_by_gene.setdefault(gene, {})[flag_name] = (
                    gene in matched_genes_by_m1.get(m1, set())
                )

        all_genes = set(sub["gene"].astype(str))
        for gene in all_genes:
            row = {"tissue": tissue, "celltype": celltype, "gene": gene}
            for _, _, flag_name in pairs:
                row[flag_name] = bool(
                    flags_by_gene.get(gene, {}).get(flag_name, False)
                )
            rows.append(row)

    return pd.DataFrame(rows)


def zscore_by_group(df, column, group_cols=("tissue", "celltype")):
    """在每个 tissue × celltype 内对 column 做 z-score。"""
    if column not in df.columns:
        return pd.Series(np.nan, index=df.index)

    group = df.groupby(list(group_cols))[column]
    mean = group.transform("mean")
    std = group.transform(lambda x: x.std(ddof=0))

    z = (df[column] - mean) / std.replace(0, np.nan)
    z = z.where(std != 0, 0.0)
    z = z.where(df[column].notna(), np.nan)
    return z


def compare_topology(long_df, groups, module_match_metric="jaccard"):
    """把 long table 转成 wide table，计算 aging / sEV rescue 分数。"""
    young, aged, sev = groups
    keys = ["tissue", "celltype", "gene", "token_id"]

    wide = None
    metrics = [
        "degree", "degree_cent", "in_degree", "out_degree",
        "strength", "in_strength", "out_strength", "betweenness",
    ]

    for metric in metrics:
        p = long_df.pivot_table(
            index=keys,
            columns="group",
            values=metric,
            aggfunc="first",
        )
        p = p.add_prefix(metric + "_")
        wide = p if wide is None else wide.join(p)

    module_p = long_df.pivot_table(
        index=keys,
        columns="group",
        values="module",
        aggfunc="first",
    )
    module_p = module_p.add_prefix("module_")
    wide = wide.join(module_p).reset_index()

    # 模块匹配：不再直接比较 module 数字，而是先匹配最相似模块
    module_flags = module_match_flags(
        long_df, groups, match_metric=module_match_metric
    )
    if not module_flags.empty:
        wide = wide.merge(
            module_flags,
            on=["tissue", "celltype", "gene"],
            how="left",
        )

    eps = 1e-8

    for metric in metrics:
        cy = "%s_%s" % (metric, young)
        ca = "%s_%s" % (metric, aged)
        cs = "%s_%s" % (metric, sev)

        for c in [cy, ca, cs]:
            if c not in wide.columns:
                wide[c] = np.nan

        delta_age = wide[ca] - wide[cy]
        delta_sev = wide[cs] - wide[ca]

        wide["delta_age_%s" % metric] = delta_age
        wide["delta_sev_%s" % metric] = delta_sev
        wide["abs_age_%s" % metric] = delta_age.abs()
        wide["abs_sev_%s" % metric] = delta_sev.abs()
        wide["rescue_ratio_%s" % metric] = (
            (delta_age.abs() - (wide[cs] - wide[cy]).abs())
            / (delta_age.abs() + eps)
        )
        wide["reversal_%s" % metric] = (
            (delta_age * delta_sev < 0).astype(int)
        )
        wide["rescue_score_%s" % metric] = (
            delta_age.abs()
            * wide["reversal_%s" % metric]
            * wide["rescue_ratio_%s" % metric].clip(lower=0)
        )

    # 每个指标先标准化，再取 max，避免大尺度指标主导
    for metric in metrics:
        wide["abs_age_%s_z" % metric] = zscore_by_group(
            wide, "abs_age_%s" % metric
        )
        wide["rescue_score_%s_z" % metric] = zscore_by_group(
            wide, "rescue_score_%s" % metric
        )

    # 模块 flag 兼容旧列名 + 新列名
    if "module_same_young_sev" not in wide.columns:
        wide["module_same_young_sev"] = False
    if "module_same_aged_sev" not in wide.columns:
        wide["module_same_aged_sev"] = False
    if "module_same_young_aged" not in wide.columns:
        wide["module_same_young_aged"] = False

    wide["module_same_young"] = wide["module_same_young_sev"]
    wide["module_same_aged"] = wide["module_same_aged_sev"]
    wide["module_rescued"] = (
        wide["module_same_young_sev"] & ~wide["module_same_aged_sev"]
    )
    wide["module_changed_age"] = ~wide["module_same_young_aged"]

    change_cols = ["abs_age_%s" % m for m in metrics]
    score_cols = ["rescue_score_%s" % m for m in metrics]
    change_cols_z = ["abs_age_%s_z" % m for m in metrics]
    score_cols_z = ["rescue_score_%s_z" % m for m in metrics]

    wide["topology_change_score"] = wide[change_cols_z].max(axis=1)
    wide["topology_rescue_score"] = wide[score_cols_z].max(axis=1)
    wide["topology_change_score_raw_max"] = wide[change_cols].max(axis=1)
    wide["topology_rescue_score_raw_max"] = wide[score_cols].max(axis=1)

    wide = wide.sort_values(
        ["tissue", "celltype", "topology_rescue_score"],
        ascending=[True, True, False],
    )
    return wide


def module_summary(long_df):
    rows = []
    for (tissue, celltype, group, module), sub in long_df.groupby(
        ["tissue", "celltype", "group", "module"]
    ):
        top = sub.nlargest(5, "degree")["gene"].tolist()
        rows.append({
            "tissue": tissue,
            "celltype": celltype,
            "group": group,
            "module": module,
            "size": len(sub),
            "top_degree_genes": ",".join(top),
        })
    return pd.DataFrame(rows)


def module_preservation(long_df, pairs):
    rows = []
    for (tissue, celltype), sub in long_df.groupby(["tissue", "celltype"]):
        for g1, g2 in pairs:
            s1 = sub[sub["group"] == g1].set_index("gene")["module"]
            s2 = sub[sub["group"] == g2].set_index("gene")["module"]
            common = s1.index.intersection(s2.index)
            if len(common) == 0:
                continue

            l1 = s1.loc[common].values
            l2 = s2.loc[common].values
            ari = float(adjusted_rand_score(l1, l2))

            m1 = {m: set(idx) for m, idx in s1.loc[common].groupby(s1.loc[common]).groups.items()}
            m2 = {m: set(idx) for m, idx in s2.loc[common].groupby(s2.loc[common]).groups.items()}

            best = []
            for genes1 in m1.values():
                best_j = 0.0
                for genes2 in m2.values():
                    union = len(genes1 | genes2)
                    if union > 0:
                        best_j = max(best_j, len(genes1 & genes2) / union)
                best.append(best_j)

            rows.append({
                "tissue": tissue,
                "celltype": celltype,
                "group1": g1,
                "group2": g2,
                "n_common_genes": len(common),
                "ari": ari,
                "mean_best_jaccard": float(np.mean(best)) if best else 0.0,
            })
    return pd.DataFrame(rows)


def main():
    args = parse_args()

    h5_dir = Path(args.h5_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    token_dict_path = Path(args.token_dict).expanduser().resolve()
    name_dict_path = Path(args.name_dict).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    expected_outputs = [
        "gene_topology_long.csv",
        "gene_topology_wide.csv",
        "network_summary.csv",
        "module_summary.csv",
        "module_preservation.csv",
    ]
    if not args.overwrite:
        existing = [output_dir / name for name in expected_outputs if (output_dir / name).exists()]
        if existing:
            raise FileExistsError(
                "以下输出已存在，请加 --overwrite 或换输出目录:\n  " +
                "\n  ".join(str(p) for p in existing)
            )

    if args.min_cells <= 0:
        raise ValueError("--min_cells 必须大于 0")
    if args.max_genes is not None and args.max_genes <= 0:
        raise ValueError("--max_genes 必须大于 0")

    groups = [args.young, args.aged, args.sev]
    if len(set(groups)) != 3:
        raise ValueError("young / aged / sev 必须是三个不同的组名")

    token_dict, id2token = load_token_dict(str(token_dict_path))
    with open(name_dict_path, "rb") as f:
        name2id = pickle.load(f)

    allowed_tokens = None
    if args.gene_list:
        allowed_tokens = load_gene_list(args.gene_list, token_dict)
        print("gene list tokens:", len(allowed_tokens))
        if not allowed_tokens:
            raise ValueError("gene_list 中没有解析到基因")

    effective_source = args.network_source
    if effective_source in ("deepsem", "both"):
        if not args.deepsem_dir:
            if effective_source == "both":
                print(
                    "提示: --network_source both 但没有 --deepsem_dir，"
                    "自动退回 embedding-only 网络"
                )
                effective_source = "embedding"
                deepsem_dir = None
            else:
                raise ValueError(
                    "--network_source deepsem 需要 --deepsem_dir"
                )
        else:
            deepsem_dir = Path(args.deepsem_dir).expanduser().resolve()
            if not deepsem_dir.exists():
                raise FileNotFoundError("deepsem_dir 不存在: %s" % deepsem_dir)
    else:
        deepsem_dir = None

    deepsem_min_cosine = args.deepsem_min_cosine
    deepsem_weight_mode = args.deepsem_weight_mode

    h5_files = discover_h5(h5_dir, args.names)
    if not h5_files:
        raise RuntimeError("没有找到 .h5 文件")

    print("h5_dir        :", h5_dir)
    print("output_dir    :", output_dir)
    print("groups        :", groups)
    print("network_source:", args.network_source, "->", effective_source)
    print(
        "edge mode     :",
        args.edge_mode,
        "top_pairs=", args.edge_top_pairs,
        "pair_mode=", args.edge_pair_mode,
        "topk=", args.edge_topk,
        "quantile=", args.edge_quantile,
    )
    print("celltype      :", args.celltype if args.celltype else "ALL")
    print("min_cells     :", args.min_cells)

    all_long = []
    all_summary = []
    t_all = time.time()

    for tissue, h5_path in h5_files:
        print("\n" + "=" * 90)
        print("processing tissue:", tissue)
        print("h5:", h5_path)

        means, counts = load_gene_means(
            h5_path=h5_path,
            groups=groups,
            min_cells=args.min_cells,
            celltype_field=args.celltype_field,
            celltype=args.celltype,
            in_memory=args.in_memory,
            allowed_tokens=allowed_tokens,
            max_genes=args.max_genes,
            normalize_cells=args.normalize_cells,
        )

        common = set(means[groups[0]])
        for group in groups[1:]:
            common &= set(means[group])
        common = sorted(common)
        if len(common) < 10:
            print("common genes < 10, skip tissue")
            continue

        print("common genes :", len(common))

        pair_sets = None

        if effective_source in ("embedding", "both"):
            embedding_graphs, pair_sets, names = build_embedding_graphs(
                means=means,
                genes=common,
                groups=groups,
                edge_mode=args.edge_mode,
                edge_top_pairs=args.edge_top_pairs,
                edge_pair_mode=args.edge_pair_mode,
                edge_topk=args.edge_topk,
                edge_quantile=args.edge_quantile,
                min_edge_weight=args.min_edge_weight,
                id2token=id2token,
            )
            if effective_source == "embedding":
                graphs = embedding_graphs
            else:
                graphs = {}

        if effective_source in ("deepsem", "both"):
            if effective_source == "deepsem":
                graphs = {}
            for group in groups:
                path = deepsem_dir / args.deepsem_pattern.format(
                    tissue=tissue, group=group
                )
                if not path.exists():
                    raise FileNotFoundError(
                        "DeepSEM 文件不存在: %s" % path
                    )
                graphs[group] = load_deepsem_graph(
                    path=path,
                    group=group,
                    common_tokens=common,
                    means_group=means[group],
                    token_dict=token_dict,
                    id2token=id2token,
                    name2id=name2id,
                    topk=args.deepsem_topk,
                    min_edge_weight=args.min_edge_weight,
                    min_cosine=deepsem_min_cosine,
                    weight_mode=deepsem_weight_mode,
                    sep=args.deepsem_sep,
                    allowed_pairs=pair_sets[group] if pair_sets is not None else None,
                )

            # 可选：按 node_list 加入所有 target/TF 节点，即使某组没有正权边
            if args.node_list:
                with open(args.node_list, "r", encoding="utf-8") as nf:
                    node_symbols = [
                        line.strip() for line in nf
                        if line.strip() and not line.startswith("#")
                    ]
                common_names = {
                    id2token.get(int(t), str(t)) for t in common
                }
                extra_nodes = {
                    name2id.get(s, s) for s in node_symbols
                } & common_names
                print("node_list extra nodes:", len(extra_nodes))
                for g in groups:
                    graphs[g].add_nodes_from(extra_nodes)

            # 三个组必须使用同一套节点，否则指标 pivot 会出现缺失
            common_nodes = set(graphs[groups[0]].nodes)
            for g in groups[1:]:
                common_nodes &= set(graphs[g].nodes)
            if not common_nodes:
                raise RuntimeError(
                    "三个组的 DeepSEM 网络没有共同节点，请检查基因名映射"
                )
            print("common DeepSEM nodes:", len(common_nodes))
            for g in groups:
                graphs[g] = graphs[g].subgraph(common_nodes).copy()

        celltype_label = args.celltype if args.celltype else "ALL"

        for group in groups:
            rows, summary, communities = graph_topology_metrics(
                G=graphs[group],
                tissue=tissue,
                group=group,
                celltype_label=celltype_label,
                module_resolution=args.module_resolution,
                seed=args.seed,
                token_dict=token_dict,
                id2token=id2token,
            )
            all_long.extend(rows)
            all_summary.append(summary)

        if torch_cuda_available():
            import torch
            torch.cuda.empty_cache()

    if not all_long:
        raise RuntimeError("没有生成任何网络结果")

    long_df = pd.DataFrame(all_long)

    # 输出时把 Ensembl ID 转回 mouse gene symbol；找不到 symbol 的保留原 ID
    ensembl_to_symbol = {str(v): str(k) for k, v in name2id.items()}
    if "gene" in long_df.columns:
        long_df["ensembl_id"] = long_df["gene"].astype(str)
        long_df["gene"] = long_df["ensembl_id"].map(
            lambda x: ensembl_to_symbol.get(x, x)
        )

    summary_df = pd.DataFrame(all_summary)
    wide_df = compare_topology(
        long_df, groups, module_match_metric=args.module_match_metric
    )
    module_df = module_summary(long_df)
    preservation_df = module_preservation(
        long_df,
        pairs=[
            (groups[0], groups[1]),
            (groups[0], groups[2]),
            (groups[1], groups[2]),
        ],
    )

    outputs = {
        "gene_topology_long.csv": long_df,
        "gene_topology_wide.csv": wide_df,
        "network_summary.csv": summary_df,
        "module_summary.csv": module_df,
        "module_preservation.csv": preservation_df,
    }

    for name, df in outputs.items():
        path = output_dir / name
        if path.exists() and not args.overwrite:
            raise FileExistsError(
                "输出已存在: %s；加 --overwrite 覆盖" % path
            )
        df.to_csv(path, index=False)
        print("saved:", path)

    manifest = {
        "h5_dir": str(h5_dir),
        "output_dir": str(output_dir),
        "groups": groups,
        "network_source_requested": args.network_source,
        "network_source_effective": effective_source,
        "edge_mode": args.edge_mode,
        "edge_top_pairs": args.edge_top_pairs,
        "edge_pair_mode": args.edge_pair_mode,
        "edge_topk": args.edge_topk,
        "edge_quantile": args.edge_quantile,
        "min_edge_weight": args.min_edge_weight,
        "deepsem_dir": str(deepsem_dir) if deepsem_dir else None,
        "deepsem_min_cosine": deepsem_min_cosine if deepsem_dir else None,
        "deepsem_weight_mode": deepsem_weight_mode if deepsem_dir else None,
        "min_cells": args.min_cells,
        "celltype": args.celltype,
        "celltype_field": args.celltype_field,
        "module_resolution": args.module_resolution,
        "module_match_metric": args.module_match_metric,
        "node_list": str(Path(args.node_list).resolve()) if args.node_list else None,
        "n_tissues": len(h5_files),
        "n_gene_rows": len(long_df),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(output_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 90)
    print("done in %.2f s" % (time.time() - t_all))
    print("output:", output_dir)
    print("=" * 90)


def torch_cuda_available():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


if __name__ == "__main__":
    main()
