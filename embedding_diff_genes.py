#!/usr/bin/env python
# coding: utf-8
"""
对 get_embedding.py 生成的 ragged HDF5 做 per-gene 的组间 embedding 差异置换检验。

统计量：
    对每个基因，在两组细胞中分别取该基因的上下文 embedding，
    计算两组平均 embedding 的：

        euclidean: obs = || mean(E_group1) - mean(E_group2) ||_2
        cosine:    obs = cos(mean(E_group1), mean(E_group2))

    默认检验欧氏距离“显著大”；
    cosine 模式默认检验余弦相似度“显著低”（即两组差异大），
    可以用 --cosine_direction 改成 high 或 two-sided。

置换检验：
    把两组细胞中“检测到该基因”的 embedding 合并，
    随机重新分成 n1 / n2 两组（保持两组细胞数不变），
    重复 n_perm 次，得到 null distribution。

    euclidean 单侧 p：
        p = (1 + #{null_dist >= obs_dist}) / (1 + n_perm)

    cosine 默认单侧 p：
        p = (1 + #{null_cos <= obs_cos}) / (1 + n_perm)

支持两种比较模式：
    --mode all        所有细胞一起比较（每个基因一个检验）
    --mode celltype   按细胞类型分别比较（每个基因 × 细胞类型一个检验）
    --mode both       两种都做（默认）

支持三种 metric：
    --metric euclidean   只输出欧氏距离检验（默认）
    --metric cosine      只输出余弦相似度检验
    --metric both        两种都做（每个基因两行）

输入：
    mywork/embeddings/*.h5
    需要包含：
        /embeddings, /token_ids, /offsets
        /groups, /abbreviations, /clusters

输出：
    mywork/embeddings/embedding_diff/<tissue>_<group1>_vs_<group2>.csv

用法：
    # Young vs Aged，所有细胞 + 分细胞类型，欧氏距离
    python embedding_diff_genes.py \
      --group1 Young --group2 Aged \
      --mode both \
      --metric euclidean \
      --n_perm 200

    # Young vs Aged，余弦相似度（默认检验相似度显著低）
    python embedding_diff_genes.py \
      --group1 Young --group2 Aged \
      --mode both \
      --metric cosine \
      --cosine_direction low \
      --n_perm 200

    # 两种 metric 都做
    python embedding_diff_genes.py \
      --group1 Young --group2 Aged \
      --mode both \
      --metric both \
      --n_perm 200

    # Aged vs sEV
    python embedding_diff_genes.py \
      --group1 Aged --group2 sEV \
      --mode both

    # 只做所有细胞，先快速测试少量基因
    python embedding_diff_genes.py \
      --group1 Young --group2 Aged \
      --mode all \
      --max_genes 100 \
      --n_perm 200

    # 只分析指定基因
    python embedding_diff_genes.py \
      --group1 Young --group2 Aged \
      --gene_list my_genes.txt

注意：
    1. 置换检验是在“检测到该基因的细胞”中做的，因此检测率差异仍然可能影响结果。
    2. 每个组织每个组目前通常只有一个样本，p 值只能作为候选排序，不能当作严格的生物学重复检验。
    3. 默认 n_perm=200 是为了速度；正式分析可以设 --n_perm 1000，但会慢很多。
    4. 如果基因很多，建议先用 --max_genes 或 --gene_list 限制。
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_H5_DIR = REPO_ROOT / "mywork" / "embeddings"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "mywork" / "embeddings" / "embedding_diff"
DEFAULT_TOKEN_DICT = REPO_ROOT / "prior_knowledge" / "human_mouse_tokens.pickle"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Permutation test of per-gene embedding distance between two groups"
    )
    parser.add_argument(
        "--h5_dir",
        default=str(DEFAULT_H5_DIR),
        help="get_embedding.py 输出的 HDF5 目录",
    )
    parser.add_argument(
        "--output_dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="CSV 输出目录",
    )
    parser.add_argument(
        "--token_dict",
        default=str(DEFAULT_TOKEN_DICT),
        help="token 字典，用于把 token id 转成基因名",
    )
    parser.add_argument(
        "--names",
        default=None,
        help="只处理指定组织，逗号分隔，例如 Colon,Fat；默认处理全部 .h5",
    )
    parser.add_argument("--group1", default="Young", help="第一组，默认 Young")
    parser.add_argument("--group2", default="Aged", help="第二组，默认 Aged")
    parser.add_argument(
        "--mode",
        default="both",
        choices=["all", "celltype", "both"],
        help="all=所有细胞；celltype=分细胞类型；both=两者都做",
    )
    parser.add_argument(
        "--metric",
        default="euclidean",
        choices=["euclidean", "cosine", "both"],
        help="比较两组平均 embedding 的欧氏距离或余弦相似度；both=两种都做",
    )
    parser.add_argument(
        "--cosine_direction",
        default="low",
        choices=["low", "high", "two-sided"],
        help="余弦检验方向：low=相似度显著低（默认）；high=显著高；two-sided=双侧",
    )
    parser.add_argument(
        "--celltype_field",
        default="abbreviations",
        choices=["abbreviations", "clusters"],
        help="使用 HDF5 里的哪个细胞类型字段",
    )
    parser.add_argument(
        "--min_cells",
        type=int,
        default=20,
        help="每个基因在每组至少有多少个细胞才检验；默认 20",
    )
    parser.add_argument(
        "--n_perm",
        type=int,
        default=200,
        help="置换次数；默认 200，正式分析可设 1000",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--max_genes",
        type=int,
        default=None,
        help="只检验检测细胞数最多的前 N 个基因；用于快速测试",
    )
    parser.add_argument(
        "--gene_list",
        default=None,
        help="只检验文件中的基因；每行一个 gene symbol 或 token id",
    )
    parser.add_argument(
        "--normalize",
        action="store_true",
        help="先对每个细胞的 embedding 做 L2 归一化，再求均值",
    )
    parser.add_argument(
        "--in_memory",
        action="store_true",
        help="把整个 /embeddings 读入内存；更快但占用大量 RAM",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="覆盖已有 CSV；默认跳过",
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

    result = []
    for path in sorted(h5_dir.glob("*.h5")):
        result.append((path.stem, path))
    return result


def load_gene_list(path, token_dict):
    """支持 gene symbol 或 token id。"""
    allowed = set()
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            x = line.strip()
            if not x or x.startswith("#"):
                continue
            if x in token_dict:
                allowed.add(int(token_dict[x]))
                continue
            try:
                allowed.add(int(x))
            except ValueError:
                continue
    return allowed


def bh_fdr(p_values):
    """Benjamini-Hochberg FDR。"""
    p = np.asarray(p_values, dtype=np.float64)
    n = len(p)
    if n == 0:
        return p
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.empty_like(p)
    q[order] = np.minimum(ranked, 1.0)
    return q


def build_gene_index(token_ids, offsets):
    """
    把 cell-major 的 token_ids 变成 gene-major 的索引。

    返回：
        unique_tokens : 每个基因的 token id
        starts, ends  : 该基因在 order 中的区间
        order         : 按 token id 排序后的全局位置索引
        cell_of_pos   : 每个全局位置属于哪个细胞
    """
    n_cells = len(offsets) - 1
    lengths = np.diff(offsets).astype(np.int64)
    if int(lengths.sum()) != len(token_ids):
        raise ValueError(
            "offsets 和 token_ids 长度不一致: sum(lengths)=%d, len(token_ids)=%d"
            % (int(lengths.sum()), len(token_ids))
        )

    cell_of_pos = np.repeat(
        np.arange(n_cells, dtype=np.int32),
        lengths,
    )

    order = np.argsort(token_ids, kind="stable")
    sorted_tokens = token_ids[order]
    unique_tokens, starts = np.unique(sorted_tokens, return_index=True)
    ends = np.r_[starts[1:], len(sorted_tokens)]

    return unique_tokens, starts, ends, order, cell_of_pos


def permutation_test_centroid(e1, e2, n_perm, rng, cosine_direction="low"):
    """
    两组平均 embedding 的置换检验，同时计算：
        - 欧氏距离
        - 余弦相似度

    参数
    ----
    e1, e2 : np.ndarray [n1,H], [n2,H] float32
    n_perm : int
    rng : np.random.Generator
    cosine_direction : {"low", "high", "two-sided"}
        low: 检验余弦相似度是否显著低于随机分组（默认，对应“两组差异大”）
        high: 检验余弦相似度是否显著高于随机分组
        two-sided: 双侧检验

    返回
    ----
    dict:
        n_group1, n_group2
        obs_dist, obs_cosine
        null_dist_mean, null_dist_std, zscore_dist, p_dist
        null_cosine_mean, null_cosine_std, zscore_cosine, p_cosine
    """
    n1 = e1.shape[0]
    n2 = e2.shape[0]
    if n1 == 0 or n2 == 0:
        return None

    mean1 = e1.mean(axis=0)
    mean2 = e2.mean(axis=0)

    obs_dist = float(np.linalg.norm(mean1 - mean2))
    denom = float(np.linalg.norm(mean1) * np.linalg.norm(mean2))
    obs_cosine = float(np.dot(mean1, mean2) / (denom + 1e-8))

    pooled = np.concatenate([e1, e2], axis=0).astype(np.float32, copy=False)
    n = n1 + n2

    # 用矩阵乘法加速置换：
    #   A1[b] @ pooled = 置换后 group1 的均值
    #   A2[b] @ pooled = 置换后 group2 的均值
    A1 = np.zeros((n_perm, n), dtype=np.float32)
    A2 = np.zeros((n_perm, n), dtype=np.float32)

    for b in range(n_perm):
        perm = rng.permutation(n)
        A1[b, perm[:n1]] = 1.0 / n1
        A2[b, perm[n1:]] = 1.0 / n2

    means1 = A1 @ pooled                    # [n_perm, H]
    means2 = A2 @ pooled                    # [n_perm, H]

    null_dist = np.linalg.norm(means1 - means2, axis=1)
    null_denom = (
        np.linalg.norm(means1, axis=1) * np.linalg.norm(means2, axis=1)
    )
    null_cosine = np.sum(means1 * means2, axis=1) / (null_denom + 1e-8)

    null_dist_mean = float(null_dist.mean())
    null_dist_std = float(null_dist.std(ddof=0))
    zscore_dist = (obs_dist - null_dist_mean) / (null_dist_std + 1e-8)
    p_dist = (
        1.0 + float(np.sum(null_dist >= obs_dist))
    ) / (1.0 + n_perm)

    null_cos_mean = float(null_cosine.mean())
    null_cos_std = float(null_cosine.std(ddof=0))
    zscore_cos = (obs_cosine - null_cos_mean) / (null_cos_std + 1e-8)

    p_low = (
        1.0 + float(np.sum(null_cosine <= obs_cosine))
    ) / (1.0 + n_perm)
    p_high = (
        1.0 + float(np.sum(null_cosine >= obs_cosine))
    ) / (1.0 + n_perm)

    if cosine_direction == "low":
        p_cos = p_low
    elif cosine_direction == "high":
        p_cos = p_high
    else:
        p_cos = min(1.0, 2.0 * min(p_low, p_high))

    return {
        "n_group1": int(n1),
        "n_group2": int(n2),
        "obs_dist": obs_dist,
        "obs_cosine": obs_cosine,
        "null_dist_mean": null_dist_mean,
        "null_dist_std": null_dist_std,
        "zscore_dist": float(zscore_dist),
        "p_dist": float(p_dist),
        "null_cosine_mean": null_cos_mean,
        "null_cosine_std": null_cos_std,
        "zscore_cosine": float(zscore_cos),
        "p_cosine": float(p_cos),
    }


def build_metric_rows(res, common, metric, cosine_direction):
    """把一次置换检验结果展开成 euclidean / cosine 行。"""
    rows = []

    if metric in ("euclidean", "both"):
        row = dict(common)
        row.update({
            "metric": "euclidean",
            "obs_value": res["obs_dist"],
            "obs_dist": res["obs_dist"],
            "obs_cosine": res["obs_cosine"],
            "null_mean": res["null_dist_mean"],
            "null_std": res["null_dist_std"],
            "zscore": res["zscore_dist"],
            "p_value": res["p_dist"],
            "cosine_direction": "",
        })
        rows.append(row)

    if metric in ("cosine", "both"):
        row = dict(common)
        row.update({
            "metric": "cosine",
            "obs_value": res["obs_cosine"],
            "obs_dist": res["obs_dist"],
            "obs_cosine": res["obs_cosine"],
            "null_mean": res["null_cosine_mean"],
            "null_std": res["null_cosine_std"],
            "zscore": res["zscore_cosine"],
            "p_value": res["p_cosine"],
            "cosine_direction": cosine_direction,
        })
        rows.append(row)

    return rows


def analyze_one_dataset(
    h5_path,
    tissue,
    group1,
    group2,
    mode,
    metric,
    cosine_direction,
    celltype_field,
    min_cells,
    n_perm,
    seed,
    normalize,
    in_memory,
    token_dict,
    id2token,
    allowed_tokens=None,
    max_genes=None,
):
    rows = []
    rng = np.random.default_rng(seed)

    with h5py.File(str(h5_path), "r") as f:
        required_keys = ["embeddings", "token_ids", "offsets", "groups"]
        if mode in ("celltype", "both"):
            required_keys.append(celltype_field)
        for key in required_keys:
            if key not in f:
                raise KeyError("HDF5 缺少 dataset: %s" % key)

        offsets = f["offsets"][:]
        token_ids = f["token_ids"][:]
        groups = f["groups"].asstr()[:]
        if mode in ("celltype", "both"):
            celltypes = f[celltype_field].asstr()[:]
        else:
            celltypes = np.array(["NA"] * (len(offsets) - 1), dtype=object)

        n_cells = len(offsets) - 1
        if len(groups) != n_cells or len(celltypes) != n_cells:
            raise ValueError("groups/celltypes 长度和 offsets 不一致")

        available_groups = set(groups.tolist())
        if group1 not in available_groups:
            raise ValueError("组别不存在: %s；可用: %s" % (group1, sorted(available_groups)))
        if group2 not in available_groups:
            raise ValueError("组别不存在: %s；可用: %s" % (group2, sorted(available_groups)))

        unique_tokens, starts, ends, order, cell_of_pos = build_gene_index(
            token_ids, offsets
        )

        # 基因选择
        gene_indices = np.arange(len(unique_tokens))
        if allowed_tokens is not None:
            mask = np.isin(unique_tokens, np.fromiter(allowed_tokens, dtype=np.int64))
            gene_indices = gene_indices[mask]

        if max_genes is not None and len(gene_indices) > max_genes:
            # 优先检验检测细胞数最多的基因
            counts = ends[gene_indices] - starts[gene_indices]
            gene_indices = gene_indices[np.argsort(-counts)[:max_genes]]

        if len(gene_indices) == 0:
            print("没有需要检验的基因")
            return rows

        print("genes to test :", len(gene_indices))
        print("cells         :", n_cells)
        print("positions     :", len(token_ids))
        print("in_memory     :", in_memory)

        emb_all = None
        if in_memory:
            print("loading /embeddings into RAM ...")
            emb_all = f["embeddings"][:]

        # 细胞类型列表（只保留在两组都出现的类型）
        if mode in ("celltype", "both"):
            celltype_values = np.unique(celltypes)
            celltype_values = [
                ct for ct in celltype_values
                if np.any((celltypes == ct) & (groups == group1))
                and np.any((celltypes == ct) & (groups == group2))
            ]
        else:
            celltype_values = []

        for g in tqdm(gene_indices, desc=tissue):
            token = int(unique_tokens[g])
            gene_name = id2token.get(token, str(token))

            positions = order[starts[g]:ends[g]]
            cells = cell_of_pos[positions]

            if emb_all is not None:
                emb = emb_all[positions]
            else:
                emb = f["embeddings"][positions]

            emb = emb.astype(np.float32, copy=False)

            if normalize:
                norm = np.linalg.norm(emb, axis=1, keepdims=True)
                emb = emb / np.maximum(norm, 1e-8)

            cell_groups = groups[cells]
            cell_types = celltypes[cells]

            # 1) 所有细胞
            if mode in ("all", "both"):
                m1 = cell_groups == group1
                m2 = cell_groups == group2

                e1 = emb[m1]
                e2 = emb[m2]

                if len(e1) >= min_cells and len(e2) >= min_cells:
                    res = permutation_test_centroid(
                        e1, e2, n_perm, rng,
                        cosine_direction=cosine_direction,
                    )
                    if res is not None:
                        common = {
                            "tissue": tissue,
                            "mode": "all",
                            "celltype": "ALL",
                            "gene": gene_name,
                            "token_id": token,
                            "group1": group1,
                            "group2": group2,
                        }
                        rows.extend(
                            build_metric_rows(
                                res, common, metric, cosine_direction
                            )
                        )

            # 2) 分细胞类型
            if mode in ("celltype", "both"):
                for ct in celltype_values:
                    mct = cell_types == ct
                    m1 = mct & (cell_groups == group1)
                    m2 = mct & (cell_groups == group2)

                    e1 = emb[m1]
                    e2 = emb[m2]

                    if len(e1) < min_cells or len(e2) < min_cells:
                        continue

                    res = permutation_test_centroid(
                        e1, e2, n_perm, rng,
                        cosine_direction=cosine_direction,
                    )
                    if res is not None:
                        common = {
                            "tissue": tissue,
                            "mode": "celltype",
                            "celltype": str(ct),
                            "gene": gene_name,
                            "token_id": token,
                            "group1": group1,
                            "group2": group2,
                        }
                        rows.extend(
                            build_metric_rows(
                                res, common, metric, cosine_direction
                            )
                        )

    df = pd.DataFrame(rows)
    if df.empty:
        return df

    # 每个 (mode, celltype, metric) 内部做 BH-FDR
    df["p_adj"] = np.nan
    for (mode_name, celltype_name, metric_name), idx in df.groupby(
        ["mode", "celltype", "metric"]
    ).groups.items():
        q = bh_fdr(df.loc[idx, "p_value"].values)
        df.loc[idx, "p_adj"] = q

    # 按 p 值排序
    df = df.sort_values(
        ["mode", "celltype", "metric", "p_value"],
        ascending=[True, True, True, True],
    )
    return df


def main():
    args = parse_args()

    if args.n_perm <= 0:
        raise ValueError("--n_perm 必须大于 0")
    if args.min_cells <= 0:
        raise ValueError("--min_cells 必须大于 0")
    if args.max_genes is not None and args.max_genes <= 0:
        raise ValueError("--max_genes 必须大于 0")

    h5_dir = Path(args.h5_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    token_dict_path = Path(args.token_dict).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    token_dict, id2token = load_token_dict(str(token_dict_path))

    allowed_tokens = None
    if args.gene_list:
        allowed_tokens = load_gene_list(args.gene_list, token_dict)
        print("gene list tokens:", len(allowed_tokens))
        if not allowed_tokens:
            raise ValueError("gene_list 中没有解析到任何基因")

    h5_files = discover_h5(h5_dir, args.names)
    if not h5_files:
        raise RuntimeError("没有找到 .h5 文件")

    print("h5_dir        :", h5_dir)
    print("output_dir    :", output_dir)
    print("group1/group2 :", args.group1, "/", args.group2)
    print("mode          :", args.mode)
    print("metric        :", args.metric)
    print("cosine dir    :", args.cosine_direction)
    print("celltype field:", args.celltype_field)
    print("min_cells     :", args.min_cells)
    print("n_perm        :", args.n_perm)
    print("normalize     :", args.normalize)
    print("in_memory     :", args.in_memory)

    manifest = []
    t_all = time.time()

    for tissue, h5_path in h5_files:
        out_path = output_dir / (
            "%s_%s_vs_%s_%s.csv"
            % (tissue, args.group1, args.group2, args.metric)
        )

        if out_path.exists() and not args.overwrite:
            print("\n[skip] 已存在:", out_path)
            manifest.append({
                "tissue": tissue,
                "h5": str(h5_path),
                "output": str(out_path),
                "skipped": True,
            })
            continue

        print("\n" + "=" * 90)
        print("processing:", tissue)
        print("h5        :", h5_path)
        print("output    :", out_path)

        t0 = time.time()
        df = analyze_one_dataset(
            h5_path=h5_path,
            tissue=tissue,
            group1=args.group1,
            group2=args.group2,
            mode=args.mode,
            metric=args.metric,
            cosine_direction=args.cosine_direction,
            celltype_field=args.celltype_field,
            min_cells=args.min_cells,
            n_perm=args.n_perm,
            seed=args.seed,
            normalize=args.normalize,
            in_memory=args.in_memory,
            token_dict=token_dict,
            id2token=id2token,
            allowed_tokens=allowed_tokens,
            max_genes=args.max_genes,
        )

        if df.empty:
            print("没有通过 min_cells 的基因，跳过写入")
            continue

        df.to_csv(out_path, index=False)
        n_sig = int((df["p_adj"] < 0.05).sum()) if "p_adj" in df else 0
        sig_by_metric = (
            df[df["p_adj"] < 0.05].groupby("metric").size().to_dict()
            if "metric" in df
            else {}
        )

        print("rows      :", len(df))
        print("sig p_adj<0.05:", n_sig)
        print("sig by metric:", sig_by_metric)
        print("elapsed   : %.2f s" % (time.time() - t0))
        print("saved     :", out_path)

        manifest.append({
            "tissue": tissue,
            "h5": str(h5_path),
            "output": str(out_path),
            "rows": int(len(df)),
            "significant_fdr_0.05": n_sig,
            "significant_by_metric": {
                str(k): int(v) for k, v in sig_by_metric.items()
            },
            "elapsed_sec": round(time.time() - t0, 2),
            "skipped": False,
        })

    manifest_path = output_dir / (
        "manifest_%s_vs_%s_%s.json"
        % (args.group1, args.group2, args.metric)
    )
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "h5_dir": str(h5_dir),
                "group1": args.group1,
                "group2": args.group2,
                "mode": args.mode,
                "metric": args.metric,
                "cosine_direction": args.cosine_direction,
                "celltype_field": args.celltype_field,
                "min_cells": args.min_cells,
                "n_perm": args.n_perm,
                "normalize": args.normalize,
                "in_memory": args.in_memory,
                "files": manifest,
                "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 90)
    print("all done in %.2f s" % (time.time() - t_all))
    print("manifest:", manifest_path)
    print("=" * 90)


if __name__ == "__main__":
    main()
