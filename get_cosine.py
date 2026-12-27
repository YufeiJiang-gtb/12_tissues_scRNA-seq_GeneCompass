#!/usr/bin/env python
# coding: utf-8
"""
不进行置换检验，直接计算每个基因在两组间的平均 embedding 余弦相似度 / 欧氏距离。

统计量：
    对每个基因，分别取 group1 / group2 中检测到该基因的细胞 embedding，
    计算两组平均 embedding 的：

        obs_dist   = || mean(E_group1) - mean(E_group2) ||_2
        obs_cosine = cos(mean(E_group1), mean(E_group2))

支持：
    --mode all        所有细胞一起计算
    --mode celltype   按细胞类型分别计算
    --mode both       两种都做（默认）
    --metric cosine      只输出 obs_cosine（默认）
    --metric euclidean   只输出 obs_dist
    --metric both        同时输出 obs_dist 和 obs_cosine

输出列只保留：
    tissue, mode, celltype, gene, group1, group2, [obs_dist], [obs_cosine]

用法：
    # Young vs Aged，所有细胞 + 分细胞类型，余弦相似度
    python get_cosine.py --group1 Young --group2 Aged --mode both --metric cosine

    # 欧氏距离
    python get_cosine.py --group1 Young --group2 Aged --mode both --metric euclidean

    # 两种都算
    python get_cosine.py --group1 Aged --group2 sEV --mode both --metric both

    # 只做所有细胞
    python get_cosine.py --group1 Young --group2 Aged --mode all

    # 只分析部分基因
    python get_cosine.py --group1 Young --group2 Aged --gene_list my_genes.txt
"""

import argparse
import pickle
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from tqdm import tqdm


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_H5_DIR = REPO_ROOT / "mywork" / "embeddings"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "mywork" / "embeddings" / "cosine"
DEFAULT_TOKEN_DICT = REPO_ROOT / "prior_knowledge" / "human_mouse_tokens.pickle"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute per-gene mean embedding cosine similarity or Euclidean distance"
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
        default="cosine",
        choices=["euclidean", "cosine", "both"],
        help="euclidean=欧氏距离；cosine=余弦相似度；both=两种都输出",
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
        help="每个基因在每组至少有多少个细胞才计算；默认 20",
    )
    parser.add_argument(
        "--max_genes",
        type=int,
        default=None,
        help="只计算检测细胞数最多的前 N 个基因；用于快速测试",
    )
    parser.add_argument(
        "--gene_list",
        default=None,
        help="只计算文件中的基因；每行一个 gene symbol 或 token id",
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
                continue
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


def compute_stats(e1, e2):
    mean1 = e1.mean(axis=0)
    mean2 = e2.mean(axis=0)

    obs_dist = float(np.linalg.norm(mean1 - mean2))
    denom = float(np.linalg.norm(mean1) * np.linalg.norm(mean2))
    obs_cosine = float(np.dot(mean1, mean2) / (denom + 1e-8))

    return obs_dist, obs_cosine


def analyze_one_dataset(
    h5_path,
    tissue,
    group1,
    group2,
    mode,
    metric,
    celltype_field,
    min_cells,
    normalize,
    in_memory,
    id2token,
    allowed_tokens=None,
    max_genes=None,
):
    rows = []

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

        gene_indices = np.arange(len(unique_tokens))
        if allowed_tokens is not None:
            mask = np.isin(
                unique_tokens, np.fromiter(allowed_tokens, dtype=np.int64)
            )
            gene_indices = gene_indices[mask]

        if max_genes is not None and len(gene_indices) > max_genes:
            counts = ends[gene_indices] - starts[gene_indices]
            gene_indices = gene_indices[np.argsort(-counts)[:max_genes]]

        if len(gene_indices) == 0:
            print("没有需要计算的基因")
            return pd.DataFrame()

        print("genes to compute :", len(gene_indices))
        print("cells            :", n_cells)
        print("positions        :", len(token_ids))

        emb_all = None
        if in_memory:
            print("loading /embeddings into RAM ...")
            emb_all = f["embeddings"][:]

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

            def add_row(mode_name, celltype_name, e1, e2):
                if len(e1) < min_cells or len(e2) < min_cells:
                    return
                obs_dist, obs_cosine = compute_stats(e1, e2)
                row = {
                    "tissue": tissue,
                    "mode": mode_name,
                    "celltype": celltype_name,
                    "gene": gene_name,
                    "group1": group1,
                    "group2": group2,
                }
                if metric in ("euclidean", "both"):
                    row["obs_dist"] = obs_dist
                if metric in ("cosine", "both"):
                    row["obs_cosine"] = obs_cosine
                rows.append(row)

            # 1) 所有细胞
            if mode in ("all", "both"):
                m1 = cell_groups == group1
                m2 = cell_groups == group2
                add_row("all", "ALL", emb[m1], emb[m2])

            # 2) 分细胞类型
            if mode in ("celltype", "both"):
                for ct in celltype_values:
                    mct = cell_types == ct
                    m1 = mct & (cell_groups == group1)
                    m2 = mct & (cell_groups == group2)
                    add_row("celltype", str(ct), emb[m1], emb[m2])

    if not rows:
        return pd.DataFrame()

    base_cols = [
        "tissue", "mode", "celltype", "gene", "group1", "group2",
    ]
    value_cols = []
    if metric in ("euclidean", "both"):
        value_cols.append("obs_dist")
    if metric in ("cosine", "both"):
        value_cols.append("obs_cosine")

    df = pd.DataFrame(rows)
    df = df[base_cols + value_cols]
    df = df.sort_values(
        ["mode", "celltype", "gene"], kind="stable"
    ).reset_index(drop=True)
    return df


def main():
    args = parse_args()

    h5_dir = Path(args.h5_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    token_dict_path = Path(args.token_dict).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.min_cells <= 0:
        raise ValueError("--min_cells 必须大于 0")
    if args.max_genes is not None and args.max_genes <= 0:
        raise ValueError("--max_genes 必须大于 0")

    token_dict, id2token = load_token_dict(str(token_dict_path))

    allowed_tokens = None
    if args.gene_list:
        allowed_tokens = load_gene_list(args.gene_list, token_dict)
        print("gene list tokens:", len(allowed_tokens))
        if not allowed_tokens:
            raise ValueError("gene_list 中没有解析到基因")

    h5_files = discover_h5(h5_dir, args.names)
    if not h5_files:
        raise RuntimeError("没有找到 .h5 文件")

    print("h5_dir        :", h5_dir)
    print("output_dir    :", output_dir)
    print("group1/group2 :", args.group1, "/", args.group2)
    print("mode          :", args.mode)
    print("metric        :", args.metric)
    print("min_cells     :", args.min_cells)

    for tissue, h5_path in h5_files:
        out_path = output_dir / (
            "%s_%s_vs_%s_%s.csv"
            % (tissue, args.group1, args.group2, args.metric)
        )

        if out_path.exists() and not args.overwrite:
            print("\n[skip] 已存在:", out_path, "（加 --overwrite 覆盖）")
            continue

        print("\n" + "=" * 90)
        print("processing:", tissue)
        print("h5        :", h5_path)
        print("output    :", out_path)

        df = analyze_one_dataset(
            h5_path=h5_path,
            tissue=tissue,
            group1=args.group1,
            group2=args.group2,
            mode=args.mode,
            metric=args.metric,
            celltype_field=args.celltype_field,
            min_cells=args.min_cells,
            normalize=args.normalize,
            in_memory=args.in_memory,
            id2token=id2token,
            allowed_tokens=allowed_tokens,
            max_genes=args.max_genes,
        )

        if df.empty:
            print("没有通过 min_cells 的基因，跳过写入")
            continue

        df.to_csv(out_path, index=False)
        print("rows :", len(df))
        print("saved:", out_path)

    print("\ndone.")


if __name__ == "__main__":
    main()
