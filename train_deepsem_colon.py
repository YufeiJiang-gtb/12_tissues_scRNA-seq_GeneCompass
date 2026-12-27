#!/usr/bin/env python
# coding: utf-8
"""
适配小鼠 aging 数据的 DeepSEM 训练脚本（组织由 --tissue 或 --h5ad 推断）。

流程：
  1. 读 h5ad/<tissue>.h5ad（原始 counts）
  2. 选基因：
       - <tissue>_AY_top_genes.csv 中的 symbol 作为“TF”列表
       - <tissue>_target_genes.csv 中的 symbol 作为“target genes”列表
       - 节点 = TF ∪ target genes
       - 若 --target_csv 设为空，则退回在 HDF5 覆盖的基因中选 HVG
  3. 对 Young / Aged / sEV 分别保存表达矩阵 h5ad（log-normalized，dense）
  4. 生成 DeepSEM 需要的 TF-target 文件（Gene1=TF, Gene2=所有节点）
  5. 对每个组调用 DeepSEM：
       - GeneCompass embedding 直接读 mywork/embeddings/<tissue>.h5（方案 B）
       - 只使用当前 group 的细胞计算 gene mean embedding
       - 余弦相似度 top 500000 pairs 作为边先验
       - DeepSEM 学习 adj_A，最后输出 GRN_inference_result_*.tsv

用法：
  # 先只准备数据、检查基因选择
  python train_deepsem_colon.py --prepare_only

  # 完整训练三个组（Colon）
  python train_deepsem_colon.py --tissue Colon --n_epochs 100

  # 其他组织：例如 Fat
  python train_deepsem_colon.py --tissue Fat --n_epochs 100

  # 快速测试（每个组只用部分细胞，少量 epoch）
  python train_deepsem_colon.py --max_cells 500 --n_epochs 3 \
      --out_dir mywork/deepsem/Colon_smoke

输出：
  <out_dir>/
    data/<tissue>_Young.h5ad
    data/<tissue>_Aged.h5ad
    data/<tissue>_sEV.h5ad
    tf_target_pairs.csv
    selected_genes.txt
    tf_genes.txt
    run_meta.json
    deepsem_epoch_metrics.csv       # 每组每个 epoch 的 loss / 边数 / top-k Jaccard
    grn/<tissue>_Young/GRN_inference_result_*.tsv
    grn/<tissue>_Aged/GRN_inference_result_*.tsv
    grn/<tissue>_sEV/GRN_inference_result_*.tsv
"""

import argparse
import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse


REPO_ROOT = Path(__file__).resolve().parent
GRN_DIR = REPO_ROOT / "downstream_tasks" / "grn_inference"
DEEPSEM_DIR = GRN_DIR / "DeepSEM-master"

# 让 DeepSEM 里的 from grn_inference import EmbeddingGenerator 能找到
sys.path.insert(0, str(REPO_ROOT / "downstream_tasks"))
sys.path.insert(0, str(GRN_DIR))
sys.path.insert(0, str(DEEPSEM_DIR))


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prepare a mouse tissue dataset and train DeepSEM per group"
    )
    parser.add_argument(
        "--tissue",
        default=None,
        help=(
            "组织名，例如 Colon / Fat；不传时从 --h5ad 文件名推断。"
            "输出文件使用 <tissue> 作为前缀，不再固定 Colon"
        ),
    )
    parser.add_argument(
        "--h5ad",
        default=None,
        help="原始 h5ad；默认 <aging>/h5ad/<tissue>.h5ad",
    )
    parser.add_argument(
        "--embeddings_h5",
        default=None,
        help="get_embedding.py 生成的 HDF5；默认 mywork/embeddings/<tissue>.h5",
    )
    parser.add_argument(
        "--tf_csv",
        default=None,
        help="TF 列表 CSV；默认 mywork/embeddings/embedding_diff/results/<tissue>_AY_top_genes.csv",
    )
    parser.add_argument(
        "--target_csv",
        default=None,
        help=(
            "target genes CSV；默认 mywork/embeddings/embedding_diff/results/<tissue>_target_genes.csv；"
            "设为空字符串时退回 HVG 方式"
        ),
    )
    parser.add_argument(
        "--out_dir",
        default=None,
        help="输出根目录；默认 mywork/deepsem/<tissue>",
    )
    parser.add_argument(
        "--n_hvg",
        type=int,
        default=2000,
        help="仅在 --target_csv 为空时使用：高变基因数量",
    )
    parser.add_argument(
        "--groups",
        default="Young,Aged,sEV",
        help="要训练的组，逗号分隔",
    )
    parser.add_argument(
        "--top_pairs",
        type=int,
        default=500000,
        help="GeneCompass 余弦 top pairs 数量，默认 500000",
    )
    parser.add_argument(
        "--cosine_threshold",
        type=float,
        default=None,
        help=(
            "如果设置（例如 0.4），则改用余弦相似度阈值建边，"
            "忽略 top_pairs；与 top_pairs 二选一"
        ),
    )
    parser.add_argument(
        "--jaccard_topk",
        type=int,
        default=1000,
        help="每个 epoch 取权重最高的前 K 条边计算与上一 epoch 的 Jaccard；默认 1000",
    )
    parser.add_argument(
        "--metrics_file",
        default=None,
        help="epoch 指标 CSV；默认 <out_dir>/deepsem_epoch_metrics.csv，所有组追加到同一个文件",
    )
    parser.add_argument(
        "--max_cells",
        type=int,
        default=None,
        help="每个组最多用多少细胞（用于快速测试）；默认全部",
    )
    parser.add_argument(
        "--drop_negative_edges",
        action="store_true",
        help="默认保留负权边；加此参数才会丢弃负权边",
    )
    parser.add_argument("--n_epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--alpha", type=float, default=100)
    parser.add_argument("--beta", type=float, default=1)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--lr_step_size", type=float, default=0.99)
    parser.add_argument("--gamma", type=float, default=0.95)
    parser.add_argument("--n_hidden", type=int, default=128)
    parser.add_argument("--K", type=int, default=1)
    parser.add_argument("--K1", type=int, default=1)
    parser.add_argument("--K2", type=int, default=2)
    parser.add_argument("--seed", type=int, default=4)
    parser.add_argument(
        "--prepare_only",
        action="store_true",
        help="只生成 h5ad / TF-target 文件，不训练 DeepSEM",
    )
    return parser.parse_args()


def load_symbols_from_csv(csv_path):
    df = pd.read_csv(csv_path)
    if "symbol" in df.columns:
        symbols = df["symbol"]
    else:
        # 兼容最后一列就是 symbol 的情况
        symbols = df.iloc[:, -1]
    symbols = [str(x).strip() for x in symbols.dropna().tolist()]
    return list(dict.fromkeys([x for x in symbols if x]))


def resolve_tissue_paths(args):
    """根据 --tissue / --h5ad / 显式路径解析所有路径和输出前缀。"""
    if args.h5ad:
        h5ad_path = Path(args.h5ad).expanduser()
    else:
        tissue_hint = args.tissue or "Colon"
        h5ad_path = REPO_ROOT.parents[1] / "h5ad" / ("%s.h5ad" % tissue_hint)

    tissue = args.tissue.strip() if args.tissue else h5ad_path.stem
    args.tissue = tissue

    if args.embeddings_h5:
        embeddings_h5 = Path(args.embeddings_h5).expanduser()
    else:
        embeddings_h5 = REPO_ROOT / "mywork" / "embeddings" / ("%s.h5" % tissue)

    results_dir = REPO_ROOT / "mywork" / "embeddings" / "embedding_diff" / "results"
    if args.tf_csv is None:
        tf_csv = results_dir / ("%s_AY_top_genes.csv" % tissue)
    else:
        tf_csv = Path(args.tf_csv).expanduser() if args.tf_csv else None

    if args.target_csv is None:
        target_csv = results_dir / ("%s_target_genes.csv" % tissue)
    else:
        target_csv = args.target_csv.strip()

    if args.out_dir:
        out_dir = Path(args.out_dir).expanduser()
    else:
        out_dir = REPO_ROOT / "mywork" / "deepsem" / tissue

    args.h5ad = str(h5ad_path)
    args.embeddings_h5 = str(embeddings_h5)
    args.tf_csv = str(tf_csv) if tf_csv else ""
    args.target_csv = str(target_csv) if target_csv else ""
    args.out_dir = str(out_dir)
    return args


def prepare_data(args):
    out_dir = Path(args.out_dir).expanduser().resolve()
    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    # 延迟 import，保证 sys.path 已经设置
    from grn_inference import EmbeddingGenerator

    # HDF5 里存在的 mouse symbol
    _, h5_symbol_to_token = EmbeddingGenerator.get_h5_gene_map(
        args.embeddings_h5
    )
    h5_symbols = set(h5_symbol_to_token.keys())
    print("H5 symbols       :", len(h5_symbols))

    tf_symbols = load_symbols_from_csv(args.tf_csv)
    tf_in_h5 = [g for g in tf_symbols if g in h5_symbols]
    print("TF total         :", len(tf_symbols))
    print("TF in H5         :", len(tf_in_h5))

    # 读表达矩阵，做和普通 scRNA-seq 一致的 log-normalization
    adata = ad.read_h5ad(str(args.h5ad))
    print("h5ad shape       :", adata.shape)
    if "group" not in adata.obs.columns:
        raise KeyError("h5ad 缺少 obs['group']")

    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)

    # 只在 H5 embedding 覆盖的基因里做 HVG，保证选出的节点都有 embedding
    h5_genes_in_adata = [
        str(g) for g in adata.var_names if str(g) in h5_symbols
    ]
    print("H5 genes in h5ad :", len(h5_genes_in_adata))

    adata_h5 = adata[:, h5_genes_in_adata].copy()
    adata_h5_var_set = set(adata_h5.var_names.astype(str))

    if args.target_csv:
        target_symbols = load_symbols_from_csv(args.target_csv)
        target_genes = [
            g for g in target_symbols
            if g in h5_symbols and g in adata_h5_var_set
        ]
        target_source = "target_csv"
        print("Target CSV       :", args.target_csv)
        print("Target total     :", len(target_symbols))
        print("Target in H5+h5ad :", len(target_genes))
    else:
        n_top = min(args.n_hvg, adata_h5.n_vars)
        sc.pp.highly_variable_genes(
            adata_h5,
            n_top_genes=n_top,
            flavor="seurat",
        )
        target_genes = adata_h5.var_names[
            adata_h5.var["highly_variable"]
        ].astype(str).tolist()
        target_source = "hvg"
        print("HVG selected     :", len(target_genes))

    # 节点 = TF ∪ target genes
    selected = list(dict.fromkeys(tf_in_h5 + target_genes))
    selected = [g for g in selected if g in adata_h5_var_set]
    tf_selected = [g for g in tf_in_h5 if g in set(selected)]

    print("TF selected      :", len(tf_selected))
    print("Nodes total      :", len(selected))
    if len(selected) > 3000:
        print(
            "警告: 节点数 %d 较大，DeepSEM 的 adj_A 是 G×G 且需要矩阵求逆；"
            "可能很慢/占显存，建议确认是否真的要用全部 target genes"
            % len(selected)
        )
    if not tf_selected:
        raise RuntimeError("没有 TF 基因同时存在于 TF CSV、h5ad 和 H5 embedding 中")
    if len(selected) < 20:
        raise RuntimeError("节点数太少: %d" % len(selected))

    adata_sel = adata_h5[:, selected].copy()

    # 保存 selected / TF 列表
    with open(out_dir / "selected_genes.txt", "w", encoding="utf-8") as f:
        for g in selected:
            f.write(g + "\n")
    with open(out_dir / "tf_genes.txt", "w", encoding="utf-8") as f:
        for g in tf_selected:
            f.write(g + "\n")

    # DeepSEM 需要一个 Gene1/Gene2 的 Ground_Truth 文件。
    # 这里没有 ground truth，用 TF × 所有节点 构造：
    #   Gene1 = TF，Gene2 = selected nodes
    # 这样 TFmask 正确限制 TF -> target，evaluation 不使用。
    tf_rows = []
    for tf in tf_selected:
        for target in selected:
            if tf != target:
                tf_rows.append((tf, target))
    net_df = pd.DataFrame(tf_rows, columns=["Gene1", "Gene2"])
    # DeepSEM 里是 pd.read_csv(..., header=0) 默认逗号分隔，所以这里写 CSV
    net_file = out_dir / "tf_target_pairs.csv"
    net_df.to_csv(net_file, index=False)
    print("TF-target pairs  :", len(net_df), "->", net_file)

    groups = [x.strip() for x in args.groups.split(",") if x.strip()]
    actual_groups = set(adata_sel.obs["group"].astype(str).unique())
    missing_groups = [g for g in groups if g not in actual_groups]
    if missing_groups:
        raise ValueError("h5ad 中缺少组: %s；可用: %s" % (
            missing_groups, sorted(actual_groups)))

    data_files = {}
    rng = np.random.default_rng(args.seed)

    for group in groups:
        sub = adata_sel[
            adata_sel.obs["group"].astype(str) == group
        ].copy()

        if args.max_cells is not None and len(sub) > args.max_cells:
            idx = rng.choice(len(sub), size=args.max_cells, replace=False)
            idx = np.sort(idx)
            sub = sub[idx].copy()

        # DeepSEM 里 data.X 会做 numpy 运算，存成 dense 更稳
        if sparse.issparse(sub.X):
            sub.X = sub.X.toarray()
        else:
            sub.X = np.asarray(sub.X)

        out_h5ad = data_dir / ("%s_%s.h5ad" % (args.tissue, group))
        sub.write_h5ad(out_h5ad)
        data_files[group] = str(out_h5ad)
        print("group %-5s cells=%d -> %s" % (
            group, sub.n_obs, out_h5ad))

    meta = {
        "tissue": args.tissue,
        "h5ad": str(Path(args.h5ad).resolve()),
        "embeddings_h5": str(Path(args.embeddings_h5).resolve()),
        "tf_csv": str(Path(args.tf_csv).resolve()),
        "target_csv": args.target_csv if args.target_csv else None,
        "target_source": target_source,
        "n_targets_requested": int(len(target_symbols)) if args.target_csv else int(args.n_hvg),
        "n_targets_actual": int(len(target_genes)),
        "n_tf": int(len(tf_selected)),
        "n_nodes": int(len(selected)),
        "net_file": str(net_file),
        "data_files": data_files,
        "groups": groups,
        "max_cells": args.max_cells,
        "top_pairs": args.top_pairs,
        "cosine_threshold": args.cosine_threshold,
        "keep_negative_edges": bool(not args.drop_negative_edges),
    }
    with open(out_dir / "run_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    return out_dir, data_files, str(net_file), groups


def train(args):
    from DeepSEM_cell_type_non_specific_GRN_model import non_celltype_GRN_model

    out_dir, data_files, net_file, groups = prepare_data(args)
    if args.prepare_only:
        print("prepare_only=True，结束")
        return

    for group in groups:
        save_dir = out_dir / "grn" / ("%s_%s" % (args.tissue, group))
        save_dir.mkdir(parents=True, exist_ok=True)

        opt = argparse.Namespace(
            n_epochs=args.n_epochs,
            task="non_celltype_GRN",
            setting="custom",
            batch_size=args.batch_size,
            data_file=data_files[group],
            net_file=net_file,
            alpha=args.alpha,
            beta=args.beta,
            lr=args.lr,
            lr_step_size=args.lr_step_size,
            gamma=args.gamma,
            n_hidden=args.n_hidden,
            K=args.K,
            K1=args.K1,
            K2=args.K2,
            save_name=str(save_dir),
            model="GeneCompass_cls_new",
            Path=str(REPO_ROOT),
            dataset_path=str(args.embeddings_h5),
            checkpoint_path="",
            get_emb=False,
            emb_file_path=None,
            prior_embedding_path=None,
            # 新增给 EmbeddingGenerator.get_GeneCompass_cls_new_embedding
            group=group,
            top_pairs=args.top_pairs,
            cosine_threshold=args.cosine_threshold,
            keep_negative_edges=not args.drop_negative_edges,
            jaccard_topk=args.jaccard_topk,
            metrics_file=str(
                Path(args.metrics_file).expanduser().resolve()
                if args.metrics_file
                else out_dir / "deepsem_epoch_metrics.csv"
            ),
            seed=args.seed,
        )

        print("\n" + "#" * 90)
        print("Training DeepSEM: %s / %s" % (args.tissue, group))
        print("data_file :", opt.data_file)
        print("net_file  :", opt.net_file)
        print("save_name :", opt.save_name)
        print("n_epochs  :", opt.n_epochs)
        print("#" * 90)

        model = non_celltype_GRN_model(opt)
        model.train_model()

        print("Finished:", group)


def main():
    args = parse_args()
    args = resolve_tissue_paths(args)
    train(args)


if __name__ == "__main__":
    main()
