#!/usr/bin/env python
# coding: utf-8
"""
从 h5ad 原始文件提取 GeneCompass per-cell / per-gene embedding，并保存为
ragged HDF5（只存非零位置、float16）。

下采样规则：
  - 默认对细胞数 > 27000 的组织，按 group × abbreviation 分层等比例下采样
    到 27000 个细胞左右；
  - 默认每个非空分层至少保留 0 个细胞（--min_per_stratum 0），如需避免稀有细胞类型
    被完全丢掉，可以设为 > 0；
  - 随机种子默认 42。

HDF5 结构（每个组织一个文件）：
    /embeddings       float16  [M, H]   所有细胞非零位置的 embedding
    /token_ids        int32    [M]      每个位置对应的基因 token id
    /offsets          int64    [N+1]    第 i 个细胞在 [offsets[i], offsets[i+1])
    /lengths          int32    [N]      每个细胞实际基因数
    /source_indices   int64    [N]      细胞在原始 h5ad 中的行号
    /cell_ids         string   [N]      h5ad obs_names
    /groups           string   [N]      Young / Aged / sEV
    /abbreviations    string   [N]      细胞类型缩写
    /clusters         string   [N]      细胞类型全名
    /orig_idents      string   [N]      样本名，例如 Colon_1
    /tissues          string   [N]      组织名

用法：
    # 先小规模测试一个组织
    python get_embedding.py --names Colon --max_cells 200 --device cuda:0

    # 正式处理所有组织
    python get_embedding.py --device cuda:0 --batch_size 8

    # 指定目标细胞数（默认 27000）
    python get_embedding.py --target_cells 27000 --device cuda:0

    # 覆盖已有结果
    python get_embedding.py --overwrite --device cuda:0

后台运行：
    mkdir -p logs
    nohup env LD_LIBRARY_PATH=/home/s502025300013/anaconda3/envs/GeneCompass/lib:$LD_LIBRARY_PATH \
      python get_embedding.py --device cuda:0 --batch_size 8 \
      > logs/get_embedding.log 2>&1 &

之后读取某个细胞：
    import h5py
    with h5py.File("scdata/output/embeddings/Colon.h5", "r") as f:
        offsets = f["offsets"][:]
        i = 0
        s, e = int(offsets[i]), int(offsets[i + 1])
        token_ids = f["token_ids"][s:e]          # [length_i]
        emb = f["embeddings"][s:e]               # [length_i, 768] float16
        group = f["groups"].asstr()[i]           # Young/Aged/sEV
        cell_type = f["abbreviations"].asstr()[i]
"""

import argparse
import json
import pickle
import sys
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path

import anndata as ad
import h5py
import numpy as np
import torch
from scipy import sparse
from tqdm import tqdm

# 保证从任意目录运行都能 import 到仓库里的 genecompass
REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from genecompass import BertForMaskedLM
from genecompass.utils import load_prior_embedding


DEFAULT_H5AD_DIR = REPO_ROOT.parents[1] / "h5ad"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "mywork" / "embeddings"
DEFAULT_TOKEN_DICT = REPO_ROOT / "prior_knowledge" / "human_mouse_tokens.pickle"
DEFAULT_NAME_DICT = REPO_ROOT / "scdata" / "Gene_id_name_dict1_mouse.pickle"
DEFAULT_MEDIAN_DICT = REPO_ROOT / "scdata" / "dict" / "mouse_gene_median_sc.pickle"
DEFAULT_FINAL_MODEL = REPO_ROOT / "outputs" / "continue_GeneCompass_Base_merged" / "checkpoint-16515"
DEFAULT_BASE_MODEL = REPO_ROOT / "pretrained_models" / "GeneCompass_Base"


def default_checkpoint():
    if DEFAULT_FINAL_MODEL.exists():
        return str(DEFAULT_FINAL_MODEL)
    return str(DEFAULT_BASE_MODEL)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract per-cell GeneCompass embeddings from h5ad into ragged HDF5"
    )
    parser.add_argument(
        "--h5ad_dir",
        default=str(DEFAULT_H5AD_DIR),
        help="原始 h5ad 目录，默认 /home/s502025300013/single_cell/aging/h5ad",
    )
    parser.add_argument(
        "--output_dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="HDF5 输出目录，默认 mywork/embeddings",
    )
    parser.add_argument(
        "--checkpoint",
        default=default_checkpoint(),
        help="GeneCompass 模型目录，默认优先用继续预训练 checkpoint-16515 (epoch3)",
    )
    parser.add_argument(
        "--token_dict",
        default=str(DEFAULT_TOKEN_DICT),
        help="token 字典 pickle，必须和 checkpoint 的 vocab_size 一致",
    )
    parser.add_argument(
        "--name_dict",
        default=str(DEFAULT_NAME_DICT),
        help="gene symbol -> Ensembl ID 的字典",
    )
    parser.add_argument(
        "--median_dict",
        default=str(DEFAULT_MEDIAN_DICT),
        help="gene ID -> median 的字典，用于和训练时一致的归一化",
    )
    parser.add_argument(
        "--names",
        default=None,
        help="只处理指定组织，逗号分隔，例如 Colon,Fat,Heart",
    )
    parser.add_argument(
        "--exclude",
        default="test",
        help="默认跳过的 h5ad 文件（不含 .h5ad），默认 test",
    )
    parser.add_argument(
        "--target_cells",
        type=int,
        default=27000,
        help="超过这个细胞数的组织下采样到该数量；<=0 表示不下采样",
    )
    parser.add_argument(
        "--min_per_stratum",
        type=int,
        default=0,
        help="每个 group×abbreviation 分层至少保留多少细胞；默认 0",
    )
    parser.add_argument("--seed", type=int, default=42, help="下采样随机种子")
    parser.add_argument(
        "--max_cells",
        type=int,
        default=None,
        help="每个组织最多处理多少细胞；用于快速测试，默认不限制",
    )
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=2048,
        help="每个细胞最多保留多少个基因，默认 2048",
    )
    parser.add_argument("--batch_size", type=int, default=32, help="前向 batch size")
    parser.add_argument(
        "--device",
        default="auto",
        help="auto / cpu / cuda / cuda:0 / cuda:1 ...",
    )
    parser.add_argument(
        "--compression",
        default="lzf",
        choices=["lzf", "gzip", "none"],
        help="HDF5 压缩方式，默认 lzf",
    )
    parser.add_argument(
        "--species",
        type=int,
        default=1,
        help="物种：0=human，1=mouse；默认 1",
    )
    parser.add_argument(
        "--group_col",
        default="group",
        help="h5ad obs 中的组别列，默认 group",
    )
    parser.add_argument(
        "--celltype_col",
        default="abbreviation",
        help="h5ad obs 中的细胞类型列，默认 abbreviation",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="如果输出 .h5 已存在，是否覆盖；默认跳过",
    )
    parser.add_argument(
        "--manifest_name",
        default="manifest.json",
        help="manifest 文件名；多进程并行时请给每个进程不同名字",
    )
    return parser.parse_args()


def get_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def discover_h5ad(h5ad_dir, names=None, exclude="test"):
    if not h5ad_dir.exists():
        raise FileNotFoundError("h5ad_dir 不存在: %s" % h5ad_dir)

    if names:
        wanted = []
        for x in names.split(","):
            x = x.strip()
            if not x:
                continue
            if x.endswith(".h5ad"):
                x = x[:-5]
            wanted.append(x)
        result = []
        for name in wanted:
            path = h5ad_dir / (name + ".h5ad")
            if not path.exists():
                raise FileNotFoundError("h5ad 不存在: %s" % path)
            result.append((name, path))
        return result

    exclude_set = {x.strip() for x in exclude.split(",") if x.strip()}
    result = []
    for path in sorted(h5ad_dir.glob("*.h5ad")):
        name = path.stem
        if name in exclude_set:
            continue
        result.append((name, path))
    return result


def load_mappings(name_dict_path, token_dict_path, median_dict_path):
    with open(name_dict_path, "rb") as f:
        name2id = pickle.load(f)
    with open(token_dict_path, "rb") as f:
        token_dict = pickle.load(f)
    with open(median_dict_path, "rb") as f:
        median_dict = pickle.load(f)
    return name2id, token_dict, median_dict


def load_model(checkpoint_path, token_dict_path, device):
    with open(token_dict_path, "rb") as f:
        token_dictionary = pickle.load(f)

    print("loading prior knowledge ...")
    prior = load_prior_embedding(token_dictionary_or_path=token_dict_path)
    knowledges = {
        "promoter": prior[0],
        "co_exp": prior[1],
        "gene_family": prior[2],
        "peca_grn": prior[3],
        "homologous_gene_human2mouse": prior[4],
    }

    print("loading model:", checkpoint_path)
    model = BertForMaskedLM.from_pretrained(
        checkpoint_path,
        knowledges=knowledges,
        ignore_mismatched_sizes=False,
    )
    model.eval()
    model.to(device)

    if model.config.vocab_size != len(token_dictionary):
        raise ValueError(
            "vocab_size 不一致: model=%d, token_dict=%d"
            % (model.config.vocab_size, len(token_dictionary))
        )

    print("model vocab_size :", model.config.vocab_size)
    print("model hidden_size:", model.config.hidden_size)
    print("use_cls_token    :", getattr(model.config, "use_cls_token", False))

    return model, token_dictionary


def map_h5ad_genes(adata, name2id, token_dict, median_dict):
    """
    把 h5ad 的 var_names（通常是 mouse gene symbol）映射到 token id。

    返回：
        kept_cols : np.ndarray  保留的 h5ad 列索引
        token_ids : np.ndarray  对应的 token id
        medians   : np.ndarray  对应的 gene median
    """
    kept_cols = []
    token_ids = []
    medians = []
    seen_gene_ids = set()

    for col, name in enumerate(adata.var_names):
        name = str(name)

        if name.startswith("ENSMUSG"):
            gene_id = name.split(".")[0]
        elif name.startswith("ENSG"):
            gene_id = name.split(".")[0]
        else:
            gene_id = name2id.get(name)

        if gene_id is None:
            continue
        if gene_id not in token_dict:
            continue
        if gene_id in seen_gene_ids:
            continue

        seen_gene_ids.add(gene_id)
        kept_cols.append(col)
        token_ids.append(int(token_dict[gene_id]))

        median = float(median_dict.get(gene_id, 1.0))
        if not np.isfinite(median) or median <= 0:
            median = 1.0
        medians.append(median)

    if not kept_cols:
        raise ValueError("没有任何基因能映射到 token 字典")

    return (
        np.asarray(kept_cols, dtype=np.int64),
        np.asarray(token_ids, dtype=np.int32),
        np.asarray(medians, dtype=np.float32),
    )


def stratified_downsample_indices(
    obs,
    group_col,
    celltype_col,
    target_cells,
    min_per_stratum=0,
    seed=42,
):
    """
    按 group × celltype 分层，等比例下采样到 target_cells 左右。

    - 只对 n_obs > target_cells 的组织生效；
    - 每个非空分层默认至少保留 min_per_stratum 个细胞；
    - 使用 largest-remainder 思路分配，尽量保持比例。
    """
    n_obs = len(obs)
    if target_cells is None or target_cells <= 0 or n_obs <= target_cells:
        return np.arange(n_obs, dtype=np.int64)

    groups = obs[group_col].astype(object).fillna("NA").astype(str).to_numpy()
    celltypes = obs[celltype_col].astype(object).fillna("NA").astype(str).to_numpy()
    strata = np.asarray(
        ["%s||%s" % (g, c) for g, c in zip(groups, celltypes)],
        dtype=object,
    )

    unique_strata, counts = np.unique(strata, return_counts=True)
    n_strata = len(unique_strata)

    alloc = np.zeros(n_strata, dtype=np.int64)

    # 每个分层至少保留 min_per_stratum，但不能超过该分层细胞数
    if min_per_stratum > 0:
        min_each = min(min_per_stratum, max(1, target_cells // n_strata))
        alloc = np.minimum(min_each, counts)

    remaining = target_cells - int(alloc.sum())

    # target 比分层数还小：只给最大的若干个分层各 1 个
    if remaining < 0:
        alloc[:] = 0
        order = np.argsort(-counts)
        alloc[order[:target_cells]] = 1
        remaining = 0

    # 剩余名额按“剩余容量”比例分配
    while remaining > 0:
        capacity = counts - alloc
        cap_sum = int(capacity.sum())
        if cap_sum <= 0:
            break

        quotas = capacity * (remaining / cap_sum)
        add = np.floor(quotas).astype(np.int64)
        add = np.minimum(add, capacity)
        add_sum = int(add.sum())

        if add_sum == 0:
            # 按小数部分从大到小，一人一个
            frac = quotas - np.floor(quotas)
            order = np.argsort(-frac)
            for idx in order:
                if remaining <= 0:
                    break
                if alloc[idx] < counts[idx]:
                    alloc[idx] += 1
                    remaining -= 1
            break

        alloc += add
        remaining -= add_sum

    # 如果还有剩余，补给容量最大的分层
    if remaining > 0:
        for idx in np.argsort(-counts):
            if remaining <= 0:
                break
            take = min(remaining, int(counts[idx] - alloc[idx]))
            alloc[idx] += take
            remaining -= take

    rng = np.random.default_rng(seed)
    chosen = []

    for stratum, n_take in zip(unique_strata, alloc):
        idx = np.flatnonzero(strata == stratum)
        n_take = int(n_take)
        if n_take <= 0:
            continue
        if n_take >= len(idx):
            chosen.extend(idx.tolist())
        else:
            chosen.extend(
                rng.choice(idx, size=n_take, replace=False).tolist()
            )

    chosen = np.asarray(sorted(chosen), dtype=np.int64)

    print("downsample: %d -> %d cells, %d strata" % (
        n_obs, len(chosen), n_strata))
    print("  selected group counts:",
          dict(Counter(groups[chosen])))
    print("  selected celltype counts:",
          dict(Counter(celltypes[chosen])))

    return chosen


def h5ad_to_ragged(
    adata,
    selected_indices,
    kept_cols,
    token_ids,
    medians,
    max_seq_len=2048,
):
    """
    把选中的 h5ad 细胞转成 ragged input_ids / values。

    归一化与训练时一致：
        counts / gene_median
        log2(1 + x)
    然后按表达量降序，最多保留 max_seq_len 个非零基因。
    """
    X = adata.X[selected_indices]
    X = X[:, kept_cols]

    if sparse.issparse(X):
        X = X.tocsr()
    else:
        X = np.asarray(X)

    input_ids_list = []
    values_list = []
    used_positions = []

    for pos in tqdm(range(len(selected_indices)), desc="preprocess cells"):
        row = X[pos]
        if sparse.issparse(row):
            row = row.toarray().ravel()
        else:
            row = np.asarray(row).ravel()

        row = row.astype(np.float32, copy=False) / medians
        np.log2(1.0 + row, out=row)

        nz = np.flatnonzero(row)
        if nz.size == 0:
            continue

        order = nz[np.argsort(row[nz])[::-1]]
        if order.size > max_seq_len:
            order = order[:max_seq_len]

        input_ids_list.append(token_ids[order].astype(np.int32))
        values_list.append(row[order].astype(np.float32))
        used_positions.append(pos)

    return input_ids_list, values_list, np.asarray(used_positions, dtype=np.int64)


def save_ragged_embeddings_hdf5(
    input_ids_list,
    values_list,
    metadata,
    output_path,
    model,
    batch_size=32,
    device="cuda",
    compression="lzf",
    species_value=1,
    overwrite=False,
    source_h5ad=None,
    checkpoint_path=None,
    token_dict_path=None,
    attrs=None,
):
    """
    对 ragged 的 input_ids / values 做 forward，并写入 HDF5。

    input_ids_list[i] : 1D int array，长度 = 细胞 i 的实际基因数
    values_list[i]    : 1D float array，与 input_ids_list[i] 对齐
    metadata          : dict，所有值都是长度 N 的 list
    """
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError("输出已存在: %s" % output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n_cells = len(input_ids_list)
    if n_cells == 0:
        raise ValueError("没有可写入的细胞")
    if len(values_list) != n_cells:
        raise ValueError("input_ids_list 和 values_list 长度不一致")

    hidden_size = int(model.config.hidden_size)
    lengths = np.asarray([len(x) for x in input_ids_list], dtype=np.int64)
    total_positions = int(lengths.sum())
    if total_positions <= 0:
        raise ValueError("total_positions = 0")

    use_cls_token = bool(getattr(model.config, "use_cls_token", False))

    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    if compression == "none":
        compression_kwargs = {"compression": None}
    elif compression == "gzip":
        compression_kwargs = {"compression": "gzip", "compression_opts": 4}
    else:
        compression_kwargs = {"compression": "lzf"}

    print("\n" + "=" * 90)
    print("output       :", output_path)
    print("cells        :", n_cells)
    print("positions    :", total_positions)
    print("hidden_size  :", hidden_size)
    print("compression  :", compression)
    print("=" * 90)

    with h5py.File(tmp_path, "w") as f:
        emb_ds = f.create_dataset(
            "embeddings",
            shape=(total_positions, hidden_size),
            dtype="float16",
            chunks=(min(4096, max(total_positions, 1)), hidden_size),
            **compression_kwargs,
        )
        token_ds = f.create_dataset(
            "token_ids",
            shape=(total_positions,),
            dtype="int32",
            chunks=(min(65536, max(total_positions, 1)),),
            **compression_kwargs,
        )
        offset_ds = f.create_dataset("offsets", shape=(n_cells + 1,), dtype="int64")
        length_ds = f.create_dataset("lengths", data=lengths.astype(np.int32))

        # 写入 metadata
        for key, values in metadata.items():
            if key == "source_indices":
                f.create_dataset(key, data=np.asarray(values, dtype=np.int64))
            else:
                arr = np.asarray([str(x) for x in values], dtype=object)
                f.create_dataset(
                    key,
                    data=arr,
                    dtype=h5py.string_dtype(encoding="utf-8"),
                )

        offset_ds[0] = 0
        cur = 0
        n_batches = (n_cells + batch_size - 1) // batch_size

        for start in tqdm(range(0, n_cells, batch_size), total=n_batches, desc=output_path.stem):
            end = min(start + batch_size, n_cells)
            batch_len = end - start
            max_len = int(lengths[start:end].max())

            if max_len <= 0:
                for i in range(batch_len):
                    offset_ds[start + i + 1] = cur
                continue

            input_ids = torch.zeros(
                (batch_len, max_len), dtype=torch.long, device=device
            )
            values = torch.zeros(
                (batch_len, max_len), dtype=torch.float32, device=device
            )
            attention_mask = torch.zeros(
                (batch_len, max_len), dtype=torch.long, device=device
            )

            for i in range(batch_len):
                length = int(lengths[start + i])
                if length <= 0:
                    continue
                input_ids[i, :length] = torch.as_tensor(
                    input_ids_list[start + i], dtype=torch.long, device=device
                )
                values[i, :length] = torch.as_tensor(
                    values_list[start + i], dtype=torch.float32, device=device
                )
                attention_mask[i, :length] = 1

            species = torch.full(
                (batch_len, 1), int(species_value), dtype=torch.long, device=device
            )

            with torch.inference_mode():
                hidden = model.bert(
                    input_ids=input_ids,
                    values=values,
                    attention_mask=attention_mask,
                    species=species,
                )[0]

            if use_cls_token:
                hidden = hidden[:, 1:, :]

            batch_token_ids = []
            batch_embeddings = []
            batch_lengths = []

            for i in range(batch_len):
                length = int(lengths[start + i])
                if length <= 0:
                    batch_lengths.append(0)
                    continue
                ids = input_ids[i, :length].detach().cpu().numpy().astype(np.int32)
                emb = hidden[i, :length].to(torch.float16).cpu().numpy()
                batch_token_ids.append(ids)
                batch_embeddings.append(emb)
                batch_lengths.append(length)

            batch_total = int(sum(batch_lengths))
            if batch_total > 0:
                token_ds[cur:cur + batch_total] = np.concatenate(
                    batch_token_ids, axis=0
                )
                emb_ds[cur:cur + batch_total] = np.concatenate(
                    batch_embeddings, axis=0
                )

            running = cur
            for i, length in enumerate(batch_lengths):
                running += length
                offset_ds[start + i + 1] = running
            cur = running

        if cur != total_positions:
            print("warning: cur=%d != total_positions=%d, resizing" % (
                cur, total_positions))
            emb_ds.resize((cur, hidden_size))
            token_ds.resize((cur,))
            total_positions = cur

        f.attrs["num_cells"] = int(n_cells)
        f.attrs["num_positions"] = int(total_positions)
        f.attrs["hidden_size"] = int(hidden_size)
        f.attrs["dtype"] = "float16"
        f.attrs["species"] = int(species_value)
        f.attrs["use_cls_token"] = bool(use_cls_token)
        f.attrs["source_h5ad"] = str(source_h5ad) if source_h5ad is not None else ""
        f.attrs["checkpoint"] = str(checkpoint_path) if checkpoint_path is not None else ""
        f.attrs["token_dict"] = str(token_dict_path) if token_dict_path is not None else ""
        f.attrs["created"] = datetime.now().isoformat(timespec="seconds")

        if attrs:
            for key, value in attrs.items():
                f.attrs[key] = value

    if output_path.exists():
        output_path.unlink()
    tmp_path.replace(output_path)

    return {
        "output_path": str(output_path),
        "n_cells": int(n_cells),
        "n_positions": int(total_positions),
        "hidden_size": int(hidden_size),
        "dtype": "float16",
    }


def get_obs_column(obs, column, indices, default="NA"):
    if column in obs.columns:
        values = obs[column].iloc[indices]
        return values.astype(object).fillna(default).astype(str).tolist()
    return [default] * len(indices)


def main():
    args = parse_args()

    h5ad_dir = Path(args.h5ad_dir).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    token_dict_path = Path(args.token_dict).expanduser().resolve()
    name_dict_path = Path(args.name_dict).expanduser().resolve()
    median_dict_path = Path(args.median_dict).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    for path in [checkpoint, token_dict_path, name_dict_path, median_dict_path]:
        if not path.exists():
            raise FileNotFoundError("文件/目录不存在: %s" % path)

    device = get_device(args.device)
    print("device        :", device)
    print("h5ad_dir      :", h5ad_dir)
    print("checkpoint    :", checkpoint)
    print("token dict    :", token_dict_path)
    print("name dict     :", name_dict_path)
    print("median dict   :", median_dict_path)
    print("output dir    :", output_dir)

    if device.type == "cpu":
        print("警告: 正在使用 CPU。12 层模型 + 2048 长度会非常慢，建议使用 GPU。")

    name2id, token_dict, median_dict = load_mappings(
        str(name_dict_path), str(token_dict_path), str(median_dict_path)
    )
    print("name2id entries :", len(name2id))
    print("token entries   :", len(token_dict))
    print("median entries  :", len(median_dict))

    h5ad_files = discover_h5ad(h5ad_dir, args.names, args.exclude)
    if not h5ad_files:
        raise RuntimeError("没有找到可处理的 h5ad 文件")

    print("\n待处理 h5ad:")
    for name, path in h5ad_files:
        print("  -", name, "->", path)

    model, token_dictionary = load_model(
        checkpoint_path=str(checkpoint),
        token_dict_path=str(token_dict_path),
        device=device,
    )
    if args.max_seq_len > model.config.max_position_embeddings:
        raise ValueError(
            "max_seq_len=%d 超过模型 max_position_embeddings=%d"
            % (args.max_seq_len, model.config.max_position_embeddings)
        )

    manifest = []
    failures = []
    t_all = time.time()

    for name, h5ad_path in h5ad_files:
        output_path = output_dir / (name + ".h5")

        if output_path.exists() and not args.overwrite:
            print("\n[skip] 已存在: %s（加 --overwrite 覆盖）" % output_path)
            manifest.append({
                "tissue": name,
                "h5ad": str(h5ad_path),
                "output": str(output_path),
                "skipped": True,
            })
            continue

        print("\n" + "#" * 90)
        print("processing:", name)
        print("h5ad      :", h5ad_path)

        try:
            t0 = time.time()
            adata = ad.read_h5ad(str(h5ad_path))
            print("h5ad shape :", adata.shape)
            print("obs columns:", list(adata.obs.columns))

            if args.group_col not in adata.obs.columns:
                raise KeyError("h5ad 缺少 obs 列: %s" % args.group_col)
            if args.celltype_col not in adata.obs.columns:
                raise KeyError("h5ad 缺少 obs 列: %s" % args.celltype_col)

            selected = stratified_downsample_indices(
                obs=adata.obs,
                group_col=args.group_col,
                celltype_col=args.celltype_col,
                target_cells=args.target_cells,
                min_per_stratum=args.min_per_stratum,
                seed=args.seed,
            )

            if args.max_cells is not None and len(selected) > args.max_cells:
                rng = np.random.default_rng(args.seed)
                selected = np.sort(
                    rng.choice(selected, size=args.max_cells, replace=False)
                )
                print("max_cells: 随机保留 %d 个选中细胞" % len(selected))

            kept_cols, gene_token_ids, medians = map_h5ad_genes(
                adata, name2id, token_dict, median_dict
            )
            print("genes kept : %d / %d" % (len(kept_cols), adata.n_vars))

            input_ids_list, values_list, used_positions = h5ad_to_ragged(
                adata=adata,
                selected_indices=selected,
                kept_cols=kept_cols,
                token_ids=gene_token_ids,
                medians=medians,
                max_seq_len=args.max_seq_len,
            )

            used_source_indices = selected[used_positions]
            n_used = len(used_source_indices)
            if n_used < len(selected):
                print("warning: %d 个细胞在预处理后为空，已跳过" % (
                    len(selected) - n_used))

            cell_ids = adata.obs_names.to_numpy()[used_source_indices].astype(str).tolist()
            groups = get_obs_column(adata.obs, args.group_col, used_source_indices)
            abbreviations = get_obs_column(adata.obs, args.celltype_col, used_source_indices)
            clusters = get_obs_column(adata.obs, "cluster", used_source_indices)
            orig_idents = get_obs_column(adata.obs, "orig.ident", used_source_indices)
            tissues = get_obs_column(adata.obs, "tissue", used_source_indices)

            metadata = {
                "source_indices": used_source_indices.astype(np.int64).tolist(),
                "cell_ids": cell_ids,
                "groups": groups,
                "abbreviations": abbreviations,
                "clusters": clusters,
                "orig_idents": orig_idents,
                "tissues": tissues,
            }

            summary = save_ragged_embeddings_hdf5(
                input_ids_list=input_ids_list,
                values_list=values_list,
                metadata=metadata,
                output_path=output_path,
                model=model,
                batch_size=args.batch_size,
                device=device,
                compression=args.compression,
                species_value=args.species,
                overwrite=args.overwrite,
                source_h5ad=h5ad_path,
                checkpoint_path=checkpoint,
                token_dict_path=token_dict_path,
                attrs={
                    "n_obs_original": int(adata.n_obs),
                    "n_obs_selected": int(len(selected)),
                    "n_obs_used": int(n_used),
                    "target_cells": int(args.target_cells),
                    "min_per_stratum": int(args.min_per_stratum),
                    "group_col": args.group_col,
                    "celltype_col": args.celltype_col,
                },
            )

            summary.update({
                "tissue": name,
                "h5ad": str(h5ad_path),
                "elapsed_sec": round(time.time() - t0, 2),
                "skipped": False,
                "n_obs_original": int(adata.n_obs),
                "n_obs_selected": int(len(selected)),
                "n_obs_used": int(n_used),
                "group_counts": dict(Counter(groups)),
                "abbreviation_counts": dict(Counter(abbreviations)),
            })
            manifest.append(summary)

            print("done      :", name)
            print("file      :", summary["output_path"])
            print("cells     :", summary["n_cells"])
            print("positions :", summary["n_positions"])
            print("elapsed   :", summary["elapsed_sec"], "s")

            del adata
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        except Exception as exc:
            print("ERROR processing %s: %s" % (name, repr(exc)))
            traceback.print_exc()
            failures.append({"tissue": name, "error": repr(exc)})
            continue

    manifest_path = output_dir / args.manifest_name
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "h5ad_dir": str(h5ad_dir),
                "checkpoint": str(checkpoint),
                "token_dict": str(token_dict_path),
                "output_dir": str(output_dir),
                "target_cells": int(args.target_cells),
                "min_per_stratum": int(args.min_per_stratum),
                "created": datetime.now().isoformat(timespec="seconds"),
                "files": manifest,
                "failures": failures,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print("\n" + "=" * 90)
    print("all done in %.2f s" % (time.time() - t_all))
    print("manifest:", manifest_path)
    if failures:
        print("failures:")
        for item in failures:
            print("  -", item["tissue"], item["error"])
        sys.exit(1)
    print("success")
    print("=" * 90)


if __name__ == "__main__":
    main()
