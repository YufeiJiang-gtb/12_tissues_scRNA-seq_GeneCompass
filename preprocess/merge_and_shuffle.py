#!/usr/bin/env python
# coding: utf-8
"""
合并 scdata/output 下的所有 HuggingFace Dataset，并重新打乱、保存。

默认行为：
  - 扫描 scdata/output 下所有直接子目录；
  - 只要目录里有 dataset_info.json、state.json 和 data-*.arrow，就当成一个数据集；
  - 合并成一个 Dataset；
  - 用固定随机种子 shuffle；
  - 保存到 scdata/output/merged；
  - 在输出目录下重新生成 sorted_length.pickle。

用法（在仓库根目录或 preprocess 目录运行都可以）：
    python preprocess/merge_and_shuffle.py
    python preprocess/merge_and_shuffle.py --output_name merged_all --seed 42
    python preprocess/merge_and_shuffle.py --names Colon,Fat,Heart
    python preprocess/merge_and_shuffle.py --overwrite

注意：
  - 原 preprocess.py 的 save_disk 保存的是 sorted(length)，
    这里保持同样的格式，方便预训练代码直接使用。
  - 如果你的输出目录已经存在，默认会报错；确认要覆盖时加 --overwrite。
"""

import argparse
import pickle
import shutil
import time
from collections import Counter
from pathlib import Path

import numpy as np
from datasets import concatenate_datasets, load_from_disk


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "scdata" / "output"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge and shuffle all HuggingFace datasets under scdata/output"
    )
    parser.add_argument(
        "--output_root",
        default=str(DEFAULT_OUTPUT_ROOT),
        help="存放各个数据集的父目录，默认 scdata/output",
    )
    parser.add_argument(
        "--output_name",
        default="merged",
        help="合并后的数据集目录名，放在 output_root 下，默认 merged",
    )
    parser.add_argument(
        "--names",
        default=None,
        help="只合并指定子目录，逗号分隔，例如 Colon,Fat,Heart；默认合并全部",
    )
    parser.add_argument(
        "--exclude",
        default="",
        help="要跳过的子目录名，逗号分隔，例如 test,tmp",
    )
    parser.add_argument("--seed", type=int, default=42, help="shuffle 随机种子")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="如果输出目录已存在，先删除再重新生成",
    )
    return parser.parse_args()


def is_hf_dataset_dir(path: Path):
    """判断一个目录是不是 datasets.save_to_disk 保存出来的数据集。"""
    if not path.is_dir():
        return False
    if not (path / "dataset_info.json").exists():
        return False
    if not (path / "state.json").exists():
        return False
    return any(path.glob("data-*.arrow"))


def get_lengths(dataset):
    """从 length 列中取出每个样本的长度。length 列通常是 [[1278], ...]。"""
    lengths = []
    for x in dataset["length"]:
        arr = np.asarray(x).reshape(-1)
        if arr.size == 0:
            raise ValueError("发现空的 length 值")
        lengths.append(int(arr[0]))
    return lengths


def main():
    args = parse_args()

    output_root = Path(args.output_root).resolve()
    output_dir = output_root / args.output_name

    if not output_root.exists():
        raise FileNotFoundError("output_root 不存在: %s" % output_root)

    if output_dir.exists():
        if not args.overwrite:
            raise FileExistsError(
                "输出目录已存在: %s\n如果确认要覆盖，请加 --overwrite" % output_dir
            )
        print("删除已有输出目录:", output_dir)
        shutil.rmtree(output_dir)

    # 选择要合并的子目录
    if args.names:
        wanted = [x.strip() for x in args.names.split(",") if x.strip()]
        candidates = [output_root / name for name in wanted]
        missing = [str(p) for p in candidates if not is_hf_dataset_dir(p)]
        if missing:
            raise FileNotFoundError("以下目录不是有效的数据集目录:\n  " + "\n  ".join(missing))
    else:
        exclude = {x.strip() for x in args.exclude.split(",") if x.strip()}
        candidates = []
        for path in sorted(output_root.iterdir()):
            if not path.is_dir():
                continue
            if path.name in exclude:
                print("跳过（--exclude）:", path.name)
                continue
            if path.resolve() == output_dir:
                continue
            if is_hf_dataset_dir(path):
                candidates.append(path)

    if not candidates:
        raise RuntimeError("在 %s 下没有找到任何数据集目录" % output_root)

    print("=" * 90)
    print("将合并以下数据集:")
    for path in candidates:
        print("  -", path)
    print("输出目录:", output_dir)
    print("shuffle seed:", args.seed)
    print("=" * 90)

    # 逐个加载，检查列和特征是否一致
    datasets = []
    base_features = None
    total_rows = 0

    for path in candidates:
        print("\n加载:", path)
        t0 = time.time()
        ds = load_from_disk(str(path))
        print("  行数:", len(ds))
        print("  列名:", ds.column_names)
        print("  耗时: %.2f s" % (time.time() - t0))

        if base_features is None:
            base_features = ds.features
        elif ds.features != base_features:
            raise ValueError(
                "数据集特征不一致，无法直接合并:\n"
                "  基准: %s\n"
                "  当前: %s\n"
                "  目录: %s" % (base_features, ds.features, path)
            )

        datasets.append(ds)
        total_rows += len(ds)

    print("\n" + "=" * 90)
    print("数据集个数:", len(datasets))
    print("合并前总行数:", total_rows)

    # 合并
    print("\n开始 concatenate_datasets ...")
    t0 = time.time()
    merged = concatenate_datasets(datasets)
    print("合并完成，行数: %d，耗时: %.2f s" % (len(merged), time.time() - t0))

    # 打乱
    print("\n开始 shuffle ...")
    t0 = time.time()
    merged = merged.shuffle(seed=args.seed)
    print("shuffle 完成，耗时: %.2f s" % (time.time() - t0))

    # 保存
    print("\n开始 save_to_disk ...")
    t0 = time.time()
    merged.save_to_disk(str(output_dir))
    print("保存完成，耗时: %.2f s" % (time.time() - t0))

    # 重新生成 sorted_length.pickle
    # 注意：这里和原 preprocess.py 的 save_disk 保持一致，保存 sorted(length)。
    print("\n生成 sorted_length.pickle ...")
    lengths = get_lengths(merged)
    if len(lengths) != len(merged):
        raise RuntimeError(
            "length 数量 (%d) 和数据行数 (%d) 不一致" % (len(lengths), len(merged))
        )

    sorted_lengths = sorted(lengths)
    length_path = output_dir / "sorted_length.pickle"
    with open(length_path, "wb") as f:
        pickle.dump(sorted_lengths, f)

    print("  sorted_length.pickle:", length_path)
    print("  样本数:", len(sorted_lengths))
    print("  最短长度:", sorted_lengths[0])
    print("  最长长度:", sorted_lengths[-1])
    print("  平均长度: %.2f" % (sum(sorted_lengths) / len(sorted_lengths)))
    print("  长度=2048 的样本数:", sum(1 for x in sorted_lengths if x == 2048))

    # 物种分布
    species_counts = Counter()
    for x in merged["species"]:
        arr = np.asarray(x).reshape(-1)
        species_counts[int(arr[0])] += 1
    print("  species 分布:", dict(species_counts))

    # 简单校验
    print("\n校验输出 ...")
    reloaded = load_from_disk(str(output_dir))
    print("  重新加载行数:", len(reloaded))
    print("  列名:", reloaded.column_names)
    if len(reloaded) != len(sorted_lengths):
        raise RuntimeError("重新加载后的行数和 sorted_length 数量不一致")

    print("\n完成。合并后的数据集位于:")
    print(" ", output_dir)
    print("=" * 90)


if __name__ == "__main__":
    main()
