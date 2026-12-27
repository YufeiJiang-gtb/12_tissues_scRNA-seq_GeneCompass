#!/usr/bin/env python
# coding: utf-8
"""
GeneCompass 最小可运行调试脚本。

目的：
  1. 从 scdata/output/Colon 读取一个 batch；
  2. 打印 mask 前后的 input_ids / values / labels；
  3. 跑一次模型 forward；
  4. 打印 logits shape、id_loss、value_loss、总 loss。

用法（在仓库根目录运行）：
    python debug_one_batch.py
    python debug_one_batch.py --batch_size 1 --show 12
    python debug_one_batch.py --num_layers 12 --device cuda   # 完整 Base 模型

说明：
  - 默认只用 2 层 Transformer，方便在 CPU 上快速跑通；
    输出 shape 和 loss 的计算方式与完整模型一致。
  - 当前环境的 torch 2.12 对 EmbeddingWarmup 里直接给 Parameter 赋值不兼容，
    所以脚本里把 alpha 直接设为 1.0，跳过 warmup 的赋值逻辑。
  - 首次运行需要加载 4 个先验知识矩阵，会占用约 600MB 内存。
"""

import argparse
import os
import pickle
import sys
import time
from pathlib import Path

# 让脚本无论从哪里运行，都能 import 到仓库里的 genecompass
REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from datasets import load_from_disk
from transformers import BertConfig

from genecompass.pretrainer import GenecompassPreCollator
from genecompass.data_collator import DataCollatorForLanguageModelingModified
from genecompass.modeling_bert import BertForMaskedLM
from genecompass.utils import load_prior_embedding


def parse_args():
    parser = argparse.ArgumentParser(description="GeneCompass one-batch debug")
    parser.add_argument(
        "--dataset_dir",
        default=str(REPO_ROOT / "scdata/output/Colon"),
        help="HuggingFace Dataset 目录，需包含 input_ids/values/length/species",
    )
    parser.add_argument(
        "--token_dict",
        default=str(REPO_ROOT / "prior_knowledge/human_mouse_tokens.pickle"),
        help="token 字典 pickle",
    )
    parser.add_argument("--batch_size", type=int, default=2, help="取多少个细胞")
    parser.add_argument("--start_index", type=int, default=0, help="从第几个细胞开始取")
    parser.add_argument(
        "--num_layers",
        type=int,
        default=2,
        help="Transformer 层数；默认 2 层用于快速调试，完整模型用 12",
    )
    parser.add_argument("--mlm_probability", type=float, default=0.15, help="mask 概率")
    parser.add_argument("--show", type=int, default=8, help="每个样本展示多少个基因/mask 位置")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def get_device(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def tok_name(token_id, id2token):
    return id2token.get(int(token_id), "<unknown:%d>" % int(token_id))


def main():
    args = parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = get_device(args.device)
    print("=" * 90)
    print("GeneCompass one-batch debug")
    print("repo root :", REPO_ROOT)
    print("device    :", device)
    print("dataset   :", args.dataset_dir)
    print("=" * 90)

    # ------------------------------------------------------------------
    # 1. token 字典
    # ------------------------------------------------------------------
    print("\n[1] 加载 token 字典")
    with open(args.token_dict, "rb") as f:
        token_dict = pickle.load(f)
    id2token = {int(v): k for k, v in token_dict.items()}

    pad_id = int(token_dict["<pad>"])
    mask_id = int(token_dict["<mask>"])
    print("  token 总数 :", len(token_dict))
    print("  <pad> id   :", pad_id)
    print("  <mask> id  :", mask_id)

    # ------------------------------------------------------------------
    # 2. 先验知识
    # ------------------------------------------------------------------
    print("\n[2] 加载 4 种先验知识")
    t0 = time.time()
    prior = load_prior_embedding(token_dictionary_or_path=token_dict)
    knowledges = {
        "promoter": prior[0],
        "co_exp": prior[1],
        "gene_family": prior[2],
        "peca_grn": prior[3],
        "homologous_gene_human2mouse": prior[4],
    }
    print("  耗时 : %.2f s" % (time.time() - t0))
    for key in ["promoter", "co_exp", "gene_family", "peca_grn"]:
        x = knowledges[key]
        print("  %-12s shape=%s dtype=%s" % (key, tuple(x.shape), x.dtype))
    print("  homologous_gene_human2mouse :", len(knowledges["homologous_gene_human2mouse"]), "条")

    # ------------------------------------------------------------------
    # 3. 模型
    # ------------------------------------------------------------------
    print("\n[3] 构建模型")
    config = BertConfig(
        hidden_size=768,
        num_hidden_layers=args.num_layers,
        initializer_range=0.02,
        layer_norm_eps=1e-12,
        attention_probs_dropout_prob=0.02,
        hidden_dropout_prob=0.02,
        intermediate_size=3072,
        hidden_act="gelu",
        max_position_embeddings=2048,
        model_type="bert",
        num_attention_heads=12,
        pad_token_id=pad_id,
        vocab_size=len(token_dict),
        use_values=True,
        use_promoter=True,
        use_co_exp=True,
        use_gene_family=True,
        use_peca_grn=True,
        warmup_steps=0,
        emb_warmup_steps=1,
        use_cls_token=True,
    )
    t0 = time.time()
    model = BertForMaskedLM(config, knowledges=knowledges)
    model.eval()
    model.to(device)

    # torch 2.12 兼容：EmbeddingWarmup.forward 里 self.alpha = ... 会报
    # "cannot assign Tensor as parameter"。这里直接让 alpha=1，跳过赋值。
    with torch.no_grad():
        model.emb_warmup.alpha.fill_(1.0)

    n_params = sum(p.numel() for p in model.parameters())
    print("  构建耗时 : %.2f s" % (time.time() - t0))
    print("  参数量   : %.2f M" % (n_params / 1e6))
    print("  num_layers :", args.num_layers)
    print("  emb_warmup.alpha :", float(model.emb_warmup.alpha))

    # ------------------------------------------------------------------
    # 4. 数据集
    # ------------------------------------------------------------------
    print("\n[4] 加载数据集")
    dataset = load_from_disk(args.dataset_dir)
    print(" ", dataset)
    print("  列名 :", dataset.column_names)

    required = {"input_ids", "values"}
    missing = required - set(dataset.column_names)
    if missing:
        raise ValueError("数据集缺少列: %s" % missing)

    length_file = Path(args.dataset_dir) / "sorted_length.pickle"
    if length_file.exists():
        with open(length_file, "rb") as f:
            lengths = pickle.load(f)
        print("  sorted_length.pickle :", len(lengths), "个，范围", lengths[0], "~", lengths[-1])
    else:
        print("  警告: 没有找到 sorted_length.pickle")

    end = min(args.start_index + args.batch_size, len(dataset))
    indices = list(range(args.start_index, end))
    if not indices:
        raise ValueError("没有取到样本，检查 --start_index / --batch_size")
    examples = [dataset[i] for i in indices]
    print("  本次使用样本索引 :", indices)

    print("\n[4.1] mask 之前的原始样本")
    for idx, ex in zip(indices, examples):
        ids = np.asarray(ex["input_ids"])
        vals = np.asarray(ex["values"])
        n_nonzero = int(np.count_nonzero(ids))
        raw_length = int(np.asarray(ex["length"]).reshape(-1)[0]) if "length" in ex else n_nonzero
        species = int(np.asarray(ex["species"]).reshape(-1)[0]) if "species" in ex else -1
        species_name = {0: "human", 1: "mouse"}.get(species, "unknown")

        print("\n  样本 %d: 非零基因=%d, length=%d, species=%d(%s)" % (
            idx, n_nonzero, raw_length, species, species_name))
        print("  前 %d 个基因（按表达量从高到低）:" % min(args.show, n_nonzero))
        print("    pos | token_id | gene              | value")
        for k in range(min(args.show, n_nonzero)):
            print("    %4d | %8d | %-17s | %.4f" % (
                k, int(ids[k]), tok_name(ids[k], id2token), float(vals[k])))

    # ------------------------------------------------------------------
    # 5. collator + mask
    # ------------------------------------------------------------------
    print("\n[5] 构建 collator 并执行 mask")
    precollator = GenecompassPreCollator(token_dictionary=token_dict)
    collator = DataCollatorForLanguageModelingModified(
        tokenizer=precollator,
        mlm=True,
        mlm_probability=args.mlm_probability,
    )

    t0 = time.time()
    batch = collator(examples)
    print("  collator 耗时 : %.2f s" % (time.time() - t0))
    print("  batch 内容:")
    for key, value in batch.items():
        if torch.is_tensor(value):
            print("    %-15s shape=%-20s dtype=%s" % (key, tuple(value.shape), value.dtype))
        else:
            print("    %-15s %r" % (key, value))

    input_ids = batch["input_ids"]
    values = batch["values"]
    labels = batch["labels"]
    labels_values = batch["labels_values"]
    attention_mask = batch["attention_mask"]

    print("\n  attention_mask 有效长度 :", attention_mask.sum(dim=1).tolist())
    valid = attention_mask.bool()
    masked = labels != -100
    total_masked = int(masked.sum())
    total_tokens = int(masked.numel())
    valid_tokens = int(valid.sum())
    print("  有效基因位置数 : %d / %d" % (valid_tokens, total_tokens))
    print("  被 mask 的位置数 : %d，占有效基因 %.2f%%，占全部位置 %.2f%%" % (
        total_masked,
        100.0 * total_masked / max(valid_tokens, 1),
        100.0 * total_masked / max(total_tokens, 1)))
    print("  落在 padding 上的 mask 数 :", int((masked & ~valid).sum()))

    n_mask_token = int(((input_ids == mask_id) & masked).sum())
    n_random = int(((input_ids != labels) & (input_ids != mask_id) & masked).sum())
    n_unchanged = int(((input_ids == labels) & masked).sum())
    print("  mask 类别统计 : <mask>=%d, random=%d, unchanged=%d" % (
        n_mask_token, n_random, n_unchanged))
    print("  values=-1 的位置数 : %d" % int(((values == -1) & masked).sum()))

    print("\n[5.1] 每个样本的 mask 详情")
    for i, idx in enumerate(indices):
        pos = torch.nonzero(masked[i], as_tuple=False).flatten().tolist()
        print("\n  样本 %d: 共 %d 个 mask，展示前 %d 个" % (idx, len(pos), min(args.show, len(pos))))
        print("    pos | 原始基因(id/name)             | 输入基因(id/name)             | 原始值 | 输入值 | 类型")
        for p in pos[: args.show]:
            orig_id = int(labels[i, p])
            in_id = int(input_ids[i, p])
            orig_val = float(labels_values[i, p])
            in_val = float(values[i, p])
            if in_id == mask_id:
                kind = "<mask>"
            elif in_id != orig_id:
                kind = "random"
            else:
                kind = "unchanged"
            print("    %4d | %6d %-22s | %6d %-22s | %6.3f | %6.3f | %s" % (
                p,
                orig_id, tok_name(orig_id, id2token),
                in_id, tok_name(in_id, id2token),
                orig_val, in_val, kind,
            ))

    # ------------------------------------------------------------------
    # 6. forward
    # ------------------------------------------------------------------
    print("\n[6] 模型 forward")
    batch_on_device = {
        key: (value.to(device) if torch.is_tensor(value) else value)
        for key, value in batch.items()
    }
    t0 = time.time()
    with torch.no_grad():
        outputs = model(**batch_on_device)
    print("  forward 耗时 : %.2f s" % (time.time() - t0))

    print("\n[6.1] 输出")
    print("  output keys :", list(outputs.keys()))
    print("  logits shape:", tuple(outputs.logits.shape))
    print("  loss        : %.6f" % float(outputs.loss))
    print("  id_loss     : %.6f" % float(outputs.id_loss))
    print("  value_loss  : %.6f" % float(outputs.value_loss))
    manual = 0.2 * float(outputs.id_loss) + 0.8 * float(outputs.value_loss)
    print("  0.2*id + 0.8*value = %.6f" % manual)
    print("  logits 长度 = input_ids 长度 -> CLS 已经在预测头之前被切掉")
    print("  emb_warmup.steps :", int(model.emb_warmup.steps))
    print("\n调试完成。")
    print("=" * 90)


if __name__ == "__main__":
    main()
