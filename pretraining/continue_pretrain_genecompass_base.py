#!/usr/bin/env python
# coding: utf-8
"""
从 GeneCompass_Base 继续预训练（continued pretraining）。

和原始 pretrain_genecompass_w_human_mouse_base.py 的区别：
  1. 数据集默认使用 scdata/output/merged；
  2. 先加载 pretrained_models/GeneCompass_Base/pytorch_model.bin；
  3. 重新建立 optimizer / lr scheduler，从头开始一个新的训练 run；
  4. 训练结束后保存到 outputs/<run_name>/final_model。

用法（在仓库根目录）：
    python pretraining/continue_pretrain_genecompass_base.py \
        --dataset_dir scdata/output/merged \
        --init_checkpoint pretrained_models/GeneCompass_Base \
        --token_dict prior_knowledge/human_mouse_tokens.pickle \
        --output_directory outputs \
        --run_name continue_Base_merged \
        --num_train_epochs 1 \
        --per_device_train_batch_size 1 \
        --gradient_accumulation_steps 4 \
        --learning_rate 1e-5 \
        --freeze_layers 4 \
        --fp16 \
        --gradient_checkpointing

多卡（torchrun）：
    torchrun --nproc_per_node=8 pretraining/continue_pretrain_genecompass_base.py ...

说明：
  - 这里只加载模型权重，不加载原 Trainer 的 optimizer/scheduler；
    如果你要恢复“中断的训练”，请使用 --resume_from_checkpoint 指向 checkpoint-* 目录。
  - GeneCompass_Base 的 emb_warmup.alpha 已经是 1.0；
    如果因为某些原因没有加载到，脚本会把它设为 1.0，避免先验知识被乘成 0。
  - 当前环境的 torch 2.12 对 EmbeddingWarmup 里直接给 Parameter 赋值不兼容，
    所以脚本里用 fill_() 而不是重新赋值。
  - --freeze_layers N 会冻结 BERT 底部 N 层 Transformer（0 <= N <= 12）。
    例如 --freeze_layers 4 冻结 layer 0~3，只训练 layer 4~11 和两个预测头。
    默认 0，表示不冻结、全参数继续预训练。
  - 如果同时开 --gradient_checkpointing 和冻结层，可能看到
    "None of the inputs have requires_grad=True" 的警告，通常不影响训练。
"""

import argparse
import os
import pickle
import random
import sys
import time
from pathlib import Path

# 保证从任意目录运行都能 import 到仓库里的 genecompass
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from datasets import load_from_disk
from transformers import BertConfig, TrainingArguments

from genecompass import GenecompassPretrainer, BertForMaskedLM
from genecompass.pretrainer import GenecompassPreCollator
from genecompass.data_collator import DataCollatorForLanguageModelingModified
from genecompass.utils import load_prior_embedding


def parse_args():
    parser = argparse.ArgumentParser(
        description="Continue pretraining GeneCompass_Base on a HuggingFace Dataset"
    )

    # 数据与权重
    parser.add_argument(
        "--dataset_dir",
        default=str(REPO_ROOT / "scdata/output/merged"),
        help="HuggingFace Dataset 目录，默认 scdata/output/merged",
    )
    parser.add_argument(
        "--init_checkpoint",
        default=str(REPO_ROOT / "pretrained_models/GeneCompass_Base"),
        help="GeneCompass_Base 目录，里面要有 config.json 和 pytorch_model.bin",
    )
    parser.add_argument(
        "--token_dict",
        default=str(REPO_ROOT / "prior_knowledge/human_mouse_tokens.pickle"),
        help="token 字典，必须和 checkpoint 的 vocab_size 一致",
    )
    parser.add_argument(
        "--example_lengths_file",
        default=None,
        help="长度文件；默认使用 <dataset_dir>/sorted_length.pickle",
    )

    # 输出
    parser.add_argument(
        "--output_directory",
        default=str(REPO_ROOT / "outputs"),
        help="训练输出根目录，默认 outputs",
    )
    parser.add_argument(
        "--run_name",
        default="continue_GeneCompass_Base_merged",
        help="本次 run 的名字，输出到 <output_directory>/<run_name>",
    )
    parser.add_argument(
        "--overwrite_output_dir",
        action="store_true",
        help="允许覆盖已存在的输出目录/最终模型目录",
    )

    # 训练超参数
    parser.add_argument("--num_train_epochs", type=float, default=1.0)
    parser.add_argument("--max_steps", type=int, default=-1, help=">0 时优先于 num_train_epochs")
    parser.add_argument("--per_device_train_batch_size", type=int, default=1)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=4)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_steps", type=int, default=1000)
    parser.add_argument("--lr_scheduler_type", default="linear")
    parser.add_argument("--logging_steps", type=int, default=100)
    parser.add_argument("--save_strategy", default="steps", choices=["steps", "epoch", "no"], help="按步数或按 epoch 保存 checkpoint")
    parser.add_argument("--save_steps", type=int, default=5000)
    parser.add_argument("--save_total_limit", type=int, default=2)
    parser.add_argument("--dataloader_num_workers", type=int, default=4)
    parser.add_argument("--mlm_probability", type=float, default=0.15)
    parser.add_argument(
        "--freeze_layers",
        type=int,
        default=0,
        help="冻结 BERT 底部 N 层 Transformer；0 表示不冻结，默认 0",
    )

    # 精度与显存
    parser.add_argument("--fp16", action="store_true", help="GPU 混合精度")
    parser.add_argument("--bf16", action="store_true", help="GPU bf16 混合精度")
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="用计算换显存，12 层模型 + 2048 长度时建议打开",
    )

    # 其他
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--resume_from_checkpoint",
        default=None,
        help="恢复中断的训练时指向 checkpoint-* 目录；不是 GeneCompass_Base",
    )

    return parser.parse_args()


def resolve_paths(args):
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    init_checkpoint = Path(args.init_checkpoint).expanduser().resolve()
    token_dict_path = Path(args.token_dict).expanduser().resolve()
    output_root = Path(args.output_directory).expanduser().resolve()

    if args.example_lengths_file:
        example_lengths_file = Path(args.example_lengths_file).expanduser().resolve()
    else:
        example_lengths_file = dataset_dir / "sorted_length.pickle"

    run_dir = output_root / args.run_name
    final_model_dir = run_dir / "final_model"

    return {
        "dataset_dir": dataset_dir,
        "init_checkpoint": init_checkpoint,
        "token_dict_path": token_dict_path,
        "example_lengths_file": example_lengths_file,
        "output_root": output_root,
        "run_dir": run_dir,
        "final_model_dir": final_model_dir,
    }


def freeze_bottom_transformer_layers(model, num_layers):
    """
    冻结 BERT 底部 num_layers 层（layer 0 ~ num_layers-1）。

    GeneCompass 的 BERT 主体是 model.bert.encoder.layer，
    每一层是 BertLayer，里面有 attention / intermediate / output 等参数。
    """
    encoder_layers = model.bert.encoder.layer
    total_layers = len(encoder_layers)

    if num_layers < 0:
        raise ValueError("freeze_layers 不能小于 0")
    if num_layers > total_layers:
        raise ValueError(
            "freeze_layers=%d 超过模型层数 %d" % (num_layers, total_layers)
        )

    for layer_idx in range(num_layers):
        for param in encoder_layers[layer_idx].parameters():
            param.requires_grad = False

    return total_layers


def main():
    args = parse_args()
    paths = resolve_paths(args)

    dataset_dir = paths["dataset_dir"]
    init_checkpoint = paths["init_checkpoint"]
    token_dict_path = paths["token_dict_path"]
    example_lengths_file = paths["example_lengths_file"]
    run_dir = paths["run_dir"]
    final_model_dir = paths["final_model_dir"]

    # ------------------------------------------------------------------
    # 0. 检查路径和随机种子
    # ------------------------------------------------------------------
    if not dataset_dir.exists():
        raise FileNotFoundError("数据集目录不存在: %s" % dataset_dir)
    if not init_checkpoint.exists():
        raise FileNotFoundError("初始 checkpoint 目录不存在: %s" % init_checkpoint)
    if not token_dict_path.exists():
        raise FileNotFoundError("token 字典不存在: %s" % token_dict_path)
    if not example_lengths_file.exists():
        raise FileNotFoundError(
            "长度文件不存在: %s\n"
            "请确认数据集目录下有 sorted_length.pickle，或用 --example_lengths_file 指定。" %
            example_lengths_file
        )

    checkpoint_file = init_checkpoint / "pytorch_model.bin"
    if not checkpoint_file.exists():
        raise FileNotFoundError(
            "没有找到 %s。当前脚本只支持 pytorch_model.bin 格式的 checkpoint。" %
            checkpoint_file
        )

    if final_model_dir.exists() and any(final_model_dir.iterdir()):
        if not args.overwrite_output_dir:
            raise FileExistsError(
                "最终模型目录已存在: %s\n"
                "换一个 --run_name，或者加 --overwrite_output_dir。" %
                final_model_dir
            )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    local_rank = int(os.environ.get("LOCAL_RANK", "-1"))
    world_rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_main = world_rank == 0

    if local_rank >= 0 and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)

    if is_main:
        print("=" * 90)
        print("GeneCompass continued pretraining")
        print("dataset       :", dataset_dir)
        print("init ckpt     :", init_checkpoint)
        print("token dict    :", token_dict_path)
        print("length file   :", example_lengths_file)
        print("output run dir:", run_dir)
        print("world size    :", world_size)
        print("cuda available:", torch.cuda.is_available())
        print("=" * 90)

    # ------------------------------------------------------------------
    # 1. token 字典
    # ------------------------------------------------------------------
    with open(token_dict_path, "rb") as f:
        token_dictionary = pickle.load(f)

    if not isinstance(token_dictionary, dict):
        raise TypeError("token 字典应该是一个 dict")
    for special in ["<pad>", "<mask>"]:
        if special not in token_dictionary:
            raise KeyError("token 字典缺少 %s" % special)

    if is_main:
        print("\n[1] token 字典")
        print("  token 数 :", len(token_dictionary))
        print("  <pad>    :", token_dictionary["<pad>"])
        print("  <mask>   :", token_dictionary["<mask>"])

    # ------------------------------------------------------------------
    # 2. 先验知识
    # ------------------------------------------------------------------
    if is_main:
        print("\n[2] 加载先验知识")
    t0 = time.time()
    prior = load_prior_embedding(token_dictionary_or_path=token_dictionary)
    knowledges = {
        "promoter": prior[0],
        "co_exp": prior[1],
        "gene_family": prior[2],
        "peca_grn": prior[3],
        "homologous_gene_human2mouse": prior[4],
    }
    if is_main:
        print("  耗时 : %.2f s" % (time.time() - t0))
        for key in ["promoter", "co_exp", "gene_family", "peca_grn"]:
            x = knowledges[key]
            print("  %-12s %s %s" % (key, tuple(x.shape), x.dtype))
        print("  homologous_gene_human2mouse :",
              len(knowledges["homologous_gene_human2mouse"]), "条")

    # ------------------------------------------------------------------
    # 3. 加载 GeneCompass_Base 权重
    # ------------------------------------------------------------------
    if is_main:
        print("\n[3] 加载 GeneCompass_Base")
    config = BertConfig.from_pretrained(str(init_checkpoint))

    if config.vocab_size != len(token_dictionary):
        raise ValueError(
            "vocab_size 不一致: checkpoint=%d, token_dict=%d" %
            (config.vocab_size, len(token_dictionary))
        )
    if config.pad_token_id != int(token_dictionary["<pad>"]):
        raise ValueError(
            "pad_token_id 不一致: checkpoint=%s, token_dict=%s" %
            (config.pad_token_id, token_dictionary["<pad>"])
        )

    model = BertForMaskedLM(config, knowledges=knowledges)

    t0 = time.time()
    state_dict = torch.load(str(checkpoint_file), map_location="cpu")

    # 兼容极少数保存成 {"state_dict": ...} 的 checkpoint
    if isinstance(state_dict, dict) and "state_dict" in state_dict:
        state_dict = state_dict["state_dict"]

    # 兼容 DDP 保存出来的 module. 前缀
    state_dict = {
        (k[len("module."):] if k.startswith("module.") else k): v
        for k, v in state_dict.items()
    }

    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

    if is_main:
        print("  加载耗时 : %.2f s" % (time.time() - t0))
        print("  参数量   : %.2f M" % (sum(p.numel() for p in model.parameters()) / 1e6))
        print("  missing keys   :", len(missing_keys))
        print("  unexpected keys:", len(unexpected_keys))
        if missing_keys:
            print("  警告: 以下 key 没有加载到:", missing_keys[:20])
        if unexpected_keys:
            print("  警告: 以下 key 被忽略:", unexpected_keys[:20])

    # GeneCompass_Base 的 alpha 应该是 1.0；如果没有加载到，补成 1.0。
    # 不直接 self.alpha = ... 是为了避开 torch 2.12 对 Parameter 赋值的限制。
    with torch.no_grad():
        alpha_before = float(model.emb_warmup.alpha)
        if alpha_before < 1.0:
            model.emb_warmup.alpha.fill_(1.0)
    if is_main:
        print("  emb_warmup.alpha : %.4f -> %.4f" % (
            alpha_before, float(model.emb_warmup.alpha)))
        print("  emb_warmup.steps :", int(model.emb_warmup.steps))

    # ------------------------------------------------------------------
    # 3.1 可选：冻结底部 Transformer 层
    # ------------------------------------------------------------------
    total_layers = len(model.bert.encoder.layer)
    frozen_layers = 0
    if args.freeze_layers > 0:
        frozen_layers = args.freeze_layers
        total_layers = freeze_bottom_transformer_layers(model, frozen_layers)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    if is_main:
        print("\n[3.1] 参数冻结")
        print("  Transformer 层数 :", total_layers)
        print("  冻结层数         :", frozen_layers)
        if frozen_layers > 0:
            print("  冻结范围         : layer 0 ~ layer %d" % (frozen_layers - 1))
            print("  可训练范围       : layer %d ~ layer %d + 预测头" % (
                frozen_layers, total_layers - 1))
        print("  总参数量         : %.2f M" % (total_params / 1e6))
        print("  可训练参数量     : %.2f M" % (trainable_params / 1e6))
        print("  冻结参数量       : %.2f M" % ((total_params - trainable_params) / 1e6))
        if frozen_layers == total_layers:
            print("  警告: 所有 Transformer 层都被冻结，只训练预测头；"
                  "这通常不是继续预训练想要的效果。")

    # ------------------------------------------------------------------
    # 4. 数据集
    # ------------------------------------------------------------------
    if is_main:
        print("\n[4] 加载数据集")
    train_dataset = load_from_disk(str(dataset_dir))

    required_columns = {"input_ids", "values", "species"}
    missing_columns = required_columns - set(train_dataset.column_names)
    if missing_columns:
        raise ValueError("数据集缺少列: %s" % missing_columns)

    if is_main:
        print(" ", train_dataset)
        print("  列名 :", train_dataset.column_names)
        print("  行数 :", len(train_dataset))

    with open(example_lengths_file, "rb") as f:
        example_lengths = pickle.load(f)
    if is_main:
        print("  length 文件样本数 :", len(example_lengths))
        print("  length 范围       :", example_lengths[0], "~", example_lengths[-1])

    if len(example_lengths) != len(train_dataset):
        raise ValueError(
            "sorted_length.pickle 的数量 (%d) 和数据集行数 (%d) 不一致" %
            (len(example_lengths), len(train_dataset))
        )

    # ------------------------------------------------------------------
    # 5. collator
    # ------------------------------------------------------------------
    precollator = GenecompassPreCollator(token_dictionary=token_dictionary)
    data_collator = DataCollatorForLanguageModelingModified(
        tokenizer=precollator,
        mlm=True,
        mlm_probability=args.mlm_probability,
    )

    # ------------------------------------------------------------------
    # 6. TrainingArguments
    # ------------------------------------------------------------------
    use_fp16 = bool(args.fp16 and torch.cuda.is_available())
    use_bf16 = bool(args.bf16 and torch.cuda.is_available())

    if is_main and args.fp16 and not use_fp16:
        print("\n警告: 没有可用 CUDA，--fp16 被关闭")
    if is_main and args.bf16 and not use_bf16:
        print("\n警告: 没有可用 CUDA，--bf16 被关闭")
    if use_fp16 and use_bf16:
        raise ValueError("--fp16 和 --bf16 只能选一个")

    effective_batch_size = (
        args.per_device_train_batch_size
        * max(world_size, 1)
        * args.gradient_accumulation_steps
    )

    if is_main:
        print("\n[5] 训练配置")
        print("  num_train_epochs           :", args.num_train_epochs)
        print("  max_steps                  :", args.max_steps)
        print("  per_device_batch_size      :", args.per_device_train_batch_size)
        print("  gradient_accumulation      :", args.gradient_accumulation_steps)
        print("  world_size                 :", world_size)
        print("  effective_batch_size       :", effective_batch_size)
        print("  learning_rate              :", args.learning_rate)
        print("  warmup_steps               :", args.warmup_steps)
        print("  freeze_layers              :", args.freeze_layers)
        print("  fp16 / bf16                :", use_fp16, "/", use_bf16)
        print("  gradient_checkpointing     :", args.gradient_checkpointing)
        print("  save_steps                 :", args.save_steps)

    run_dir.mkdir(parents=True, exist_ok=True)

    training_args = TrainingArguments(
        output_dir=str(run_dir),
        overwrite_output_dir=args.overwrite_output_dir,
        run_name=args.run_name,
        do_train=True,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type=args.lr_scheduler_type,
        logging_steps=args.logging_steps,
        logging_dir=str(run_dir / "logs"),
        save_strategy=args.save_strategy,
        save_steps=args.save_steps if args.save_strategy == "steps" else None,
        save_total_limit=args.save_total_limit,
        dataloader_num_workers=args.dataloader_num_workers,
        fp16=use_fp16,
        bf16=use_bf16,
        gradient_checkpointing=args.gradient_checkpointing,
        group_by_length=True,
        length_column_name="length",
        ddp_find_unused_parameters=False,
        remove_unused_columns=True,
        report_to="none",
        seed=args.seed,
        disable_tqdm=False,
    )

    # ------------------------------------------------------------------
    # 7. Trainer
    # ------------------------------------------------------------------
    trainer = GenecompassPretrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        token_dictionary=token_dictionary,
        example_lengths_file=str(example_lengths_file),
    )

    if is_main:
        print("\n[6] 开始训练")
        print("  checkpoint 会保存到:", run_dir)
        print("  最终模型会保存到  :", final_model_dir)

    resume_from_checkpoint = None
    if args.resume_from_checkpoint:
        resume_from_checkpoint = str(Path(args.resume_from_checkpoint).expanduser().resolve())

    trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # ------------------------------------------------------------------
    # 8. 保存最终模型
    # ------------------------------------------------------------------
    if trainer.is_world_process_zero():
        final_model_dir.mkdir(parents=True, exist_ok=True)
        trainer.save_model(str(final_model_dir))

        # 顺手把 token 字典也复制进去，方便以后加载
        with open(final_model_dir / "token_dictionary.pickle", "wb") as f:
            pickle.dump(token_dictionary, f)

        print("\n[7] 训练完成")
        print("  最终模型:", final_model_dir)
        print("  包含文件: config.json, pytorch_model.bin, token_dictionary.pickle")
        print("=" * 90)


if __name__ == "__main__":
    main()
