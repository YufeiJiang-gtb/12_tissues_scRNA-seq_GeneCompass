import pickle
import numpy as np
import torch
from tqdm import tqdm
from datasets import load_from_disk
from genecompass import BertForMaskedLM
from genecompass.utils import load_prior_embedding
import matplotlib.pyplot as plt
import pandas as pd


### 提取 embedding #############################
def get_per_cell_gene_embeddings(
    dataset_path,
    checkpoint_path,
    token_dict_path,
    batch_size=32,
    device="cuda",
    strip_cls=True,
    return_genes=True,
):
    """
    对数据集中的每个细胞、每个基因位置，提取 GeneCompass 的 BERT 隐状态 embedding。

    参数
    ----
    dataset_path : str
        HuggingFace Dataset 目录（需含 input_ids / values / species 列）。
    checkpoint_path : str
        训练好的 GeneCompass 模型目录（BertForMaskedLM.from_pretrained 可加载）。
    token_dict_path : str
        token 字典 pickle 路径（token -> id），用于把 input_ids 还原成基因名。
    prior_embedding_path : str or None
        先验知识 pickle 路径；None 时传给 load_prior_embedding 用默认值。
    batch_size : int
        前向 batch 大小。
    device : str
        "cuda" 或 "cpu"。
    strip_cls : bool
        True 时去掉序列第 0 个位置（GeneCompass 的 <cls> token）。
    return_genes : bool
        True 时额外返回每个位置的基因名列表。

    返回
    ----
    embeddings : np.ndarray, shape [N_cells, L, H]
        N_cells 个细胞，每个细胞 L 个基因位置（strip_cls 后 L = seq_len - 1），
        每个位置 H 维隐状态。
    genes : list[str] （仅 return_genes=True）
        长度为 L 的基因名列表，与 embeddings 的第 2 维对齐。
    """
    # ---------- 1. 加载 token 字典并建反向索引 ----------
    with open(token_dict_path, "rb") as f:
        token_dictionary = pickle.load(f)          # token(str) -> id(int)
    id_to_token = {v: k for k, v in token_dictionary.items()}

    # ---------- 2. 加载先验知识并构建模型 ----------
    prior = load_prior_embedding(token_dictionary_or_path=token_dict_path)

    knowledges = {
        "promoter": prior[0],
        "co_exp": prior[1],
        "gene_family": prior[2],
        "peca_grn": prior[3],
        "homologous_gene_human2mouse": prior[4],
    }

    model = BertForMaskedLM.from_pretrained(
        checkpoint_path,
        knowledges=knowledges,
        ignore_mismatched_sizes=True,
    ).to(device)
    model.eval()

    # ---------- 3. 加载数据集 ----------
    data = load_from_disk(dataset_path)
    n = len(data)

    # ---------- 4. 从第一条样本推断基因名列表（位置 -> 基因名） ----------
    first_ids = data[0]["input_ids"]
    genes = []
    for pos, tid in enumerate(first_ids):
        if strip_cls and pos == 0:
            genes.append("<cls>")
            continue
        token = id_to_token.get(int(tid), "<unk>")
        genes.append(token)

    # ---------- 5. 分批前向，逐细胞收集 embedding ----------
    all_embs = []
    with torch.no_grad():
        for start in tqdm(range(0, n, batch_size), desc="extract"):
            end = min(start + batch_size, n)
            batch = data[start:end]

            input_ids = torch.tensor(batch["input_ids"], device=device)
            values = torch.tensor(batch["values"], device=device)
            species = torch.tensor(batch["species"], device=device)

            # BertForMaskedLM 的 .bert 返回 (last_hidden_state, ...)
            hidden = model.bert.forward(
                input_ids=input_ids, values=values, species=species
            )[0]                                  # [B, L, H]

            if strip_cls:
                hidden = hidden[:, 1:, :]         # 去掉 <cls>，[B, L-1, H]

            all_embs.append(hidden.cpu().float().numpy())

    embeddings = np.concatenate(all_embs, axis=0)  # [N, L, H]

    if return_genes:
        # genes 与 strip_cls 后的位置对齐
        if strip_cls:
            genes = genes[1:]
        return embeddings, genes
    return embeddings


### 提取 loss 画图 ###################################################
def find_latest_checkpoint(run_dir):
    """找到 step 最大的 checkpoint-* 目录。"""
    candidates = []
    for path in run_dir.iterdir():
        try:
            step = int(path.name.split("-")[-1])
        except ValueError:
            continue
        state_file = path / "trainer_state.json"
        if state_file.exists():
            candidates.append((step, path))
    return max(candidates, key=lambda x: x[0])


def extract_loss_curve(trainer_state, interval=100):
    """
    从 trainer_state['log_history'] 提取 loss。

    id_loss / value_loss 每个 step 都有；
    total loss 每 interval 步有一个，且是该区间的平均值，不使用。
    """
    history = trainer_state.get("log_history", [])
    per_step_id_value = {}

    for record in history:
        step = record.get("step")
        step = int(step)
        if "id_loss" in record and "value_loss" in record:
            per_step_id_value[step] = (
                float(record["id_loss"]),
                float(record["value_loss"]),
            )
        else:
            continue
    
    total_steps = sorted(per_step_id_value)
    max_step = total_steps[-1]
    selected_steps = [s for s in total_steps if s % interval == 0]

    rows = []
    for step in selected_steps:
        start = step
        values = [per_step_id_value[s] for s in range(start, min(step + interval, max_step + 1))]
        id_loss = float(np.mean([v[0] for v in values]))
        value_loss = float(np.mean([v[1] for v in values]))
        total_loss = 0.2 * id_loss + 0.8 * value_loss

        rows.append(
            {
                "step": step,
                "id_loss": id_loss,
                "value_loss": value_loss,
                "total_loss": total_loss,
                "n_id_value_steps_in_block": len(values),
            }
        )

    return pd.DataFrame(rows), interval

def plot_single(df, column, title, ylabel, output_path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(
        df["step"], df[column], color="#1f77b4", linewidth=1.5, marker="o", markersize=3, label=column,
    )
    ax.set_xlabel("Training step")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)

def plot_all_panels(df, output_path):
    fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)

    axes[0].plot(df["step"], df["id_loss"], color="#1f77b4", linewidth=1.5)
    axes[0].set_ylabel("id_loss")
    axes[0].set_title("Gene identity loss")
    axes[0].grid(alpha=0.3)

    axes[1].plot(df["step"], df["value_loss"], color="#2ca02c", linewidth=1.5)
    axes[1].set_ylabel("value_loss")
    axes[1].set_title("Expression value loss")
    axes[1].grid(alpha=0.3)

    axes[2].plot(df["step"], df["total_loss"], color="#d62728", linewidth=1.5)
    axes[2].set_xlabel("Training step")
    axes[2].set_ylabel("total loss")
    axes[2].set_title("Total loss")
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)