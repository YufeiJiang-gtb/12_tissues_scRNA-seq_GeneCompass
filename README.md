# 基于多组织单细胞转录组图谱，利用 GeneCompass 与 DeepSEM 探究衰老及年轻小鼠血浆来源的细胞外小囊泡干预所致的基因网络变化

- GeneCompass：单细胞大模型，使用了人类和小鼠两个物种的单细胞转录组数据进行预训练，包含了超过 1.26 亿个单细胞并覆盖 3.6 万个基因，融合了启动子序列、基因共表达关系、基因家族标注和基因调控关系四种先验知识  
  Yang X, Liu G, Feng G, et al. GeneCompass: deciphering universal gene regulatory mechanisms with a knowledge-informed cross-species foundation model. Cell Res. 2024;34(12):830-845.
- DeepSEM：基于 β-VAE 框架的基因调控网络推断模型  
  Shu H, Zhou J, Lian Q, et al. Modeling gene regulatory networks using neural network architectures. Nat Comput Sci. 2021;1(7):491-501.
- 本课题组于 2024 年在 Nature Aging 上发表了题为 Small extracellular vesicles from young plasma reverse age-related functional declines by improving mitochondrial energy metabolism 的论文，首次证明向老年小鼠静脉注射年轻小鼠来源的细胞外小囊泡（small extracellular vesicles, sEV）可延长其寿命、缓解衰老表型，并改善多种组织中与年龄相关的功能衰退，且这种效应至少部分源于对线粒体能量代谢的改善。基于这一发现，我们参照论文中的实验方案，准备注射PBS的年轻对照小鼠、注射PBS的老年对照小鼠、短期注射年轻小鼠血浆sEV的老年小鼠共三组小鼠，取其结肠、肾脏、肺、脾脏、胃、睾丸、胸腺、脂肪、心脏、海马、肝脏、骨骼肌共 12 个组织进行单细胞/单细胞核转录组测序，试图通过多组织单细胞转录组图谱分析年轻小鼠血浆 sEV 延缓衰老的分子机制以及衰老的驱动因素。  
  常规单细胞分析重在揭示基因的表达变化；而一些基因在衰老过程中可能不出现明显的表达量变化，但其网络拓扑属性可能发生了变化，导致其与其他基因的功能关系发生异常，这种异常可能被年轻 sEV 挽救。我们试图通过 GeneCompass 输出基因 embeddings，找到 embedding 被挽救的基因，利用 DeepSEM 推断其网络属性变化及受年轻 sEV 的挽救情况。

## 步骤及主要代码

- 1. 数据预处理：用`preprocess/preprocess.py`对单细胞 h5ad 文件进行细胞、基因过滤及中值 normalization 等预处理（中值字典用自有 12 个组织数据生成，scRNA-seq、snRNA-seq 使用不同的中值字典），转为 huggingface datasets。用`preprocess/merge_and_shuffle.py`将 12 个组织的 huggingface datasets 合并并打乱。
- 2. 对 GeneCompass 进行继续预训练：通过`pretraining/continue_pretrain_genecompass_base.py`，使用合并的大 huggingface dataset（约 33 万细胞）对 GeneCompass 大模型进行继续预训练，以适应新数据。冻结前 4 个 Transformer 层，使用 4 张 NVIDIA RTX A6000 显卡进行训练，至第 3 个 epoch 损失基本收敛。
     ![loss_plot](img/loss_all_panels.png)
- 3. 提取基因 embedding 并计算基因平均 embedding 的组间余弦相似度：用`get_embedding.py`提取每个细胞每个基因的 embedding，并保存为 ragged HDF5（只存非零位置、float16），避免文件过大。用`get_cosine.py`计算每个基因的平均 embedding，计算余弦相似度。
- 4. 筛选 embedding 被年轻 sEV 挽救的基因，准备 DeepSEM 训练节点：`mywork/embeddings/embedding_diff/1.ipynb`，选择老年组与年轻组余弦相似度最小的 5% 基因，视为在衰老中 embedding 变化最大的基因，再看这部分基因在 sEV 组与年轻组之间的余弦相似度是否增大，即被挽救，选择被挽救的基因；同时，由于 DeepSEM 对于大量基因训练较慢，不宜以所有基因为节点进行训练，故选取前 3000 个在每个组中都有至少 20 个细胞表达的高变基因。  
     （曾尝试用`embedding_diff_genes.py`进行细胞组别标签的置换检验，以检验基因的组间余弦相似度大小是否显著。但组间的批次效应主导了显著性。）
- 5. 训练 DeepSEM：`train_deepsem_colon.py`，推断余弦相似度被挽救的基因与高变基因的作用强度与方向，只保留 GeneCompass embedding 余弦相似度 > 0.4 的基因对。每个组织每个组别训练 400 epochs，至第 300 个 epoch 损失基本收敛，故选取第 300 个 epoch 的推断结果。
- 6. 输出网络拓扑属性的组间差异：`network_topology_diff.py`，对每个组织，分别构建 Young / Aged / sEV 三个网络，计算每个基因的度中心性（degree）、介数中心性（betweenness）、所在模块（module）、强度（strength），然后比较组间变化，并通过为每个指标计算 topology_rescue_score，评估 sEV 是否把 Aged 的拓扑属性“拉回” Young。
- 7. 分析网络拓扑属性变化的基因的功能：`mywork/analysis/1.R`，对于每个组织，统计所有 embedding 余弦相似度被挽救的基因里有多少在表达量上被挽救，多少在网络拓扑上被挽救（z-score 后的 topology_rescue_score > 0.84），有多少重叠。如下图所示，许多基因可能存在表达量没有显著变化但网络属性有显著变化的情况。
     ![venn](img/venn.png)
     对在网络拓扑上被挽救但在表达量上没有被挽救的基因做 GO 富集分析：
     ![GO](img/GO_all.png)
