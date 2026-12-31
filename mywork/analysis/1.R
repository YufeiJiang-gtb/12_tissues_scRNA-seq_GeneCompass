# conda activate base_env
library(dplyr)
library(clusterProfiler)
library(org.Mm.eg.db)
library(ggplot2)
library(viridis)
degAY <- readRDS('mywork/analysis/deg_tissues_AY.rds')
degEA <- readRDS('mywork/analysis/deg_tissues_EA.rds')

result <- data.frame()
for (tis in c('Colon','Kidney','Lung','Spleen','Stomach','Testis','Thymus','Fat','Heart','Hippocampus','Liver','Muscle')) {
  subres <- data.frame(tissue=tis)
  subdegAYup <- rownames(degAY[[tis]] %>% filter(p_val_adj<0.05 & avg_log2FC>0.25))
  subdegAYdown <- rownames(degAY[[tis]] %>% filter(p_val_adj<0.05 & avg_log2FC<(-0.25)))
  subdegEAup <- rownames(degEA[[tis]] %>% filter(p_val_adj<0.05 & avg_log2FC>0.25))
  subdegEAdown <- rownames(degEA[[tis]] %>% filter(p_val_adj<0.05 & avg_log2FC<(-0.25)))
  rescued_genes <- c(intersect(subdegAYup, subdegEAdown), intersect(subdegAYdown, subdegEAup))
  emb_rescued <- read.csv(paste0('mywork/embeddings/embedding_diff/results/',tis,'_AY_top_genes.csv'))
  emb_rescued <- emb_rescued$symbol
  subres$num_emb_rescued <- length(emb_rescued)
  emb_exp_rescued <- intersect(emb_rescued, rescued_genes)
  subres$num_emb_exp_rescued <- length(emb_exp_rescued)

  topology <- read.csv(paste0('mywork/deepsem/',tis,'/network_topology_diff/gene_topology_wide.csv')) %>% filter(topology_rescue_score>0.84) #80%
  topo_rescued <- intersect(topology$gene, emb_rescued)
  subres$num_emb_topo_rescued <- length(topo_rescued)
  subres$num_emb_exp_topo_rescued <- length(intersect(emb_exp_rescued, topo_rescued))

  subres$emb_exp_topo_rescued <- paste(intersect(emb_exp_rescued, topo_rescued), collapse='/')
  subres$emb_top_noexp_rescued <- paste(setdiff(topo_rescued, emb_exp_rescued), collapse='/')
  num_union <- length(union(emb_exp_rescued, topo_rescued))
  subres <- subres %>% mutate(A=num_emb_exp_rescued-num_emb_exp_topo_rescued, B=num_emb_topo_rescued-num_emb_exp_topo_rescued, C=num_emb_rescued-num_union)

  result <- rbind(result, subres)
}
write.csv(result, 'mywork/analysis/venn_df.csv', row.names=F)

emb_top_noexp_rescued <- result$emb_top_noexp_rescued
gene_rows <- strsplit(emb_top_noexp_rescued, "/", fixed = TRUE)
all_genes <- unlist(gene_rows)
count_df <- as.data.frame(table(all_genes), stringsAsFactors = FALSE)
colnames(count_df) <- c("gene", "n_rows")
count_df <- count_df[order(-count_df$n_rows), ]
write.table(count_df, "mywork/analysis/gene_tissue_counts.csv", quote = FALSE, row.names = FALSE)

result <- read.csv('mywork/analysis/venn_df.csv')
GO <- data.frame()
for (tis in c('Colon','Kidney','Lung','Spleen','Stomach','Testis','Thymus','Fat','Heart','Hippocampus','Liver','Muscle')) {
  genes <- result$emb_top_noexp_rescued[result$tissue==tis]
  genes <- strsplit(genes, '/')[[1]]
  geneID <- bitr(genes, fromType = "SYMBOL", toType = "ENTREZID", OrgDb = org.Mm.eg.db)
  subGO <- enrichGO(gene = geneID$ENTREZID, OrgDb = org.Mm.eg.db, keyType = "ENTREZID", ont = "BP", pAdjustMethod = "BH", pvalueCutoff = 1, qvalueCutoff = 1, readable = T)
  subGO <- as.data.frame(subGO) %>% mutate(tissue=tis)
  GO <- rbind(GO, subGO)
}
write.csv(GO, 'mywork/analysis/GO.csv', row.names=F)

terms_plot <- list('Colon'=c('aerobic respiration','protein folding','primary alcohol metabolic process','negative regulation of intrinsic apoptotic signaling pathway','hormone metabolic process'),
  'Kidney'=c('renal system process','cellular response to abiotic stimulus','regulation of phosphate metabolic process','diaphragm development','cell proliferation involved in metanephros development'),
  'Lung'=c('chemotaxis','hormone metabolic process','tissue remodeling','proteoglycan catabolic process','positive regulation of lipid storage'),
  'Spleen'=c('DNA-templated DNA replication','double-strand break repair','mitotic sister chromatid segregation','negative regulation of gene expression, epigenetic','protein-DNA complex assembly'),
  'Stomach'=c('positive regulation of angiogenesis','extracellular matrix organization','regulation of fatty acid oxidation','positive regulation of leukocyte migration','purine nucleotide catabolic process'),
  'Testis'=c('response to xenobiotic stimulus','response to metal ion','positive regulation of endocytosis','positive regulation of proteolysis','monocarboxylic acid biosynthetic process'),
  'Thymus'=c('positive regulation of cell growth','regulation of calcium-mediated signaling','tissue remodeling','lymphocyte proliferation','negative regulation of MAPK cascade'),
  'Fat'=c('cell-substrate adhesion','endothelial cell migration','negative regulation of cell activation','negative regulation of cytokine production','blood coagulation'),
  'Heart'=c('mitotic spindle elongation','spindle elongation','spindle midzone assembly'),
  'Hippocampus'=c('positive regulation of synaptic transmission','positive regulation of nervous system development','canonical glycolysis','glucose catabolic process to pyruvate','regulation of blood circulation'),
  'Liver'=c('regulation of tissue remodeling','negative regulation of complement activation','B cell receptor signaling pathway','negative regulation of humoral immune response','regulation of complement activation'),
  'Muscle'=c('striated muscle tissue development','striated muscle contraction','striated muscle cell differentiation','myofibril assembly','sarcomere organization'))

for (tis in c('Colon','Kidney','Lung','Spleen','Stomach','Testis','Thymus','Fat','Heart','Hippocampus','Liver','Muscle')) {
  tis_terms <- terms_plot[[tis]]
  subgo <- subset(GO, tissue==tis & Description %in% tis_terms)
  subgo$Description <- factor(subgo$Description, levels=rev(subgo$Description))
  subgo$p_to_plot <- -log10(subgo$p.adjust)
  ggplot(subgo, aes(x=Count, y=Description, fill=p_to_plot)) + geom_col(width=0.8) + scale_fill_viridis() +
    labs(x='Count', y='', title=tis, fill='-log10(p.adjust)') +
    scale_x_continuous(expand = expansion(mult = c(0, 0))) + theme_classic()
  ggsave(paste0('mywork/analysis/GO_plots/',tis,'.pdf'), width=5.5, height=2)
}
