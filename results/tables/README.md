# Main-Text Tables

本目录保存主文 `TB-MutFormer_v6.md` 中当前使用的 3 个结果表的归档副本，便于投稿打包、单独调用和后续排版。所有数值统一来自最终模型（α=0，无 WHO loss weighting，密码子位置修正）及联合解释分析。

## 文件对应关系

| 主文表号 | 文件名 | 列 | 内容说明 |
| --- | --- | --- | --- |
| Table 1 | `Table_1_novel_gene_positive_lineage_adjusted_significant.csv` | drug, site_label, gene_name, mutation, present, mean_signed_importance, credible_rank, credible_N, n_carrier, n_carrier_development, n_carrier_external, cohort_replicated, n_total, mh_common_or, mh_z | 位于当前 GeneGrid 定义新耐药基因上、经谱系矫正后仍显著的高重要性单突变候选（联合解释分析候选列表，6 行） |
| Table 2 | `Table_2_novel_gene_positive_low_support_exploratory.csv` | drug, rank, gene_name, mutation, mean_signed_importance, n_carrier, n_carrier_external, cohort_replicated, abs_mh_z | 位于当前 GeneGrid 定义新耐药基因上的探索性高重要性低样本单突变候选（联合解释分析候选列表 + ETO/KAN/PTO 手稿行，56 行 / 13 药） |
| Table 3 | `Table_3_negative_importance_top5_by_drug.csv` | drug, rank, gene_name, mutation, mean_signed_importance, n_carrier, n_carrier_external, cohort_replicated | 负向重要性候选单突变（平均有符号重要性 < −0.2 且未列入 WHO 1/2 级核心位点，每药至多 5 条；19 行 / 13 药）。**无 MH z 列**——与 Table 2 不同，Table 3 的筛选不依赖 Mantel–Haenszel 统计量，主文表中相应列亦已移除 |

## 来源说明

- Table 1–3 基于联合解释分析（开发队列 + PRJEB2138 独立外部测试样本，post-hoc 归因，α=0 冻结模型）的候选表生成，位于 联合无验证候选归因输出 与 联合单突变归因。
- 外部性能评估在 v6 主文中由正文文字与 Supplementary Table S6/S7 承载，不再作为主文 Table；旧 `Table_4_independent_external_validation_auc.csv` 已归档至 归档目录。
- `table123_joint_summary.json` 为 Table 1–3 的联合摘要（候选计数、药内可信位次、逐药集合大小等），由 `scripts/r7_alpha0_joint_tables.py` 从联合候选表生成，供正文与排版引用。
- **归档 CSV 的药物范围：** 归档 `Table_2_...csv` 与 `Table_3_...csv` 现与主文一致覆盖 13 种非稀疏药物。其中 10 种（AMK、CPM、EMB、INH、LFX、MFX、OFX、PZA、RIF、SM）来自联合解释分析（开发队列 + PRJEB2138），由 `scripts/r7_alpha0_joint_tables.py` 的 `HEADLINE10` 门控生成；ETO、KAN、PTO 三种药物因 PRJEB2138 缺少外部表型，其行**忠实复现主文 Table 2/3 已发表的行**（来源：开发队列单独的归因分析 开发队列单独的归因分析输出），由 `scripts/r7_alpha0_tables13_faithful_archive.py` 组装并逐字段核对手稿。具体行数：Table 2 = 56 行（AMK 5、CPM 5、EMB 4、ETO 5、INH 5、KAN 5、LFX 5、MFX 5、OFX 1、PTO 5、PZA 2、RIF 5、SM 4）；Table 3 = 19 行（EMB 1、ETO 5、INH 4、KAN 5、LFX 1、PTO 2、RIF 1）。
- **ETO/KAN/PTO 行的 curation 口径：** 手稿这些行是人工 curation——对 dev-only 候选应用 WHO 核心（rank 1/2）排除（如 ETO 排除 ethA/ethR 等已知核心基因）且不要求 novel_gene_mutation（dev-only 分析中这些药物 novel 全为 0、who_rank 从未命中 1/2）。这与 10 药联合 pipeline 的筛选口径（novel==1 且 WHO 排除）不同；归档 CSV 以手稿行为权威忠实复现，10 药行保持 pipeline 输出不变。主文表中「谱系特异」「新候选基因」显示列不在归档 CSV schema 内（源自旧 reviewer-workflow 谱系分析，当前候选 CSV 无法复算），为既有差异。
- 若后续重新运行联合解释分析并更新主文表格，请同步刷新本目录中的对应文件（10 药行重跑 `r7_alpha0_joint_tables.py`，13 药归档重跑 `r7_alpha0_tables13_faithful_archive.py`）。

## 历史说明（已废弃，仅供追溯）

- 旧文件 `Table_1_candidate_hypotheses_0712_reannotated.csv`（曾含 α=2 数值）已不再作为 v6 主文表格来源；如需重建，必须从 α=0 联合解释分析输出生成。
- 早前基于 若干早期实验（α=2 等）的表格来源说明均不适用于当前 v6。
