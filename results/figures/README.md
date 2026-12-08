# Figure Source Map

本目录存放当前正式主文 `TB-MutFormer_v6.md` 使用的图文件，文件名前缀已与 v6 图号一一对应（`figN_*` 对应正文 Figure N）。旧稿 `TB-MutFormer_NatureMicrobiology_ZH_v4/v5.md` 采用另一套图号，已弃用；其图片链接可能失效，不再维护。完整训练划分中的 train/val/test 为同一开发样本集合，其内部指标不得用于核验泛化性能；仅 PRJEB2138 预测可作为该运行的外部性能来源。

## 当前主文（v6）结果图对应来源

| v6 图号 | 当前文件 | 实验来源 |
| --- | --- | --- |
| Figure 3 | `fig3_variant_comparison.png` / `.svg` / `.pdf` / `.tiff` | B/C/D 由 最终模型（α=0）的五折交叉验证重绘；逐药物五个验证折均值，与 Supplementary Table S1/S2 同源；A（AF 分布）为数据集属性，沿用其 source_data。中间态经 `scripts/build_fig3_variant_staging_r7alpha0.py` 归并为流水线所需布局，再由 `scripts/RFigScr/render_fig3_variant_only.R`（复用 `plot_variant_comparison.R`）渲染。无内部测试折，变体比较为开发队列五折 CV，不涉及外部队列 |
| Figure 4 | `fig4_mic.png` / `.pdf` | 预测概率–MIC 一致性（6 药，α=0 最终模型（α=0，full-AF 输入））；脚本 `scripts/RFigScr/make_fig4_mic.R`；source data 为 `fig4_mic_source_data.csv` |
| Figure 5 | `fig5_external_auroc.png` / `.pdf` | PRJEB2138 逐药物四方法 AUROC 热图（α=0）；直接读取 外部评估的逐药物 AUROC 汇总；脚本 `scripts/RFigScr/make_fig5_perdrug_auroc.R` |
| Figure 6 | `fig6_drug_performance.png` / `.svg` / `.pdf` / `.tiff` | 外部评估的逐药物预测输出（α=0 最终模型）；脚本 `scripts/RFigScr/plot_external_drug_performance.R`；source data 为 `fig6_drug_performance_source_data.csv` |
| Figure 7 | `fig7_circos.png` / `.svg` / `.pdf` / `.tiff` | R 环形景观图（6 药三轨 circos，α=0 最终模型（α=0，full-AF 输入））；由 `scripts/RFigScr/render_fig7_circos_alpha0.R` 渲染（联合解释分析完成前读取 α=0 的单突变与突变对归因输出；后续切换为联合突变组合归因输出）；source data 为 `fig7_circos_{segments,single_events,pairs}_source_data.csv` |
| Figure 8 | `fig8_who_grade_consistency.png` / `.pdf` | 单突变重要性–WHO 等级一致性（α=0，联合解释语料 dev+PRJEB2138）；source data `fig8_who_grade_source_data.csv` 由 `scripts/build_fig8_source_alpha0.py` 生成（读 WHO 等级联合归因输出）；脚本 `scripts/RFigScr/make_fig8_who_grade.R` |
| Figure 9 | `fig9_candidate_gene_bubble.png` / `.pdf` | 候选基因气泡图汇总输出（α=0）；脚本 `scripts/RFigScr/make_fig9_bubble.R` |
| Figure 10 | `fig10_mutation_combination.png` / `.pdf` | 突变组合效应配对输出（α=0）；脚本 `scripts/RFigScr/make_fig10_combination.R` |

## 备注

- Figure 1 为模型结构图，不属于任何结果实验的输出。
- Figure 2 为主实验标签结构图，为数据属性描述，不随 α 变化。
- 弃用图件（仅被 v4/v5 旧稿引用，保留归档，不在 v6 中直接使用）：`fig3_baseline_comparison.*`（旧三合一图，已按面板拆入 v6 Figure 5 / 正文 / Figure S1），其 `fig3_baseline_comparison_source_data.csv` 已随旧图归档至 归档目录，不再是 v6 图件的上游；v6 Figure 5 直接读取 外部评估的逐药物 AUROC 汇总（α=0），Figure S1 的五折 baseline 面板读 baseline 五折对照输出。
- 已移除孤儿文件：`fig5_drug_performance_source_data.csv`（旧 α=2 fig6 source data，文件名与脚本实际输出 `fig6_drug_performance_source_data.csv` 不符，无脚本读取）。
- α=0 迁移（历史记录，2026-07-28）：所有 v6 结果图/表统一以最终模型（α=0，无 WHO 上加权，密码子位置修正）为准，替换早前的 α=2 消融（早期 α=2 实验）与密码子修正前实验（早期实验）。这些旧实验仅供追溯，不得作为 v6 结果来源。
- 已移除：`fig6_who_mic_consistency.*`（旧 WHO+MIC 合并图）及其生成脚本 `plot_who_mic_consistency.R` — 已拆为 v6 Figure 4（`make_fig4_mic.R`）与 Figure 8（`make_fig8_who_grade.R`），panel A 的 source data 重命名为 `fig8_who_grade_source_data.csv`。
- Figure 7 circos 已由 Python nature-panel（`scripts/build_representative_circos_nature_panel.py` → `representative_circos_panel_nature.png`）切换为 `scripts/RFigScr` 的 R 三轨 circos（`render_fig7_circos_alpha0.R`）。二者覆盖同一 6 药（RIF/INH/EMB/ETO/AMK/KAN），但 R 版为外圈"基因区带带符号重要性 −1…+1"＋生物类型轨＋内圈单突变棒图＋中心交互弦的经典三轨布局；Python 版仅作归档，不再用于主文。切换前的 Python fig7 已备份于 临时备份目录。
- 联合解释分析（2026-07-31）：解释性图件（Figure 7/9/10）的 source data 逐步切换到 联合单突变归因、联合突变组合归因、联合无验证候选归因与联合附加归因（开发队列 + PRJEB2138 联合 post-hoc 归因）。
- 所有模型性能热图统一使用 `scripts/RFigScr/common.R` 中定义的低饱和顺序红色梯度；缺失值使用中性灰，不改变方法类别、误差线或非性能轨道的既有配色。
