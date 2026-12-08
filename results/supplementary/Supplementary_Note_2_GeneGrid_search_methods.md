# Supplementary Note 2. WHO 目录之外潜在 MIC 改变基因的检索、纳入与引文校正

本说明对应主文 Methods 中"药物特异候选区域集合"的构建方法，描述 WHO 目录之外候选基因的文献检索策略、检索边界、判定口径与引文校核流程。纳入/排除的完整规则与 H37Rv 区间映射见 Supplementary Note 1。

## 1. 研究基线与范围

本研究以 WHO 相关耐药突变目录及 WHO 原始药物-基因表（`WHO-UCN-TB-2023.7-eng.xlsx`）为基线。WHO 目录已收录的基因作为基线集合，不重复列为"新耐药基因"；"新/补充候选"仅指 WHO 目录之外、且经下述标准纳入的基因。补充检索覆盖表中全部 18 种药物（AMK、BDQ、CFZ、CPM、DLM、EMB、ETO、INH、KAN、LFX、LZD、MFX、OFX、PAS、PTO、PZA、RIF、SM）。文献检索截至 2026 年 7 月 31 日。

## 2. 检索策略与检索边界

文献检索以 PubMed 为主，采用分层、迭代式人工检索，而非单一固定检索式或系统综述流程（未按 PRISMA 流程报告检索量与筛选记录；完整检索式与筛选记录可向编辑索取）。检索分两轮执行：

1. **药物优先检索**：将结核分枝杆菌（Mycobacterium tuberculosis / M. tuberculosis / tuberculosis）与药物全称、缩写及药物类别名称组合，联合 resistance、susceptibility、hypersusceptibility、MIC、minimum inhibitory concentration、drug susceptibility 等表型词检索；当结果过宽或需强化证据约束时，追加 gene、mutation、variant、overexpression、deletion、knockout、knockdown、complementation、CRISPRi、efflux 等机制或证据词。
2. **基因优先补检**：对候选位点联合基因符号、Rv 位点号、操纵子名称、同义词及旁系名称进行补检，并辅以综述追溯、参考文献回查和 PMID 定向核对，以减少单一检索路径带来的漏检。

代表性检索框架为：`("Mycobacterium tuberculosis" OR "M. tuberculosis" OR tuberculosis) AND (药物名/缩写/药物类别) AND (resistance OR susceptibility OR MIC OR "minimum inhibitory concentration")`，必要时追加 `(gene OR mutation OR variant OR overexpression OR deletion OR knockout OR CRISPRi OR efflux)`；对已识别候选基因，用 `("基因符号" OR "Rv号" OR "同义词") AND (药物名/类别) AND (resistance OR susceptibility OR MIC)` 进行补检与证据追踪。

**停止条件**：对每种药物，至少完成一轮药物优先检索与一轮基因优先补检；当连续两轮补检不再出现新候选时终止该药检索。鉴于检索为定向人工执行，该边界为覆盖性约定，而非对全部文献的穷尽性保证。

**局限**：检索仅覆盖 PubMed 收录文献，未系统纳入非英语语种文献、预印本及 Embase/Scopus 等其他数据库；对主要依赖非英语或灰色文献支持的机制可能存在遗漏。

## 3. 判定口径

纳入/排除的完整规则见 Supplementary Note 1，此处仅说明检索层面的判定口径：

- WHO 之外的候选基因需满足 Note 1 中"临床分离株证据"或"明确功能学证据"二者之一；单研究支持在证据直接且未发现相反证据时可纳入。"未发现相反证据"指经检索未见该基因与耐药无关、仅提示 minor contribution 或不能稳定改变 MIC 的明确相反报道。
- 仅通路相关性、诱导表达、组学相关或计算预测而无直接 MIC/表型证据者不纳入；仅列为筛选候选而未完成功能确认者不纳入；无法在 H37Rv 层面解析到具体 paralog 者不纳入。
- 对药物特异性降低 MIC 或增加敏感性的基因予以保留，因其同样可解释表型差异。

## 4. 基因范围拓展与交叉注释

对每种药物，从精确药名扩展至药物类别（氟喹诺酮类、硫酰胺类、二线注射类、硝基咪唑类、草酰胺类及叶酸通路相关药物）；候选位点从标准基因名扩展至 Rv 号、同义词、操纵子及旁系名称。对共享明确生化通路的药物（如 ETO 与 PTO），仅在文献支持共同激活酶、靶点或调控通路时进行交叉注释；若证据仅支持通路层面的泛化而不支持具体位点，则不据此扩展主表。

## 5. 筛选流程与引文校核

基因检索与初步筛选由一名研究人员作为主要执行者完成。为控制单人筛选的主观偏差，辅以两层独立校验：

1. **引文校核**：对中间工作表中的全部参考文献逐条校核；PMID 明显错误、文献主题与相应药物-基因关系不符、或仅保留占位式引用者，替换为本地核实的原始研究文献；对最初由综述提示的候选位点，综述仅用于发现线索，主表引文优先替换为与纳入理由一致的原始研究。
2. **抽样复核**：对最终保留条目按不少于 10% 随机抽样，由另一名研究人员独立复核基因-药物映射、证据方向与引文，分歧经讨论解决。

所有保留位点最终经人工统一复核药物标签、基因别名、证据方向及引用信息后写入完成表；新增基因的逐药清单与数量见 Supplementary Table S3。经上述流程，最终 GeneGrid 共 132 条药物-基因条目，其中 67 条为文献补充的新候选：45 个 WHO 目录之外新增基因（38 条，对应 40 篇唯一 PMID 文献，另有非 PMID 的目录表或预印本来源）与 30 个 WHO 已有基因向其他药物的拓展（29 条，如 ethA/ethR/inhA 等向 PTO、embA/B/C 向 KAN/AMK 的拓展）。两类基因不重叠。
