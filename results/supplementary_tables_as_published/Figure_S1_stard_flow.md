# Figure S1. STARD flow of isolates through the study

![Figure S1](Figure_S1_stard_flow.png)

*Figure S1. STARD flow of isolates through the study.*
**Index test**: TB-MutFormer, a drug-specific Transformer over mutation-event inputs, applied as the frozen full-event model with a fixed resistance-probability threshold of 0·5 and no threshold tuning.
**Reference standard**: phenotypic drug-susceptibility testing as recorded by each contributing study, using that source's own critical concentration without recalibration across sources.
**Participants**: *Mycobacterium tuberculosis* isolates held in the CRyPTIC data compendium and in the 17 public BioProjects listed in Supplementary Table S1b; no new specimens were collected. Isolates entered the analysis if they had at least one recorded drug-susceptibility phenotype and a variant call set passing the filters described in the Supplementary Methods.
**Split**: all 841 PRJEB2138 isolates were set aside in their entirety as the independent external cohort before any training, parameter selection or threshold fitting, as a BioProject-level split; the remaining 24,906 isolates formed the development cohort.
**Per-drug flow**: drug-specific external sets comprised 377-841 isolates with susceptible or resistant reference labels (59-522 resistant); intermediate, conflicting and unlabelled records were excluded from binary classification. The exact cross-tabulation of index-test results against reference-standard results for each drug is given in Supplementary Table S2.
