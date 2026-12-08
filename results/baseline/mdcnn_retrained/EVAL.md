# Retrained MD-CNN on the PRJEB2138 external cohort

Training set: union of the 18 `*_final_fulltrain_all.json` splits (24,906 strains).
The 841 PRJEB2138 strains are not in any training split.
Encoding follows Green et al. 2022 (FRS >= 0.75, DP >= 20).

macro AUROC: **retrained 0.8195** | published MD-CNN zero-shot 0.8392 | TBGF fullaf 0.857

| drug   |   n |   n_R |   n_S |   AUROC_MDCNN_A' |   AUROC_MDCNN_official |   AUROC_TBGF_fullaf |   TBGF_main_MDCNN_baseline |
|:-------|----:|------:|------:|-----------------:|-----------------------:|--------------------:|---------------------------:|
| RIF    | 841 |   422 |   419 |           0.9655 |                 0.9637 |              0.9582 |                     0.9678 |
| INH    | 840 |   522 |   318 |           0.9769 |                 0.9742 |              0.9787 |                     0.9761 |
| PZA    | 837 |   163 |   674 |           0.7832 |                 0.8331 |              0.7671 |                     0.8321 |
| EMB    | 841 |   242 |   599 |           0.8351 |                 0.8523 |              0.8495 |                     0.8531 |
| SM     | 841 |   480 |   361 |           0.9282 |                 0.9275 |              0.9404 |                     0.9397 |
| LFX    | 422 |   117 |   305 |           0.7508 |                 0.7509 |              0.8306 |                     0.7489 |
| CPM    | 425 |    68 |   357 |           0.6898 |                 0.7653 |              0.8026 |                     0.7646 |
| AMK    | 425 |    59 |   366 |           0.736  |                 0.7716 |              0.7937 |                     0.7351 |
| MFX    | 377 |   101 |   276 |           0.7766 |                 0.7862 |              0.8381 |                     0.7884 |
| OFX    | 424 |   119 |   305 |           0.7529 |                 0.7672 |              0.8107 |                     0.7764 |
