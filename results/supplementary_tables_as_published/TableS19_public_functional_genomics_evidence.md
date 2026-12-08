# Supplementary Table S19 - Public functional-genomics evidence for prioritised candidates

**Supplementary Table S19 | Public functional-genomics evidence for prioritised candidates.**
**Part A** lists the 12 mutation-level hypotheses of Table 1; **Part B** lists the 44 drug-gene groups of Supplementary Tables S17 and S18. For each entry the table reports the model's mean signed importance, the direction expected from the curated mechanism, the resulting public-evidence class, and - where available - the drug-matched direct effect (log2 fold-change for CRISPRi screens; relative fitness for Tn-seq screens) with its FDR, or the effect measured in a surrogate drug (proxy) together with the pathway, cross-resistance or drug-class scope of that proxy. Baseline essentiality is taken from the CRISPRi and Tn-seq essentiality datasets and is not treated as resistance evidence. Proxy evidence was never counted as drug-matched support; "no drug-matched data" means that no screen testing the candidate's own drug covered that gene. Effect magnitudes from different screens are not directly comparable, because assays, drug concentrations and time points differ. Screens test gene-level function, so they support - but do not establish - allele-level causality. 

**Source datasets.** CRISPRi chemical genetics: Li et al., *Nature Microbiology* 2022 (PMC9159947, PRJNA738381). Tn-seq cross-technology comparison: Xu et al. 2017 (PMID 28893793). In vivo Tn-seq: Bellerose et al., *mSystems* 2020 (PMC7406225, GSE154627; doi:10.1128/mSystems.00396-20). PZA/POA/MZA Tn-seq: *PNAS Nexus* 2025 (PMC12342587, doi:10.1093/pnasnexus/pgaf242). These four datasets are cited as references 18-21 in the main reference list.

## Part A. Mutation-level hypotheses of Table 1 (n = 12)

| Drug | Gene | Variant | Model signed importance | Carrier count | MH OR (95% CI) | q_BH | Lineage-specific | Conditional-coresistance test | Cross-project direction | Public evidence class | Direct dataset | Direct effect | Direct FDR | Proxy drug | Proxy scope | Proxy effect | Proxy FDR | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AMK | embB | p.Cys361Ser | 0.45 | 5 | 10.16 (2.63-39.27) | 6.4×10-3 | - | Coresistance marker (no support in RIF-S/INH-S) | 1/1 (n=5) | Cross-drug proxy evidence |  |  |  | EMB | cell_envelope_cross_resistance | -2.018 | 3.1e-05 | embB cell-envelope signal may share the EMB pathway; proxy only. |
| CPM | rpoB | p.His445Arg | 0.108 | 49 | 3.14 (1.58-6.22) | 9×10-3 | No | Independent of EMB (p=9.1×10-3); co-varies with INH | 3/3 (n=47) | Cross-drug proxy evidence |  |  |  | RIF | rpoB_cross_resistance | -2.125 | 9e-06 | rpoB His445Arg is a RIF/CPM cross-resistance marker; proxy only. |
| ETO | fabG1 | c.-15C>T | 0.561 | 1264 | 56.89 (47.33-68.37) | <1×10-4 | No | INH cross-resistance marker (fabG1 promoter, shared InhA pathway) | - | Cross-drug proxy evidence |  |  |  | INH | shared_InhA_pathway | -2.077 | 1.3e-05 | fabG1 promoter activation/InhA pathway is shared with INH; proxy only, not drug-matched. |
| ETO | fabG1 | c.609G>A | 0.407 | 167 | 29.77 (18.93-46.80) | <1×10-4 | No | fabG1 coding-region synonymous substitution, co-marker independent of the promoter signal | - | Cross-drug proxy evidence |  |  |  | INH | shared_InhA_pathway | -2.077 | 1.3e-05 | fabG1 promoter activation/InhA pathway is shared with INH; proxy only, not drug-matched. |
| INH | ahpC | c.-77T>G | 0.322 | 9 | 9.04 (1.95-41.90) | 0.31 | No | Not testable in RIF-S (no RIF-S carriers) | 1/1 (n=9) | Direct resistance evidence | CRISPRi (Li 2022) | -3.769 | 1.3e-05 |  |  |  |  |  |
| INH | ahpC | c.-57C>T | 0.241 | 24 | 18.78 (4.40-80.22) | 7.7×10-3 | No | Independent of RIF | 1/1 (n=21) | Direct resistance evidence | CRISPRi (Li 2022) | -3.769 | 1.3e-05 |  |  |  |  |  |
| INH | ahpC | c.-54C>T | 0.239 | 23 | 12.40 (3.67-41.96) | 5.5×10-3 | No | Independent of RIF (p=4×10-4) | 1/1 (n=19) | Direct resistance evidence | CRISPRi (Li 2022) | -3.769 | 1.3e-05 |  |  |  |  |  |
| KAN | whiB7 | c.-80A>C | 0.344 | 17 | 4.79 (1.59-14.43) | <1×10-4 | No | whiB7 regulatory-region variant (regulates eis expression), non-classical aminoglycoside resistance module | - | Cross-drug proxy evidence |  |  |  | CLR | whiB7_regulon | -3.378 | 7e-06 | whiB7 is a resistance regulator and Li 2022 CLR screen can test whiB7 vulnerability; not KAN-specific. |
| KAN | embB | p.Tyr319Ser | 0.278 | 147 | 1.84 (1.11-3.08) | <1×10-4 | No | embB cell-envelope candidate, boundary marker with the same origin as the AMK embB signal | - | Cross-drug proxy evidence |  |  |  | EMB | cell_envelope_cross_resistance | -2.018 | 3.1e-05 | embB boundary marker may share the EMB pathway; proxy only. |
| PTO | fabG1 | c.-15C>T | 0.46 | 32 | 11.20 (4.96-25.26) | 1.3×10-3 | No | INH/ETH cross-resistance marker, shares the InhA pathway with ETO | - | Cross-drug proxy evidence |  |  |  | INH | shared_InhA_pathway | -2.077 | 1.3e-05 | fabG1 promoter activation/InhA pathway is shared with INH; proxy only, not drug-matched. |
| PTO | mshC | c.171C>T | 0.203 | 127 | 12.41 (6.88-22.37) | 1.3×10-3 | Yes | mycothiol ligase, non-classical prodrug-activation bypass candidate | - | No drug-matched data |  |  |  |  |  |  |  |  |
| PZA | Rv3008 | c.-229A>C | 0.012 | 10 | 7.85 (2.80-22.00) | 9.6×10-3 | Yes | Independent of RIF and INH | 1/1 (n=10) | Direct resistance evidence (directional only) | In vivo Tn-seq (Bellerose 2020) | -0.04065 | 0.5 |  |  |  |  |  |

## Part B. Drug-gene groups of Supplementary Tables S17 and S18 (n = 44)

| Drug | Gene | Mutation(s) | Model signed importance | Candidate source | Public-evidence class | Direct dataset | Direct effect | Direct FDR | Proxy drug | Proxy scope | Proxy effect | Proxy FDR | Baseline essentiality | Notes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| AMK | PPE42 | c.-125A>C | 0.512 | S15 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | NE |  |
| AMK | embA | c.1500G>A; p.Gln497Arg; p.Gln497His; p.Tyr502Cys | 0.629 | S15 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | ES |  |
| CPM | rpoB | c.-498A>G; c.-90A>G; p.Arg845Gln; p.Asp571Tyr; p.Leu1127Pro | 0.437 | S15 | Cross-drug proxy evidence |  |  |  | RIF | rpoB_cross_resistance | -2.125 | 9e-06 | ES | rpoB His445Arg is a RIF/CPM cross-resistance marker; proxy only. |
| EMB | celA1 | p.Cys213Trp | -0.284 | S16 | Resistance-pathway evidence | CRISPRi (Li 2022) | 0.2533 | 0.0027 |  |  |  |  | NE |  |
| EMB | Rv1273c | p.Gln480Arg | 0.278 | S15 | Resistance-pathway evidence | CRISPRi (Li 2022) | 0.2132 | 0.02 |  |  |  |  | NE |  |
| EMB | ppsA | p.Gly1026Cys | 0.263 | S15 | Resistance-pathway evidence | CRISPRi (Li 2022) | 0.3429 | 7e-06 |  |  |  |  | NE |  |
| EMB | ppsB | p.Ala492Ser; p.His361Arg | 0.53 | S15 | Resistance-pathway evidence | CRISPRi (Li 2022) | 0.3967 | 7e-06 |  |  |  |  | NE |  |
| ETO | ino1 | c.849C>G; p.Glu216Asp | 0.57 | S15 and S16 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | ES |  |
| ETO | mshB | c.475ins | 0.703 | S15 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | NE |  |
| ETO | mshC | c.1119T>C | -0.32 | S16 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | GD |  |
| ETO | virS | c.-291C>T; c.522G>T; c.738G>T | -0.278 | S16 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | NE |  |
| ETO | nudC | c.377ins | 0.772 | S15 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | NE |  |
| ETO | fabG1 | c.-20C>T; c.624G>A | 0.774 | S15 | Cross-drug proxy evidence (supportive) |  |  |  | INH | shared_InhA_pathway | -2.077 | 1.3e-05 | ES | fabG1 promoter activation/InhA pathway is shared with INH; proxy only, not drug-matched. |
| INH | iniC | c.139del | -0.371 | S16 | No drug-matched evidence (tested, not significant) | CRISPRi (Li 2022) | -0.4786 | 0.051 |  |  |  |  | NE |  |
| INH | nat | c.310ins | -0.244 | S16 | No drug-matched evidence (tested, not significant) | CRISPRi (Li 2022) | 0.9794 | 0.13 |  |  |  |  | NE |  |
| INH | Rv0485 | c.-492T>A | -0.35 | S16 | Resistance-pathway evidence | CRISPRi (Li 2022) | 1.525 | 2.5e-05 |  |  |  |  | NE |  |
| INH | nadD | c.291C>T | -0.454 | S16 | Resistance-pathway evidence | CRISPRi (Li 2022) | 3.082 | 2.5e-05 |  |  |  |  | ES |  |
| INH | ahpC | c.-39C>G; c.-54ins; c.-62C>T; c.-74G>T; c.-75T>G | 0.796 | S15 | Direct resistance evidence | CRISPRi (Li 2022) | -3.769 | 1.3e-05 |  |  |  |  | NE |  |
| KAN | Rv0194 | p.Ala236Thr | -0.288 | S16 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | GA |  |
| KAN | Rv0528 | p.His109Arg | 0.265 | S15 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | ES |  |
| KAN | PPE42 | p.Gln356Pro | 0.289 | S15 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | NE |  |
| KAN | fprA | p.Val126Ile | -0.273 | S16 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | NE |  |
| KAN | Rv3737 | p.Gly445Ser; p.Val280Ile | -0.268 | S16 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | NE |  |
| KAN | embA | p.Gln497Arg; p.Tyr496His; p.Tyr502Cys; p.Val479Met | 0.369 | S15 and S16 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | ES |  |
| LFX | Rv2688c | p.Glu46Ter | 0.337 | S15 | Direct resistance evidence (directional only) | CRISPRi (Li 2022) | -0.6744 | 0.088 |  |  |  |  | NE |  |
| LFX | pks12 | p.Glu3061Val | 0.305 | S15 | Resistance-pathway evidence | CRISPRi (Li 2022) | 0.2366 | 2.7e-05 |  |  |  |  | NE |  |
| LFX | ppsB | p.Ala917Glu; p.Gly1387Ter; p.Gly930Ter; p.Thr915Lys | 0.695 | S15 and S16 | Resistance-pathway evidence | CRISPRi (Li 2022) | 0.1817 | 0.042 |  |  |  |  | NE |  |
| MFX | Rv2688c | p.Glu46Ter | 0.602 | S15 | No drug-matched evidence (baseline essentiality only) |  |  |  | LFX | fluoroquinolone_class | -0.6744 | 0.088 | NE | LVX/LFX is in the same fluoroquinolone class; class-level proxy only. |
| MFX | ppsA | p.Asp434Ala | 0.26 | S15 | No drug-matched evidence (baseline essentiality only) |  |  |  | LFX | fluoroquinolone_class | 0.1928 | 0.23 | NE | LVX/LFX is in the same fluoroquinolone class; class-level proxy only. |
| MFX | pks12 | p.Glu2488Ter; p.Pro3062Gln | 0.396 | S15 | Cross-drug proxy evidence |  |  |  | LFX | fluoroquinolone_class | 0.2366 | 2.7e-05 | NE | LVX/LFX is in the same fluoroquinolone class; class-level proxy only. |
| MFX | ppsB | p.Gly930Ter | 0.574 | S15 | Cross-drug proxy evidence |  |  |  | LFX | fluoroquinolone_class | 0.1817 | 0.042 | NE | LVX/LFX is in the same fluoroquinolone class; class-level proxy only. |
| OFX | Rv3361c | p.Arg78Trp | 0.355 | S15 | Cross-drug proxy evidence |  |  |  | LFX | fluoroquinolone_class | -0.5277 | 5e-05 | NE | LVX/LFX is in the same fluoroquinolone class; class-level proxy only. |
| PTO | mshB | c.271del; c.725ins | 0.362 | S15 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | NE |  |
| PTO | mshC | c.828G>A | -0.254 | S16 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | GD |  |
| PTO | virS | c.894G>A; c.905del | 0.362 | S15 and S16 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | NE |  |
| PTO | nudC | c.734del | 0.38 | S15 | No drug-matched evidence (baseline essentiality only) |  |  |  |  |  |  |  | NE |  |
| PTO | fabG1 | c.-179C>T | 0.28 | S15 | Cross-drug proxy evidence (supportive) |  |  |  | INH | shared_InhA_pathway | -2.077 | 1.3e-05 | ES | fabG1 promoter activation/InhA pathway is shared with INH; proxy only, not drug-matched. |
| PZA | lprG | p.Leu204Pro | 0.789 | S15 | Direct resistance evidence | Tn-seq (PNAS Nexus 2025) | 0.4156 | 1.6e-07 |  |  |  |  | NE |  |
| PZA | glpK | p.Arg395Gly | 0.25 | S15 | Direct resistance evidence | In vivo Tn-seq (Bellerose 2020) | 3.142 | 0.002 |  |  |  |  | NE |  |
| RIF | rpoC | p.Arg815Leu; p.Leu1034Met; p.Met733Ile; p.Val709Phe | 0.323 | S15 | Resistance-pathway evidence (indirect) | CRISPRi (Li 2022) | -2.188 | 9e-06 |  |  |  |  | ES |  |
| RIF | prpD | c.1578A>T | -0.474 | S16 | Resistance-pathway evidence | CRISPRi (Li 2022) | 0.4216 | 0.038 |  |  |  |  | NE |  |
| RIF | Rv0194 | p.Ile172Met | 0.474 | S15 | Direct resistance evidence | CRISPRi (Li 2022) | -0.4426 | 0.045 |  |  |  |  | GA |  |
| SM | Rv0194 | p.Ala48Val; p.Asp46Gly; p.His241Asn | 0.558 | S15 | Direct resistance evidence (directional only) | CRISPRi (Li 2022) | -0.2975 | 0.44 |  |  |  |  | GA |  |
| SM | ppsB | p.Ala917Glu | 0.472 | S15 | Resistance-pathway evidence | CRISPRi (Li 2022) | 0.2196 | 0.024 |  |  |  |  | NE |  |
