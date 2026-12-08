# Supplementary Note 2. Search, inclusion, and citation verification of potential MIC-altering genes beyond the WHO catalogue

This note corresponds to the construction of the "drug-specific candidate regions" set described in the main-text Methods and describes the literature search strategy, search boundaries, adjudication criteria, and citation verification workflow for candidate genes beyond the WHO catalogue. The complete inclusion/exclusion rules and H37Rv interval mapping are given in Supplementary Note 1.

## 1. Study baseline and scope

The WHO catalogue of drug resistance mutations and the original WHO drug-gene table (`WHO-UCN-TB-2023.7-eng.xlsx`) served as the baseline. Genes already listed in the WHO catalogue were treated as the baseline set and were not re-listed as "new resistance genes"; "new/supplementary candidates" refers only to genes outside the WHO catalogue that were included according to the criteria below. The supplementary search covered all 18 drugs in the table (AMK, BDQ, CFZ, CPM, DLM, EMB, ETO, INH, KAN, LFX, LZD, MFX, OFX, PAS, PTO, PZA, RIF, SM). The literature search covered publications up to July 31, 2026.

## 2. Search strategy and search boundaries

The search relied primarily on PubMed and used a layered, iterative manual approach rather than a single fixed query or a systematic review protocol (search volume and screening records were not reported following the PRISMA workflow; complete search queries and screening records are available from the editors on request). The search was executed in two rounds:

1. **Drug-first search**: search terms combined *Mycobacterium tuberculosis* (*M. tuberculosis* / tuberculosis) with full drug names, abbreviations, and drug-class terms, joined with phenotypic terms such as resistance, susceptibility, hypersusceptibility, MIC, minimum inhibitory concentration, and drug susceptibility. When the results were too broad or stronger evidence constraints were required, mechanism- or evidence-related terms such as gene, mutation, variant, overexpression, deletion, knockout, knockdown, complementation, CRISPRi, and efflux were added.
2. **Gene-first supplementary search**: candidate loci were re-searched by combining gene symbols, Rv locus numbers, operon names, synonyms, and paralog names, supplemented by review tracing, reference-list backtracking, and targeted PMID verification, to reduce omissions arising from any single search path.

The representative search framework was: `("Mycobacterium tuberculosis" OR "M. tuberculosis" OR tuberculosis) AND (drug name/abbreviation/drug class) AND (resistance OR susceptibility OR MIC OR "minimum inhibitory concentration")`, with `(gene OR mutation OR variant OR overexpression OR deletion OR knockout OR CRISPRi OR efflux)` added when necessary; for already identified candidate genes, supplementary searches and evidence tracing used `("gene symbol" OR "Rv number" OR "synonym") AND (drug name/class) AND (resistance OR susceptibility OR MIC)`.

**Stopping criteria**: for each drug, at least one round of drug-first search and one round of gene-first supplementary search were completed; the search for a given drug was terminated when two consecutive supplementary rounds yielded no new candidates. Because the search was a targeted manual effort, this boundary is a coverage convention rather than an exhaustive guarantee over all published literature.

**Limitations**: the search covered only literature indexed in PubMed and did not systematically include non-English-language literature, preprints, or other databases such as Embase and Scopus; mechanisms supported mainly by non-English or grey literature may therefore have been missed.

## 3. Adjudication criteria

The complete inclusion/exclusion rules are given in Supplementary Note 1; only the adjudication criteria at the search level are described here.

- Candidate genes beyond the WHO catalogue were required to satisfy either the "clinical isolate evidence" or the "clear functional evidence" criterion in Note 1; a gene supported by a single study could be included when the evidence was direct and no contrary evidence was found. "No contrary evidence found" means that the search identified no explicit contrary report indicating that the gene is unrelated to drug resistance, contributes only a minor effect, or does not reproducibly alter the MIC.
- Genes supported only by pathway association, induced expression, omics correlation, or computational prediction, without direct MIC or phenotypic evidence, were not included; genes listed only as screening candidates without completed functional confirmation were not included; and genes that could not be resolved to a specific paralog at the H37Rv level were not included.
- Genes that specifically lower the MIC of a drug or increase susceptibility were retained, because they can equally account for phenotypic differences.

## 4. Gene-range expansion and cross-annotation

For each drug, the search expanded from the exact drug name to the drug class (fluoroquinolones, thioamides, second-line injectables, nitroimidazoles, oxazolidinones, and folate-pathway-related drugs); candidate loci expanded from standard gene names to Rv numbers, synonyms, operons, and paralog names. For drugs sharing a clear biochemical pathway (e.g., ETO and PTO), cross-annotation was applied only when the literature supported a shared activating enzyme, target, or regulatory pathway; when the evidence supported only pathway-level generalization without implicating a specific locus, the main table was not expanded on that basis.

## 5. Screening workflow and citation verification

Gene retrieval and initial screening were carried out by one researcher as the primary executor. To control for the subjective bias of single-person screening, two layers of independent verification were applied:

1. **Citation verification**: every reference in the intermediate worksheet was checked item by item. References with clearly erroneous PMIDs, topics inconsistent with the corresponding drug-gene relationship, or placeholder-only citations were replaced with locally verified original research papers. For candidate loci originally suggested by reviews, the reviews served only to identify leads, and the main-table citations were preferentially replaced with original studies consistent with the reason for inclusion.
2. **Sampled re-review**: at least 10% of the final retained entries were randomly sampled and independently re-reviewed by a second researcher for the gene-drug mapping, the direction of evidence, and the citations; disagreements were resolved by discussion.

After this workflow, all retained loci were finally reviewed manually for drug labels, gene aliases, direction of evidence, and citation information before being written into the final table; the per-drug list and counts of new genes are given in Supplementary Table S12. The final GeneGrid comprised 132 drug-gene entries, of which 67 were new candidates added from the literature: 45 newly added genes beyond the WHO catalogue (38 entries, corresponding to 40 unique-PMID papers, plus non-PMID catalogue-table or preprint sources) and 30 extensions of WHO genes to additional drugs (29 entries, such as the extension of ethA/ethR/inhA to PTO and of embA/B/C to KAN/AMK). The two categories do not overlap.
