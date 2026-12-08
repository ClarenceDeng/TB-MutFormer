# Supplementary Note 1. Inclusion and Exclusion Criteria for Drug-Resistance-Associated Candidate Genes in GeneGrid

This Note complements the brief description of GeneGrid construction in the Methods of the main text, specifying the inclusion and exclusion criteria for candidate resistance genes beyond the WHO catalogue and the interval-mapping rules on the H37Rv reference genome.

## 1. Baseline sources

GeneGrid construction begins with the WHO catalogue of resistance-associated mutations and its corresponding drug-gene baseline information. On this foundation, candidate genes and regulatory regions that may affect the minimum inhibitory concentration (MIC) or phenotypic resistance are systematically supplemented on a per-drug basis through literature searches and manual curation.

## 2. Overview of rules

| Module | Rule |
| --- | --- |
| Baseline inclusion | Classical resistance genes in the WHO catalogue and its corresponding drug-gene baseline information are directly adopted as the initial GeneGrid set |
| Priority expansion scope | Drug targets, genes involved in prodrug activation/inactivation, metabolic bypass and compensatory pathways, efflux and transport systems, and loci reported in candidate-gene sequencing, genome-wide association, phenotype-genotype discordance analyses, and functional screens to be associated with changes in drug susceptibility |
| Inclusion condition 1 for genes outside the WHO catalogue | Clinical-isolate evidence linking a variant in the gene to elevated MIC, phenotypic resistance, or reduced drug susceptibility |
| Inclusion condition 2 for genes outside the WHO catalogue | Clear functional evidence that gene deletion, overexpression, site-directed mutagenesis, complementation experiments, or heterologous expression alters susceptibility to the corresponding drug |
| Not included independently 1 | Genes supported only by pathway membership, drug-induced expression, omics correlations, or biological plausibility are not included independently |
| Not included independently 2 | Non-classical loci that appear only as co-mutations in early candidate screens, without subsequent independent replication or functional validation, are not included independently |
| Drug assignment | Drug mapping is based on the specific drug, drug class, or explicitly reported resistance phenotype described in the literature |
| Interval mapping | All included genes are mapped to H37Rv; single-gene entries extend up to 500 bp upstream of the coding region in the direction of transcription, bounded by adjacent genes to avoid overlap; operons or contiguous gene clusters are represented by the combined interval spanning the first and last genes, with their corresponding 5' upstream regulatory regions retained |

## 3. Detailed inclusion criteria

1. GeneGrid is not an unconstrained, prior-free genome-wide search space; it is a set of drug-specific candidate regions constructed for the review of resistance mechanisms.
2. Candidate genes outside the WHO catalogue must satisfy at least one of two criteria, clinical-isolate association evidence or clear functional evidence, before entering the primary-analysis candidate space.
3. Literature curation prioritizes evidence that directly links to a resistance phenotype or to MIC changes, over indirect clues that merely have general biological plausibility.

## 4. Detailed exclusion criteria

1. Genes that are included solely because they fall within a known resistance pathway, but that lack direct clinical or functional support, are not included independently.
2. Genes supported only by drug-induced expression, multi-omics correlations, or theoretical inference are not independently adopted as GeneGrid candidates.
3. Non-classical loci that appear only against a co-mutation background in initial screening studies, without subsequent independent replication or functional validation, are not included independently.

## 5. H37Rv interval definitions and handling of regulatory regions

1. All candidate entries are mapped to the H37Rv reference-genome coordinates.
2. Single-gene entries include the coding region by default and extend up to 500 bp upstream in the direction of transcription to cover potential promoter regions.
3. If the upstream extension would overlap an adjacent gene, it is truncated at the boundary of that gene.
4. For operons or contiguous gene clusters, the GeneGrid range is defined by the combined interval spanning the first and last genes, with the corresponding 5' upstream regulatory regions retained.

## 6. Scope of use

GeneGrid defines the candidate space available to the main-text model for ranking and interpretation, rather than an unbiased discovery scan across all genomic positions. The model can therefore prioritize mutation events within this candidate space. For unknown resistance mechanisms that lie entirely outside GeneGrid and offer neither existing mechanistic clues nor adjacent structural context, the candidate space must continue to be expanded through the accumulation of further samples, catalogue updates, and independent mechanistic studies.

## 7. Search and citation methods

This Note describes the inclusion/exclusion criteria and interval mapping. The literature search strategy, search boundaries, adjudication criteria, and citation-verification workflow for candidate genes outside the WHO catalogue are described in Supplementary Note 2.
