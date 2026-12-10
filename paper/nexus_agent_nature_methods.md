# NEXUS-Agent: a governed multi-agent system for spatial omics analysis with measured confidence and auditable evidence

*Article — prepared following the Nature Methods format (Abstract ≤150 words; main text with Introduction, Results and Discussion; Online Methods; Data and Code availability). Draft for internal review.*

**Authors:** [Author list and affiliations to be completed]

**Correspondence:** [to be completed]

---

## Abstract

Large language model agents are increasingly used to analyse spatial omics data, but they report findings without calibrated confidence, can return enrichment on noise and give reviewers no record to audit. Here we present NEXUS-Agent, a multi-agent system in which every biological claim must pass an independent Critic agent that applies statistical controls and attaches evidence before a report is written. Agents for quality control, annotation, spatial niches and pathway enrichment run as a fixed graph under a written design specification. On 25 public datasets from nine technologies, including every open 10x Genomics chemistry with tissue images, random gene lists were reported as enriched 0–4% of the time (up to 100% with a whole-genome background), and cell-type confidence calibration error fell from 0.39 to 0.06 on Slide-seqV2. Niche agreement with published regions did not exceed simple expression clustering. The system processes 372,000 cells end to end in 38 minutes on CPU.

---

## Author summary

Spatial transcriptomics measures which genes are active at each position in a tissue, producing data sets of hundreds of thousands of cells. Turning these data into biological conclusions takes many analysis steps, and each step can produce patterns that look meaningful but are not. AI "agents" built on large language models are now being used to run such analyses automatically, but they report their conclusions without saying how likely each one is to be right, and without the checks a statistician would apply.

We built NEXUS-Agent so that every conclusion it reports has to pass an independent reviewing agent first. That reviewer applies statistical checks, attaches the evidence behind the conclusion, and sends weak results back or to a human instead of reporting them. Every conclusion also carries a confidence measured from the data. We tested the system on 25 public data sets from nine technologies. It almost never reported biological pathways for random gene lists, a common error of standard methods, and its stated confidence matched how often it was actually right. It did not yet find tissue regions more accurately than simple methods, and we report that openly. The system analyses a 372,000-cell sample in under 40 minutes on an ordinary server.

---

## Main

Spatial transcriptomics now measures hundreds to tens of thousands of genes in situ across hundreds of thousands of cells per section, on platforms that differ in resolution, gene coverage and noise: sequencing-based arrays (Visium, Visium HD, Slide-seq), and imaging-based panels (MERFISH, seqFISH, Xenium)^1–5^. Analysing such data requires a chain of choices — quality filters, normalization, clustering, annotation, spatial statistics, enrichment — and each choice can create apparent biology. Mature toolkits such as Scanpy^6^ and Squidpy^7^ implement the individual steps, but the burden of choosing and controlling them remains with the analyst.

Agentic systems built on large language models (LLMs) aim to take on that burden by planning and executing analyses from a natural-language goal^8–11^. Benchmarks of such agents on spatial data show that they frequently reach confident but wrong conclusions: they fall back on prior biological knowledge rather than the data, group by the wrong variable, or miss metadata^12^. A broader problem is that an agent's output is a narrative: claims arrive without a stated probability of being right, without the negative controls a statistician would require, and without a record a reviewer can check.

We reasoned that the useful property of an analysis system is not autonomy but *accountability*: every reported claim should carry a confidence that means what it says, should have survived controls that would reject noise, and should be traceable to its evidence. NEXUS-Agent is designed around that requirement. Its behaviour is fixed by a written specification (the "Constitution", Supplementary Note 1) that defines which agents exist, what each may claim, the thresholds a claim must meet and the evidence it must carry. LLMs are optional and confined: they may parse the request and write a narrative over claims already accepted, but no model output can create a claim or change a confidence.

Here we describe the architecture, then evaluate it on 25 public datasets against the baselines that a generic pipeline or a code-writing agent would use. We report where the system's controls succeed — false-positive enrichment, confidence calibration, tissue-plausibility checks, scale — and where it does not yet beat simple baselines, which we consider equally part of the result.

---

## Results

### A governed agent graph in which claims must pass review

NEXUS-Agent is implemented as a directed graph of agents (LangGraph^13^) whose routing is fixed in code rather than chosen by a model (Fig. 1a). A **Coordinator** turns the analytical goal into a plan. A **QC** agent gates the raw data before any claim is made. A **Vision** agent segments nuclei (Cellpose^14^) and embeds cell morphology (OmiCLIP^15^ by default, or VGG16/DINOv2). An **Analyst** agent fuses morphology and expression when both are present and annotates cell types from expression. Opt-in **Spatial** and **Biology** agents define spatial niches, cell–cell signalling and pathway enrichment. Analyst, Spatial and Biology are the only claim producers.

Every claim producer's output goes to a **Critic** agent, which has three possible verdicts. *Pass* sends the claims to the report. *Veto* (confidence below 0.4) returns the output to the agent that produced it. *Escalate* (below 0.15, or after two vetoes of the same agent) sends the run to a human-review queue. The graph has no path from a claim producer to the report that bypasses Critic, and QC failure routes directly to human review without producing any claims. These properties are enforced by the graph's router functions and covered by regression tests.

On a pass, Critic also generates an evidence bundle for every claim — a Grad-CAM++ attribution map^16^ when image evidence was used, SHAP gene importances^17^ when a trained classifier made the call, and literature retrieved from a vector index with a similarity threshold, or an explicit "no supporting literature" flag. Bundles are stored in Postgres independently of the rendered report, so a claim can be verified without re-running the pipeline (Fig. 1b). Each agent message, verdict and confidence is logged, and reviewer corrections feed a gated fine-tuning loop for the cell-type classifier (Methods).

![Figure 1](figures/fig1_architecture.png)

**Figure 1 | Architecture of NEXUS-Agent.** **a**, The agent graph. Coordinator plans the analysis from the goal; QC gates the raw data, and a failing sample goes to human review without any claim being made. Vision (when an image is present) segments and embeds cells; Analyst annotates cell types and fuses modalities; Spatial and Biology (opt-in) define niches, signalling and pathways. Analyst, Spatial and Biology are the only claim producers, and each sends its claims to Critic. Critic's verdict is pass (to the report), veto (confidence < 0.4; back to the producing agent, at most twice per agent) or escalate (confidence < 0.15, or after two vetoes; to human review). Routing is implemented by deterministic functions, not chosen by a model. Dashed boxes run only when their input or opt-in flag is present. **b**, Governance, evidence and learning. A versioned design specification (the Constitution) fixes permitted claims, thresholds, evidence requirements and validation duties. On a pass, Critic stores an evidence bundle for every claim — an attribution map when image evidence was used, SHAP gene importances when a classifier made the call, and literature above a similarity threshold or an explicit 'none retrieved' flag — in Postgres and object storage, independently of the report, so any claim can be audited without re-running. The report weights each finding by its confidence tier. Reviewer corrections from the human-review queue feed a gated fine-tuning loop whose classifier is promoted only if it beats the current one. The optional language-model layer can parse the request and narrate already-passed claims, but cannot create or alter claims.

### What distinguishes NEXUS-Agent from existing analysis agents

Existing spatial and single-cell agents^8–11^ use an LLM to plan an analysis and write and execute code, and judge success by whether the code runs and the result reads plausibly. NEXUS-Agent inverts this: analysis methods are fixed, tested functions, and the system's intelligence is spent on *deciding whether a result may be reported*. Six properties, taken together, are to our knowledge unique to it (Table 1):

1. **Mandatory, independent review.** No claim reaches the report without a Critic verdict; the graph has no bypass, and rejection sends work back (at most twice) or to a human rather than being smoothed over.
2. **Confidence measured from the data and checked for calibration.** Every claim carries a confidence derived from stability or neighbourhood agreement, never self-reported by a model, and the benchmark measures whether it is calibrated.
3. **Null controls built into the analysis.** Shuffled-coordinate controls for niches, annotated-gene backgrounds for enrichment and bootstrap stability for markers and terms are part of every run, not optional post hoc checks; claims that fail them are withheld and labelled as such.
4. **Auditable per-claim evidence.** Attribution maps, gene importances and literature (or an explicit absence of it) are stored per claim independently of the report, so any claim can be verified without re-running.
5. **A written, versioned design specification.** Thresholds, permitted claims, evidence requirements and validation duties are defined in a constitution whose amendments are recorded and ratified, so the system's behaviour is reviewable as a document rather than inferred from prompts.
6. **LLMs cannot create or alter claims.** The optional language layer may parse a request and summarize accepted findings; sentences that do not cite a finding are removed. All results here were produced without it, so they are deterministic and reproducible.

A further practical difference is evaluation: NEXUS-Agent ships with a benchmark that scores each step against the baselines a generic pipeline or code-writing agent would use, across 25 datasets and every open 10x chemistry, and reports where it loses.

**Table 1 | Design properties of NEXUS-Agent and LLM-driven analysis agents.** *Properties of other systems are as described in their publications^8–11^ and must be confirmed against the final versions before submission.*

| Property | LLM-driven agents (e.g. SpatialAgent, CellAgent, CellVoyager, ChatSpatial) | NEXUS-Agent |
|---|---|---|
| Who decides the analysis steps | LLM plans and writes code | Fixed graph of tested functions; routing deterministic |
| Review before reporting | Self-check by the same or another LLM, if any | Mandatory Critic with numeric thresholds; veto and escalation paths |
| Confidence on each claim | Usually none, or model-stated | Measured from data; calibration benchmarked |
| Negative controls | Left to the generated code | Built in (shuffled coordinates, annotated background, bootstrap) |
| Evidence per claim | Narrative and plots | Stored bundle per claim, retrievable independently |
| Role of the LLM | Core reasoning engine | Optional; cannot create or change claims |
| Human oversight | Conversational | Review queue, attributed corrections, gated fine-tuning |
| Reproducibility | Varies run to run | Deterministic without the LLM layer |
| Disclosed failures | Rarely benchmarked against simple baselines | Benchmark against baselines on 25 datasets, losses reported |

### Confidence is computed from the data

The specification forbids constant or self-reported confidences. Each agent derives its confidence from a measurable property of the data (Methods): Vision from Cellpose's cell probability; Analyst's per-cell cell-type confidence from the agreement of the cell's 15 nearest expression neighbours with its call; Spatial's niche confidence from the minimum of the niche's bootstrap stability and its neighbourhood agreement; Biology's term confidence from the bootstrap stability of the term's genes. A consequence is that spatially structureless data score low and are vetoed, then escalated, rather than reported.

### Benchmark design

We assembled 25 public datasets spanning nine technologies (Supplementary Table 1): the five Squidpy datasets^7^ (Visium H&E and fluorescence mouse brain, MERFISH hypothalamus^1^, Slide-seqV2 cerebellum^3^, seqFISH embryo^4^), one section of the Allen Brain Cell atlas MERFISH data^18^, and 19 10x Genomics datasets covering Xenium v1 and Xenium Prime 5K, Visium fresh-frozen and FFPE, CytAssist FFPE and fresh-frozen, Targeted Visium with its whole-transcriptome parent library on the same spots, and Visium HD (16 µm bins). All 10x datasets were downloaded with their H&E image. Six datasets carry published labels against which accuracy can be scored.

Each analysis step was compared with baselines that represent what a generic pipeline or code-writing agent would do (Methods): Louvain or k-means clustering on expression for niches; per-cell argmax of marker scores, and Louvain clusters named by top-marker overlap ("agent-style"), for cell typing; and whole-genome or all-measured-gene backgrounds for enrichment. Results were averaged over three random subsamples of 2,000 cells and repeated at full dataset size.

### Enrichment controls prevent reporting pathways on noise

The most consequential false positive we found was in pathway enrichment. We drew random 30-gene lists from each dataset's measured genes — lists that should be enriched for nothing — and counted how often any term reached FDR < 0.05 (Fig. 2a). With a whole-genome background, random lists from targeted panels were reported as enriched up to 100% of the time, because a panel is itself a biased sample of the genome. Using all measured genes as the background still gave 16–45% on targeted panels. NEXUS-Agent's background is the set of measured genes that the gene-set library annotates (the GOseq/g:Profiler "annotated domain" convention^19,20^); with it, random lists were reported as enriched 0–4% of the time on all 25 datasets, at or below the nominal 5%.

Term confidence was previously reported as 1 − *p*, which is close to 1 for any significant term. It is now the bootstrap stability of the term's supporting genes. Per-dataset results are in Supplementary Table 10.

### Cell-type confidence is calibrated

A confidence is useful only if a claim made with confidence 0.8 is right about 80% of the time. We measured this with reliability diagrams and expected calibration error (ECE^21,22^) on the three labelled single-cell-resolution datasets (Fig. 3). The previous confidence — the bootstrap stability of the cell's cluster — was near 1.0 for any cluster of a few hundred cells: on Slide-seqV2, claims made at 0.99 were correct 46% of the time (ECE 0.39). Replacing it with per-cell neighbourhood agreement reduced ECE to 0.06 on Slide-seqV2 and 0.11 on MERFISH (from 0.12), and made confidence useful for selection: on Slide-seqV2, keeping the most confident 15% of claims raised accuracy from 51% to about 90%. On the Allen MERFISH section the new confidence is underconfident (ECE 0.19, against 0.02 previously): claims at ~0.3 confidence were right ~85% of the time. We report this rather than tune it away, because tuning on three datasets would not generalize.

### Cell-type annotation: strong on curated panels, behind a simple baseline elsewhere

Annotation scores canonical markers, restricted to the cell types plausible for the stated tissue, on expression clusters, and calls a type only if its score beats every other type by a margin and is supported by significant cluster markers (Methods). At full dataset size, the share of all cells named correctly was 0.95 on Allen MERFISH (agent-style baseline 0.86; per-cell argmax 0.52), 0.75 on Moffitt MERFISH (baseline 0.88) and 0.31 on Slide-seqV2 (baseline 0.49) (Fig. 2b). The system therefore leads on one dataset and trails the simple baseline on two. On Slide-seqV2 both methods are around 50% precise, consistent with 10 µm beads mixing transcripts from neighbouring cells. Reference-based label transfer, not marker lists, is the likely route to closing this gap (Discussion).

The tissue restriction matters for plausibility. Before kidney-specific types were added to the marker database, mouse kidney tubule spots were called "Hepatocyte", because several hepatocyte markers (APOA1, SERPINA1, TF) are also tubular, and the generic epithelial set was the only one permitted. With a kidney compartment (proximal and distal tubule, loop of Henle, collecting duct principal and intercalated cells, podocytes), the calls follow renal anatomy — cortex, outer medulla, inner medulla and hilar fat — in both a fresh-frozen and an FFPE section, and the share of spots named rose from 35% to 63% and from 10% to 74% respectively (Fig. 2c). No published labels exist for these sections, so this is a plausibility result, not an accuracy measurement.

### Spatial niches are stable and spatially real, but do not beat expression clustering

Niches are Louvain communities of BANKSY-style features^23^, which concatenate a cell's expression with its spatial neighbourhood average; this replaced k-means with silhouette-selected *k*, which chose two domains on both MERFISH brain datasets. Each niche is tested against a control in which spatial coordinates are shuffled, and niches that are too small or unstable under bootstrap are withheld from the findings and labelled as such.

Against published region labels (Fig. 2d), NEXUS niches reached adjusted Rand index (ARI^24^) 0.64 on Allen MERFISH, 0.58 and 0.64 on the two Visium brain sections, 0.31 on Moffitt MERFISH, 0.25 on seqFISH and 0.08 on Slide-seqV2 at full size. Louvain clustering of expression alone reached 0.64, 0.75, 0.81, 0.34, 0.44 and 0.12 on the same datasets, and k-means on expression reached 0.87 on Allen MERFISH. NEXUS niches did not outperform expression-only clustering on any labelled dataset. Two causes are apparent. First, at a fixed resolution the number of niches grows with the number of cells (32 niches on seqFISH against 22 published regions). Second, published labels are often cell-type-like rather than tissue-domain-like, which favours methods without spatial smoothing. None of the datasets reaches the production threshold the specification sets for domain recovery (ARI ≥ 0.70), and the system's reports state that its findings are provisional.

The spatial controls behave as intended: niches were more coherent than on shuffled coordinates in every dataset (for example, neighbour coherence 0.85 versus 0.28 on Visium H&E), and bootstrap stability ARI ranged from 0.81 to 0.99 at 2,000 cells.

### Cross-chemistry robustness

All 25 datasets completed the full graph end to end with a Critic pass. Per-cell QC (minimum 10 counts, log-count outlier at 5 median absolute deviations, ≤20% mitochondrial reads) passed 84–100% of cells on every dataset; an earlier sample-level rule had rejected the 10x mouse-brain Visium sample on its 16% mean mitochondrial fraction. Image QC loaded all 17 available H&E images and flagged one, a visibly soft Visium lymph node image (Supplementary Table 13).

The targeted-panel experiment quantifies a cross-platform limitation the specification requires us to disclose. On 3,000 shared spots, the Targeted Visium panel (1,056 genes) and its whole-transcriptome parent library gave niches that agreed only moderately (ARI 0.51), and cell types were named in both libraries on 7.5% of spots, agreeing on 8% of those. Marker-based annotation therefore does not transfer across gene panels of very different size.

### Scaling to hundreds of thousands of cells

Profiling a 30,000-bin Visium HD run showed that 52 of its 56 minutes were spent in per-claim database round trips. A 30,000-cell sample produces about 60,000 claims (one cell-type and one niche claim per cell), and evidence storage and retrieval opened a connection per claim. Batching evidence writes, retrieving literature once per distinct subject and fetching evidence in chunks reduced the run to 4 minutes 14 seconds, with identical verdicts, confidences and niches. At full size (Fig. 4), 99,000–164,000 cells completed in 13–18 minutes and the 372,000-cell Xenium lymph node in 38 minutes on CPU. Peak memory depended on gene count rather than cell count: 32–33 GB for whole-transcriptome Visium HD (18,000–19,000 genes) against 6–11 GB for Xenium panels of up to 5,000 genes.

---

## Discussion

NEXUS-Agent shows that an agentic analysis system can be built so that its claims carry calibrated confidence, survive explicit negative controls and remain auditable after the fact. The clearest gains are in the controls: a principled enrichment background removed a failure that reported pathways on random gene lists up to every time, and per-cell neighbourhood agreement turned an uninformative confidence into one that can be used to select reliable calls.

The results also show the limits of the current analysis methods. Spatial niches and marker-based annotation do not outperform simple expression baselines on most labelled datasets. We regard the honest reporting of this as a requirement of the design rather than an embarrassment: the specification requires measured degradation to be disclosed, and a system that reports its own uncertainty is only credible if its authors do the same. The governed architecture makes the methods replaceable; for example, reference-based annotation or resolution chosen by stability can be swapped in behind the same Critic, evidence and calibration machinery and immediately measured by the same benchmark.

Several limitations remain. First, image–expression fusion, a core aim of the design, does not yet run on public data: the fusion step requires image-segmented cells and expression rows to be the same cells, which no public dataset provides without registration. Every real-data claim in this study is therefore expression-only and labelled provisional. Where an image and expression profile are paired, the fusion network runs, but it is untrained; the system labels that path experimental and keeps its claims provisional until a trained fusion base is configured. Xenium's DAPI image, natively in the cell coordinate frame, and spot-level fusion for Visium are the natural next steps. Second, calibration was measured for cell-type claims only, on three datasets; niche and pathway confidences have no ground truth here. Third, whole-transcriptome samples return hundreds of significant pathway terms per run, which is statistically valid but hard to read. Fourth, we have not evaluated the system on an external agent benchmark such as SpatialBench^12^, which would allow direct comparison with LLM-driven agents.

Agentic analysis will be adopted in practice only if its outputs can be trusted and checked. We propose that the measurable properties used here — calibration error, false-positive rate under null inputs, and the availability of per-claim evidence — should be reported for any such system alongside its accuracy.

---

## Online Methods

### Software architecture

NEXUS-Agent is written in Python and orchestrated with LangGraph^13^ as a state graph with seven agent nodes (Coordinator, QC, Vision, Analyst, Spatial, Biology, Critic) and two terminal nodes (report, human review). Agents communicate by appending schema-validated message envelopes (agent, recipient, confidence, payload, verdict) to the run state. Routing is implemented by six deterministic router functions that read the state; no model chooses the next step. The run state can be checkpointed to Postgres. Messages, evidence bundles, provenance, escalations, reviewer corrections and fine-tuning runs are stored in Postgres (with pgvector for the literature index), and large binary artifacts (images, maps, heatmaps, expression matrices) in S3-compatible object storage. The design is governed by a versioned specification (Supplementary Note 1) whose amendments are recorded in a ratification log.

### Quality control

Expression QC computes per-cell metrics with Scanpy^6^ and scores the sample by the fraction of cells that pass three filters: total counts ≥10; log total counts no more than 5 median absolute deviations below the median; and mitochondrial fraction ≤20%. Image QC computes focus as the variance of the Laplacian and tissue coverage by Otsu thresholding, with the background side determined from the image border so that brightfield and fluorescence images are both handled. A sample failing QC is routed to human review without producing claims.

### Cell-type annotation and confidence

Expression is normalized to counts per cell, log-transformed and clustered (k-means on principal components, with the number of clusters scaled to sample size). For each cluster, each candidate cell type is scored as the mean z-scored expression of its measured canonical markers (curated from PanglaoDB, CellMarker 2.0 and the source publications; Supplementary Table 2), restricted to the compartments permitted for the stated tissue. A type is called if its score is at least 0.2 s.d., exceeds the best type of a different lineage by at least 0.1, has at least two measured markers, and at least one of its markers is a significant marker of the cluster (Wilcoxon test, Benjamini–Hochberg FDR < 0.05). Types with heterogeneous programmes (for example cerebellar granule cells and Purkinje cells) are scored as separate subprogrammes and reported under the parent type. Species is detected from gene-symbol case and markers are matched accordingly.

Per-cell confidence is the fraction of the cell's 15 nearest neighbours in expression space (principal components) whose own highest-scoring type equals the type called for the cell.

### Spatial niches

Features are the concatenation of each cell's principal components with the mean of its spatial nearest neighbours' components, weighted 0.8 (BANKSY-style^23^), with spatial graphs built separately per tissue section. Niches are Louvain communities^25^ (resolution 0.5) of a 15-nearest-neighbour graph of these features; communities with fewer than three cells are merged into their nearest neighbour. Niche confidence is the minimum of (i) bootstrap stability, the agreement of the niche's cells when niches are recomputed on resamples, and (ii) neighbourhood agreement, the share of a cell's spatial neighbours in the same niche. Spatial structure is tested by comparing neighbour coherence with that obtained after shuffling coordinates. Neighbourhood enrichment, co-occurrence and spatial autocorrelation (Moran's *I*) are computed with Squidpy^7^, and ligand–receptor interactions between adjacent niches with a permutation test over OmniPath pairs^26^. Critic's plausibility review withholds niches below 2% of cells or with stability below 0.6, flags niches whose marker identity disagrees with their dominant cell type, and flags cell types implausible for the stated tissue and pathway terms named after diseases, drugs or infections.

### Pathway enrichment

For each niche (or cluster), over-representation of library gene sets (GO Biological Process, KEGG, Reactome, WikiPathways, MSigDB Hallmark) among its significant markers is tested with a one-sided hypergeometric test against a background of the measured genes annotated by the library, with Benjamini–Hochberg correction. When g:Profiler^20^ is used, the equivalent `custom_annotated` domain scope is applied. Term confidence is the bootstrap stability of the term's supporting genes.

### Evidence bundles

For each claim on a pass, Critic stores an evidence bundle: a Grad-CAM++^16^ map (on VGG16's last convolutional layer, or on OmiCLIP's last transformer block with the cell's gene-sentence embedding as target) where image evidence was used; SHAP^17^ gene importances where a promoted cell-type classifier made the call; and the top literature passages above a cosine similarity of 0.75 from a pgvector index, or an explicit no-literature flag. Bundles are written in batches over one connection and fetched in chunks of 50,000 claims. Reports are rendered as self-contained HTML and as Markdown with separate map, table and per-claim evidence files; in both, presentation weight is tied to the confidence tier so that low-confidence findings cannot appear with the same weight as high-confidence ones.

### Optional language-model layer

When enabled, an LLM may (i) set the two opt-in analysis flags from a free-text request and (ii) write a narrative summary after Critic's pass. Narrative sentences that do not cite the findings they mention are removed. No model output can create a claim or change a confidence, and any failure falls back to the deterministic path. All results in this paper were produced with the LLM layer disabled.

### Benchmark

Experiments (implemented in `benchmark/comparison.py`, run with `scripts/run_comparison.py`): (A) niches against published region labels, scored by ARI and normalized mutual information over three seeds, with baselines Louvain on expression (Scanpy defaults), k-means with *k* = 4, k-means with silhouette-selected *k*, the previous NEXUS k-means method, and both clusterers given the true number of regions; (B) cell typing against published labels mapped to the marker database's types, scored as coverage, precision among named cells and the share of all cells named correctly, with per-cell argmax and agent-style (Louvain clusters named by top-10 marker overlap) baselines; calibration as reliability diagrams with 10 equal-width bins, ECE and selective accuracy; (C) false-positive enrichment on 50 random 30-gene lists per dataset, tested against a species-matched KEGG library under the annotated-measured-gene and whole-genome backgrounds; (D) the full graph end to end with the expression-only path; (E) targeted panel versus whole-transcriptome parent on shared spots; (F) image QC. Subsampled experiments used 2,000 cells per seed (3,000 for D); full-size experiments used all cells. Runs used CPU only, on a shared 128-core server with 251 GB of memory; full-size runs were limited to 120 GB.

### Statistics

ARI, normalized mutual information and silhouette were computed with scikit-learn. Multiple testing was controlled with Benjamini–Hochberg. ECE is the bin-weighted mean absolute difference between mean confidence and accuracy. Ranges reported are across datasets; values are means over seeds where seeds are stated (standard deviations are in Supplementary Tables 4–7; at full size results are deterministic).

### Software testing

The repository includes 291 tests: a fast suite (run in continuous integration without databases, network or model weights) and an integration suite that drives the real graph against Postgres, object storage and real model inference.

---

## Data availability

All datasets are public. The Squidpy datasets are retrieved with `squidpy.datasets`; the Allen Brain Cell atlas MERFISH data from the Allen Institute's public S3 bucket; the 10x Genomics datasets from the 10x Genomics website. `scripts/fetch_platform_datasets.py` downloads and converts every dataset used here, with no account required. Dataset identifiers are listed in Supplementary Table 1.

## Code availability

NEXUS-Agent, the benchmark and the scripts that produce every figure are available at [repository URL to be added] under [licence to be added].

---

## References

*Numbered in order of first citation. Entries marked [verify] must be checked against the published record before submission.*

1. Moffitt, J. R. et al. Molecular, spatial, and functional single-cell profiling of the hypothalamic preoptic region. *Science* **362**, eaau5324 (2018).
2. Ståhl, P. L. et al. Visualization and analysis of gene expression in tissue sections by spatial transcriptomics. *Science* **353**, 78–82 (2016).
3. Stickels, R. R. et al. Highly sensitive spatial transcriptomics at near-cellular resolution with Slide-seqV2. *Nat. Biotechnol.* **39**, 313–319 (2021).
4. Lohoff, T. et al. Integration of spatial and single-cell transcriptomic data elucidates mouse organogenesis. *Nat. Biotechnol.* **40**, 74–85 (2022).
5. Janesick, A. et al. High resolution mapping of the tumor microenvironment using integrated single-cell, spatial and in situ analysis. *Nat. Commun.* **14**, 8353 (2023).
6. Wolf, F. A., Angerer, P. & Theis, F. J. SCANPY: large-scale single-cell gene expression data analysis. *Genome Biol.* **19**, 15 (2018).
7. Palla, G. et al. Squidpy: a scalable framework for spatial omics analysis. *Nat. Methods* **19**, 171–178 (2022).
8. Xiao, Y. et al. CellAgent: an LLM-driven multi-agent framework for automated single-cell data analysis. *arXiv* (2024). [verify]
9. Wang, H. et al. SpatialAgent: an autonomous AI agent for spatial biology. *bioRxiv* (2025). [verify]
10. Alber, S. et al. CellVoyager: AI CompBio agent generates new insights by autonomously analyzing biological data. *bioRxiv* (2025). [verify]
11. ChatSpatial / STAgent — [verify authors, title and venue]
12. SpatialBench: a benchmark for AI agents on spatial biology analysis. [verify authors, title and venue]
13. LangChain, Inc. LangGraph (software). https://github.com/langchain-ai/langgraph
14. Stringer, C., Wang, T., Michaelos, M. & Pachitariu, M. Cellpose: a generalist algorithm for cellular segmentation. *Nat. Methods* **18**, 100–106 (2021).
15. Chen, W. et al. A visual–omics foundation model to bridge histopathology with spatial transcriptomics. *Nat. Methods* (2025). [verify]
16. Chattopadhay, A., Sarkar, A., Howlader, P. & Balasubramanian, V. N. Grad-CAM++: generalized gradient-based visual explanations for deep convolutional networks. In *Proc. IEEE WACV* 839–847 (2018).
17. Lundberg, S. M. & Lee, S.-I. A unified approach to interpreting model predictions. In *Adv. Neural Inf. Process. Syst.* **30** (2017).
18. Yao, Z. et al. A high-resolution transcriptomic and spatial atlas of cell types in the whole mouse brain. *Nature* **624**, 317–332 (2023).
19. Young, M. D., Wakefield, M. J., Smyth, G. K. & Oshlack, A. Gene ontology analysis for RNA-seq: accounting for selection bias. *Genome Biol.* **11**, R14 (2010).
20. Kolberg, L. et al. g:Profiler—interoperable web service for functional enrichment analysis and gene identifier mapping (2023 update). *Nucleic Acids Res.* **51**, W207–W212 (2023).
21. Naeini, M. P., Cooper, G. F. & Hauskrecht, M. Obtaining well calibrated probabilities using Bayesian binning. In *Proc. AAAI* **29** (2015).
22. Guo, C., Pleiss, G., Sun, Y. & Weinberger, K. Q. On calibration of modern neural networks. In *Proc. ICML* 1321–1330 (2017).
23. Singhal, V. et al. BANKSY unifies cell typing and tissue domain segmentation for scalable spatial omics data analysis. *Nat. Genet.* **56**, 431–441 (2024).
24. Hubert, L. & Arabie, P. Comparing partitions. *J. Classif.* **2**, 193–218 (1985).
25. Blondel, V. D., Guillaume, J.-L., Lambiotte, R. & Lefebvre, E. Fast unfolding of communities in large networks. *J. Stat. Mech.* P10008 (2008).
26. Türei, D., Korcsmáros, T. & Saez-Rodriguez, J. OmniPath: guidelines and gateway for literature-curated signaling pathway resources. *Nat. Methods* **13**, 966–967 (2016).

---

## Figure legends

**Figure 1 | Architecture of NEXUS-Agent.** Shown in the main text (above); vector files `figures/fig1_architecture.pdf` and `.svg`, generated by `figures/make_fig1_architecture.py`.

**Figure 2 | Accuracy and false-positive control on labelled and unlabelled data.** **a**, Fraction of random 30-gene lists reported as enriched (any term FDR < 0.05) under whole-genome, all-measured-gene and annotated-measured-gene backgrounds, for all 25 datasets; dashed line, nominal 5%. **b**, Cell-type annotation at full dataset size: share of all cells named correctly by NEXUS-Agent, per-cell argmax and agent-style baselines on Allen MERFISH, Moffitt MERFISH and Slide-seqV2. **c**, Spatial maps of cell-type calls in fresh-frozen (left) and FFPE (right) mouse kidney after adding kidney cell types. **d**, Niche agreement with published regions (ARI) for NEXUS-Agent and expression-clustering baselines at full dataset size. *[Panels a, b, d from `examples_out/comparison_final.json`, `examples_out/bigdata_accuracy.json`; panel c from the kidney annotation maps.]*

**Figure 3 | Calibration of cell-type confidence.** Top, reliability diagrams for the previous confidence (cluster bootstrap) and the current one (neighbourhood agreement) on Moffitt MERFISH, Allen MERFISH and Slide-seqV2 (3 seeds × 2,000 cells; bins with fewer than 20 claims hidden; marker area proportional to claims per bin); ECE given per dataset. Bottom, selective accuracy: accuracy of the claims kept when keeping the most confident first. *[`examples_out/calibration.png`.]*

**Figure 4 | Run time and memory at scale.** Wall-clock time and peak memory of the full graph against number of cells for the seven largest datasets (99,000–372,000 cells), and the 30,000-bin Visium HD run before and after batching evidence storage (56 min to 4 min). *[From `examples_out/bigdata_full/` and `examples_out/bigdata_scaling/`.]*

---

## Supplementary information

`supplementary_information.md` (generated by `make_supplementary.py` from the result files) contains:

- **Supplementary Note 1.** The design specification (the full Constitution is provided as a separate file).
- **Supplementary Note 2.** Benchmark design: every experiment, baseline and metric.
- **Supplementary Note 3.** How to read the comparisons.
- **Supplementary Note 4.** Provenance, caveats and known inconsistencies.
- **Supplementary Table 1.** The 25 datasets.
- **Supplementary Tables 2–3.** Marker database and tissue-to-compartment mapping.
- **Supplementary Tables 4–8.** Niches and cell typing at 2,000 cells and full size, with per-class recall.
- **Supplementary Table 9.** Calibration, with reliability bins.
- **Supplementary Table 10.** Enrichment false positives on all 25 datasets.
- **Supplementary Table 11.** End-to-end runs on all 25 datasets.
- **Supplementary Table 12.** Targeted panel versus whole transcriptome.
- **Supplementary Table 13.** Image QC.
- **Supplementary Table 14.** Run time and memory, subsampled and full size.
