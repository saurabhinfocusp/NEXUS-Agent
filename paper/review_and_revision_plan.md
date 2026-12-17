# Review of NEXUS-Agent and plan for the paper (17 December 2026)

Pilot data and scripts: `examples_out/review_pilots/`. Pilots use one seed and at most 3,000 cells unless stated.

> **Update, 17 December 2026.** 1.1-1.4 are fixed; the numbers in section 1 describe the system before. Results after the fixes: Supplementary Note 10 and Tables 30-34.
> Still open: the confidence gate acts only on Analyst in practice; experiments E1-E10 (E1 is partly done: three nulls, 66 datasets, one full-graph seed each); the restructuring in section 4; 1.5.

## 1. What must be fixed before submission

### 1.1 The gate passes data with no biology in it
**Test.** Each cell is drawn from one pooled expression profile, keeping its real sequencing depth and position (a "depth-only" null). There is one cell population, so nothing biological should be reported. Run through the full graph on 14 datasets.

| Outcome | Datasets |
|---|---|
| Critic passed, niches and ligand-receptor pairs reported | 5 (Visium: mouse brain H&E, breast IDC, colorectal, fetal lung, mouse kidney) |
| Critic passed, niches withheld, 303 and 94 pathways reported | 2 (Slide-seq human kidney, TLS kidney 1) |
| Escalated by the expression-structure test | 1 (Slide-seqV2) |
| Escalated only because Biology had no markers and returned its 0.1 placeholder | 6 |

The expression-structure test called 13 of 14 structured. With depth also made constant it called 0 of 14 structured, so depth is the cause. Shuffling coordinates removed every niche call.

**Why the published nulls missed it.** Permuting genes also destroys depth, and shuffling coordinates destroys everything spatial. With spatial weight 0 the niche labels do not depend on coordinates, so a shuffled run is compared with another shuffle of itself and fails almost by construction.

**Caveat.** Depth can reflect tissue biology. The null shows that the report names niches and pathways where only depth varies.

**Fix.** Compare with a depth-matched null instead of a permutation null, for both tests. In the pilot the real leading eigenvalue was at least 1.48 times the depth-only one on 13 of 14 datasets; fetal lung was 0.99. The test therefore also needs depth-corrected residuals. Fix the margin on the development split before scoring held-out data.

### 1.2 The main enrichment result follows from how the lists are drawn
`comparison.py:568` draws the random lists from the annotated measured genes, which is exactly the NEXUS background. The paper says "measured genes". Share of 200 lists called enriched, 8 datasets:

| Lists drawn from | NEXUS background | All measured genes |
|---|---|---|
| annotated measured genes (the paper's design) | 0-2% | 10-53% |
| all measured genes | 0-3% | 0-2% |
| genes detected in >= 10% of cells | 0.5-75%; above 5% on 4 of 8 | 0.5-97% |
| top expressed genes | 1-15%; above 5% on 5 of 8 | 0-31% |

The advantage over "all measured genes" disappears when lists come from all measured genes. Lists resembling real markers, which must be expressed, exceed 5% on several datasets even with the NEXUS background. The whole-genome failure on targeted panels is not challenged by this. **Fix:** restrict the background to genes eligible to be markers, and report all four designs.

### 1.3 The Critic's confidence gate acts on one agent of three
- **Spatial** cannot fall below about 0.56 (disclosed in the paper).
- **Biology** only uses markers with stability >= 0.6, so a term's confidence is normally at least 0.6. On permuted data it scored 0.83-1.00 whenever it made claims. Not disclosed.
- **Veto** never helped: 10 of 188 saved runs were vetoed, all on Analyst, and none recovered. The real path recomputes the same result.
- **Single claims** are not gated. Critic checks each agent's mean; 30% of about 85,000 named cell-type claims in the saved real-data reports are below 0.4. They are labelled low confidence but reported.

### 1.4 The evidence claim is not true as written
- The literature table in the local database has **0 rows**. None of about 670,000 exported claims has a citation.
- Loading the corpus would not help: it has 35 hand-written statements without references, matched by keyword hashing. Ten typical queries reached at most 0.40 similarity against a threshold of 0.75.
- No exported claim has SHAP. Image runs do have heatmaps.
- The paper describes literature retrieval without saying this.

### 1.5 Smaller problems
- Database root terms ("REACTOME root term", "WIKIPATHWAYS", "biological_process") are reported as pathways; 9 of 132 real runs had one in their top five. The median real run reports 392 pathways.
- Markers are tested on clusters made from the same cells and genes, so their p-values are too small. The paper does not mention this.
- Parallel runs fetching gene sets can collide in the gseapy cache. The agent then skips the library, so results can depend on concurrency. Pin libraries with the data catalog.
- The repository has no licence file.

## 2. Improving the system (in order)
1. Depth-matched nulls for expression and niches; an explicit "one population found" outcome.
2. Split the genes or counts: cluster on one part, test markers on the other.
3. Make a veto change something: the retry tries a defined alternative (other resolution, reference typing, deconvolution for spots), and the report records it. Otherwise remove the loop.
4. Gate claims and niches one by one, not by agent mean.
5. Marker-eligible background, root terms removed, redundant terms merged.
6. Real literature (PubMed abstracts with PMIDs, biomedical embeddings), or drop the claim.
7. Keep image fusion, fine-tuning and the LLM layer out of the main claims: none has shown a benefit.

## 3. Experiments

**Essential**
| # | Experiment | Question it answers |
|---|---|---|
| E1 | Null ladder on all 66 datasets, >= 20 draws on a subset: permuted, shuffled, depth-only, one real cell type, spatially smooth noise | What is the whole-run false-positive rate, with intervals? |
| E2 | Planted signal: add niches or cell types of known size and strength | What does the gate cost in sensitivity? |
| E3 | Two or three LLM agents on the same nulls and planted data, repeated runs, same output schema | Is NEXUS actually better? Without it the central claim has no comparator |
| E4 | Ablation: no Critic, last-agent gate, each null test removed, no veto, plain script | Does the multi-agent design contribute anything? |
| E5 | DLPFC (12 sections, expert layers) against BANKSY, GraphST, STAGATE, SpaGCN, BayesSpace | Is the niche method competitive? The paper compares only with Louvain and k-means |
| E6 | Untouched test datasets with the code frozen | The held-out split has been used three times for niche settings |

**Valuable**
- E7: 2-3 blinded experts rate about 200 claims, real and null mixed; report agreement between raters.
- E8: cell-type calibration on more than three datasets, including per-type error.
- E9: replicate sections: do claims made on one appear in the next?
- E10: SpatialBench public items, only if an open-question mode is added.

**Stop spending on:** more fusion training, more platforms, more scaling runs.

A partial-shuffle pilot supports E2: with 25, 50, 75 and 90% of cells moved, 11, 4, 0 and 0 of 14 datasets still counted as spatially structured.

## 4. Rethinking the paper

**Problem.** It presents a system, a benchmark, a fusion study, a calibration study and a scaling study. The one new idea, testing whether an agent stays silent when there is nothing to find, appears late in Results. A reviewer will also ask why a fixed pipeline without a language model is called multi-agent.

**Recommended framing.** A measurement paper, with NEXUS as the worked example.

**Title.** *Do analysis agents know when there is nothing to find? Whole-run null tests for spatial omics*

**Single claim.** Checking each step is not enough; agents must be tested end to end on graded null data, and doing so exposes failures that accuracy benchmarks miss.

**Draft abstract** (brackets need E1-E4)
> AI agents now analyse spatial omics data with little supervision, and are judged on whether they recover known answers. Whether they stay silent when there is nothing to find is rarely measured. We introduce a ladder of null datasets, from permuted genes to a single cell population that varies only in sequencing depth, and score complete runs for false findings. Applied to NEXUS-Agent, a deterministic system whose claims must pass a statistical reviewer, the ladder exposed two failures that step-level checks missed: a reviewer that saw only the last agent's confidence, and structure tests that mistook sequencing depth for biology. Correcting them reduced false findings from [x] to [y] of runs while retaining [z]% of planted signals. Language-model agents reported findings on [a]% of the same nulls. We release the ladder and propose whole-run false-positive rate, sensitivity and calibration as standard measures for analysis agents.

**Structure**
| Section | Content | Figure |
|---|---|---|
| 1. The question | Agents are scored on answers, not on silence | 1: null ladder, plus a small system diagram |
| 2. Step checks are not enough | First Critic: 6 of 6 shuffled runs passed | 2: outcome by null, before and after each fix |
| 3. Harder nulls find more | Depth-only failure and its correction | 2 |
| 4. Cost of the gate | Planted-signal sensitivity | 3: sensitivity against false-positive rate |
| 5. Other agents | Same nulls, same scoring | 4 |
| 6. What confidence means | Cell types calibrated on some data; niche confidence does not rank runs | 5 |
| 7. Accuracy in context | Niches and typing against proper baselines, including losses | 6 |

**Move to the supplement:** fusion training, image runs, reference typing, the C2S-Scale test, scaling, input formats, permissions and kill switch, kidney maps.

**Wording to correct now**
| Current | Problem | Replace with |
|---|---|---|
| "a statistical Critic gates every claim" | gates agent means; only Analyst's can normally fail | "Critic gates each agent's output and withholds claims whose null test fails" |
| "no null run ... reported a spatial finding" | true only for the two nulls tested | name the nulls; add the depth-only result |
| "random gene lists ... 0-4%" | depends on the sampling pool | state the pool; show all four designs |
| "evidence is stored per claim" | no citations or SHAP exist | "a confidence and provenance record is stored per claim" |
| "multi-agent" in the title | no adaptive behaviour shown | drop unless E4 supports it |
| "50 datasets" / "66 datasets" / "28 datasets" | three totals compete | one dataset table, one total, stated subsets |

**Decision rule.** If E3 shows LLM agents also stay silent on nulls, the measurement still stands but the case for NEXUS weakens. If E4 shows a plain script performs the same, call it a governed pipeline.
