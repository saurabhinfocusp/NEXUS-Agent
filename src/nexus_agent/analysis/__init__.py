"""Shared statistical building blocks for the expression-side agents
(Analyst's expression-only annotation, Spatial, Biology, Critic's
plausibility checks): species detection, marker genes with bootstrap
stability, spatially-aware domain detection, panel-aware gene-set
enrichment, marker-based cell-type annotation and spatially restricted
ligand-receptor analysis.

Kept out of `agents/` so the statistics are testable without a graph state,
and so the benchmark (`benchmark/spatial_benchmark.py`) runs exactly the code
the agents run.
"""
