# Blind evidence-type labels

`evidence-sample.json` lists 50 queries (25 per split) drawn uniformly without replacement with
`numpy.random.default_rng(511)`, DocVQA first. `evidence-labels-blind.csv` holds one row per judged page,
labeled from the question and its judged page(s) only, following `../EVIDENCE-AUDIT.md`.

These labels were committed before any full-split ranking existed (see the commit time of this
directory against the benchmark run that produced `results/`).

Limits to state whenever the labels are used:

- One annotator, an AI assistant, in a single pass. No second annotator, no agreement statistic,
  no human verification yet. Treat them as provisional until a person reviews them.
- Pages were viewed downscaled to at most 780 px wide, so `small_label` is a visual judgment,
  not a measured character height. Bounding boxes were not recorded.
- The sample is uniform, so category counts estimate prevalence only roughly (n = 25 per split).
- arXivQA pages are single figures, so almost every arXivQA label is "Chart or figure"; the tags
  (data plot, schematic, image panels, multi-panel, small label) carry the useful variation there.
