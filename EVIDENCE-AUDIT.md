# EvidenceLens blinded evidence audit

Use this form before looking at rankings. Work from the exact question and labeled page(s); record the smallest human-readable evidence region that supports the question. Do not infer that the retriever used that region. Mixed or ambiguous queries should retain their tags instead of being forced into a convenient category.

| Primary category | Decision rule |
|---|---|
| Table lookup | Answer depends on a cell, row/column pairing, header association or value comparison within a table. |
| Chart or figure | Answer depends on an axis, data mark, legend, annotation, schematic relationship or another visual feature of a figure. |
| Ordinary text | One or more words or sentences suffice if their order is preserved; answer does not depend on page layout beyond text reading order. |
| Layout-dependent | Relative placement, grouping, hierarchy, or connection across regions is essential and the first two types do not already explain the dependence. |
| Ambiguous or insufficient | The page does not clearly provide the evidence, or the source is unclear even when inspected. Keep it visible in denominators. |

Add independent tags for small label, high information density, multiple regions, or multiple plausible pages. For the small-label tag, examine the encoder input, record its dimensions and record the approximate label character height or evidence bounding box. Keep any numeric definition fixed before seeing results. If sampling by evidence category for coverage, do not present the category counts as prevalence in the full benchmark.

Before anyone sees results, export a frozen CSV with this header. Keep separate annotator records, adjudicate disagreements, and report sampling seed, category sizes and agreement.

```csv
dataset,dataset_revision,query_id,gold_page_id,annotator,primary_category,tags,bbox_x1,bbox_y1,bbox_x2,bbox_y2,coordinate_units,notes
```

Join those rows with `variants[*].by_query[*]` from the benchmark, one analysis row per query. Report absolute and paired changes in nDCG and first relevant rank, top-five losses versus gains, and whether the full system missed. For selected examples show the original and pooled rankings with the relevant page and highest outranking distractor. Share only document material licensed for release, or use an independently drawn illustration.
