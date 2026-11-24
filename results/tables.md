### ViDoRe DocVQA (451 queries, 500 pages)

| System | nDCG@5 (95% CI) | Recall@5 | Index bytes | % of full | Retention (95% CI) | Median search | p95 search |
|---|---|---|---|---|---|---|---|
| BM25 (OCR chunks) | 0.3326 (0.290 to 0.374) | 0.3792 | 627,182 | 0.475% |  | 0.26 ms | 0.33 ms |
| BGE-M3 dense (OCR chunks) | 0.3104 (0.270 to 0.352) | 0.3588 | 2,244,027 | 1.699% |  | 1.71 ms | 1.76 ms |
| Full ColPali v1.3 | 0.5915 (0.551 to 0.634) | 0.6640 | 132,087,453 | 100.000% | 100% (reference) | 146.74 ms | 158.69 ms |
| 2x pooled ColPali | 0.5834 (0.543 to 0.625) | 0.6603 | 66,039,453 | 49.997% | 98.63% (96.85 to 100.48) | 87.28 ms | 93.01 ms |
| 4x pooled ColPali | 0.5744 (0.535 to 0.617) | 0.6541 | 33,015,453 | 24.995% | 97.11% (95.34 to 98.91) | 56.79 ms | 60.77 ms |

- 2x verdict: quality pass (98.63% vs 95% floor), bytes pass (49.997% vs 50% ceiling). Per query: 8 lost, 7 gained, 18 pushed down, 15 moved up, 403 unchanged.
- 4x verdict: quality pass (97.11% vs 95% floor), bytes pass (24.995% vs 50% ceiling). Per query: 7 lost, 2 gained, 27 pushed down, 15 moved up, 400 unchanged.

### ViDoRe arXivQA (500 queries, 500 pages)

| System | nDCG@5 (95% CI) | Recall@5 | Index bytes | % of full | Retention (95% CI) | Median search | p95 search |
|---|---|---|---|---|---|---|---|
| BM25 (OCR chunks) | 0.2708 (0.236 to 0.308) | 0.3080 | 182,653 | 0.138% |  | 0.18 ms | 0.28 ms |
| BGE-M3 dense (OCR chunks) | 0.3293 (0.292 to 0.369) | 0.3680 | 1,865,956 | 1.413% |  | 1.38 ms | 1.43 ms |
| Full ColPali v1.3 | 0.8312 (0.800 to 0.862) | 0.8780 | 132,087,953 | 100.000% | 100% (reference) | 153.80 ms | 168.77 ms |
| 2x pooled ColPali | 0.8281 (0.797 to 0.858) | 0.8780 | 66,039,953 | 49.997% | 99.63% (98.98 to 100.22) | 90.97 ms | 99.89 ms |
| 4x pooled ColPali | 0.8264 (0.795 to 0.856) | 0.8740 | 33,015,953 | 24.995% | 99.41% (98.50 to 100.29) | 58.71 ms | 64.39 ms |

- 2x verdict: quality pass (99.63% vs 95% floor), bytes pass (49.997% vs 50% ceiling). Per query: 2 lost, 2 gained, 13 pushed down, 6 moved up, 477 unchanged.
- 4x verdict: quality pass (99.41% vs 95% floor), bytes pass (24.995% vs 50% ceiling). Per query: 4 lost, 2 gained, 14 pushed down, 11 moved up, 469 unchanged.

### Queries that lost their page

| Split | Query | Question | Judged page(s) | Lost at | Best rank full / 2x / 4x |
|---|---|---|---|---|---|
| docvqa | 53 | When was the meeting held? | 54 | 2x | 4 / 15 / 5 |
| docvqa | 70 | What is the name of the company on the letter head ? | 72 | 2x and 4x | 1 / 29 / 13 |
| docvqa | 75 | What is the figure number? | 77 450 | 2x | 5 / 6 / 3 |
| docvqa | 162 | What is written at the top of the page in bold capital letters? | 169 | 2x and 4x | 5 / 34 / 53 |
| docvqa | 201 | What is the name of the magazine mentioned at the top left of the page? | 213 | 2x and 4x | 5 / 6 / 7 |
| docvqa | 248 | Whose picture is given? | 262 278 | 4x | 3 / 4 / 6 |
| docvqa | 259 | Which department is mentioned in the document? | 274 | 4x | 4 / 4 / 10 |
| docvqa | 312 | How many points are there under the title ‘distribution’? | 335 | 2x | 5 / 6 / 5 |
| docvqa | 345 | Which is the last food specified in the page ? | 375 | 2x and 4x | 5 / 7 / 6 |
| docvqa | 434 | Which page of the form is this | 481 | 2x and 4x | 1 / 8 / 9 |
| arxivqa | 180 | What does \( \beta \) likely symbolize in this figure? | 180 | 4x | 4 / 4 / 7 |
| arxivqa | 196 | If you were to extrapolate the trend observed in the graph, which of the following outcomes would be most likely at temperatures slightly above 3 K? | 196 | 4x | 5 / 3 / 6 |
| arxivqa | 210 | What do the images in figures (c), (d), and (e) represent in the context of the study? | 210 | 2x and 4x | 4 / 7 / 16 |
| arxivqa | 277 | What is the main focus of panel B in the figure? | 277 | 2x and 4x | 5 / 6 / 6 |

### Blind evidence-type sample (labeled queries only)

| Split | Category | n | nDCG@5 full | 2x | 4x | 2x lost / pushed down | 4x lost / pushed down |
|---|---|---|---|---|---|---|---|
| arxivqa | Chart or figure | 24 | 0.797 | 0.789 | 0.797 | 0 / 2 | 0 / 1 |
| arxivqa | Ordinary text | 1 | 1.000 | 1.000 | 1.000 | 0 / 0 | 0 / 0 |
| docvqa | Chart or figure | 1 | 0.307 | 0.264 | 0.000 | 0 / 1 | 1 / 0 |
| docvqa | Layout-dependent | 13 | 0.187 | 0.187 | 0.187 | 0 / 0 | 0 / 0 |
| docvqa | Ordinary text | 10 | 0.606 | 0.606 | 0.626 | 0 / 0 | 0 / 0 |
| docvqa | Table lookup | 1 | 1.000 | 1.000 | 1.000 | 0 / 0 | 0 / 0 |

