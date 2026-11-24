# EvidenceLens

Find the page that answers a question in a pile of PDFs, keep the index small, and see exactly which questions the smaller index gets wrong.

EvidenceLens is a local page-retrieval tool built on the frozen [ColPali v1.3](https://huggingface.co/vidore/colpali-v1.3) vision-language retriever. It stores each page as a set of vectors, optionally pools those vectors to half or a quarter of their number, and ranks pages with exact late interaction. It returns ranked page references and raw scores. It does not generate answers, and a high score is not proof that a page contains the answer.

The project asks one narrow question and measures it end to end:

> Can a pooled index keep at least 95% of the full index's nDCG@5 while using at most 50% of its bytes, on each dataset separately, and which queries pay for the saving?

**Measured answer: yes on both datasets.** 2x pooling kept 98.63% of full nDCG@5 on ViDoRe DocVQA and 99.63% on arXivQA at 49.997% of the full index's bytes. 4x kept 97.11% and 99.41% at 24.995%. Pooling did cost some individual questions: 8 of 451 DocVQA questions and 2 of 500 arXivQA questions lost their judged page from the top 5 at 2x. Details are in [Results](#results) and `results/`.

## Contents

- [Background](#background)
- [Motivation](#motivation)
- [The idea](#the-idea)
- [Implementation](#implementation)
- [Results](#results)
- [Install](#install)
- [Use it](#use-it): command line, side-by-side viewer, MCP plugin, Python
- [Reproduce the benchmark](#reproduce-the-benchmark)
- [Limits](#limits)
- [References](#references)

## Background

Most document search first turns a page into text (OCR, layout detection, chunking) and then searches the text. Every step can lose the thing a question depends on: a table cell loses its column header, a chart loses its axis, a small label is misread.

[ColPali](https://arxiv.org/abs/2407.01449) skips that pipeline. It feeds the page image to a vision-language model and keeps one 128-dimensional vector per image patch. A question is encoded the same way, one vector per token. A page is scored by late interaction (MaxSim), introduced by [ColBERT](https://arxiv.org/abs/2004.12832): each question token picks its best-matching page vector, and those best matches are summed.

```text
score(question, page) = sum over question tokens i of  max over page vectors j of  (q_i . d_j)
```

The "max" is what makes it precise: one patch that matches a question token strongly is enough, no matter what the rest of the page looks like.

The price is storage. In this project every page produces 1,031 vectors of 128 numbers (measured on all 1,000 benchmark pages, see [Results](#results)). The ColPali paper reports 257.5 KB per page for its index against 8.60 KB for a BGE-M3 dense text index and 3.00 KB for BM25 ([Table 4](https://arxiv.org/html/2407.01449)).

## Motivation

Published work already shows that pooling page vectors costs little on average. For ColPali v1.3, [Clavié et al.](https://www.jstage.jst.go.jp/article/jnlp/33/3/33_1484/_pdf/-char/en) report DocVQA nDCG@5 of 0.590 full against 0.587 at 2x and 0.583 at 4x, and arXivQA 0.831 against 0.828 and 0.829 (their Tables 4 and 5).

An average hides three things this project measures directly:

1. Bytes, not vector counts. "Half the vectors" is not automatically "half the bytes on disk": file headers, a manifest and odd vector counts all move the ratio. The target here is stated in bytes, so bytes are counted from the files.
2. Individual questions. A mean that drops 1% can be one hundred small shifts or five questions that lose their page completely. Those are different failures for someone who needs the page.
3. Kinds of evidence. Pooling averages neighbouring patches. A paragraph is redundant; a single small label is not. Whether the damage concentrates on tables, figures or small labels has not, to our knowledge, been reported per query in published work ("not found" in the sources listed under [References](#references)).

## The idea

Pooling replaces groups of similar page vectors with their mean. With one exact match averaged into its neighbours, the "max" in MaxSim gets smaller, and a page that is uniformly "sort of close" can overtake the page that held the exact match.

The offline demo shows this with two-dimensional toy vectors, no model needed:

```console
$ evidencelens demo
{"kind": "synthetic_demo_not_benchmark",
 "ranks": {"1": {"scores": {"A": 1.0, "B": 0.8}, "first": "A"},
           "2": {"scores": {"A": 0.707, "B": 0.8}, "first": "B"}}}
```

Page A contains the exact match, so it wins at full size. Pooling A's two rows into one moves its best match from 1.0 to 0.707, and B takes first place. EvidenceLens is built to find the real questions where this happens.

## Implementation

```mermaid
flowchart LR
    P[PDF page or benchmark image] --> E[Frozen ColPali v1.3]
    E --> V[1,031 x 128 page vectors]
    V --> W[Ward tree on the page's vectors]
    W --> F1[1x: all vectors]
    W --> F2[2x: 515 normalized means]
    W --> F4[4x: 257 normalized means]
    F1 & F2 & F4 --> S[float16 .npy files + manifest]
    Q[Question] --> E2[Same frozen model] --> QV[Question vectors]
    S & QV --> M[Exact MaxSim over every page]
    M --> R[Top 5 pages, scores, bytes, timing, per-query audit]
```

| Step | What the code does | Where |
|---|---|---|
| Encode | Loads the adapter at a pinned commit and the backbone at a separately pinned commit, checks the load report, drops padded positions with the attention mask. | `src/evidencelens/model.py` |
| Pool | Builds one [SciPy Ward tree](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html) per page on the embedding rows and cuts the same tree at `n // 2` and `n // 4` clusters. Each cluster becomes the mean of its original rows, renormalized to unit length. | `core.ward_levels` |
| Store | One float16 `.npy` file per page per budget, plus a JSON manifest that records the encoder settings. Index bytes are the sum of those file sizes, headers and manifest included. | `core.build_indexes`, `core.LocalIndex` |
| Search | Exact dot-product MaxSim against every page, no approximate search, ties broken by page ID. | `core.maxsim`, `LocalIndex.search_vectors` |
| Measure | Linear-gain nDCG@5 and Recall@5, paired query bootstrap for retention, relevant-page rank to depth 100, lost / gained / pushed-down verdict per query, median and p95 search time. | `benchmark.py` |
| Baselines | BM25 and BGE-M3 dense retrieval on the released OCR chunks of the same pages, scored on the same queries and judgments. | `baselines.py` |
| Report | One table, one CSV row per query, one plot. | `report.py` |

Design choices worth knowing:

- Pooling clusters the embedding rows themselves with Euclidean Ward. This is not the legacy ColPali-engine pooler, which runs Ward on [similarity-profile rows](https://github.com/illuin-tech/colpali/blob/main/colpali_engine/compression/token_pooling/hierarchical_token_pooling.py). Numbers from the two should not be mixed.
- All budgets come from one tree per page, so the 2x clusters are unions of the 4x clusters' parents rather than an unrelated clustering.
- The full index is also stored as float16, so the comparison isolates pooling. Precision is the same on both sides.
- Page files are never zero-padded. A real maximum can be negative, and a padded zero would beat it.
- The encoder settings are written into the index and checked at search time. A query encoded with a different revision, precision or CPU kernel is refused.

Pinned inputs:

| Input | Pin |
|---|---|
| Adapter | [`vidore/colpali-v1.3` @ `b5c6dd6`](https://huggingface.co/vidore/colpali-v1.3/tree/b5c6dd62125326e6f0b540c1f7b36e901cdc0a11) |
| Backbone | [`vidore/colpaligemma-3b-pt-448-base` @ `30ab955`](https://huggingface.co/vidore/colpaligemma-3b-pt-448-base/tree/30ab955d073de4a91dc5a288e8c97226647e3e5a) |
| DocVQA | [`vidore/docvqa_test_subsampled_beir` @ `b4f7c58`](https://huggingface.co/datasets/vidore/docvqa_test_subsampled_beir/tree/b4f7c5806d1f300e239aa21f4bac118768db4d5e): 500 pages, 451 queries, 500 judgments |
| arXivQA | [`vidore/arxivqa_test_subsampled_beir` @ `4abc1dd`](https://huggingface.co/datasets/vidore/arxivqa_test_subsampled_beir/tree/4abc1ddbb7247b6bb1447227923c0b9ebef5dd49): 500 pages, 500 queries, 500 judgments |
| OCR chunks | [`docvqa_test_subsampled_ocr_chunk` @ `7d6e367`](https://huggingface.co/datasets/vidore/docvqa_test_subsampled_ocr_chunk/tree/7d6e367999e7f71d28d9360e5b8d44c3ff864f46), [`arxivqa_test_subsampled_ocr_chunk` @ `b5dc75a`](https://huggingface.co/datasets/vidore/arxivqa_test_subsampled_ocr_chunk/tree/b5dc75a8675867caf3c0527976266a4d5370800c) |
| Text encoder | [`BAAI/bge-m3` @ `5617a9f`](https://huggingface.co/BAAI/bge-m3/tree/5617a9f61b028005a4858fdac845db406aefb181) |
| Python packages | `requirements/benchmark-cpu.txt` |

## Results

All numbers below come from one run of this repository: encoding run [45356688165](https://github.com/jatinkars/EvidenceLens/actions/runs/45356688165), scoring run [45386732020](https://github.com/jatinkars/EvidenceLens/actions/runs/45386732020). Raw JSON, the per-query CSV and the shard records are in `results/`.

Protocol: same queries, same 500-page candidate pool and same judgments for every system. All five systems were scored in one job on one machine (AMD EPYC 9V45, 2 vCPUs), with float16 storage for every vector index. Retention is pooled nDCG@5 divided by full nDCG@5. The interval comes from a paired bootstrap over queries (2,000 resamples, seed 511). Search time covers scoring a query against the index only. Query encoding is excluded.

![Quality against index size](results/tradeoff.png)

#### ViDoRe DocVQA (451 queries, 500 pages)

| System | nDCG@5 (95% CI) | Recall@5 | Index bytes | % of full | Retention (95% CI) | Median search | p95 search |
|---|---|---|---|---|---|---|---|
| BM25 (OCR chunks) | 0.3326 (0.290 to 0.374) | 0.3792 | 627,182 | 0.475% |  | 0.26 ms | 0.33 ms |
| BGE-M3 dense (OCR chunks) | 0.3104 (0.270 to 0.352) | 0.3588 | 2,244,027 | 1.699% |  | 1.71 ms | 1.76 ms |
| Full ColPali v1.3 | 0.5915 (0.551 to 0.634) | 0.6640 | 132,087,453 | 100.000% | 100% (reference) | 146.74 ms | 158.69 ms |
| 2x pooled ColPali | 0.5834 (0.543 to 0.625) | 0.6603 | 66,039,453 | 49.997% | 98.63% (96.85 to 100.48) | 87.28 ms | 93.01 ms |
| 4x pooled ColPali | 0.5744 (0.535 to 0.617) | 0.6541 | 33,015,453 | 24.995% | 97.11% (95.34 to 98.91) | 56.79 ms | 60.77 ms |

- 2x verdict: quality pass (98.63% vs 95% floor), bytes pass (49.997% vs 50% ceiling). Per query: 8 lost, 7 gained, 18 pushed down, 15 moved up, 403 unchanged.
- 4x verdict: quality pass (97.11% vs 95% floor), bytes pass (24.995% vs 50% ceiling). Per query: 7 lost, 2 gained, 27 pushed down, 15 moved up, 400 unchanged.

#### ViDoRe arXivQA (500 queries, 500 pages)

| System | nDCG@5 (95% CI) | Recall@5 | Index bytes | % of full | Retention (95% CI) | Median search | p95 search |
|---|---|---|---|---|---|---|---|
| BM25 (OCR chunks) | 0.2708 (0.236 to 0.308) | 0.3080 | 182,653 | 0.138% |  | 0.18 ms | 0.28 ms |
| BGE-M3 dense (OCR chunks) | 0.3293 (0.292 to 0.369) | 0.3680 | 1,865,956 | 1.413% |  | 1.38 ms | 1.43 ms |
| Full ColPali v1.3 | 0.8312 (0.800 to 0.862) | 0.8780 | 132,087,953 | 100.000% | 100% (reference) | 153.80 ms | 168.77 ms |
| 2x pooled ColPali | 0.8281 (0.797 to 0.858) | 0.8780 | 66,039,953 | 49.997% | 99.63% (98.98 to 100.22) | 90.97 ms | 99.89 ms |
| 4x pooled ColPali | 0.8264 (0.795 to 0.856) | 0.8740 | 33,015,953 | 24.995% | 99.41% (98.50 to 100.29) | 58.71 ms | 64.39 ms |

- 2x verdict: quality pass (99.63% vs 95% floor), bytes pass (49.997% vs 50% ceiling). Per query: 2 lost, 2 gained, 13 pushed down, 6 moved up, 477 unchanged.
- 4x verdict: quality pass (99.41% vs 95% floor), bytes pass (24.995% vs 50% ceiling). Per query: 4 lost, 2 gained, 14 pushed down, 11 moved up, 469 unchanged.

#### Queries that lost their page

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

#### Blind evidence-type sample (labeled queries only)

| Split | Category | n | nDCG@5 full | 2x | 4x | 2x lost / pushed down | 4x lost / pushed down |
|---|---|---|---|---|---|---|---|
| arxivqa | Chart or figure | 24 | 0.797 | 0.789 | 0.797 | 0 / 2 | 0 / 1 |
| arxivqa | Ordinary text | 1 | 1.000 | 1.000 | 1.000 | 0 / 0 | 0 / 0 |
| docvqa | Chart or figure | 1 | 0.307 | 0.264 | 0.000 | 0 / 1 | 1 / 0 |
| docvqa | Layout-dependent | 13 | 0.187 | 0.187 | 0.187 | 0 / 0 | 0 / 0 |
| docvqa | Ordinary text | 10 | 0.606 | 0.606 | 0.626 | 0 / 0 | 0 / 0 |
| docvqa | Table lookup | 1 | 1.000 | 1.000 | 1.000 | 0 / 0 | 0 / 0 |


#### Against published numbers

| | DocVQA nDCG@5 | arXivQA nDCG@5 |
|---|---|---|
| Full ColPali v1.3, this run | 0.5915 | 0.8312 |
| Full ColPali v1.3, [model card results](https://huggingface.co/vidore/colpali-v1.3/raw/main/results.json) | 0.5845 | 0.8304 |
| Full / 2x / 4x, [Clavié et al., Tables 4 and 5](https://www.jstage.jst.go.jp/article/jnlp/33/3/33_1484/_pdf/-char/en) | .590 / .587 / .583 | .831 / .828 / .829 |
| Full / 2x / 4x, this run | .5915 / .5834 / .5744 | .8312 / .8281 / .8264 |
| BM25 / BGE-M3, [ColPali paper, Table 2](https://arxiv.org/html/2407.01449) | 0.368 / 0.257 | 0.316 / 0.314 |
| BM25 / BGE-M3, this run (own implementation on released OCR chunks) | 0.3326 / 0.3104 | 0.2708 / 0.3293 |

The full-index numbers are close to both published references. The 2x and 4x drops on DocVQA are somewhat larger than those of Clavié et al., whose pooling is not identical to ours (see [Implementation](#implementation)). The text baselines differ from the paper's because the chunking, tokenizer and page aggregation are this project's own.

#### What the lost questions have in common

Most of the DocVQA questions that lost their page ask about something small and isolated near the edge of the page: a letterhead, a bold title at the top, a magazine name at the top left, a page number on a form. That fits the mechanism in [The idea](#the-idea): a single distinctive patch is averaged into its neighbours. This is an observation from 10 questions, not a tested result.


## Install

Python 3.10 or newer. The core (pooling, MaxSim, index, demo) needs only NumPy and SciPy.

```sh
# core only: demo, pooling, index format, benchmark scoring
python -m pip install "evidencelens @ git+https://github.com/jatinkars/EvidenceLens"

# everything needed to index PDFs, search, serve MCP and open the viewer
python -m pip install "evidencelens[model,mcp,viewer] @ git+https://github.com/jatinkars/EvidenceLens"
```

Or from a clone:

```sh
git clone https://github.com/jatinkars/EvidenceLens && cd EvidenceLens
python -m pip install -e ".[model,mcp,viewer]"
python -m unittest discover -s tests -v     # offline, no weights
evidencelens demo
```

While the repository is private, the `git+https` form needs GitHub credentials with access to it. Pin a tag or commit (`...EvidenceLens@<commit>`) for anything you want to reproduce later ([pip VCS support](https://pip.pypa.io/en/stable/topics/vcs-support/)).

| Extra | Adds | Needed for |
|---|---|---|
| `model` | colpali-engine, transformers, peft, pypdfium2 | indexing and searching real PDFs |
| `mcp` | MCP Python SDK | `serve-mcp` |
| `viewer` | Gradio, pypdfium2 | `view` |
| `beir` | huggingface-hub, pyarrow, pillow | ViDoRe benchmark data |
| `report` | matplotlib | plot in `evidencelens.report` |

The first model run downloads about 6 GB of weights. The backbone carries the [Gemma terms of use](https://ai.google.dev/gemma/terms).

## Use it

### Command line

```sh
REV=b5c6dd62125326e6f0b540c1f7b36e901cdc0a11

# full, 2x and 4x side by side (use --factors 2 alone for a deployment)
evidencelens index manual.pdf report.pdf --out ./idx --revision $REV --factors 1 2 4

evidencelens search --index ./idx/2x "What is the rated input voltage?"
```

No GPU: add `--low-memory` to `index`. It keeps the weights in BF16 and runs linear layers in FP32, which fits in about 6 GB of RAM instead of about 12 GB for FP32 weights. Expect tens of seconds per page on a laptop CPU. `search`, `view` and `serve-mcp` read the setting from the index, so they need no flag.

### Side-by-side viewer

```sh
evidencelens view --index ./idx --pdf manual.pdf report.pdf
```

Opens a page on `127.0.0.1:7860` (never a public share link). One question is ranked against the full index and each pooled copy; the table shows every page's rank and score in each, marks pages that moved up, moved down, dropped out of or entered the top results, and shows the rendered pages. Index sizes in bytes are shown at the top.

### MCP plugin

EvidenceLens runs as a local [Model Context Protocol](https://modelcontextprotocol.io) server over stdio, so any MCP client (Claude Desktop, Cursor, VS Code, and others) can call it as a tool. Build an index first, then add this to the client's MCP configuration:

```json
{
  "mcpServers": {
    "evidencelens": {
      "command": "/absolute/path/to/venv/bin/evidencelens",
      "args": ["serve-mcp", "--index", "/absolute/path/to/idx/2x"]
    }
  }
}
```

Without a manual install, [uv](https://docs.astral.sh/uv/) can fetch and run it straight from GitHub:

```json
{
  "mcpServers": {
    "evidencelens": {
      "command": "uvx",
      "args": ["--from", "evidencelens[model,mcp] @ git+https://github.com/jatinkars/EvidenceLens",
               "evidencelens", "serve-mcp", "--index", "/absolute/path/to/idx/2x"]
    }
  }
}
```

The server exposes one read-only tool:

| Tool | Arguments | Returns |
|---|---|---|
| `search_evidence` | `query` (up to 2,000 characters), `k` (1 to 20, default 5) | ranked `page_id`, `source` file name, `page` number, `score` |

It can only search the index named on its command line. It cannot index new files, read arbitrary paths or return page images. Results go to the MCP client, which may forward them to a hosted model, so index only material you are allowed to share with that client.

### Python

```python
from evidencelens import LocalIndex, maxsim, ward_levels
from evidencelens.model import Encoder

index = LocalIndex("./idx/2x")
encoder = Encoder(revision=index.encoder["revision"], device="auto")
assert index.encoder == encoder.spec
hits = index.search_vectors(encoder.query("What is the rated input voltage?"), k=5)

# pooling and scoring work on any [vectors, dimensions] array, with any multi-vector model
pooled = ward_levels(page_vectors, factors=[2, 4])   # {2: array, 4: array}
score = maxsim(query_vectors, pooled[2])
```

`examples/byte_accounting.py` counts every byte of a synthetic index (payload, file headers, manifest) without any model.

## Reproduce the benchmark

Check the data joins first. This needs no weights:

```sh
python -m pip install -e ".[beir]"
evidencelens vidore-audit docvqa
evidencelens vidore-audit arxivqa
```

On GitHub Actions (how the numbers above were produced): run the "ViDoRe benchmark (CPU shards)" workflow from the Actions tab. It encodes the two splits in 20 disjoint shards on hosted CPU runners, then one job builds the three indexes, scores all five systems and uploads `results`. To re-score without re-encoding, pass an earlier run ID as `reuse_run_id`.

On one machine with a GPU or enough patience:

```sh
python -m pip install --extra-index-url https://download.pytorch.org/whl/cpu \
  -c requirements/benchmark-cpu.txt -e ".[model,beir,report]"
python -m evidencelens.resumable --out run --full-only --device cuda:0        # or: --cpu-kernel bf16-fp32-linear
for split in docvqa arxivqa; do
  python -m evidencelens.baselines $split --out run/baselines-$split.json --work run/baseline-indexes
done
python -m evidencelens.report --colpali run/full-results.json \
  --baselines run/baselines-docvqa.json run/baselines-arxivqa.json \
  --labels audit/evidence-labels-blind.csv --out results
```

The runner saves every page and query embedding atomically, so an interrupted run resumes where it stopped. Do not mix caches from different devices, precisions or kernels; the scorer refuses shards whose encoder settings differ.

## Limits

- Two datasets, 451 and 500 queries, 500 pages each. Results on other collections, languages or page types are not measured.
- Encoding ran on CPU, using BF16 weights with FP32 accumulation in linear layers, across six CPU models on GitHub-hosted runners. It is not bitwise identical to GPU BF16 encoding. The full-index scores land within 0.007 nDCG@5 of the published GPU results, but GPU parity itself was not tested.
- The interval is a query bootstrap. It is not a formal non-inferiority test, and it ignores page-sampling variance.
- Search time is an exact scan of 500 pages on a 2-vCPU runner. It covers search only, not query encoding (about 5 s per query on this CPU) or cold-cache disk reads. It does not predict times for an approximate index at scale.
- The 2x byte ratio is 49.997%, a margin of only about 48 KB. On very small collections, file headers and the manifest can push 2x just over 50%; an 11-page test index measured 50.02%.
- Evidence-type labels cover 50 questions and come from a single AI annotator, with no human review. They are provisional. Too few labeled questions changed rank to compare evidence types.
- BM25 and BGE-M3 run on the released OCR chunks with this project's settings. They are not the paper's baselines. 4 DocVQA pages and 68 arXivQA pages have no OCR text, so text systems cannot retrieve them.


## References

- Faysse et al., [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449). Model, ViDoRe benchmark, baseline and storage tables.
- Khattab and Zaharia, [ColBERT](https://arxiv.org/abs/2004.12832). Late interaction.
- Clavié, Chaffin and Adams, [Reducing the Footprint of Multi-Vector Retrieval with Minimal Performance Impact via Token Pooling](https://arxiv.org/abs/2409.14683), and the [journal version](https://www.jstage.jst.go.jp/article/jnlp/33/3/33_1484/_pdf/-char/en) with ColPali v1.3 pooling tables.
- [Light-ColPali / Light-ColQwen2](https://arxiv.org/abs/2506.04997), [DocPruner](https://arxiv.org/abs/2509.23883), [AnchorFold](https://arxiv.org/abs/2608.08732). Other ways to shrink multi-vector page indexes.
- [ColPali v1.3 model card](https://huggingface.co/vidore/colpali-v1.3) and its [reported ViDoRe results](https://huggingface.co/vidore/colpali-v1.3/raw/main/results.json).
- [colpali-engine](https://github.com/illuin-tech/colpali), [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk).
