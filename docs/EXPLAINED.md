# EvidenceLens, Explained Simply

EvidenceLens is a search tool for documents that searches what pages look like, not only their text. It asks one question: can the search index be made half the size or smaller while still finding the right page? On two public benchmarks the answer was yes. The smaller index kept 97–99.6% of the search quality. A few questions did lose their page, and the project lists each one by name.

## The Problem

Many real documents are scans, forms, charts and figures. Text-only search misses a lot of this, because OCR (turning images into text) loses layout, bold headers, tables and plots.

[ColPali](https://arxiv.org/html/2407.01449) fixes this by searching the page image directly. In the paper's Table 2 it scores 54.4 on DocVQA, against 36.8 for OCR text with BM25. On arXivQA it scores 79.1 against 31.6. The cost is storage. ColPali keeps about 1,030 small vectors per page, about 257.5 KB per page in the [paper's estimate](https://arxiv.org/html/2407.01449), so a million pages is roughly 257 GB.

## Why It Matters

- **Need:** companies, libraries and courts have millions of scanned pages. Storage and search time grow with the index.
- **Motivation:** [published work](https://www.jstage.jst.go.jp/article/jnlp/33/3/33_1484/_pdf/-char/en) shows that merging similar vectors ("pooling") keeps about 99% of quality. That number is an average, though, and file sizes are usually estimated rather than measured.
- **This project's twist:** count every real byte on disk, and check which individual questions get hurt.

## The Librarian Analogy

Picture a librarian who remembers each page as about 1,000 tiny sticky notes, one per patch of the page. When you ask a question, the librarian finds the best-matching note on each page for every word in your question and adds up the matches. That is ColPali's "MaxSim" scoring, which comes from [ColBERT](https://arxiv.org/abs/2004.12832).

Pooling means merging similar sticky notes into one averaged note. Merging pairs (2×) halves the notes, and merging groups of four (4×) leaves a quarter. The risk is that one sharp, important note, such as a small company name on a letterhead, gets averaged away.

## How It Works

1. **Pages to images:** PDFs are rendered page by page.
2. **Encode:** the frozen [ColPali v1.3](https://huggingface.co/vidore/colpali-v1.3) model turns each page into about 1,030 vectors of 128 numbers.
3. **Pool:** Ward hierarchical clustering groups similar vectors and replaces each group with its average ([token pooling](https://arxiv.org/abs/2409.14683)).
4. **Store:** fp16 `.npy` files plus a manifest. Every byte is counted, including headers and the page list.
5. **Search:** the question is encoded, every page is scored with exact MaxSim, and the top 5 pages are returned.
6. **Audit:** for each question, the run compares where the right page ranked in the full index and in the pooled ones.

## Tech Stack

| Layer | Tools |
|---|---|
| Data | Hugging Face Hub, PyArrow; ViDoRe DocVQA and arXivQA at pinned revisions |
| Model | ColPali v1.3 (PaliGemma-3B), PyTorch, colpali-engine, frozen weights |
| Compression | SciPy (Ward clustering), NumPy |
| Retrieval | Exact MaxSim in NumPy |
| Baselines | BM25 and BGE-M3 on the released OCR text chunks (this project's own implementation) |
| Compute | GitHub Actions 2-core CPU runners: 20 parallel encoding jobs and one scoring job |
| Interfaces | Command line, Gradio viewer, MCP server for AI assistants ([MCP](https://modelcontextprotocol.io)) |

## Methodology

- **Datasets:** ViDoRe DocVQA (451 questions, 500 scanned pages) and ViDoRe arXivQA (500 questions, 500 figure pages).
- **Held fixed:** same questions, same candidate pages, same machine, same precision (BF16 encoding with FP32 linear accumulation on CPU).
- **Quality metric:** nDCG@5, which is high when the right page sits near the top of the five results (1.0 means always first).
- **Retention:** pooled nDCG@5 ÷ full nDCG@5, with 95% bootstrap confidence intervals.
- **Success target:** at least 95% retention using at most 50% of index bytes, on each dataset.
- **Runs:** [encoding run](https://github.com/jatinkars/EvidenceLens/actions/runs/45356688165) and [scoring run](https://github.com/jatinkars/EvidenceLens/actions/runs/45386732020). The repository is private, so these links only work for people with access.

## Results

All numbers below come from this project's runs (repo `results/`) unless a link says otherwise.

| System | DocVQA nDCG@5 | arXivQA nDCG@5 | Index bytes (DocVQA) | Retention DocVQA / arXivQA | Median search time |
|---|---|---|---|---|---|
| BM25 (text) | 0.333 | 0.271 | 0.63 MB | n/a | 0.26 ms |
| BGE-M3 (text) | 0.310 | 0.329 | 2.24 MB | n/a | 1.71 ms |
| Full ColPali | 0.592 | 0.831 | 132.1 MB (100%) | 100% | 147 ms |
| 2× pooled | 0.583 | 0.828 | 66.0 MB (49.997%) | 98.6% / 99.6% | 87 ms |
| 4× pooled | 0.574 | 0.826 | 33.0 MB (24.995%) | 97.1% / 99.4% | 57 ms |

- **95% intervals:** DocVQA 2× 96.9–100.5%, 4× 95.3–98.9%. arXivQA 2× 99.0–100.2%, 4× 98.5–100.3%. Every lower bound is above 95%.
- **Sanity check:** the full-index scores are close to the published [v1.3 results file](https://huggingface.co/vidore/colpali-v1.3/raw/main/results.json) (0.585 DocVQA, 0.830 arXivQA). They also match the [Clavié et al.](https://www.jstage.jst.go.jp/article/jnlp/33/3/33_1484/_pdf/-char/en) pooling numbers (DocVQA .590/.587/.583).
- **Per-question changes at 2×:** on DocVQA, 8 questions lost their page from the top 5, 7 gained it, 18 were pushed down, and 403 were unchanged. On arXivQA, 2 were lost and 2 gained.
- **Example DocVQA losses:** "company name on the letterhead" went from rank 1 to 29, and "which page of the form" went from 1 to 8.

## What the Results Mean

- **Picture search clearly beats text search** on these scanned and figure pages, by 0.26 to 0.56 nDCG@5.
- **Half the storage costs almost nothing on average:** about 1 point out of 59 on DocVQA and 0.3 points on arXivQA. A quarter of the storage still meets the target.
- **Search gets faster:** about 40% less scoring time at 2×, because there are fewer vectors to compare.
- **Averages hide failures:** a few real questions, often about small text near the edge of a page, lost their page. A real product should report these named losses next to the average.

## Limits

- Only two datasets were tested. These results do not prove the method works on other collections, languages or ViDoRe V2/V3.
- Pooling is not lossless. Some questions got worse.
- Only 4 of 50 blind-labeled questions changed, and the labels came from one AI annotator. That is too few to rank which kinds of evidence suffer most. The "small edge text" pattern is a hint, not a proven rule.
- Encoding ran on CPU. GPU speed and full end-to-end time (including encoding the question, about 5 s on CPU) were not measured.
- The text baselines are this project's own and do not reproduce the paper's numbers exactly.
- The 2× size came out just under 50% here, but that depends on page counts and headers. It is not guaranteed.

## How to Use It

The repository is private. Ask the owner for access.

```bash
git clone https://github.com/jatinkars/EvidenceLens
cd EvidenceLens
python -m pip install '.[model,viewer,mcp]'
evidencelens demo                 # toy example, no model needed
python -m unittest                # 22 tests
evidencelens index manual.pdf --out idx --revision <commit> --factors 1 2 4 --low-memory
evidencelens search --index idx/2x "your question"
evidencelens view                 # compare full / 2x / 4x side by side
```

**As an AI-assistant plugin (MCP):** run `evidencelens serve-mcp`, or install with [uv](https://docs.astral.sh/uv/) without cloning:

```bash
uvx --from "evidencelens[model,mcp] @ git+https://github.com/jatinkars/EvidenceLens" evidencelens serve-mcp
```

Add that command to the MCP server settings in Claude Desktop, Cursor or VS Code. The assistant then gets a `search_evidence` tool that returns the top pages. It does not write answers.

## Glossary

- **Embedding / vector:** a list of numbers that captures meaning.
- **Multi-vector:** many vectors per page, one per patch.
- **MaxSim:** for each question word, take the best-matching patch on a page, then add up the scores.
- **Pooling:** merging similar vectors into their average to save space.
- **nDCG@5:** a score from 0 to 1 for how high the right page ranks in the top 5.
- **Recall@5:** how often the right page appears anywhere in the top 5.
- **Retention:** compressed score as a percentage of the full score.
- **Confidence interval:** the range the true value likely falls in.
- **MCP:** Model Context Protocol, a standard way to plug tools into AI assistants.
