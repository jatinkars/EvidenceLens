# EvidenceLens local retrieval starter

EvidenceLens finds likely evidence pages in PDFs and lets the operator choose how many page vectors to keep. This source bundle is a reference implementation, not the original course repository and not a verified ViDoRe benchmark run. It returns ranked page IDs, source names, page numbers and raw scores; it does not generate answers or prove a page contains the answer.

## Try it offline

Create a virtual environment, activate it and install from this directory. The following demo needs no model weights, token, PDF or GPU after installation. It shows the synthetic case in which pooling changes the highest ranked page.

```sh
python -m pip install .
evidencelens demo
python -m unittest discover -s tests -v
```

## Search your own PDFs

The optional model path follows the [ColPali v1.3 model card](https://huggingface.co/vidore/colpali-v1.3). Its adapter and referenced ViDoRe backbone currently download without gating ([adapter metadata](https://huggingface.co/api/models/vidore/colpali-v1.3), [backbone metadata](https://huggingface.co/api/models/vidore/colpaligemma-3b-pt-448-base)); the backbone still carries the [Gemma terms](https://ai.google.dev/gemma/terms). If your selected weights are gated, obtain access in your own Hugging Face account and use [`hf auth login`](https://huggingface.co/docs/huggingface_hub/guides/cli); do not commit a token.

```sh
python -m pip install '.[model,mcp]'
evidencelens index ./manual.pdf --out ./local-index \
  --revision b5c6dd62125326e6f0b540c1f7b36e901cdc0a11 --factors 2
evidencelens search --index ./local-index/2x 'What is the rated input voltage?'
```

The loader pins the [Hugging Face adapter revision](https://huggingface.co/vidore/colpali-v1.3/tree/b5c6dd62125326e6f0b540c1f7b36e901cdc0a11) and separately resolves the [backbone revision](https://huggingface.co/vidore/colpaligemma-3b-pt-448-base/tree/30ab955d073de4a91dc5a288e8c97226647e3e5a). Use `--factors 1 2 4` for a side-by-side comparison, not for a deployment whose total budget is charged across all three copies. Select `--device cpu` or `--device cuda:0` consistently for indexing and searching. Only open PDFs you trust; the reference path is local and is not a public upload service. The custom PDF path is supplied as an optional integration.

The implementation uses [SciPy Euclidean Ward](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html) on embedding rows and cuts a single page-local tree at each target vector count. It averages the original rows within each cluster, normalizes nondegenerate centroids, and keeps one original row in the degenerate zero-centroid case. This operation is deliberately distinguished from legacy Ward on similarity-profile rows. FP16 `.npy` files store vectors; scoring widens them to FP32 and scans all pages, with deterministic tie-breaking. Manifest and file headers count toward reported logical index bytes. This simple exact backend favors clarity over serving speed.

## Connect an MCP client

Run `evidencelens serve-mcp --index /absolute/path/to/local-index/2x` in a client that supports local stdio servers. Configure the client to launch the executable from the virtual environment where the extras were installed. A common configuration shape is shown below; consult your client's conventions and the [MCP Python SDK](https://github.com/modelcontextprotocol/python-sdk/tree/v1.x).

```json
{
  "mcpServers": {
    "evidencelens": {
      "command": "/absolute/path/to/venv/bin/evidencelens",
      "args": ["serve-mcp", "--index", "/absolute/path/to/local-index/2x"]
    }
  }
}
```

The tool exposes search over one operator-selected index; it cannot index arbitrary client-supplied paths. Search results are sent to the MCP client, which may forward them to a hosted model. Use public or approved material when testing such a client. This adapter returns page references, not page pixels; a client needing the image must obtain it through an authorized viewer or attachment step.

The repository smoke test uses a real MCP stdio client with a synthetic encoder and local fixture. It verifies tool discovery and retrieval without claiming that a particular assistant UI, model runtime or PDF integration was tested.

## Reproduce the visual benchmark

Inspect the two pinned [DocVQA](https://huggingface.co/api/datasets/vidore/docvqa_test_subsampled_beir) and [arXivQA](https://huggingface.co/api/datasets/vidore/arxivqa_test_subsampled_beir) BEIR releases before loading weights. The audit checks query/qrel joins, including distinct query IDs, duplicate judgments and multiple relevant pages.

```sh
python -m pip install '.[beir]'
evidencelens vidore-audit docvqa
evidencelens vidore-audit arxivqa
```

On a suitably provisioned GPU host, install the model extension and run the visual preparation and benchmark. The starter separately stores the original query embeddings and each standalone page index. Preparation is atomic but does not resume after interruption; split work into durable shards before a large run.

```sh
python -m pip install '.[beir,model]'
evidencelens vidore-pilot --device cuda:0
for split in docvqa arxivqa; do
  evidencelens vidore-prepare "$split" --out "$split-cache" --device cuda:0
  OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    evidencelens benchmark --indexes "$split-cache/indexes" \
    --queries "$split-cache/queries.json" --out "$split-results.json"
done
```

The pilot checks one source page and one linked query per split; it is not a ranking benchmark and does not calculate retention. The full scorer checks that encoder metadata and candidate IDs match, then writes per-query rankings, linear-gain [trec_eval-style nDCG](https://github.com/usnistgov/trec_eval/blob/main/m_ndcg_cut.c), Recall, paired query-bootstrap retention intervals, exact logical index bytes including metadata, raw vector payload, and median/p95 CPU search time. Query encoding and cold-cache/end-to-end latency are not measured by this command. A point-estimate pass is not a statistical non-inferiority conclusion. The visual runner does not implement BM25/BGE-M3, a Gradio viewer, label collection or answer generation; use the [evidence audit rubric](EVIDENCE-AUDIT.md) alongside the measured rankings. Record resolved dependencies, GPU model, RAM/VRAM, Git commit and source data hashes before treating any result as release-ready.

### Resume a local CPU run

The Linux CPU runner saves each successful page and query embedding atomically. After an interruption, rerun the same command in the same directory with the same environment and kernel. Run time is strongly hardware dependent, and the whole corpus can take many hours.

```sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 \
  python -m evidencelens.resumable --out ./vidore-cpu-run \
  --preview-pages 3 --interim-pages 8 --cpu-kernel bf16-fp32-linear
```

The optional `bf16-fp32-linear` kernel uses the same frozen BF16 weights and BF16 activations, but computes compatible CPU linear layers in FP32 and rounds to BF16 on output; it is not guaranteed bitwise equivalent to the default library kernel. Do not combine caches from different kernels. `preview-results.json` and `interim-results.json` use prefix-restricted candidate pools and in-pool judgments; they are runnable checks, not estimates of the official benchmark. Each split writes `full/results.json` independently once complete. The run only writes a combined `full-results.json` after both splits finish.

## Reuse from Python

```python
from evidencelens import LocalIndex
from evidencelens.model import Encoder

index = LocalIndex("./local-index/2x")
encoder = Encoder(revision=index.encoder["revision"], device="auto")
assert index.encoder == encoder.spec
hits = index.search_vectors(encoder.query("What is the rated input voltage?"))
```

## Publish from GitHub

Copy the starter into the project repository or publish it separately after reviewing its contents and choosing a source-code license. Set up a tagged release and test in a clean environment. Do not bundle model weights, private PDFs, local indexes, tokens or benchmark answers. Installers can then use a tag or full commit following [pip VCS support](https://pip.pypa.io/en/stable/topics/vcs-support/):

```sh
python -m pip install \
  'evidencelens-starter[model,mcp] @ git+https://github.com/OWNER/REPO.git@TAG_OR_COMMIT'
```

If the starter lives in a subdirectory, append `#subdirectory=evidencelens-starter` inside the quoted URL. The included GitHub Actions workflow runs the synthetic test suite only. Keep the full GPU benchmark as a separate job with pinned data, environment and provenance. Publish benchmark outputs only after validating them.
