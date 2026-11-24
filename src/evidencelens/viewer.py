"""Side-by-side viewer: the same question against the full index and its pooled copies.

`compare` is plain NumPy and needs no model. `launch` adds a local Gradio page
(127.0.0.1 only, no public share link) that also shows the rendered source pages.
"""

import hashlib
from pathlib import Path

from .core import LocalIndex


def load_variants(parent):
    """Open every factor directory (1x, 2x, 4x) under one parent, full index first."""
    parent = Path(parent)
    found = {int(p.name[:-1]): LocalIndex(p) for p in sorted(parent.glob("[124]x")) if (p / "manifest.json").is_file()}
    if 1 not in found or len(found) < 2:
        raise ValueError("Need 1x and at least one pooled index; build with: evidencelens index ... --factors 1 2 4")
    first = found[1]
    for index in found.values():
        if index.encoder != first.encoder or [p["page_id"] for p in index.pages] != [p["page_id"] for p in first.pages]:
            raise ValueError("Factor directories were not built together")
    return dict(sorted(found.items()))


def compare(variants, query_vectors, k=5):
    """Rank one query in every variant and say what pooling changed relative to full.

    Movement is judged on the top-k window only: `dropped` left it, `entered` joined it.
    A higher rank is not proof that a page is the right evidence.
    """
    hits = {factor: index.search_vectors(query_vectors, k) for factor, index in variants.items()}
    full = {hit["page_id"]: hit["rank"] for hit in hits[1]}
    rows = {}
    for factor, found in hits.items():
        for hit in found:
            row = rows.setdefault(hit["page_id"], {"page_id": hit["page_id"], "source": hit["source"],
                                                   "page": hit["page"], "ranks": {}, "scores": {}, "movement": {}})
            row["ranks"][factor], row["scores"][factor] = hit["rank"], hit["score"]
    for row in rows.values():
        before = full.get(row["page_id"])
        for factor in variants:
            if factor == 1:
                continue
            after = row["ranks"].get(factor)
            row["movement"][factor] = ("dropped" if after is None else "entered" if before is None else
                                       "same" if after == before else "up" if after < before else "down")
    order = sorted(rows.values(), key=lambda r: (r["ranks"].get(1, k + 1), min(r["ranks"].values()), r["page_id"]))
    same_top = {f: [h["page_id"] for h in hits[f]] == [h["page_id"] for h in hits[1]] for f in variants if f != 1}
    return {"k": k, "hits": hits, "rows": order, "identical_top_k": same_top}


def _sources(pdfs):
    table = {}
    for path in map(Path, pdfs or ()):
        with path.open("rb") as handle:
            digest = hashlib.sha256()
            for part in iter(lambda: handle.read(1 << 20), b""):
                digest.update(part)
        table[digest.hexdigest()] = path
    return table


def _render(sources, page_id, width=900):
    """Render an indexed page from the original PDF, matched by content hash (not file name)."""
    import pypdfium2 as pdf

    digest, _, number = page_id.rpartition(":")
    if digest not in sources:
        return None
    with pdf.PdfDocument(sources[digest]) as document:
        page = document[int(number) - 1]
        try:
            bitmap = page.render(scale=width / page.get_size()[0])
            try:
                return bitmap.to_pil().convert("RGB")
            finally:
                bitmap.close()
        finally:
            page.close()


def build_app(parent, encoder, pdfs=()):
    import gradio as gr

    variants, sources = load_variants(parent), _sources(pdfs)
    full = variants[1]
    if full.encoder != encoder.spec:
        raise ValueError("Encoder settings differ from the stored index")
    names = {f: "Full" if f == 1 else f"{f}x pooled" for f in variants}
    sizes = "  |  ".join(f"{names[f]}: {v.index_bytes:,} bytes ({100 * v.index_bytes / full.index_bytes:.2f}%)"
                         for f, v in variants.items())

    def run(query, k):
        result = compare(variants, encoder.query(query), int(k))
        table = []
        for row in result["rows"]:
            line = [row["source"], row["page"]]
            for f in variants:
                line.append(row["ranks"].get(f, f">{result['k']}"))
            for f in variants:
                line.append("" if f not in row["scores"] else round(row["scores"][f], 3))
            line += [row["movement"][f] for f in variants if f != 1]
            table.append(line)
        galleries = [[(_render(sources, h["page_id"]), f"#{h['rank']}  {h['source']} p.{h['page']}  score {h['score']:.2f}")
                      for h in result["hits"][f] if h["page_id"].rpartition(":")[0] in sources] for f in variants]
        note = "  |  ".join(f"{names[f]} top-{result['k']} " + ("identical to full" if same else "DIFFERS from full")
                            for f, same in result["identical_top_k"].items())
        return [table, note, *galleries]

    headers = (["File", "Page"] + [f"Rank {names[f]}" for f in variants] + [f"Score {names[f]}" for f in variants]
               + [f"{names[f]} vs full" for f in variants if f != 1])
    with gr.Blocks(title="EvidenceLens") as app:
        gr.Markdown(f"## EvidenceLens: what did pooling change?\n{len(full.pages)} pages. {sizes}\n\n"
                    "Scores rank pages; they do not prove a page answers the question. Open the page and check.")
        with gr.Row():
            query = gr.Textbox(label="Question", scale=5)
            k = gr.Slider(1, 20, value=5, step=1, label="Pages to show", scale=1)
        button = gr.Button("Search", variant="primary")
        note = gr.Markdown()
        table = gr.Dataframe(headers=headers, interactive=False, wrap=True)
        galleries = []
        with gr.Row():
            for f in variants:
                galleries.append(gr.Gallery(label=names[f], columns=1, height=640, object_fit="contain"))
        if not sources:
            gr.Markdown("Pass `--pdf` with the original files to see page images.")
        for trigger in (button.click, query.submit):
            trigger(run, [query, k], [table, note, *galleries], api_name=False if trigger is query.submit else "search")
    return app


def launch(parent, encoder, pdfs=(), port=7860):
    build_app(parent, encoder, pdfs).launch(server_name="127.0.0.1", server_port=port, share=False)
