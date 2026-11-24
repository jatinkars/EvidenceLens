"""Turn benchmark JSON into a results table, a per-query audit CSV and a trade-off plot."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from .benchmark import classify_change

TITLES = {"docvqa": "ViDoRe DocVQA", "arxivqa": "ViDoRe arXivQA"}
ROWS = (("bm25", "BM25 (OCR chunks)"), ("bge-m3", "BGE-M3 dense (OCR chunks)"), ("1", "Full ColPali v1.3"),
        ("2", "2x pooled ColPali"), ("4", "4x pooled ColPali"))
VERDICTS = ("lost", "gained", "pushed_down", "moved_up", "unchanged")


def _mean_interval(values, seed=511, samples=2000):
    values, rng = np.asarray(values, dtype=np.float64), np.random.default_rng(seed)
    draws = [values[rng.integers(len(values), size=len(values))].mean() for _ in range(samples)]
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def _best_rank(row, depth):
    ranks = [r for r in (row.get("relevant_ranks") or {}).values() if r is not None]
    return str(min(ranks)) if ranks else f">{depth}"


def summarize(colpali, baselines, labels=()):
    """Compact, by-query-free summary plus the per-query table used by the CSV."""
    summary, per_query = {}, []
    category = {(r["dataset"], r["query_id"]): r for r in reversed(list(labels))}
    for name, run in colpali.items():
        variants, depth = run["variants"], run.get("audit_rank_depth", 5)
        full = variants["1"]
        systems = {}
        for key, variant in variants.items():
            scores = [row["ndcg_at_5"] for row in variant["by_query"].values()]
            systems[key] = {k: v for k, v in variant.items() if k not in ("by_query", "change_audit_vs_full")}
            systems[key]["ndcg_at_5_query_bootstrap_95pct"] = _mean_interval(scores)
            audit = variant.get("change_audit_vs_full")
            if audit:
                systems[key]["change_counts_vs_full"] = {
                    v: audit["unchanged_count"] if v == "unchanged" else len(audit[v]) for v in VERDICTS}
        text = (baselines.get(name) or {}).get("systems", {})
        for key, system in text.items():
            systems[key] = {k: v for k, v in system.items() if k != "by_query"}
            systems[key]["relative_index_bytes"] = system["index_bytes"] / full["index_bytes"]
        for qid in sorted(full["by_query"], key=int):
            row = {"dataset": name, "query_id": qid, "gold_page_ids": " ".join(sorted(
                (p for p in full["by_query"][qid]["relevant_ranks"]), key=int))}
            for key in ("1", "2", "4"):
                if key in variants:
                    item = variants[key]["by_query"][qid]
                    tag = "full" if key == "1" else f"{key}x"
                    row[f"ndcg_at_5_{tag}"] = round(item["ndcg_at_5"], 6)
                    row[f"best_relevant_rank_{tag}"] = _best_rank(item, depth)
                    row[f"top5_{tag}"] = " ".join(item["page_ids"])
                    if key != "1":
                        row[f"verdict_{tag}"] = classify_change(full["by_query"][qid], item)
            for key in text:
                row[f"ndcg_at_5_{key}"] = round(text[key]["by_query"][qid]["ndcg_at_5"], 6)
            label = category.get((name, qid), {})
            row["evidence_category"], row["evidence_tags"] = label.get("primary_category", ""), label.get("tags", "")
            per_query.append(row)
        summary[name] = {
            "dataset": run["dataset"], "revision": run["revision"], "query_count": run["query_count"],
            "candidate_count": run["candidate_count"], "qrels_count": run["qrels_count"],
            "encoder": run["encoder"], "encoding": run.get("encoding"), "scoring_environment": run["environment"],
            "latency_boundary": run["latency_boundary"], "systems": systems,
            "text_chunks": (baselines.get(name) or {}).get("chunks"),
        }
    return summary, per_query


def evidence_table(per_query):
    """Mean nDCG@5 and verdict counts per blind evidence category (labeled queries only)."""
    groups = {}
    for row in per_query:
        if row["evidence_category"]:
            groups.setdefault((row["dataset"], row["evidence_category"]), []).append(row)
    table = []
    for (name, cat), rows in sorted(groups.items()):
        item = {"dataset": name, "category": cat, "n": len(rows)}
        for tag in ("full", "2x", "4x"):
            item[f"ndcg_at_5_{tag}"] = float(np.mean([r[f"ndcg_at_5_{tag}"] for r in rows]))
        for tag in ("2x", "4x"):
            item[f"changed_{tag}"] = {v: sum(r[f"verdict_{tag}"] == v for r in rows) for v in VERDICTS[:4]}
        table.append(item)
    return table


def _fmt_bytes(n):
    return f"{n:,}"


def markdown(summary, per_query, queries=None):
    out = []
    for name, data in summary.items():
        systems = data["systems"]
        out += [f"### {TITLES.get(name, name)} ({data['query_count']} queries, {data['candidate_count']} pages)", "",
                "| System | nDCG@5 (95% CI) | Recall@5 | Index bytes | % of full | Retention (95% CI) | "
                "Median search | p95 search |", "|---|---|---|---|---|---|---|---|"]
        for key, title in ROWS:
            if key not in systems:
                out.append(f"| {title} | not run | | | | | | |")
                continue
            s = systems[key]
            lo, hi = s["ndcg_at_5_query_bootstrap_95pct"]
            retention = ""
            if key in ("2", "4"):
                a, b = s["retention_query_bootstrap_95pct"]
                retention = f"{100 * s['relative_ndcg_at_5']:.2f}% ({100 * a:.2f} to {100 * b:.2f})"
            elif key == "1":
                retention = "100% (reference)"
            out.append(f"| {title} | {s['ndcg_at_5']:.4f} ({lo:.3f} to {hi:.3f}) | {s['recall_at_5']:.4f} | "
                       f"{_fmt_bytes(s['index_bytes'])} | {100 * s['relative_index_bytes']:.3f}% | {retention} | "
                       f"{s['median_search_ms']:.2f} ms | {s['p95_search_ms']:.2f} ms |")
        out.append("")
        for key in ("2", "4"):
            if key in systems:
                s = systems[key]
                quality = "pass" if s["meets_quality_target"] else "FAIL"
                size = "pass" if s["meets_byte_target"] else "FAIL"
                counts = s["change_counts_vs_full"]
                out.append(f"- {key}x verdict: quality {quality} ({100 * s['relative_ndcg_at_5']:.2f}% vs 95% floor), "
                           f"bytes {size} ({100 * s['relative_index_bytes']:.3f}% vs 50% ceiling). Per query: "
                           + ", ".join(f"{counts[v]} {v.replace('_', ' ')}" for v in VERDICTS) + ".")
        out.append("")
    lost = [r for r in per_query if "lost" in (r.get("verdict_2x"), r.get("verdict_4x"))]
    if lost:
        out += ["### Queries that lost their page", "",
                "| Split | Query | Question | Judged page(s) | Lost at | Best rank full / 2x / 4x |", "|---|---|---|---|---|---|"]
        for r in lost:
            where = " and ".join(t for t in ("2x", "4x") if r.get(f"verdict_{t}") == "lost")
            text = (queries or {}).get((r["dataset"], r["query_id"]), "").replace("|", "\\|")
            out.append(f"| {r['dataset']} | {r['query_id']} | {text} | {r['gold_page_ids']} | {where} | "
                       f"{r['best_relevant_rank_full']} / {r.get('best_relevant_rank_2x', '')} / "
                       f"{r.get('best_relevant_rank_4x', '')} |")
        out.append("")
    table = evidence_table(per_query)
    if table:
        out += ["### Blind evidence-type sample (labeled queries only)", "",
                "| Split | Category | n | nDCG@5 full | 2x | 4x | 2x lost / pushed down | 4x lost / pushed down |",
                "|---|---|---|---|---|---|---|---|"]
        for t in table:
            out.append(f"| {t['dataset']} | {t['category']} | {t['n']} | {t['ndcg_at_5_full']:.3f} | "
                       f"{t['ndcg_at_5_2x']:.3f} | {t['ndcg_at_5_4x']:.3f} | "
                       f"{t['changed_2x']['lost']} / {t['changed_2x']['pushed_down']} | "
                       f"{t['changed_4x']['lost']} / {t['changed_4x']['pushed_down']} |")
        out.append("")
    return "\n".join(out)


def plot(summary, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"bm25": "#8a8f98", "bge-m3": "#5b6b7a", "1": "#0b3d5c", "2": "#1b8a8f", "4": "#d1782f"}
    fig, axes = plt.subplots(1, len(summary), figsize=(6.2 * len(summary), 4.6), dpi=200, sharey=True)
    for ax, (name, data) in zip(np.atleast_1d(axes), summary.items()):
        systems = data["systems"]
        full = systems["1"]
        ax.axhline(0.95 * full["ndcg_at_5"], color="#b03a2e", lw=1, ls="--")
        ax.axvline(0.5 * full["index_bytes"], color="#b03a2e", lw=1, ls="--")
        ax.text(full["index_bytes"], 0.95 * full["ndcg_at_5"] - 0.012, "95% of full nDCG@5", color="#b03a2e",
                fontsize=8, ha="right", va="top")
        ax.text(0.5 * full["index_bytes"] * 0.93, 0.03, "50% of full bytes", color="#b03a2e", fontsize=8,
                rotation=90, ha="right", va="bottom")
        for key, title in ROWS:
            if key in systems:
                s = systems[key]
                lo, hi = s["ndcg_at_5_query_bootstrap_95pct"]
                ax.errorbar(s["index_bytes"], s["ndcg_at_5"], yerr=[[s["ndcg_at_5"] - lo], [hi - s["ndcg_at_5"]]],
                            fmt="o", ms=7, color=colors[key], capsize=3, lw=1.2)
                ax.annotate(f"{title}\n{s['ndcg_at_5']:.3f}", (s["index_bytes"], s["ndcg_at_5"]),
                            textcoords="offset points", xytext=(8, -4 if key in ("1", "2", "4") else 8),
                            fontsize=8, color=colors[key], va="top" if key in ("1", "2", "4") else "bottom")
        ax.set_xscale("log")
        ax.set_xlim(left=ax.get_xlim()[0] * 0.7, right=ax.get_xlim()[1] * 6)
        ax.set_ylim(0, 1)
        ax.set_title(f"{TITLES.get(name, name)}: {data['query_count']} queries, {data['candidate_count']} pages",
                     fontsize=10, loc="left")
        ax.set_xlabel("Index bytes on disk (log scale)")
        ax.grid(alpha=0.25, lw=0.5)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    np.atleast_1d(axes)[0].set_ylabel("nDCG@5 (query bootstrap 95% interval)")
    fig.suptitle("EvidenceLens: retrieval quality against measured index size", fontsize=12, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--colpali", required=True, help="full-results.json from the benchmark")
    p.add_argument("--baselines", nargs="*", default=[], help="baselines-<split>.json files")
    p.add_argument("--labels", help="blind evidence label CSV")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--no-query-text", action="store_true", help="do not download query text for the lost list")
    a = p.parse_args()
    colpali = json.loads(Path(a.colpali).read_text())
    by_dataset = {run["dataset"]: name for name, run in colpali.items()}
    baselines = {}
    for file in a.baselines:
        data = json.loads(Path(file).read_text())
        baselines[by_dataset[data["dataset"]]] = data
    labels = list(csv.DictReader(open(a.labels, newline=""))) if a.labels else []
    summary, per_query = summarize(colpali, baselines, labels)
    queries = {}
    if not a.no_query_text:
        from .vidore import _load_judgments

        for name in colpali:
            for qid, text in _load_judgments(name)[2].items():
                queries[(name, qid)] = text
        for row in per_query:
            row["query"] = queries[(row["dataset"], row["query_id"])]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(
        {"splits": summary, "evidence_sample": evidence_table(per_query)}, indent=2, allow_nan=False) + "\n")
    fields = list(dict.fromkeys(k for row in per_query for k in row))
    with (out / "per-query-audit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(per_query)
    (out / "tables.md").write_text(markdown(summary, per_query, queries) + "\n")
    plot(summary, out / "tradeoff.png")
    print(markdown(summary, per_query, queries))


if __name__ == "__main__":
    main()
