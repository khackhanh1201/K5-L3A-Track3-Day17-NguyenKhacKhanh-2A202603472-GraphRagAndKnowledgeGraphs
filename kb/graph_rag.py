"""Part 6 — GraphRAG: answer by walking the knowledge graph, not by ranking chunks.

    seeds     entities/symbols named in the question  +  pages BM25 likes best
    expand    breadth-first walk up to `hops`, skipping structural edges and hub nodes
    textualize  typed facts  "head -[REL]-> tail  (source; evidence)"  + best chunk per reached page

Global/community summaries (Edge et al., 2024) are a stretch goal; this is the *local* variant.

    python -m kb.graph_rag "Can I use the 3D view together with map mode?"
    python -m kb.graph_rag --related "map mode"
"""
from __future__ import annotations

import argparse
import re
from collections import deque
from functools import lru_cache

from . import llm
from .flat_rag import generate
from .graph_build import canon, load
from .retriever import get_retriever, tokenize

SKIP_RELATIONS = {"IN_SECTION", "NEXT", "MEMBER_OF"}   # structural: they connect everything to everything
HUB_DEGREE = 40                                        # do not expand *through* nodes busier than this
MAX_FACTS = 40
MAX_PAGES = 6


@lru_cache(maxsize=1)
def graph():
    return load()


def _label(g, n: str) -> str:
    return g.nodes[n].get("label", n)


# --------------------------------------------------------------------------- seeds
def seeds(question: str, g=None, k_pages: int = 3) -> list[str]:
    """Return seed node ids for the question, most specific first, no duplicates:
      1. every Symbol / Entity node whose canonical label occurs in the question
         (match whole words; for single-word labels require length >= 4 to avoid noise),
      2. the pages of the top-`k_pages` BM25 chunks for the question ("page:<slug>").
    """
    g = g or graph()
    text = re.sub(r"\s+", " ", question.lower().replace("()", " "))

    # 1. Concept nodes (API symbols + LLM entities) grouped by canonical label.
    by_label: dict[str, list[str]] = {}
    for n in g.nodes:
        if n.startswith(("sym:", "ent:")):
            key = canon(_label(g, n))
            if len(key) >= 4 or " " in key or "." in key:      # single short words are noise
                by_label.setdefault(key, []).append(n)

    out: list[str] = []
    taken: list[tuple[int, int]] = []                       # character spans already matched
    for key in sorted(by_label, key=len, reverse=True):     # longest first: "map mode" beats "map"
        for m in re.finditer(r"(?<![\w.])" + re.escape(key) + r"(?![\w])", text):
            if any(a <= m.start() and m.end() <= b for a, b in taken):
                continue                                    # inside a longer label we already used
            taken.append((m.start(), m.end()))
            out.extend(n for n in by_label[key] if n not in out)
            break

    # 2. Pages of the best BM25 chunks, so questions that name no entity still get seeds.
    for c in get_retriever().search(question, k_pages * 2):
        node = f"page:{c['slug']}"
        if node in g and node not in out:
            out.append(node)
            if sum(s.startswith("page:") for s in out) >= k_pages:
                break
    return out


# --------------------------------------------------------------------------- expand
def expand(g, start: list[str], hops: int = 2) -> tuple[set[str], list[tuple]]:
    """Breadth-first walk from the seeds over edges in BOTH directions (g.out_edges and
    g.in_edges), up to `hops` steps. Ignore edges whose relation is in SKIP_RELATIONS.
    A node with total degree > HUB_DEGREE may be reached but is not expanded further
    (seeds are always expanded). Returns (visited nodes, list of traversed edges as
    (u, v, data) tuples, each edge once)."""
    seed_set = {s for s in start if s in g}
    visited: set[str] = set(seed_set)
    queue = deque((s, 0) for s in start if s in g)
    seen_edges: set[tuple] = set()
    edges: list[tuple] = []

    while queue:
        node, depth = queue.popleft()
        if depth >= hops:
            continue
        if node not in seed_set and g.degree(node) > HUB_DEGREE:
            continue                                # hub: reachable, but do not walk through it
        incident = list(g.out_edges(node, keys=True, data=True)) + list(g.in_edges(node, keys=True, data=True))
        for u, v, key, d in incident:
            if d.get("relation") in SKIP_RELATIONS:
                continue
            if (u, v, key) not in seen_edges:
                seen_edges.add((u, v, key))
                edges.append((u, v, d))
            other = v if u == node else u
            if other not in visited:
                visited.add(other)
                queue.append((other, depth + 1))
    return visited, edges


# --------------------------------------------------------------------------- textualize
def _edge_score(d: dict, question_tokens: set[str], g, u, v) -> float:
    """Prefer semantic (llm) edges and edges whose endpoints share words with the question."""
    words = set(tokenize(_label(g, u) + " " + _label(g, v)))
    return {"llm": 3.0, "derived": 1.0}.get(d.get("layer"), 0.5) + len(words & question_tokens)


def textualize(g, question: str, nodes: set[str], edges: list[tuple]) -> tuple[str, list[str]]:
    """Turn the subgraph into LLM context. Returns (context text, page slugs used).

    * Facts: keep llm-layer and RELATED/LINKS_TO/MENTIONS edges, rank them with _edge_score,
      keep the top MAX_FACTS, one line each:
          Chart.layout -[REQUIRES]-> chart.load   [graph-nexus-api-chart-layout] "evidence..."
      (llm edges carry an evidence quote; other edges just the source slug).
    * Passages: for the reached pages (page:<slug> nodes), rank them by how many kept facts
      cite them, keep MAX_PAGES, and add the best BM25 chunk *from that page* for the question.
      Format passages as "[slug] text" so generate() can cite them.
    """
    q_tokens = set(tokenize(question))
    page_nodes = {n for n in g.nodes if n.startswith("page:")}

    def name(n: str) -> str:
        return n[5:] if n.startswith("page:") else _label(g, n)      # pages are shown by slug

    def cited(u: str, v: str, d: dict) -> list[str]:
        slugs = [n[5:] for n in (u, v) if n in page_nodes]
        src = d.get("source", "")
        if f"page:{src}" in page_nodes and src not in slugs:
            slugs.insert(0, src)
        return slugs

    # 1. Facts: semantic edges plus the useful derived/deterministic ones, best first.
    kept = [(u, v, d) for u, v, d in edges
            if d.get("layer") == "llm" or d.get("relation") in {"RELATED", "LINKS_TO", "MENTIONS"}]
    kept.sort(key=lambda e: _edge_score(e[2], q_tokens, g, e[0], e[1]), reverse=True)
    kept = kept[:MAX_FACTS]

    lines, cite_count = [], {}
    for u, v, d in kept:
        slugs = cited(u, v, d)
        for s in slugs:
            cite_count[s] = cite_count.get(s, 0) + 1
        line = f"{name(u)} -[{d['relation']}]-> {name(v)}"
        if slugs:
            line += f"   [{', '.join(slugs)}]"
        if d.get("evidence"):
            line += f' "{d["evidence"]}"'
        lines.append(line)

    # 2. Passages: rank reached pages by how many kept facts cite them PLUS how well their best
    #    chunk matches the question. Fact counts alone favour hub pages (api-signatures, *-docs)
    #    that are cited by many MENTIONS edges and push out the pages the question is about.
    retriever = get_retriever()
    scores = retriever.bm25.scores(tokenize(question))
    best_chunk: dict[str, int] = {}
    for i, c in enumerate(retriever.chunks):
        if c["slug"] not in best_chunk or scores[i] > scores[best_chunk[c["slug"]]]:
            best_chunk[c["slug"]] = i
    top_score = max(scores, default=0.0) or 1.0

    reached = sorted(n[5:] for n in nodes if n in page_nodes)    # sorted: set order is not stable
    top_cites = max(cite_count.values(), default=0) or 1

    def page_rank(s: str) -> tuple:
        graph_signal = cite_count.get(s, 0) / top_cites                              # 0..1
        text_signal = scores[best_chunk[s]] / top_score if s in best_chunk else 0.0  # 0..1
        return (-(graph_signal + text_signal), s)

    top_pages = sorted(reached, key=page_rank)[:MAX_PAGES]
    passages = [f"[{s}] {retriever.chunks[best_chunk[s]]['text']}" for s in top_pages if s in best_chunk]

    context = ("Facts from the knowledge graph:\n" + ("\n".join(lines) or "(none)")
               + "\n\nPassages:\n" + ("\n\n".join(passages) or "(none)"))
    return context, top_pages


# --------------------------------------------------------------------------- answer
def answer(question: str, hops: int = 2, hybrid: bool = False) -> dict:
    """GraphRAG answer. hybrid=True also appends the flat-RAG top-4 chunks (graph + text)."""
    g = graph()
    start = seeds(question, g)
    nodes, edges = expand(g, start, hops)
    context, pages = textualize(g, question, nodes, edges)
    if hybrid:
        extra = [c for c in get_retriever().search(question, 4) if c["slug"] not in pages]
        context += "\n\n" + "\n\n".join(f"[{c['slug']}] {c['text']}" for c in extra)
        pages += list(dict.fromkeys(c["slug"] for c in extra))
    return {"answer": generate(question, context), "pages": pages, "seeds": start[:10],
            "subgraph": {"nodes": len(nodes), "edges": len(edges)},
            "context_tokens": llm.approx_tokens(context)}


def related(entity: str, g=None) -> list[str]:
    """Every semantic (llm-layer) edge touching an entity, for exploration in class."""
    g = g or graph()
    key = canon(entity)
    nodes = [n for n, d in g.nodes(data=True) if canon(d.get("label", "")) == key]
    out = []
    for n in nodes:
        for u, v, d in list(g.out_edges(n, data=True)) + list(g.in_edges(n, data=True)):
            if d.get("layer") == "llm":
                out.append(f"{_label(g, u)} -[{d['relation']}]-> {_label(g, v)}  [{d['source']}]")
    return sorted(set(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--related")
    ap.add_argument("--hybrid", action="store_true")
    args = ap.parse_args()
    if args.related:
        print("\n".join(related(args.related)) or "(no semantic edges: did you build with the LLM layer?)")
    else:
        q = " ".join(args.question) or "Can I use the 3D view together with map mode?"
        out = answer(q, hybrid=args.hybrid)
        print(out["answer"], "\n\npages:", ", ".join(out["pages"]))
        print("seeds:", out["seeds"], "| subgraph:", out["subgraph"])
