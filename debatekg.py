"""DebateKG — Semantic sentence knowledge graph and argument chain finder.

Standalone CLI extracted from ``Semantic_Graph_Sentence.ipynb`` (EACL 2023).
Uses NetworkX with a zero-download TF-IDF semantic similarity backend by
default, with optional SentenceTransformers support when installed.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
import sys
from typing import Iterable, Sequence

import networkx as nx

STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has",
        "have", "in", "is", "it", "its", "of", "on", "or", "that", "the",
        "their", "this", "to", "was", "were", "will", "with", "into", "over",
        "more", "than", "can", "also", "while", "through", "between",
    }
)

DEMO_CORPUS = [
    {
        "evidence_id": 0,
        "abstract": "Carbon pricing accelerates renewable energy deployment",
        "citation": "Chen 2021, Energy Economics Quarterly",
        "text": (
            "Carbon pricing mechanisms create predictable market incentives that accelerate "
            "private investment in renewable solar and wind energy infrastructure. "
            "Grid operators integrate renewable energy storage to lower utility emissions."
        ),
    },
    {
        "evidence_id": 1,
        "abstract": "Renewable grid storage reduces fossil fuel volatility",
        "citation": "Patel 2022, Clean Power Policy Review",
        "text": (
            "Expanding utility renewable energy storage reduces electricity price volatility "
            "caused by imported fossil fuel supply shocks. "
            "Stable electricity prices protect industrial manufacturing competitiveness and domestic jobs."
        ),
    },
    {
        "evidence_id": 2,
        "abstract": "Industrial competitiveness strengthens economic resilience",
        "citation": "Alvarez 2021, Journal of Trade and Industry",
        "text": (
            "Strong domestic industrial manufacturing competitiveness cushions national economic "
            "resilience against global trade disruptions and supply chain bottlenecks. "
            "Resilient domestic supply chains reduce strategic vulnerability to foreign export controls."
        ),
    },
    {
        "evidence_id": 3,
        "abstract": "Reducing supply chain vulnerability lowers geopolitical escalation",
        "citation": "Kowalski 2022, International Security Affairs",
        "text": (
            "Lower strategic vulnerability to foreign export controls and resource chokepoints "
            "reduces geopolitical escalation risks between major powers. "
            "Diplomatic de-escalation preserves multilateral arms control and global peace."
        ),
    },
    {
        "evidence_id": 4,
        "abstract": "Unchecked fossil emissions intensify climate migration and instability",
        "citation": "Ndiaye 2020, Global Environmental Politics",
        "text": (
            "Unchecked fossil fuel emissions accelerate extreme drought, crop failure, and "
            "climate migration across vulnerable coastal regions. "
            "Climate-driven resource scarcity increases regional instability and geopolitical escalation risks."
        ),
    },
    {
        "evidence_id": 5,
        "abstract": "Multilateral climate treaties foster diplomatic cooperation",
        "citation": "Okafor 2023, Diplomatic Studies Review",
        "text": (
            "Joint carbon pricing treaties and shared clean energy technology standards build "
            "diplomatic trust and multilateral cooperation between rival states. "
            "Sustained multilateral cooperation reinforces arms control verification and global peace."
        ),
    },
]


def segment_sentences(text: str) -> list[str]:
    """Split text into sentences using pysbd when available, else regex."""
    cleaned = " ".join(text.split())
    if not cleaned:
        return []
    try:
        import pysbd

        segmenter = pysbd.Segmenter(language="en", clean=False)
        return [s.strip() for s in segmenter.segment(cleaned) if s.strip()]
    except ImportError:
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", cleaned)
        return [p.strip() for p in parts if p.strip()]


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization with basic stopword filtering."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [t for t in tokens if len(t) > 2 and t not in STOPWORDS]


class TfidfVectorizerLite:
    """Lightweight pure-Python TF-IDF vectorizer with L2-normalized sparse rows."""

    def __init__(self) -> None:
        self.idf: dict[str, float] = {}

    def fit_transform(self, texts: Sequence[str]) -> list[dict[str, float]]:
        tokenized = [tokenize(t) for t in texts]
        n_docs = len(tokenized)
        df: Counter[str] = Counter()
        for toks in tokenized:
            df.update(set(toks))

        self.idf = {
            term: math.log((1.0 + n_docs) / (1.0 + count)) + 1.0
            for term, count in df.items()
        }
        return [self._vectorize_tokens(toks) for toks in tokenized]

    def transform(self, text: str) -> dict[str, float]:
        return self._vectorize_tokens(tokenize(text))

    def _vectorize_tokens(self, tokens: Sequence[str]) -> dict[str, float]:
        if not tokens:
            return {}
        tf = Counter(tokens)
        vec: dict[str, float] = {}
        for term, count in tf.items():
            idf = self.idf.get(term)
            if idf is not None:
                vec[term] = (1.0 + math.log(count)) * idf
        norm = math.sqrt(sum(v * v for v in vec.values()))
        if norm > 0:
            vec = {k: v / norm for k, v in vec.items()}
        return vec


def sparse_cosine(a: dict[str, float], b: dict[str, float]) -> float:
    """Cosine similarity between two L2-normalized sparse dicts."""
    if not a or not b:
        return 0.0
    if len(a) > len(b):
        a, b = b, a
    return sum(val * b.get(k, 0.0) for k, val in a.items())


def semantic_distance(
    _source: int,
    _target: int,
    attrs: dict[str, float],
    *,
    min_distance: float = 0.15,
) -> float:
    """Edge distance function from DebateKG (penalizes near-duplicate hops)."""
    distance = max(1.0 - float(attrs.get("weight", 0.0)), 0.0)
    return distance if distance >= min_distance else 1.0


class DebateKnowledgeGraph:
    """Semantic sentence knowledge graph backed by NetworkX."""

    def __init__(self) -> None:
        self.graph: nx.Graph = nx.Graph()
        self.vectorizer = TfidfVectorizerLite()
        self.vectors: list[dict[str, float]] = []
        self.dense_vectors: list[list[float]] | None = None
        self.dense_model = None

    def build(
        self,
        documents: Iterable[dict[str, object]],
        *,
        min_score: float = 0.05,
        top_k: int = 8,
        model_name: str | None = None,
    ) -> nx.Graph:
        """Segment documents into sentences and link semantically similar nodes."""
        nodes: list[dict[str, object]] = []
        node_id = 0
        for doc_idx, doc in enumerate(documents):
            raw_text = str(doc.get("text") or doc.get("Full-Document") or "")
            for sentence in segment_sentences(raw_text):
                nodes.append(
                    {
                        "id": node_id,
                        "text": sentence,
                        "evidence_id": doc.get("evidence_id", doc_idx),
                        "abstract": str(doc.get("abstract") or doc.get("Abstract") or ""),
                        "citation": str(doc.get("citation") or doc.get("Citation") or ""),
                    }
                )
                node_id += 1

        self.graph = nx.Graph()
        for node in nodes:
            self.graph.add_node(
                node["id"],
                text=node["text"],
                evidence_id=node["evidence_id"],
                abstract=node["abstract"],
                citation=node["citation"],
            )

        texts = [str(n["text"]) for n in nodes]
        if not texts:
            return self.graph

        if model_name:
            from sentence_transformers import SentenceTransformer

            self.dense_model = SentenceTransformer(model_name)
            embs = self.dense_model.encode(texts, normalize_embeddings=True)
            self.dense_vectors = [list(map(float, row)) for row in embs]
        else:
            self.dense_model = None
            self.dense_vectors = None
            self.vectors = self.vectorizer.fit_transform(texts)

        n = len(nodes)
        for i in range(n):
            scored: list[tuple[float, int]] = []
            for j in range(n):
                if i == j:
                    continue
                sim = self._pair_similarity(i, j)
                if sim >= min_score:
                    scored.append((sim, j))
            scored.sort(reverse=True)
            for sim, j in scored[:top_k]:
                if not self.graph.has_edge(i, j) or sim > self.graph[i][j]["weight"]:
                    self.graph.add_edge(i, j, weight=round(float(sim), 6))

        self._assign_topics()
        return self.graph

    def _pair_similarity(self, i: int, j: int) -> float:
        if self.dense_vectors is not None:
            a, b = self.dense_vectors[i], self.dense_vectors[j]
            return sum(x * y for x, y in zip(a, b))
        return sparse_cosine(self.vectors[i], self.vectors[j])

    def _assign_topics(self) -> None:
        if self.graph.number_of_nodes() == 0:
            return
        communities = nx.community.louvain_communities(self.graph, weight="weight", seed=42)
        for topic_idx, members in enumerate(communities):
            term_counts: Counter[str] = Counter()
            for node_id in members:
                term_counts.update(tokenize(self.graph.nodes[node_id]["text"]))
            label = "_".join(t for t, _ in term_counts.most_common(3)) or f"topic_{topic_idx}"
            for node_id in members:
                self.graph.nodes[node_id]["topic"] = label

    def search(self, query: str, top_k: int = 5) -> list[dict[str, object]]:
        """Rank sentence nodes by similarity to ``query``."""
        if self.graph.number_of_nodes() == 0:
            return []

        if self.dense_model is not None and self.dense_vectors is not None:
            q_vec = list(map(float, self.dense_model.encode([query], normalize_embeddings=True)[0]))
            scores = [
                (sum(x * y for x, y in zip(q_vec, vec)), idx)
                for idx, vec in enumerate(self.dense_vectors)
            ]
        else:
            q_vec_sparse = self.vectorizer.transform(query)
            scores = [
                (sparse_cosine(q_vec_sparse, vec), idx)
                for idx, vec in enumerate(self.vectors)
            ]

        scores.sort(reverse=True)
        results = []
        for score, node_id in scores[:top_k]:
            attrs = self.graph.nodes[node_id]
            results.append(
                {
                    "id": node_id,
                    "score": round(float(score), 4),
                    "text": attrs["text"],
                    "topic": attrs.get("topic", ""),
                    "evidence_id": attrs.get("evidence_id"),
                    "abstract": attrs.get("abstract", ""),
                    "citation": attrs.get("citation", ""),
                }
            )
        return results

    def shortest_argument_chain(
        self,
        start_id: int,
        end_id: int,
        *,
        min_distance: float = 0.15,
    ) -> list[int]:
        """Find the shortest semantic argument path between two sentence nodes."""
        return nx.shortest_path(
            self.graph,
            source=start_id,
            target=end_id,
            weight=lambda u, v, d: semantic_distance(u, v, d, min_distance=min_distance),
        )

    def chain_between_claims(
        self,
        claims: Sequence[str],
        *,
        min_distance: float = 0.15,
    ) -> list[int]:
        """Resolve text claims to graph nodes and connect them via shortest paths."""
        if len(claims) < 2:
            raise ValueError("Need at least two claims to build an argument chain.")
        waypoints = [int(self.search(claim, top_k=1)[0]["id"]) for claim in claims]
        full_path: list[int] = []
        for src, dst in zip(waypoints, waypoints[1:]):
            segment = self.shortest_argument_chain(src, dst, min_distance=min_distance)
            if full_path and segment and full_path[-1] == segment[0]:
                full_path.extend(segment[1:])
            else:
                full_path.extend(segment)
        return full_path

    def top_central_nodes(self, top_k: int = 5) -> list[tuple[int, float]]:
        """Return highest weighted PageRank sentence nodes (pure-Python fallback)."""
        if self.graph.number_of_nodes() == 0:
            return []
        try:
            pr = nx.pagerank(self.graph, weight="weight")
        except ImportError:
            pr = _pagerank_pure_python(self.graph, weight="weight")
        return sorted(pr.items(), key=lambda kv: kv[1], reverse=True)[:top_k]


def _pagerank_pure_python(
    graph: nx.Graph,
    *,
    alpha: float = 0.85,
    max_iter: int = 100,
    tol: float = 1.0e-6,
    weight: str = "weight",
) -> dict[int, float]:
    """Dependency-free weighted PageRank power iteration for NetworkX graphs."""
    nodes = list(graph.nodes())
    n = len(nodes)
    if n == 0:
        return {}
    scores = {u: 1.0 / n for u in nodes}
    out_weights = {
        u: sum(float(data.get(weight, 1.0)) for _, _, data in graph.edges(u, data=True))
        for u in nodes
    }
    for _ in range(max_iter):
        prev = scores
        dangling_sum = sum(prev[u] for u in nodes if out_weights[u] == 0.0)
        base = (1.0 - alpha) / n + alpha * dangling_sum / n
        scores = {u: base for u in nodes}
        for u in nodes:
            total = out_weights[u]
            if total > 0.0:
                share = alpha * prev[u] / total
                for _, v, data in graph.edges(u, data=True):
                    scores[v] += share * float(data.get(weight, 1.0))
        if sum(abs(scores[u] - prev[u]) for u in nodes) < n * tol:
            break
    return scores


def load_documents(path: Path) -> list[dict[str, object]]:
    """Load debate documents from CSV, JSONL, JSON, or plain text."""
    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open(encoding="utf-8", newline="") as fh:
            return [dict(row) for row in csv.DictReader(fh)]
    if suffix == ".jsonl":
        docs = []
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    docs.append(json.loads(line))
        return docs
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else [data]
    return [
        {"evidence_id": idx, "text": line.strip()}
        for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines())
        if line.strip()
    ]


def format_chain(kg: DebateKnowledgeGraph, path: Sequence[int]) -> str:
    """Format an argument chain for readable terminal output."""
    lines = []
    for step, node_id in enumerate(path, start=1):
        attrs = kg.graph.nodes[node_id]
        edge_info = ""
        if step > 1:
            prev = path[step - 2]
            weight = kg.graph[prev][node_id]["weight"]
            edge_info = f" [sim={weight:.3f}]"
        lines.append(f"  {step}. (node {node_id}{edge_info}, topic={attrs.get('topic', '')})")
        lines.append(f"     {attrs['text']}")
        if attrs.get("citation"):
            lines.append(f"     -- {attrs['citation']}")
    return "\n".join(lines)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="debatekg",
        description="Build semantic sentence knowledge graphs over debate evidence and discover argument chains.",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run a self-contained demo on bundled debate evidence (no model download required).",
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        help="Input debate corpus (.csv, .jsonl, .json, or .txt).",
    )
    parser.add_argument(
        "--start",
        default="Carbon pricing accelerates renewable solar and wind energy",
        help="Starting claim for shortest-path argument chain discovery.",
    )
    parser.add_argument(
        "--end",
        default="Diplomatic de-escalation preserves multilateral arms control and global peace",
        help="Target claim for shortest-path argument chain discovery.",
    )
    parser.add_argument(
        "--query",
        help="Optional semantic search query over indexed sentences.",
    )
    parser.add_argument(
        "--min-score",
        type=float,
        default=0.05,
        help="Minimum cosine similarity to create an edge (default: 0.05).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=8,
        help="Maximum nearest neighbors linked per sentence node (default: 8).",
    )
    parser.add_argument(
        "--min-distance",
        type=float,
        default=0.15,
        help="Minimum semantic distance threshold for argument chain hops (default: 0.15).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional SentenceTransformers model name (requires sentence-transformers).",
    )
    parser.add_argument(
        "--export-graph",
        type=Path,
        default=None,
        help="Optional path to export the NetworkX graph as node-link JSON.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)

    if not args.demo and args.input is None:
        print(
            "Error: pass --demo for the bundled argument-chain walkthrough or --input <file>.",
            file=sys.stderr,
        )
        return 2

    docs = DEMO_CORPUS if args.demo else load_documents(args.input)
    kg = DebateKnowledgeGraph()
    kg.build(docs, min_score=args.min_score, top_k=args.top_k, model_name=args.model)

    n_nodes = kg.graph.number_of_nodes()
    n_edges = kg.graph.number_of_edges()
    topics = sorted({kg.graph.nodes[n].get("topic", "") for n in kg.graph.nodes})
    print(f"DebateKG — {n_nodes} sentence nodes, {n_edges} semantic edges, {len(topics)} topics")
    print("Topics:", ", ".join(topics))

    print("\nTop central claims (PageRank):")
    for node_id, score in kg.top_central_nodes(top_k=3):
        print(f"  [{score:.3f}] (node {node_id}) {kg.graph.nodes[node_id]['text']}")

    if args.query:
        print(f"\nSearch results for {args.query!r}:")
        for hit in kg.search(args.query, top_k=5):
            print(f"  [{hit['score']:.3f}] (node {hit['id']}) {hit['text']}")

    print(f"\nShortest semantic argument chain:\n  Start: {args.start}\n  End  : {args.end}")
    try:
        path = kg.chain_between_claims([args.start, args.end], min_distance=args.min_distance)
        print(format_chain(kg, path))
    except nx.NetworkXNoPath:
        print("  No path found between the matched nodes; try lowering --min-score.")

    if args.export_graph is not None:
        args.export_graph.parent.mkdir(parents=True, exist_ok=True)
        data = nx.node_link_data(kg.graph)
        args.export_graph.write_text(json.dumps(data, indent=2), encoding="utf-8")
        print(f"\nExported graph JSON to {args.export_graph}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
