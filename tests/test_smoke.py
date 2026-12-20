import json
from pathlib import Path

from debatekg import DEMO_CORPUS, DebateKnowledgeGraph, main, semantic_distance


def test_semantic_distance_penalizes_near_duplicates():
    assert semantic_distance(0, 1, {"weight": 0.95}) == 1.0
    assert abs(semantic_distance(0, 1, {"weight": 0.60}) - 0.40) < 1e-9


def test_build_graph_and_shortest_chain():
    kg = DebateKnowledgeGraph()
    kg.build(DEMO_CORPUS, min_score=0.05, top_k=6)
    assert kg.graph.number_of_nodes() >= 10
    assert kg.graph.number_of_edges() > 0

    path = kg.chain_between_claims(
        [
            "Carbon pricing accelerates renewable solar and wind energy",
            "Diplomatic de-escalation preserves multilateral arms control and global peace",
        ]
    )
    assert len(path) >= 2


def test_cli_demo_and_export(tmp_path: Path, capsys):
    out_json = tmp_path / "kg.json"
    rc = main(["--demo", "--export-graph", str(out_json)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "DebateKG" in out
    assert "Shortest semantic argument chain" in out
    graph_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(graph_data["nodes"]) >= 10
