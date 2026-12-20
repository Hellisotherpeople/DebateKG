# DebateKG

Code repository for the DebateKG paper (EACL 2023): semantic sentence knowledge graphs over competitive debate evidence for argument chain discovery.

* Paper PDF: [`knowledge_graphs_eacl.pdf`](./knowledge_graphs_eacl.pdf)
* EACL 2023 Presentation Video: https://youtu.be/PLi_BZwNvMo
* Interactive Hugging Face Space: https://huggingface.co/spaces/Hellisotherpeople/DebateKG
* Full research notebook (`txtai` + `DebateSum`): [`Semantic_Graph_Sentence.ipynb`](./Semantic_Graph_Sentence.ipynb)

## Quick Start (`uvx`)

Run the standalone semantic sentence graph and shortest-path argument chain demo in one command (zero model downloads required):

```bash
uvx --from git+https://github.com/Hellisotherpeople/DebateKG debatekg --demo
```

Explore custom claims, search, or your own CSV/JSONL/TXT debate corpus:

```bash
# Find a semantic argument chain on your own corpus
uvx --from git+https://github.com/Hellisotherpeople/DebateKG debatekg \
  --input evidence.csv \
  --start "Carbon pricing accelerates renewable energy" \
  --end "Multilateral arms control preserves global peace" \
  --export-graph debate_kg.json
```

If you have `sentence-transformers` installed, pass `--model sentence-transformers/all-mpnet-base-v2` to use dense neural embeddings instead of the lightweight TF-IDF fallback.

## Local Development

```bash
uv run pytest
uv run debatekg --demo
```

## Notes
Most pre-built Semantic Graphs are uploaded to the [Hugging Face Space](https://huggingface.co/spaces/Hellisotherpeople/DebateKG).
