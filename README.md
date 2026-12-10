# GraphRAG Resume Matcher

> **Early prototype, no longer maintained.** The matching in this repo is a simple skill-overlap
> score and has known bugs. For a working graph-based retrieval project, see
> [graphrag-agent](https://github.com/axon011/graphrag-agent).

An experiment in matching resumes to job descriptions with a small knowledge graph.

## What the code does

- `src/extract_entities.py` pulls skills, roles, certifications and durations out of text with regular
  expressions. An optional LangChain + Ollama path exists and falls back to the regex extractor.
- `src/build_knowledge_graph.py` builds a `networkx` graph per document from the extracted entities.
- `src/query_engine.py` scores a candidate against a job description by how many of the job's skills the
  candidate has (set overlap) and produces a short text explanation.
- `app.py` is a small Streamlit page for uploading a resume and a job description.
- `tests/test_matching.py` has unit tests for extraction, graph building and the matcher.

## Known problems

- The candidate lookup in the query engine does not match the graph's node naming, so matching results
  are unreliable and the Streamlit page can show "No matches found".
- Skill relations are naive (for example, shared string prefixes), and some patterns such as `C++` do not match.
- There is no evaluation. No accuracy or speed figure for this project has been measured.

## Run it

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
pytest tests/ -v
streamlit run app.py            # needs streamlit installed separately
```

`scripts/ingest.py` builds a FAISS index over text files. It reads `Data/` and writes to `output/` by
default (override with `DATA_DIR` and `OUTPUT_DIR`), and needs `sentence-transformers`, `scikit-learn` and
`faiss` installed separately. The sample resumes and job descriptions in `Data/` are made-up examples.

## License

MIT
