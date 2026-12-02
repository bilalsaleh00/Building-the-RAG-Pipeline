# Module 8 — Your RAG Pipeline: Test Results

## Project Overview

I built a RAG pipeline using Python, ChromaDB, and Ollama (`llama3.2:1b`).

The application loads documents, splits them into paragraphs, stores them in persistent ChromaDB, retrieves relevant chunks, and generates responses using a local language model.

## Test 1 — Answerable Question

**Question:** How does Streamlit session state work?

**Retrieved:** 3 chunks.

**Top Source:** `streamlit_guide.txt`

**Top Similarity:** 80.86%

**Response Time:** 2.37 seconds

**Result:** Partial failure.

The retrieval system correctly identified a document explaining `st.session_state`. However, Ollama responded that there was insufficient information, even though the answer was present.

This demonstrates an over-refusal problem in the generation stage.

## Test 2 — Related but Not Directly Answerable

**Question:** Who created Streamlit and in what year?

**Retrieved:** 3 chunks.

**Top Source:** `streamlit_guide.txt`

**Top Similarity:** 60.87%

**Response Time:** 2.41 seconds

**Result:** Passed.

The model correctly stated that the available documents did not contain information about Streamlit's creators or founding year.

## Test 3 — Completely Outside Scope

**Question:** How do plants make food through photosynthesis?

**Retrieved:** 0 chunks.

**Result:** Passed.

The retrieval system found no sufficiently similar documents. The application returned its insufficient-information fallback without generating an unsupported answer.

## Analysis

Two of the three tests demonstrated the intended behavior.

The main issue was over-refusal in Test 1. Although retrieval found the correct information, the language model did not produce the expected grounded answer.

## Suggested Improvements

- Improve the RAG system prompt with a clearer instruction to answer when sufficient context is present.
- Experiment with a larger local language model.
- Filter less relevant chunks to reduce distracting context.
- Evaluate retrieval quality and generation quality separately.
- Test additional questions to measure reliability.

## Conclusion

The RAG pipeline successfully integrates document ingestion, vector retrieval, local LLM generation, source reporting, and an interactive question loop.

The experiment shows that successful retrieval does not guarantee a correct generated answer. Both retrieval quality and generation reliability must be evaluated.