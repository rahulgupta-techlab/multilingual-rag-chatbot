# Multilingual RAG Chatbot (EN / DE)

A chatbot that answers questions about documents in **English and German**, in the user's language, **with citations**, including **cross-lingual** questions: ask in German, get the answer from an English document, and the other way round. The documents are self-written rulebooks, so every answer can be checked by hand.

> **The source code is private.** This page shows what the project does and how well it works.
> Code walkthroughs and a demo are available on request:
> [email me](mailto:rahulg1397rg@gmail.com?subject=Code%20access%3A%20multilingual-rag-chatbot) or send a message on [LinkedIn](https://www.linkedin.com/in/rahul-gupta-49508b144/).

## What it does

- **Citations:** documents are split by section with stable IDs, so every answer points to its source.
- **Language routing:** detects English or German and answers in the same language.
- **Hybrid search:** keyword search (BM25 with German and English stopwords and umlaut handling) plus multilingual embeddings, merged with Reciprocal Rank Fusion.
- **Says "I don't know":** groundedness and refusal checks for questions the documents cannot answer.
- **Runs anywhere:** any OpenAI-compatible LLM (vLLM, Ollama, OpenAI), with a fallback that needs no LLM. FastAPI and Docker Compose with Qdrant.

## Results

Benchmark: 32 hand-written questions (one English and one German per document section) plus 16 questions the documents cannot answer.

- **Cross-lingual check:** the multilingual model found the right section first in **4/4** German-to-English and English-to-German test questions, compared with 2/4 for keyword search.
- **Why multilingual embeddings are needed**, keyword-based baselines:

| retriever | same language: recall@5 | cross-lingual: recall@5 |
| --- | --- | --- |
| BM25 | 0.812 | 0.250 |
| hybrid (BM25 + offline embeddings) | 1.000 | 0.250 |

Keyword search works within one language but fails across languages.

## Tech stack

Python · sentence-transformers · Qdrant · FastAPI · vLLM / Ollama · Docker Compose

## Status

Work in progress, built in small tested steps.

## Access to the code

The full source code is in a private repository. Access is given on request, read-only:
[email me](mailto:rahulg1397rg@gmail.com?subject=Code%20access%3A%20multilingual-rag-chatbot) or send a message on [LinkedIn](https://www.linkedin.com/in/rahul-gupta-49508b144/).

## License

Copyright (c) 2026 Rahul Gupta. All rights reserved. See [LICENSE](LICENSE).
