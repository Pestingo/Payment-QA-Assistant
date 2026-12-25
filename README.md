# Payment QA Assistant

**Pester Mbhetse | Project Batman · AI Engineering**

A local semantic retrieval assistant for payment-operations analytics. Ask a plain-English question; the assistant ranks 17 evidence records computed directly from a synthetic 4,800-row CSV and returns the most relevant answer with its source filter. Low-similarity questions receive a no-match response.

This project uses the Apache-2.0 licensed [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) model with a lightweight, official quantized ONNX export. It is **retrieval-only**, not an LLM-generated chatbot, and needs no paid API or GPU. It is a foundation for a later RAG project.

## Screenshots

These are actual captures of the local application running the MiniLM model on CPU and querying the supplied dataset.

![Payment QA Assistant dashboard](screenshots/01-overview.webp)

| Example | What it demonstrates |
| --- | --- |
| [May API incident](screenshots/02-api-incident.webp) | Natural-language retrieval, ranked results and the source filter |
| [Out-of-scope question](screenshots/03-no-match.webp) | Abstaining when evidence is not relevant |
| [Mobile interface](screenshots/04-mobile.webp) | Responsive 390 px layout and ledger reconciliation query |

## Architecture

```text
Synthetic CSV -> deterministic metrics -> evidence records
                                        |
                            MiniLM sentence embeddings
                                        |
Question -> MiniLM embedding -> cosine similarity -> best evidence + scope
```

Each 384-dimensional vector is formed with attention-mask mean pooling and unit normalization. The CPU model matches meaning, while exact payment counts and rates come from ordinary Python calculations. Similarity is a relevance signal, not confidence in factual accuracy.

## Run in Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Pestingo/Payment-QA-Assistant/blob/main/Payment_QA_Assistant.ipynb)

Open the notebook in Colab, select a standard CPU runtime, and run the cells in order. The notebook retrieves the pinned public synthetic dataset and official model files, checks their SHA-256 digests, computes evidence, and runs an evaluation. Try a new paraphrase in the final cell. No account tokens or secrets are used.

## Run locally

Tested on Linux x86-64 CPU, Python 3.12. The ONNX export is intended for x86-64 CPUs with AVX2; another official export may be needed on ARM. Use a supported Python 3.10–3.12 environment.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
python -m pip install -r requirements.txt
python download_model.py
python assistant.py "What happened to the API in May?"
python -m unittest -v
python evaluation.py
python server.py
```

Open http://127.0.0.1:8765 to use the local web application. It has example question buttons, KPIs, sources and similarity scores. It binds to localhost and does not send questions to an external AI service. Model files (~23 MB) are downloaded once and excluded from Git.

## Example answer

> **Question:** What happened to the API in May?
>
> **Retrieved evidence:** API in May: 28/132 failed (21.21%), versus 55/721 (7.63%) in other months. Response-time breaches: 82.58% vs 3.61%. The deterioration was injected into the synthetic data.
>
> **Source:** data/payment_attempts.csv — channel=API, compare May with other months.

## Verification and limitations

- Seven automated tests passed, including exact counts, API incident, embedding shape, source references, invalid input and no-match response.
- Development set: 17/17 in-scope top-1 matches and 5/5 unrelated questions rejected after improving the evidence descriptions. See `evaluation_results.json`. This is a small tuned development set, not an independent accuracy estimate.
- Additional challenge set: 9/10 in-scope top-1 matches, 10/10 top-three matches; 5/5 intentionally unsupported questions rejected. One vague pending-payment question was correctly ranked first but fell below the 0.36 similarity threshold. See `challenge_results.json`. These small hand-labelled sets do not establish general accuracy.
- Local HTTP endpoints tested with valid requests, out-of-scope search and invalid input. Chromium browser smoke tests passed at desktop and 390 px mobile widths, including rendering the metrics, API example, source attribution, unsupported-query abstention and a ledger query without horizontal overflow or JavaScript errors.
- The assistant cannot calculate arbitrary new queries yet, infer real causes, identify customers, or give live account information. It can retrieve an imperfect match. A future version can use explicit parameterized SQL tool calls, then add an open-weight generation model and more robust evaluation.

## Data and model provenance

The [Payment Operations & QA Analytics](https://github.com/Pestingo/Data-Analytics-Portfolio/tree/main/projects/payments) portfolio fixture is intentionally synthetic, deterministic seed 20261224, with no real employer, transaction or customer records. See `data/DATA_SOURCE.md` for the original fixture methodology; its generation scripts are in the linked data analytics repository. The ONNX weights and tokenizer are downloaded from the pinned revision of the official [Hugging Face model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), Apache-2.0, and do not include custom remote code. [Sentence Transformers semantic search documentation](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html).

**Designed by Pester Mbhetse.** AI-assisted learning prototype, built with transparent source and measured evaluation.
