# 3-day team scope

The 3-day build of the team's HR knowledge assistant on The Bank HR Corpus.

**In scope:** dense retrieval (`bge-small-en-v1.5`), one `audience` field (Employee / HR) applied **before** ranking,
a score threshold, one LLM call per question, validated citations, a small eval, a Streamlit/Gradio chat UI.
**Out of scope:** BM25/SPLADE/ANN, hybrid + rerank, agent loop, multi-hop, clarifying questions.

## Flowchart

```mermaid
flowchart TB
    subgraph D1["Day 1: index + test set"]
        direction LR
        A["Documents (10-20)<br/>audience = Employee / HR"] --> B["Chunking<br/>chunk_id + audience"]
        B --> C["Embeddings<br/>(bge-small-en-v1.5)"]
        C --> S["Vector store<br/>(in-memory)"]
        G["Gold Q&A set (10-15)<br/>incl. 2-3 access tests<br/>+ 2 null questions"]
    end

    subgraph D2["Day 2: answer, check, measure"]
        direction TB
        subgraph ANS["Answer pipeline"]
            direction LR
            Q["Question + role"] --> F["Audience filter<br/>(before ranking)"]
            F --> R["Dense search (cosine)<br/>top-5 allowed chunks"]
            R --> T{"Cosine score above<br/>threshold?"}
            T -->|"yes"| L["LLM call<br/>JSON: answer + citations"]
            L --> V{"Citation check:<br/>chunk_id retrieved?"}
            V -->|"1+ valid"| OK["Answer + source tag"]
            T -->|"no"| DG["I don't know"]
            V -->|"none valid / bad JSON"| DG
        end
        subgraph EVL["Eval"]
            direction LR
            EV["Eval script"] --> M["hit@k, answer vs gold,<br/>leak check, abstention"]
        end
        ANS -.->|"retrieved chunk_ids + answers"| EVL
    end

    subgraph D3["Day 3: UI + demo"]
        direction LR
        UI["Chat UI (Streamlit / Gradio)<br/>answer + source, or I don't know"]
    end

    D1 -->|"vector store + gold set"| D2
    D2 -->|"answer or I don't know"| D3

    classDef default fill:#2b3442,stroke:#9fb3c8,stroke-width:1px,color:#ffffff
    classDef decision fill:#4a3b1f,stroke:#f0b429,stroke-width:1.5px,color:#ffffff
    classDef good fill:#1f4d2e,stroke:#5fd38a,stroke-width:1.5px,color:#ffffff
    classDef bad fill:#4d2424,stroke:#ef6b6b,stroke-width:1.5px,color:#ffffff
    class T,V decision
    class OK good
    class DG bad
    style D1 fill:#16202c,stroke:#5b9bd5,stroke-width:2px,color:#ffffff
    style D2 fill:#16202c,stroke:#5fd38a,stroke-width:2px,color:#ffffff
    style D3 fill:#16202c,stroke:#b18cf0,stroke-width:2px,color:#ffffff
    style ANS fill:#1c2735,stroke:#5fd38a,stroke-dasharray:4 4,color:#ffffff
    style EVL fill:#1c2735,stroke:#5fd38a,stroke-dasharray:4 4,color:#ffffff
```

## Sequence diagram

```mermaid
sequenceDiagram
    actor U as End user
    participant UI as Chat UI
    participant F as Access filter
    participant R as Retrieval
    participant L as LLM
    participant C as Citation check

    U->>UI: Select role + type question
    UI->>F: Question + role
    F->>F: Keep only chunks this role may see
    F->>R: Question + allowed chunks only
    R->>R: Rank allowed chunks by similarity (top-k)

    alt No chunk above score threshold
        R-->>UI: Nothing relevant
        UI-->>U: Show "I don't know" (LLM skipped)
    else Relevant chunks found
        R->>L: Question + top-k chunks with chunk_ids
        R->>C: Retrieved chunk_ids (the allowed list)
        L->>L: Draft answer + proposed citations (JSON)
        L->>C: answer + citations
        C->>C: Is each cited chunk_id in the retrieved list?
        alt At least one citation valid
            C->>UI: Answer + valid citations (invalid ones dropped)
            UI-->>U: Show answer + source tag
        else No valid citation, or bad JSON
            C->>UI: Downgrade
            UI-->>U: Show "I don't know" (not a guess)
        end
    end

    Note over F,L: Restricted chunks never reach Retrieval or the LLM.<br/>A restricted question ends as "I don't know", never as "restricted".
```

## Rules

- Every chunk carries `chunk_id` (for citations) and `audience` (for the filter).
- **Citation check:** drop cited IDs that weren't retrieved; keep the answer if at least one is valid;
  no valid citation or unparseable JSON → "I don't know".
- **Eval:** hit@k is scored on retrieved chunk IDs; the access tests check that HR-only text never
  appears in an Employee answer; the null questions (no answer in the documents) must return
  "I don't know" with the LLM skipped, which tests the score threshold.
- **"I don't know" wording in the UI:** *"I couldn't find an answer in the documents available to your
  role."* The same message is used for null questions, restricted questions and failed citation checks.

## Decision: retrieval method

**Dense retrieval with `bge-small-en-v1.5`** (loaded through sentence-transformers), top-5 by cosine similarity.

| Method | Finds the answer (of 55) | MRR | Fixed score threshold possible? |
|---|---|---|---|
| Keyword (BM25) | 46 | 0.59 | No: scores are unbounded and vary by question |
| **Dense** | 46 | 0.58 | **Yes: cosine scores are comparable across questions** |
| Hybrid (RRF) | 48 | 0.70 | No: rank-based scores can't tell "no match" from "great match" |

Numbers are from [harness_v1](../experiments/harness_v1.ipynb) (262 docs, top 5).

- **Why dense:** it's the only method whose scores support the "I don't know" threshold, and it's
  within 2 questions of hybrid. With 10-20 docs the gap is likely smaller still. One index makes
  filtering before ranking a simple mask.
- **Risks:** the model is English-only (pick English docs), and BM25 did better on exact HR terms
  (watch hit@k on those questions).
- **Upgrade path:** hybrid is the first lever to try once the eval runs, kept only if hit@k improves.

## Decision: no "Access restricted" badge

The system never confirms that a restricted document exists, because the confirmation is itself a leak
(e.g. an Employee learning an HR file on a topic exists). No second, unfiltered search is built; the
UI mockup's 🔒 badge is replaced by the "I don't know" wording above.

## Day 1 plan (2 people)

**Kickoff (both, 30 min):** agree the repo layout (`pipeline/`, `eval/`, `app/`), the chunk record
(`chunk_id`, `doc_id`, `audience`, `text`, `start`, `end`), the `answer()` contract below, and whether Managers
count as Employee or HR.

```python
answer(question, role) -> {"retrieved_ids", "top_score", "llm_called", "status", "answer", "citations", "dropped"}
```

| | **Person A: index + search** | **Person B: data, eval, LLM** |
|---|---|---|
| Morning | `config.py` (paths, doc list, roles, chunk size, k, threshold, model) + `index.py`: load → chunk (1,200 / 200) → tag audience → embed (`bge-small-en-v1.5`, normalised) | Check the 15 gold rows against the 13 docs: quotes answer the question, references hold only what's asked, blocked rows' `leak_markers` exact, null topics absent from all 13 docs |
| Midday | `search.py`: `filter_by_audience` before ranking, `dense_search` with the BGE query prompt | `eval/run_eval.py`: calls only `answer()`; saves `per_question.csv`, `summary.txt`, `setup.json` per run; `--pick-threshold` mode |
| Afternoon | `answer.py` with a stubbed LLM + citation check; tests: no HR chunk for Employee, HR still reaches HR docs, unique IDs and exact offsets, a known question finds its doc | LLM: provider + model, key in git-ignored `.env`, test calls on hr-029 and hr-045; record JSON validity, latency, tokens; hand over `call_real_llm(prompt)` |

**End of day (both, 30 min):** run the eval on A's code. Done when it reproduces the harness numbers:
127 chunks, hit@5 9/10, context leaks 0/15, threshold 0.676, 3/5 no-answer rows caught by the threshold.

**Traps:** missing the BGE query prompt (scores shift, threshold breaks) · filtering after ranking · dropping
`start`/`end` (no hit@5) · committing `.env` · the eval calling anything except `answer()`.

**Day balance:** Day 2 is the heaviest. Move the eval script to Day 3 if needed, and use the rest of
Day 3 as buffer and demo rehearsal.
