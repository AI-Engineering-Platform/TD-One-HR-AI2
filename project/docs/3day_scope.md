# 3-day team scope

The 3-day build of the team's HR knowledge assistant on The Bank HR Corpus.

**Minimum scope (the baseline, Day 1):** dense retrieval (`bge-small-en-v1.5`), one `audience` field (Employee / Manager / HR / HR leadership) applied **before** ranking, a score threshold, one LLM call per question, validated citations, a small eval on 15 questions, and later a Streamlit/Gradio chat UI. This is the floor the team commits to, and the baseline every later technique must beat.

**After the baseline:** more data and more advanced techniques: hybrid search + reranker on Day 2, agentic retrieval on Day 3. Each stage starts only when the one before it is done, and a technique is kept only if the eval improves. See [After the baseline](#after-the-baseline).

**Not planned:** SPLADE, approximate nearest-neighbour indexes (not needed at 262 documents), clarifying questions.

The 3-day test set, how it was picked and its target numbers are in [3day_dataset.md](3day_dataset.md).

## Decision: retrieval method

**We use dense retrieval: the `bge-small-en-v1.5` embedding model, returning the 5 passages closest in meaning to the question.**

**What retrieval is.** Before the AI model (the LLM) answers, the system searches the HR documents for the few passages most likely to hold the answer and gives only those to the LLM. The documents are first cut into chunks of about 1,200 characters, and retrieval ranks those chunks. If retrieval misses the right passage, the LLM can't answer correctly, however good it is.

**The three methods we compared:**

- **Keyword search (BM25):** scores a chunk by the words it shares with the question, **giving rare words more weight** (a match on "bereavement" counts for more than a match on "the"). It misses passages that say the same thing in other words.
- **Dense retrieval:** an embedding model turns the question and every chunk into a list of numbers (a vector) that captures meaning, so "pink slip" can find a passage about "termination". The score, cosine similarity, says **how close in meaning two texts are**, on the same scale for every question.
- **Hybrid:** runs both searches and merges the two ranked lists by position, using reciprocal rank fusion (RRF). Each chunk's hybrid score is:

  ```text
  RRF score = 0.2 / (60 + dense rank) + 0.8 / (60 + keyword rank)
  ```

  A chunk's rank is its position in each list (1 = first). Each search returns its top 50, and a chunk missing from one list gets nothing from that list. 60 is the standard RRF constant: it keeps the first few positions from dominating. 0.2 and 0.8 are the weights given to the dense and keyword lists; with equal weights this is plain RRF. Chunks are then sorted by this score.

**How we compared them.** I ran each method on all 262 documents in The Bank HR Corpus with the 55 questions from the team's gold set (our answer key: questions written from the documents, each with the passage that answers it) that have an answer in the documents. For each question we checked whether the passage holding the answer came back in the top 5, and how high it ranked.

"How high it ranked" is measured by MRR (mean reciprocal rank):

```text
MRR = (1/rank_1 + 1/rank_2 + ... + 1/rank_55) / 55

rank_q = position of the first passage that holds the answer to question q (1/rank_q = 0 if it is not in the top 5)
```

For each question, take the position of the first passage that holds the answer: 1st place scores 1, 2nd scores 1/2, 3rd scores 1/3, and so on, and a question whose answer isn't in the top 5 scores 0. MRR is the average over the 55 questions, so 1.0 means the answer always came first. For example, answers at 1st, 2nd and missing over three questions give (1 + 0.5 + 0) / 3 = 0.5.

| Method          | Answer found in the top 5 (of 55) | How high it ranks (MRR, 1.0 = always first) | Can one fixed "I don't know" cutoff work? |
| --------------- | --------------------------------- | ------------------------------------------- | ----------------------------------------- |
| Keyword (BM25)  | 46                                | 0.59                                        | No                                        |
| **Dense** | 46                                | 0.58                                        | **Yes**                             |
| Hybrid          | 48                                | 0.70                                        | No                                        |

**Why dense.** Our pipeline answers "I don't know" without calling the LLM when even the best passage scores below a fixed cutoff (0.676). That only works if a score means the same thing for every question, and only dense scores do:

- **Keyword scores have no fixed scale.** A long question full of rare words can score 25 and a short one 8, both on good matches, so no single cutoff fits every question.
- **Hybrid scores come only from rank positions.** A chunk ranked first in both lists always scores 0.2/61 + 0.8/61 = 1/61 ≈ 0.016, whether it matches perfectly or barely, so the score can't tell "no match" from "great match".
- **Dense scores sit on one scale for every question**, so one cutoff can separate relevant from irrelevant.

Dense also finds the answer only 2 questions fewer than hybrid on the full corpus, and probably fewer still on our 13 documents. It uses a single index, so hiding HR-only passages from Employees before ranking is a simple filter.

**What we give up.** The model handles English only, which is one reason French documents come last (see [After the baseline](#after-the-baseline)). Keyword search did better on exact HR terms, so we watch the questions that use them.

**Upgrade path.** Hybrid with a reranker is the first technique to try after the baseline (see [After the baseline](#after-the-baseline)). We keep it only if it finds more answers, and it would need another way to decide "I don't know".

The comparison lives in [harness_v1.ipynb](../experiments/harness_v1.ipynb) (no need to open it to follow this plan).

## Flowchart

```mermaid
flowchart TB
    subgraph D1["Index + test set"]
        direction LR
        A["A · Documents (13)<br/>audience = Employee / Manager / HR / HR leadership"] --> B["A · Chunking<br/>chunk_id + audience"]
        B --> C["A · Embeddings<br/>(bge-small-en-v1.5)"]
        C --> S["A · Vector store<br/>(in-memory)"]
        G["B · Test set (15 questions)<br/>incl. 3 access pairs<br/>+ 2 null questions"]
    end

    subgraph D2["Answer, check, measure"]
        direction TB
        subgraph ANS["Answer pipeline"]
            direction LR
            Q["A · Question + role"] --> F["A · Audience filter<br/>(before ranking)"]
            F --> R["A · Dense search (cosine)<br/>top-5 allowed chunks"]
            R --> T{"A · Cosine score above<br/>threshold?<br/>(value picked by B's eval)"}
            T -->|"yes"| L["B · LLM call<br/>JSON: answer + citations<br/>(B: connection + prompt,<br/>A: wires it into answer())"]
            L --> V{"A · Citation check:<br/>cited passage retrieved?"}
            V -->|"1+ valid"| OK["Answer + source tag"]
            T -->|"no"| DG["I don't know"]
            V -->|"none valid / bad JSON"| DG
        end
        subgraph EVL["Eval"]
            direction LR
            EV["B · Eval<br/>calls only answer()"] --> M["B · hit@k, answer vs gold,<br/>leak check, abstention"]
        end
        ANS -.->|"retrieved chunk_ids + answers"| EVL
    end

    subgraph D3["UI (after the session)"]
        direction LR
        UI["Chat UI (Streamlit / Gradio)<br/>answer + source, or I don't know"]
    end

    subgraph LEG["Who builds what"]
        direction LR
        LA["A · Person A: pipeline"]
        LB["B · Person B: data, eval, LLM"]
    end

    D1 -->|"vector store + test set"| D2
    D2 -->|"answer or I don't know"| D3

    classDef default fill:#2b3442,stroke:#9fb3c8,stroke-width:1px,color:#ffffff
    classDef decision fill:#4a3b1f,stroke:#f0b429,stroke-width:1.5px,color:#ffffff
    classDef good fill:#1f4d2e,stroke:#5fd38a,stroke-width:1.5px,color:#ffffff
    classDef bad fill:#4d2424,stroke:#ef6b6b,stroke-width:1.5px,color:#ffffff
    class T,V decision
    class OK good
    class DG bad
    classDef ownerA stroke:#4fc3f7,stroke-width:3px
    classDef ownerB stroke:#f06292,stroke-width:3px
    class A,B,C,S,Q,F,R,T,V,LA ownerA
    class G,L,EV,M,LB ownerB
    style D1 fill:#16202c,stroke:#5b9bd5,stroke-width:2px,color:#ffffff
    style D2 fill:#16202c,stroke:#5fd38a,stroke-width:2px,color:#ffffff
    style D3 fill:#16202c,stroke:#b18cf0,stroke-width:2px,color:#ffffff
    style ANS fill:#1c2735,stroke:#5fd38a,stroke-dasharray:4 4,color:#ffffff
    style EVL fill:#1c2735,stroke:#5fd38a,stroke-dasharray:4 4,color:#ffffff
    style LEG fill:#16202c,stroke:#9fb3c8,stroke-dasharray:4 4,color:#ffffff
```

## Sequence diagram

```mermaid
sequenceDiagram
    actor U as End user
    box rgba(79,195,247,0.15) Person A - pipeline
    participant UI as Chat UI
    participant F as Access filter
    participant R as Retrieval
    participant C as Citation check
    end
    box rgba(240,98,146,0.15) Person B - data, eval, LLM
    participant L as LLM (connection + prompt)
    end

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
    Note over UI,L: Person B's eval calls answer() exactly as the UI does, and scores the result.
```

## Rules

- Every chunk carries `chunk_id` (for citations) and `audience` (for the filter).
- **Citation check:** drop cited IDs that weren't retrieved; keep the answer if at least one is valid; no valid citation or unparseable JSON → "I don't know".
- **Eval:** hit@k is scored on retrieved chunk IDs; the access tests check that HR-only text never appears in an Employee answer; the null questions (no answer in the documents) must return "I don't know" with the LLM skipped, which tests the score threshold.
- **Corpus check:** the corpus is stored byte for byte in [data/hr_corpus/](../../data/hr_corpus/README.md) (or wherever `HR_CORPUS_DIR` points), and the gold set marks answers by character offsets in it. Loading stops with an error if the folder or any listed document is missing, or if any gold quote no longer sits at its offsets. Each eval run records a sha256 of the corpus text, since the corpus repo's git commit doesn't cover the unzipped files.
- **"I don't know" wording in the UI:** *"I couldn't find an answer in the documents available to your role."* The same message is used for null questions, restricted questions and failed citation checks.

## Decision: no "Access restricted" badge

The system never confirms that a restricted document exists, because the confirmation is itself a leak (e.g. an Employee learning an HR file on a topic exists). No second, unfiltered search is built; the UI mockup's 🔒 badge is replaced by the "I don't know" wording above.

## Decision: four roles, one per audience level

**Manager as its own role: agreed by Frank and Kavitha on 1 December 2026. HR leadership as its own role: Frank, 2 December 2026.** The roles are Employee, Manager, HR and HR leadership.

The corpus has four audience levels, and the gold set's scorer ranks them: Employees < Managers < HR only < HR leadership (`ACCESS_RANK` in [scoring.py](../../hr_gold_set/scoring.py)). Each role sees its own level and every level below it, so the filter matches the scorer exactly. Merging any two levels into one role breaks a gold row:

| Option | What goes wrong |
|---|---|
| Managers count as HR | A manager's search reaches HR-only documents, which the scorer counts as context leaks on the Manager rows |
| Managers count as Employee | Managers can't see the 9 Managers documents, so they get wrong refusals |
| HR only and HR leadership as one HR role (the 1 December choice) | HR staff reach the 4 HR leadership documents (committee minutes). hr-058 and hr-082 test that HR staff can't see them, so the scorer counts context leaks, and leaks above 0 fail every Stage 1 run |
| **One role per level (chosen)** | Matches the scorer: no leaks, no wrong refusals |

**What it changes:** `config.py`: `HR leadership` in `ROLES`, `HR leadership` mapped to its own role in `ROLE_OF_AUDIENCE`, and in `VISIBLE_TO` HR sees Employee, Manager and HR documents while HR leadership sees all four. The eval's asker-to-role mapping in `eval.py` follows the same settings. The filter code reads these settings, so it doesn't change. `project/tests/test_roles.py` checks the settings against the scorer for all 16 asker/document pairs. The UI role picker gets four choices.

**Effect on results:** none on Day 1: the 13 documents and 15 rows have no Managers or HR leadership content. It matters from Stage 1, which indexes the 9 Managers and 4 HR leadership documents and includes Manager, HR leadership (hr-056) and HR-staff-blocked rows (hr-058, hr-082).

## After the baseline

The minimum scope above is what we commit to. Once it works, we grow the data first and add techniques second; the day-by-day order is in [3day_plan.md](3day_plan.md).

**Rules for this work:**

- **The demo runs on the baseline frozen and tagged at the end of Day 1**, unless a later version beats it. Each technique is built on its own feature branch and behind the `PIPELINE` setting in `config.py`, so an experiment can't break the demo.
- **Each stage starts only when the one before it meets its "done when".**
- **A technique is kept only if the eval improves** on the same test set, compared with the baseline run.
- **`answer()` keeps its contract**, so the eval and the UI work with every version unchanged.

### Grow the data first

On 15 questions, one row is 10% of the answerable set, so a technique can't show a real difference. Advanced techniques are therefore compared on the Stage 1 set or larger, not on the 15. Row counts are from [gold_set.jsonl](../../hr_gold_set/gold_set.jsonl); how each stage changes the test set is in [3day_dataset.md](3day_dataset.md#full-scope).

| Stage | Documents | Gold rows added | What's new to build |
|---|---|---|---|
| Minimum | 13 | 15 | (Day 1) |
| **1** | All 247 English `Current` documents | Single-hop, access and null rows: 65 in total | A longer document list in `config.py`; a new threshold; the Managers and HR leadership documents and rows (see [four roles](#decision-four-roles-one-per-audience-level)) |
| 2 | Add superseded and draft documents | About 8 rows whose old answer differs from the current one | A document-status filter, built like the audience filter |
| 3 | Same | 14 multi-hop, comparison and temporal rows | The technique that suits them: agentic retrieval (below) |
| Optional | Add 5 French documents; CSV tables | 4 French rows; 13 table rows (`gold_set_tables.jsonl`) | A multilingual embedding model; a way to search tables. Last, or dropped |

### Then add techniques, in this order

| # | Technique | Gap it targets | Starts when |
|---|---|---|---|
| 1 | **Hybrid search + reranker:** keyword and dense search combined, then a cross-encoder (a model that reads the question and a passage together and scores how well they match) reorders the top results | Dense misses exact HR terms. Hybrid found 48 of 55 answers vs 46 for dense, MRR 0.70 vs 0.58 (see the retrieval decision above). Needs a check that the reranker's score can serve as the "I don't know" cutoff | Stage 1 eval runs |
| 2 | **Better chunking:** split by section heading, or also pass the chunks just before and after each hit | hr-031: the chunk next to the answer ranks first | Stage 1 eval runs |
| 3 | **Agentic retrieval:** the LLM searches, reads the results and can search again before answering | Multi-hop and comparison questions that one search can't cover | Stage 3 rows are in the test set |

Agentic retrieval drops the baseline's one-LLM-call rule. Before building it, the team agrees:

- **Access control:** the search tool the agent calls applies the audience filter itself, so restricted chunks still never reach the LLM.
- **Abstention:** a rule for when the agent gives up and says "I don't know", since the score threshold only covers a single search.
- **Cost:** a cap on searches and LLM calls per question.
- **Output:** the same `answer()` dictionary. `retrieved_ids` lists every chunk the agent saw, the citation check runs against that list, and the optional `trace` field records the agent's steps.

Working examples are in [02_agentic_retrieval.ipynb](../../implementations/cross_document_synthesis/02_agentic_retrieval.ipynb) and [agent_native_retrieval](../../implementations/agent_native_retrieval/).

**For the demo:** if any stage is done, show a baseline vs. advanced table from the eval runs next to the UI.

## Day-by-day plan

Who does what on each of the three days, and how the work after the baseline starts, is in [3day_plan.md](3day_plan.md).
