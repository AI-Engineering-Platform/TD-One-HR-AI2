```
flowchart TD
    subgraph S1["① Documents + Metadata"]
        A1["Raw docs"] --> A2["Chunking"] --> A3["Metadata tagging"]
    end

    subgraph S2["② Indexes"]
        B1["Keyword index"]
        B2["Semantic embeddings"]
        B3["Vector index (later)"]
    end

    subgraph S3["③ Access Chokepoint"]
        C1["Permission check\nEVERY retrieval path must call this"]
    end

    subgraph S4["④ Hybrid Retrieval"]
        D1["Lexical search"] --> D4["Rank fusion"]
        D2["Semantic search"] --> D4
        D3["Sparse retrieval (optional)"] --> D4
        D4 --> D5["Reranking (optional)"]
    end

    subgraph S5["⑤ Evaluation Harness - build this now"]
        E1["Gold Q&A set"] --> E2["Scoring"] --> E3["Hit rate / recall / leak count"]
    end

    subgraph S6["⑥ Agent Loop"]
        F1["Model"] <--> F2["Tool calls: retrieval / lookup"]
        F3["Identity context + call budget + forced final answer"]
    end

    subgraph S7["⑦ Grounding + Optional Levers"]
        G1["Citation check"] --> G2["Structured answer"]
        G3["Try sparse retrieval / reranking / vector index here,\nmeasured against ⑤"]
    end

    subgraph S8["⑧ Multi-hop? Check First"]
        H1["Readiness check"] --> H2{"Headroom found?"}
        H2 -->|"No"| H3["Stop here"]
        H2 -->|"Yes"| H4{"Loop already solves it?"}
        H4 -->|"Yes"| H3
        H4 -->|"No"| H5["Only now consider a multi-hop technique"]
    end

    subgraph S9["⑨ Clarifying Questions"]
        I1["Needs-clarification status"] --> I2["Resumable conversation"]
    end

    subgraph S10["⑩ UI / CLI - thin client only"]
        J1["No new retrieval or access logic"]
    end

    S1 --> S2 --> S3 --> S4 --> S5 --> S6 --> S7 --> S8 --> S9 --> S10

```
