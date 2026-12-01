# tests/

Pipeline and LLM adapter tests, written on Day 1 with the code. The pipeline
tests are owned by Person A; the LLM adapter tests by Person B. They check:

- an Employee never gets an HR chunk;
- HR still reaches HR documents;
- chunk IDs are unique and `start`/`end` match the document text exactly;
- the citation check drops a made-up chunk ID;
- grounded response parsing handles wrapped JSON and rejects malformed citation
  types; and
- empty model replies, API failures and timeouts become abstentions, while
  missing credentials remain explicit configuration errors.

Run them from the repository root with `pytest project/tests`.
