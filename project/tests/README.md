# tests/

Tests for the pipeline, written on Day 1 with the code. Owned by Person A. They check:

- an Employee never gets an HR chunk;
- HR still reaches HR documents;
- chunk IDs are unique and `start`/`end` match the document text exactly;
- the citation check drops a made-up chunk ID.

Run them from the repository root with `pytest project/tests`.
