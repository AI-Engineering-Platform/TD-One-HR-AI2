# The Bank HR Corpus

The HR documents the pipeline indexes and the gold set (`hr_gold_set/`) points into. All of it is synthetic: a fictional bank, fictional people, no real records.

| | |
|---|---|
| Folder | `hr_documents_CC_BY_SA_4.0/`: 263 Markdown documents, 13 CSV tables (including `policy_register.csv`, which lists each document's audience and status), `profile.yaml` and the licence |
| Source | [rouzbeh-afrasiabi/the_bank_hr_corpus](https://github.com/rouzbeh-afrasiabi/the_bank_hr_corpus), commit `249e422`, extracted from `The_Bank_HR_Corpus_CC_BY_SA_4.0.zip` unchanged |
| Licence | CC BY-SA 4.0, The Bank HR Corpus © 2026 by Rouzbeh Afrasiabi (see `hr_documents_CC_BY_SA_4.0/License_CC_BY_SA_4.0.txt`) |

`project/config.py` reads this folder by default. To use another copy, set `HR_CORPUS_DIR` to its `hr_documents_CC_BY_SA_4.0` folder.

## Don't edit these files

The gold set marks every answer by character offsets in these files, and each eval run records a sha256 of the corpus. Changing one byte can move the offsets and fails the corpus check.

The bytes are protected in two places, so keep both:

- `.gitattributes` marks the folder `-text`. Most files use Windows line endings (CRLF), and without this setting git could convert them on a teammate's machine.
- `.pre-commit-config.yaml` excludes the folder, so the whitespace and line-ending hooks (and pre-commit.ci's automatic fixes on pull requests) leave it alone.

To take a new release of the corpus, replace the whole folder in its own pull request, rebuild the gold set with `hr_gold_set/build_gold_set.py`, and rerun the eval before merging.
