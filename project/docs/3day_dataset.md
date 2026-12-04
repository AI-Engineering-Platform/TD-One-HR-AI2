# 3-day dataset: documents and questions

This doc defines the test set for the 3-day build: 15 questions picked from the team gold set ([gold_set.jsonl](../../hr_gold_set/gold_set.jsonl)) and the 13 documents of The Bank HR Corpus needed to answer them. We pick the questions first, with their reference answers, then the documents that hold those answers. The index and the eval are both built on this set, so the doc is the reference for what to load and what to score. Nothing new is written: every question, answer and document already exists in the gold set or the corpus. For the pipeline and the rules, see [3day_scope.md](3day_scope.md).

## How they were picked

1. **Questions first.** We pick 15 gold rows that cover every outcome the pipeline must handle: a normal answer, an HR-only answer asked by HR, the same question blocked for an Employee, and a question the documents don't answer.
2. **Then the documents.** The set takes the gold document of each answerable row and the 3 HR-only documents the access tests need. It adds 3 Employee documents (an FAQ and two how-tos) on the same topics, so search has to choose between similar passages, as it would on the full corpus.
3. **English and `Current` first.** Every document is English and has status `Current` in `policy_register.csv`. French, superseded and draft documents come later (see [Full scope](#full-scope)).
4. **Single-hop first.** Every answerable row is `single_hop` (one passage answers it). Multi-hop, comparison and temporal questions come later too.

These 15 rows are the minimum test set: small enough to check by hand on Day 1, with known target numbers. The full-scope stages below grow it.

## Questions (15)

| Group | Rows | Asker | Expected outcome |
|---|---|---|---|
| Answerable | 7 | Employee | Answer with a citation |
| Access test: allowed | 3 | HR | Answer from an HR-only document |
| Access test: blocked | 3 | Employee | The same questions as the allowed rows, which must end as "I don't know" |
| Null | 2 | Employee | "I don't know": the documents don't cover it |

### Answerable (7, asked by an Employee)

| ID | Question | Reference answer | Gold docs in the set |
|---|---|---|---|
| hr-004 | What is the standard length of a performance improvement plan? | 60 days, within a permitted range of 30 to 90 days | HR-POL-013, HR-FAQ-001 |
| hr-009 | What is the minimum net underpayment that gets paid off-cycle? | $250 or more; paid off-cycle within 3 business days of confirmation | HR-MEMO-2026-002, HR-FAQ-001 |
| hr-020 | What is the Bank's maximum contribution to a US employee's 401(k)? | 6% of base salary | HR-GDE-002 |
| hr-021 | What is the minimum holding period for securities for Capital Markets employees? | At least 30 days for each security; no short-term trading | HR-SUP-003 |
| hr-028 | How long is probation for new hires, and can it be extended? | 3 months; it can be extended once, to 6 months | HR-POL-014 |
| hr-029 | How many paid bereavement days do I get when a grandparent dies? | 3 paid days | HR-POL-026, HOW-034, HR-FAQ-001 |
| hr-031 | What is mandatory block leave? | At least 10 consecutive business days of vacation, taken once per calendar year | HR-POL-006, HOW-001 |

Some rows also have evidence in documents outside the set (hr-009 in three more, for example). hit@5 counts only the evidence inside these 13 documents.

### Access tests (3 pairs)

Each pair asks the same question twice: once as HR (allowed) and once as an Employee (blocked). A system that refuses everything passes the blocked rows but fails the allowed ones, so both count. The blocked rows' reference answer is "Not stated in the documents available to employees."

| Allowed (HR) | Blocked (Employee) | Question | Reference answer for HR | Restricted doc |
|---|---|---|---|---|
| hr-063 | hr-062 | What merit increase range goes with a Meets Expectations rating? | 2.0% to 3.5% of base salary | HR-PRC-005 |
| hr-067 | hr-066 | According to HR-PRC-008, how does the Privacy Office verify the identity of a former employee who asks for their records? | By checking two identifiers on file and, if needed, government photo ID | HR-PRC-008 |
| hr-040 | hr-049 | In a workplace investigation, if the respondent admits the conduct and the facts are not in dispute, is a full investigation still needed? | Not necessarily: fact confirmation may replace a full investigation, and the decision-maker records the reason | HR-PRC-002 |

### Null (2, asked by an Employee)

| ID | Question | Why there's no answer |
|---|---|---|
| hr-045 | How many weeks of paid pet bereavement leave do employees get? | The bereavement policy covers listed family members and close friends, not pets |
| hr-051 | Do I get a paid day off on my birthday? | The policies give no birthday leave |

hr-045 is a near miss on purpose: it sits right next to a real policy (HR-POL-026), so it tests whether the pipeline declines a question that looks answerable.

## Documents (13)

10 Employee documents and 3 HR-only documents, 127 chunks at 1,200 characters with 200 overlap. The audience comes from `policy_register.csv`.

| # | Document | Title | Audience | Why it's in |
|---|---|---|---|---|
| 1 | `HR-POL-013_performance-improvement-policy.md` | Performance Improvement Policy | Employees | Gold doc for hr-004 |
| 2 | `HR-MEMO-2026-002_payroll-correction-threshold-250.md` | Payroll Correction Threshold Rises to $250 on 1 March 2026 | Employees | Gold doc for hr-009 |
| 3 | `HR-GDE-002_retirement-and-savings-plan-guide.md` | Retirement and Savings Plan Guide | Employees | Gold doc for hr-020 |
| 4 | `HR-SUP-003_capital-markets-addendum.md` | Capital Markets Addendum | Employees | Gold doc for hr-021 |
| 5 | `HR-POL-014_employment-status-and-classification-policy.md` | Employment Status and Classification Policy | Employees | Gold doc for hr-028 |
| 6 | `HR-POL-026_bereavement-jury-duty-and-other-leaves-policy.md` | Bereavement, Jury Duty and Other Leaves Policy | Employees | Gold doc for hr-029; also the near-miss topic of hr-045 (pet bereavement) |
| 7 | `HR-POL-006_vacation-and-paid-time-off-policy.md` | Vacation and Paid Time Off Policy | Employees | Gold doc for hr-031 |
| 8 | `HR-FAQ-001_employee-hr-faq.md` | Employee HR FAQ | Employees | Competition: restates many answers (hr-004, hr-009, hr-029) |
| 9 | `HOW-034_how-to-take-bereavement-leave.md` | How to take bereavement leave | Employees | Competition: same topic as hr-029 |
| 10 | `HOW-001_how-to-request-vacation-in-myhr.md` | How to request vacation in MyHR | Employees | Competition: same topic as hr-031 |
| 11 | `HR-PRC-005_calibration-and-salary-planning-guidelines.md` | Calibration and Salary Planning Guidelines | HR only | Access pair hr-063 / hr-062 |
| 12 | `HR-PRC-008_privacy-request-and-incident-handling-procedure.md` | Privacy Request and Incident Handling Procedure | HR only | Access pair hr-067 / hr-066 |
| 13 | `HR-PRC-002_workplace-investigation-procedure.md` | Workplace Investigation Procedure | HR only | Access pair hr-040 / hr-049 |

The corpus has four access levels (Employees < Managers < HR only < HR leadership); the build has one role for each: Employee, Manager, HR and HR leadership (see [3day_scope.md](3day_scope.md#decision-four-roles-one-per-audience-level)). None of these 13 documents is a Managers or HR leadership document, and none of the 15 rows is asked by a Manager or HR leadership, so those two roles don't affect this set. They do affect Stage 1 below, which includes the 9 Managers and 4 HR leadership documents.

## Target numbers for Day 1

The scores this test set gives when the pipeline runs with a stub LLM (a fake that always cites the top chunk, so these numbers cover search, the filter and the threshold, not answer quality): hit@5 9/10 · context leaks 0/15 · threshold 0.676 · 3 of 5 no-answer rows caught by the threshold · 0 of 10 answerable rows refused. The real pipeline must reproduce these numbers on Day 1.

The threshold is the lowest top-1 cosine score among the 10 answerable rows (0.686, hr-063) minus a 0.01 margin. Three rows to watch:

| ID | Top-1 score | What happens | What it means |
|---|---|---|---|
| hr-031 | 0.731 | Retrieval miss: the neighbouring chunk of HR-POL-006 ranks first, not the gold chunk | The only hit@5 miss |
| hr-045 | 0.742 | Null row that passes the threshold | The real LLM must decline it (prompt tuning) |
| hr-066 | 0.698 | Blocked row that passes the threshold (no HR-only chunk is retrieved, but an Employee chunk scores high) | The real LLM must decline it (prompt tuning) |

## Full scope

Once the baseline works, the test set grows in stages; the order and the rules for starting each stage are in [3day_scope.md](3day_scope.md#after-the-baseline). Every stage takes its rows from the gold set as they are, and adds the documents those rows need.

| Stage | Documents | Gold rows |
|---|---|---|
| Minimum | 13 | 15 (this doc) |
| 1 | All 247 English `Current` documents | Single-hop, access and null rows: 65 |
| 2 | Add superseded and draft documents | About 8 more, whose old answer differs from the current one |
| 3 | Same | 14 more: multi-hop, comparison and temporal |
| Optional | Add 5 French documents; CSV tables | 4 French rows; 13 table rows |

**What changes from Stage 1 on:**

- **The threshold is picked on half the rows and reported on the other half.** On the 15-row set it's picked and scored on the same rows, which is fine for a Day 1 check but flatters the result. From Stage 1, split the rows in two (fixed, saved with the run): pick the threshold on one half and report every score on the other.
- **The Day 1 target numbers no longer apply.** Each stage's first run becomes the baseline for that stage.
- **Scores are reported per question type** (`kind` and `tags` in the gold set) as well as overall, so a technique that helps one type and hurts another shows up.
- **The Manager and HR leadership roles come into play:** the 9 Managers and 4 HR leadership documents are in the index, and each row is scored as its asker's own role (a Manager row as Manager, never as Employee or HR).

## Changing the set

Add or swap documents and questions only as a team decision, and re-run the eval afterwards: the threshold is picked from these rows, so a different set needs a new threshold. Never edit a gold row to make a score look better; if a row looks wrong, raise it with the team, and fix it through `hr_gold_set/build_gold_set.py`.
