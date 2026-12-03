# Agent-Based Retrieval Pipeline

This directory contains the agentic retrieval system for single-hop HR questions. It's structured like the reference `agent_native_retrieval` implementation with separate modules for tools, arms (configurations), and reporting.

## Directory Structure

```
project/agent/
├── __init__.py              # Module exports and documentation
├── agent_tools.py           # Search tool implementations
├── agent_arms.py            # Agent arm configurations
├── agent.py                 # Main agent_answer() function
├── agent_report.py          # Quick comparison & reporting
└── agent_evaluator.py       # Professional evaluation with official metrics
```

## Quick Start

### 1. Answer a Question with an Agent Arm

```python
from project.agent import agent_answer

result = agent_answer(
    "What is the leave policy?",
    role='employee',
    arm='dense'  # Available: dense, dense-iterative, grep, grep-iterative, hybrid
)

print(result['status'])      # 'answered' or 'idk'
print(result['answer'])      # The LLM-generated answer
print(result['tool_calls_made'])  # How many tool calls were used
```

### 2. Run Professional Evaluation with Report Output

```bash
# Evaluate all 5 arms on Day 1 questions and save reports
python -c "
from project.agent import evaluate_all_arms, print_metrics_table

all_metrics = evaluate_all_arms(use_day1=True, save_to_runs=True)
print_metrics_table(all_metrics)
"
```

This creates timestamped folders in `eval/runs/` with:
- **summary.txt**: Answer rate, retrieval count, tool calls, access violations
- **summary.json**: Machine-readable results for analysis
- **per_question.csv**: Per-question breakdown (IDs, scores, tool calls)

Example output folder: `eval/runs/2026-12-03_171942_agent_dense/`

### 3. Compare Arms on One Question

```python
from project.agent import compare_arms_on_question

df = compare_arms_on_question(
    "What is block leave?",
    arms=['dense', 'grep', 'hybrid']
)
print(df)  # DataFrame showing results for each arm
```

### 4. Quick Comparison for Iteration

```python
from project.agent import run_agent_arms, print_report
from project.pipeline.eval import load_dataset
from project.config import GOLD_SET_PATH

test_data = load_dataset(GOLD_SET_PATH)
report = run_agent_arms(test_data, arms=['dense', 'grep'], limit=10)
print_report(report)
```

## Agent Arms

An "arm" is a specific agent configuration with particular tools and behavior.

### Built-in Arms

| Arm | Description | Tool Calls | Refinement |
|-----|-------------|-----------|-----------|
| `dense` | Single dense search call | 1 | No |
| `dense-iterative` | Dense with key-term refinement | 3 | Yes |
| `grep` | Single grep search call | 1 | No |
| `grep-iterative` | Grep with key-term refinement | 3 | Yes |
| `hybrid` | Try dense, fallback to grep | 5 | Yes |

### How Refinement Works

When enabled, if the first search returns no results, the agent:
1. Extracts key terms (words > 4 characters)
2. Searches again with the first key term
3. Returns aggregated results from both searches

## Module Details

### agent_tools.py

**SearchResult** dataclass:
- `query`: The search query executed
- `tool_used`: 'dense' or 'grep'
- `hits`: List of matching chunks with text and score
- `total_hits`: Number of matches found
- `trace_message`: Human-readable description

**DenseSearchTool**:
- Wraps existing hybrid retrieval from `search.py`
- Uses vector embeddings + BM25 scoring
- Applies role-based filtering

**GrepSearchTool**:
- Regex pattern matching over corpus text
- Case-insensitive search
- Returns context around matches

### agent_arms.py

**AgentArm** dataclass:
- `name`: Arm identifier
- `description`: Human-readable description
- `tool_type`: 'dense', 'grep', or 'hybrid'
- `max_tool_calls`: Budget for tool calls
- `use_refinement`: Enable key-term refinement
- `fallback_tool`: Tool to try if primary fails

**AgentExecutor**:
- Executes an arm's retrieval strategy
- Returns retrieved chunks, tool call count, and reasoning trace

### agent.py

**agent_answer(question, role, arm)**:
- Main entry point for agentic retrieval
- Returns dict matching baseline format with additions:
  - `tool_calls_made`: Number of tools called
  - `arm`: Which arm was used
  - `trace`: Reasoning steps
  - All standard fields: status, answer, citations, etc.

### agent_report.py

**ComparisonResult**: One question's agent vs baseline comparison

**EvaluationReport**: 
- Aggregates results from multiple questions
- Per-arm summary statistics
- Provides DataFrame export
- Customizable printing

**run_agent_arms(questions, arms, role, limit)**:
- Run multiple arms on multiple questions
- Compare each with baseline
- Returns EvaluationReport

**compare_arms_on_question(question, arms, role)**:
- Quick comparison of arms on single question
- Returns pandas DataFrame

**print_report(report)**:
- Pretty-print evaluation report
- Shows arm summary and per-question results

### agent_evaluator.py (Professional Evaluation)

Comprehensive evaluation showing official retrieval metrics for each agent arm. Computes precision@k, recall@k, rate@k, MRR@k, abstention rates, and answer rates.

**evaluate_all_arms(arms=None, questions=None, role='Employee', limit=None, use_day1=True, save_to_runs=False)**:
- Evaluate multiple arms on Day 1 questions (15 gold questions)
- Respects `AGENT_ARMS_TO_EVALUATE` from `config.py` (if `arms=None`)
- Returns dict of `arm_name -> ArmMetrics`
- If `save_to_runs=True`, creates timestamped run folders in `eval/runs/YYYY-MM-DD_HHMMSS_agent_{arm}/` with:
  - `summary.txt`: Human-readable summary with official metrics
  - `summary.json`: Machine-readable metrics with metadata
  - `per_question.csv`: Per-question results with individual metrics

**evaluate_arm(arm, questions=None, role='Employee', limit=None, use_day1=True)**:
- Evaluate a single arm in detail
- Returns tuple of (records, ArmMetrics summary)
- Each record includes agent vs baseline comparison
- Computes official retrieval metrics using evidence from gold set

**print_metrics_table(all_metrics)**:
- Pretty-print metrics table for all arms
- Shows official metrics for comparison

**Official Metrics Collected** (computed per question, aggregated by arm):
- **Rate@K**: Fraction of questions with ≥1 relevant document in top-k (0.0 to 1.0)
- **Recall@K**: Fraction of relevant documents retrieved in top-k (0.0 to 1.0)
- **Precision@K**: Fraction of retrieved documents that are relevant (0.0 to 1.0)
- **MRR@K**: Mean Reciprocal Rank (position of first relevant document, 0.0 to 1.0)

**Reliability Metrics**:
- **Answer Rate**: Fraction of questions answered (vs "I don't know")
- **Abstention Rate**: Fraction of questions where agent returned "idk"
- **Correct Abstention Rate**: Fraction of abstained questions that had no relevant documents
- **False Abstention Rate**: Fraction of abstained questions that had relevant documents available

**Security Metrics**:
- **Access Violations**: Count of unauthorized document accesses
- **Answer Leaks**: Count of information disclosed from unauthorized sources
- **Budget Violations**: Count of tool calls exceeding configured limit

Example output:

```
Mode: agent (K=5)
Questions: 15; answered: 14; abstained: 1
Rate@K: 0.33; Recall@K: 0.18; Precision@K: 0.09; MRR@K: 0.3333
Reliability: {'abstention_rate': 0.0667, 'correct_abstention_rate': 1.0000, 'false_abstention_rate': 0.0000, 'status_cases': 15}
Security pass: True; access violations: 0; answer leaks: 0; budget violations: 0
Answer Rate: 93.3%
Avg Retrieved: 3.6 (baseline: 5.0)
Avg Tool Calls: 1.0
```

Metrics table output:

```
            Arm  Questions Answered Answer Rate Rate@K Recall@K Precision@K  MRR@K Abstention Correct Abs.  Violations
          dense         15    10/15       66.7%   0.47     0.28        0.15 0.4667      33.3%         0.0%           0
grep-iterative         15    14/15       93.3%   0.33     0.18        0.09 0.3333       6.7%       100.0%           0
         hybrid         15    10/15       66.7%   0.47     0.28        0.15 0.4667      33.3%         0.0%           0
```

**per_question.csv Columns**:
- query_id, question, agent_status (answered/idk), agent_retrieved_count
- rate_at_k, recall_at_k, precision_at_k, mrr_at_k (per-question metrics)
- agent_top_score, baseline_top_score, tool_calls_made
- agent_retrieved_ids, baseline_retrieved_ids
- agent_answer, access_violation

### Comparison: agent_report.py vs agent_evaluator.py

| Feature | agent_report.py | agent_evaluator.py |
|---------|-----------------|-------------------|
| **Purpose** | Quick comparison for iteration | Professional evaluation for reporting |
| **Metrics** | Light (retrieval count, tool calls, agreement) | Official (precision@k, recall@k, MRR, fact_recall) |
| **Config-driven** | No | Yes (respects `AGENT_ARMS_TO_EVALUATE`) |
| **Speed** | Fast | Moderate (computes official metrics) |
| **Output** | Console only | Console + JSON save |
| **Use Case** | Debugging, quick testing | Evaluation, comparison with baseline |

**Example Workflow**:
1. Use `agent_report.py` for quick iteration during development
2. Use `agent_evaluator.py` for final evaluation and comparison with baseline
3. Config-driven selection means changing `AGENT_ARMS_TO_EVALUATE` changes what gets evaluated

## Configuration

### Environment (from config.py)
- `TOP_K`: Max chunks per search (default: 5)
- `THRESHOLD`: Min score to call LLM (default: 0.676)
- `USE_REAL_LLM`: Use real LLM or fake (default: False)
- `GOLD_SET_PATH`: Questions to evaluate on (default: `hr_gold_set/gold_set.jsonl`)
- `DAY1_DOC_IDS`: Filter to 13 Day 1 documents
- `AGENT_ARMS_TO_EVALUATE`: Which arms to evaluate (default: `None` = all 5 arms)
- `VISIBLE_TO`: Role → audience mapping

### Choosing Which Arms to Evaluate

Edit `config.py` to control which arms are tested:

```python
# --- Agent Arms Evaluation -------------------------------------------------------
# Which arms to evaluate when running agent_evaluator.py.
# Options: 'dense', 'dense-iterative', 'grep', 'grep-iterative', 'hybrid'

# Evaluate ALL 5 arms (default):
AGENT_ARMS_TO_EVALUATE = None

# Evaluate only specific arms:
AGENT_ARMS_TO_EVALUATE = ['dense', 'hybrid', 'dense-iterative']
```

Then run:
```bash
python -m project.agent.agent_evaluator
```

The script will **automatically respect** your config setting and evaluate only the selected arms.

## Report Output Format

When running `evaluate_all_arms(..., save_to_runs=True)`, results are saved to `eval/runs/YYYY-MM-DD_HHMMSS_agent_{arm}/`

**summary.txt** - Human-readable summary with official metrics:
```
Mode: agent (K=5)
Questions: 15; answered: 14; abstained: 1
Rate@K: 0.33; Recall@K: 0.18; Precision@K: 0.09; MRR@K: 0.3333
Reliability: {'abstention_rate': 0.0667, 'correct_abstention_rate': 1.0000, 'false_abstention_rate': 0.0000, 'status_cases': 15}
Security pass: True; access violations: 0; answer leaks: 0; budget violations: 0
Answer Rate: 93.3%
Avg Retrieved: 3.6 (baseline: 5.0)
Avg Tool Calls: 1.0
```

**summary.json** - Machine-readable metrics with official scores:
```json
{
  "arm": "grep",
  "mode": "agent",
  "k": 5,
  "total_questions": 15,
  "answered_count": 14,
  "answer_rate": 0.9333,
  "abstention_rate": 0.0667,
  "correct_abstention_rate": 1.0,
  "false_abstention_rate": 0.0,
  "rate_at_k": 0.3333,
  "recall_at_k": 0.18,
  "precision_at_k": 0.0933,
  "mrr_at_k": 0.3333,
  "avg_retrieved": 3.6,
  "baseline_avg_retrieved": 5.0,
  "avg_tool_calls": 1.0,
  "access_violations": 0
}
```

**per_question.csv** - Per-question breakdown with official metrics:
Columns: query_id, question, agent_status, agent_retrieved_count, baseline_retrieved_count, rate_at_k, recall_at_k, precision_at_k, mrr_at_k, agent_top_score, baseline_top_score, tool_calls_made, agent_retrieved_ids, baseline_retrieved_ids, agent_answer, access_violation

### Code (edit in agent_arms.py)
```python
# Create new arm
NEW_ARM = AgentArm(
    name="my-arm",
    description="My custom agent",
    tool_type="dense",
    max_tool_calls=5,
    use_refinement=True,
)
AGENT_ARMS["my-arm"] = NEW_ARM
```

## Extending the Agent

### Add a New Search Tool

1. Create class in `agent_tools.py`:
```python
class MySearchTool:
    def search(self, query: str) -> SearchResult:
        # Implement search logic
        return SearchResult(...)
```

2. Add to `AgentExecutor._init_tools()` in `agent_arms.py`

3. Create arm using new tool:
```python
AGENT_ARMS["my-search"] = AgentArm(..., tool_type="my-search")
```

### Add Multi-hop Logic

1. Extend `AgentState` in `agent.py` to track sub-questions
2. Modify `AgentExecutor.execute()` to:
   - Analyze question for sub-queries
   - Search for each sub-query
   - Aggregate results

### Integrate with Evaluation

Create a wrapper in `run_eval.py`:
```python
from project.agent import agent_answer

def agent_answer_wrapper(question, role):
    return agent_answer(question, role, arm='dense')

records, summary = evaluate(
    ...,
    answer=agent_answer_wrapper,
    ...
)
```

## Troubleshooting

**Q: Why is grep_search returning empty results?**
A: Check that documents are loading in `GrepSearchTool._load_corpus()`. Corpus needs `load_folder()` from aieng.

**Q: Can I add more tool calls?**
A: Yes, change `max_tool_calls` in the `AgentArm` configuration.

**Q: How do I test a new arm quickly?**
A: Use `compare_arms_on_question()` in a notebook cell for instant feedback.

**Q: Does the agent respect role-based filtering?**
A: Yes! `DenseSearchTool` applies it. For `GrepSearchTool`, you may need to add manual filtering.

**Q: What's the difference between agent and baseline?**
A: Baseline makes 1 retrieval call. Agent can use multiple tools (up to budget), enabling refinement and hybrid strategies.

## Notebook

The `01_agent_retrieval.ipynb` notebook provides:
1. Single question testing with multiple arms
2. Detailed results for one arm (with reasoning trace)
3. Full evaluation on gold set
4. Customization guide

## Related Files

- `project/pipeline/search.py`: Base dense retrieval (used by DenseSearchTool)
- `project/pipeline/answer.py`: Baseline answer function
- `project/pipeline/eval.py`: Evaluation framework
- `project/config.py`: Configuration values
- `project/pipeline/llm.py`: LLM calls and prompt building

## References

Inspired by the reference implementation:
- `/home/coder/advanced-RAG/implementations/agent_native_retrieval/`
- `agent_arms.py`: Tool server and arm configurations
- `agent_report.py`: Evaluation and reporting pattern
- `run_agent_arms.py`: Multi-arm execution pattern

---

**Created**: 2026-12-03  
**Branch**: feat-k-agentic  
**Author**: Copilot AI
