# llm-judge-eval

Can a **small local LLM (Qwen2.5-0.5B-Instruct, CPU)** judge another model's answers? This repo takes the 220 answers produced by [finance-tool-agent-eval](https://github.com/faisalakbawi/finance-tool-agent-eval) (44 tasks x 5 agent policies, with deterministic grader labels) and compares four judges against those labels.

Built with AI assistance. Everything ran on a 2-core, 2 GB CPU machine with free tools only (no paid APIs).

## Result in one paragraph

A 0.5B judge is conservative to the point of uselessness unless you show it examples. Zero-shot it agrees with the deterministic grader on 81% of the 220 answers, but that number is flattered by the data being mostly wrong answers: it calls only 12 of 52 genuinely-correct answers correct (recall 0.21), and Cohen's kappa is 0.28. Two worked examples in the prompt lift kappa to 0.68 with zero false positives, but it still misses 22 of 52 correct answers - including pairs where the candidate and reference are the *same number* ("116.46" vs 116.46). A one-forward-pass binary judge (pick the higher logit of " correct" vs " incorrect") has kappa 0.03: it says "incorrect" to 219 of 220 answers. Meanwhile a strict exact-match judge with no LLM at all agrees with the grader 99.5% of the time, because the grader's tolerant rules (0.5% numeric tolerance, substring match) almost never get exercised on this data.

| Judge | Agreement with grader | Cohen's kappa | Judge says "correct" | Grader says "correct" | Precision | Recall |
|---|---|---|---|---|---|---|
| Strict exact match (no LLM) | 0.995 | 0.987 | 51 | 52 | 1.00 | 0.98 |
| 0.5B LLM, zero-shot | 0.809 | 0.28 | 12 | 52 | 0.92 | 0.21 |
| 0.5B LLM, few-shot (2 examples) | 0.900 | 0.68 | 30 | 52 | 1.00 | 0.58 |
| 0.5B LLM, logit-forced binary | 0.768 | 0.03 | 1 | 52 | 1.00 | 0.02 |

220 judgments per judge. Raw rows: `results/*.jsonl`. Summary: `results/summary.json`.

## The judges

- **Strict** (`src/judges.py`): normalized exact match - numbers must be exactly equal, text must equal the gold after lowercasing and removing punctuation/articles. No LLM.
- **LLM zero-shot / few-shot**: the model sees a rubric, the question, the reference answer and the candidate answer, and replies `correct` or `incorrect`. Few-shot adds two hand-written worked examples (not from the eval set).
- **Logit-forced binary**: same prompt, one forward pass, compare the logits of the tokens ` correct` and ` incorrect`. The logit gap doubles as a confidence score.

Agreement by policy (where the label mix differs) shows the base-rate trap: all judges "agree" most on the policies whose answers are almost all wrong (`constrained`: 44/44 for every judge), and least on the policies with the most correct answers (`fewshot`: as low as 26/44).

## Failure analysis (from the rows)

- **The logit judge is just biased**: median logit margin is -8.1 toward "incorrect"; only 1 of 220 cases preferred "correct". Forcing a binary token does not create discrimination.
- **The zero-shot judge nearly always says incorrect** (12/220 correct verdicts), but its agreement looks okay (81%) because 76% of the labels are "wrong answer". Accuracy without kappa hides this.
- **The few-shot judge's misses are strange**: it calls exact numeric matches incorrect ("42.0" vs 42, "116.46" vs 116.46). Its 30 correct verdicts are all right (precision 1.0); the problem is recall, not hallucinated approvals.
- **The strict judge's single disagreement** is a last-number-matching artifact: the candidate repeats "510.55" and then keeps rambling, so the *last* number in the string is a truncated fragment, not the answer.
- **The one false positive across all LLM judges**: zero-shot marked "6 days from 2026-12-03 to the date 45 days later, minus 5 da..." correct against gold 40.
- During development the model also ignored a yes/no wording entirely (it kept answering "correct"/"incorrect"), which is why the rubric uses those words.

## Limits

- The labels come from the original project's deterministic grader (0.5% numeric tolerance; text = contains gold, <= 120 chars), not from human review. All "agreement" is agreement with that grader.
- 220 judgments, one small model, greedy decoding, one run. No confidence intervals.
- The two few-shot examples were hand-picked; different examples may give different recall.
- Judges are reference-based (they see the gold). A reference-free judge is a different, harder task.
- Kappa readings ("fair", "substantial") follow the usual rough rule of thumb.

## Run it

```bash
pip install -r requirements.txt
python src/run_eval.py strict              # no model needed
python src/run_eval.py llm 300             # LLM; resumable, budget in seconds, re-run until 220 rows
python src/run_eval.py llmfs 300
python src/run_eval.py logit 300
python src/run_eval.py report
python -m pytest tests
```

`data/` is copied from finance-tool-agent-eval: the 44 tasks and the five policy result files (220 answers with grader labels).

## Licences and sources

Code: MIT. Model: Qwen/Qwen2.5-0.5B-Instruct (Apache-2.0), downloaded from Hugging Face. Task data derives from the linked project (MIT); its passages are English Wikipedia text (CC BY-SA 4.0).
