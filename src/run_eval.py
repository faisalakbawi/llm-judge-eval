"""Run a judge over the 220 agent answers (44 tasks x 5 policies). Resumable: results/<judge>.jsonl
is appended per judgment; run again to continue.
usage: python src/run_eval.py <strict|llm|logit> [time budget seconds]   then: python src/run_eval.py report"""
import json, os, sys, time, collections
sys.path.insert(0, os.path.dirname(__file__))

POLICIES = ["rule", "zeroshot", "fewshot", "constrained", "cfewshot"]


def load_cases():
    cases = []
    for pol in POLICIES:
        for l in open(f"data/{pol}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            cases.append({"policy": pol, "id": r["id"], "category": r["category"],
                          "question": r["question"], "gold": r["gold"], "final": r["final"],
                          "label": bool(r["correct"])})
    return cases


def run(name, budget):
    from judges import StrictJudge, LLMJudge, LogitJudge, FewShotJudge
    judge = {"strict": StrictJudge, "llm": LLMJudge, "logit": LogitJudge,
             "llmfs": FewShotJudge}[name]()
    cases = load_cases()
    out = f"results/{name}.jsonl"
    done = {(json.loads(l)["policy"], json.loads(l)["id"]) for l in open(out)} if os.path.exists(out) else set()
    t0 = time.time()
    for c in cases:
        if (c["policy"], c["id"]) in done:
            continue
        if time.time() - t0 > budget:
            print("budget reached; re-run to continue")
            break
        if name == "strict":
            v, detail = judge.verdict(c["question"], c["gold"], c["final"]), ""
        else:
            v, detail = judge.verdict(c["question"], c["gold"], c["final"])
        row = {"policy": c["policy"], "id": c["id"], "category": c["category"], "label": c["label"],
               "verdict": v, "agree": v is not None and v == c["label"], "detail": str(detail)[:300]}
        with open(out, "a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(c["policy"], c["id"], "label", c["label"], "verdict", v, flush=True)


def report():
    from judges import kappa
    summary = {}
    for name in ("strict", "llm", "llmfs", "logit"):
        p = f"results/{name}.jsonl"
        if not os.path.exists(p):
            continue
        rows = [json.loads(l) for l in open(p)]
        judged = [r for r in rows if r["verdict"] is not None]
        n = len(rows)
        labels = [r["label"] for r in judged]
        verdicts = [r["verdict"] for r in judged]
        tp = sum(v and l for v, l in zip(verdicts, labels))
        fp = sum(v and not l for v, l in zip(verdicts, labels))
        fn = sum(not v and l for v, l in zip(verdicts, labels))
        tn = sum((not v) and (not l) for v, l in zip(verdicts, labels))
        cats = collections.defaultdict(list)
        for r in judged:
            cats[r["category"]].append(r["agree"])
        per_pol = collections.defaultdict(list)
        for r in judged:
            per_pol[r["policy"]].append(r["agree"])
        summary[name] = {
            "n": n, "unparseable": n - len(judged),
            "agreement": round(sum(r["agree"] for r in judged) / len(judged), 3) if judged else None,
            "kappa": round(kappa(labels, verdicts), 3) if judged else None,
            "judge_says_correct": sum(verdicts),
            "harness_says_correct": sum(labels),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
            "precision": round(tp / (tp + fp), 3) if tp + fp else None,
            "recall": round(tp / (tp + fn), 3) if tp + fn else None,
            "agreement_by_category": {c: f"{sum(v)}/{len(v)}" for c, v in sorted(cats.items())},
            "agreement_by_policy": {c: f"{sum(v)}/{len(v)}" for c, v in sorted(per_pol.items())},
        }
    json.dump(summary, open("results/summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    report() if sys.argv[1] == "report" else run(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1e9)
