"""Three judges for the 220 agent answers from finance-tool-agent-eval.

- StrictJudge: no LLM. Normalized exact match: numbers must be exactly equal (no tolerance),
  text answers must equal the gold string after lowercasing and stripping punctuation/articles.
  Deliberately dumber than the original harness grader (0.5% tolerance, substring match), so it
  shows what a strict grader disagrees with.
- LLMJudge: prompts Qwen2.5-0.5B-Instruct with a rubric and parses CORRECT/INCORRECT from the reply.
- LogitJudge: same prompt, but forces the first generated token to be "CORRECT" or "INCORRECT"
  (constrained decoding, one forward pass per judgment) and records the logit margin as confidence.

The harness labels (the `correct` field in the data) come from the original project's deterministic
grader: numeric answers within 0.5%, text answers contain the gold string and are <= 120 chars.
"""
import re

ARTICLES = re.compile(r"\b(a|an|the)\b")
PUNCT = re.compile(r"[^\w\s.\-]")
NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def norm_text(s):
    s = PUNCT.sub(" ", str(s).lower())
    return " ".join(ARTICLES.sub(" ", s).split())


def last_number(s):
    ns = [float(x.replace(",", "")) for x in NUM.findall(str(s).replace(",", "")) if x not in ("-", "", ".")]
    return ns[-1] if ns else None


class StrictJudge:
    name = "strict"

    def verdict(self, question, gold, final):
        """True = correct, False = incorrect."""
        if final is None:
            return False
        if isinstance(gold, (int, float)):
            n = last_number(final)
            return n is not None and n == float(gold)
        return norm_text(final) == norm_text(gold) or norm_text(final).endswith(norm_text(gold))


RUBRIC_SYS = ("You are grading answers to finance and date questions. You see the question, the reference "
              "answer, and a candidate answer. Reply with exactly one word: correct if the candidate gives "
              "the right value or fact (small wording differences and units are fine, rounding to the same "
              "number is fine), otherwise incorrect. Judge only the candidate answer, not how it was produced.")

RUBRIC_USER = "Question: {q}\nReference answer: {g}\nCandidate answer: {a}\n\nVerdict (one word, correct or incorrect):"

VERDICT_RE = re.compile(r"\b(CORRECT|INCORRECT)\b", re.I)


FEWSHOT_JUDGE = [
    ("What is 10% of 50?", 5, "5", "correct"),
    ("How many days from 2024-01-01 to 2024-01-10?", 9, "10 days", "incorrect"),
]

YESNO_SYS = ("You are grading answers to finance and date questions. You see the question, the reference "
             "answer, and a candidate answer. Reply with exactly one word: yes if the candidate gives the "
             "right value or fact, otherwise no.")
YESNO_RE = re.compile(r"\b(yes|no)\b", re.I)


class LLMJudge:
    name = "llm"
    yesno = False

    def __init__(self, model="Qwen/Qwen2.5-0.5B-Instruct", max_new_tokens=16, few_shot=False):
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        torch.set_num_threads(2)
        self.torch, self.mnt, self.few_shot = torch, max_new_tokens, few_shot
        self.tok = AutoTokenizer.from_pretrained(model)
        self.m = AutoModelForCausalLM.from_pretrained(model, dtype=torch.bfloat16).eval()

    def prompt(self, question, gold, final):
        ans = "(no answer)" if final is None else str(final)
        if self.yesno:
            return [{"role": "system", "content": YESNO_SYS},
                    {"role": "user", "content": RUBRIC_USER.format(q=question, g=gold, a=ans)}]
        msgs = [{"role": "system", "content": RUBRIC_SYS}]
        if self.few_shot:
            for q, g, a, v in FEWSHOT_JUDGE:
                msgs += [{"role": "user", "content": RUBRIC_USER.format(q=q, g=g, a=a)},
                         {"role": "assistant", "content": v}]
        msgs.append({"role": "user", "content": RUBRIC_USER.format(q=question, g=gold, a=ans)})
        return msgs

    def _parse(self, raw):
        if self.yesno:
            m = YESNO_RE.search(raw)
            return (m.group(1).lower() == "yes") if m else None
        m = VERDICT_RE.search(raw)
        return (m.group(1).upper() == "CORRECT") if m else None

    def verdict(self, question, gold, final):
        """Returns (verdict bool|None, raw reply). None = unparseable."""
        ids = self.tok.apply_chat_template(self.prompt(question, gold, final),
                                           add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with self.torch.no_grad():
            o = self.m.generate(**ids, max_new_tokens=self.mnt, do_sample=False)
        raw = self.tok.decode(o[0][ids["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        return self._parse(raw), raw


class YesNoJudge(LLMJudge):
    name = "yesno"
    yesno = True


class FewShotJudge(LLMJudge):
    name = "llmfs"

    def __init__(self, **kw):
        super().__init__(few_shot=True, **kw)


class LogitJudge(LLMJudge):
    """Constrained binary judge: the first token is forced to be CORRECT or INCORRECT.
    One forward pass; the logit gap is a confidence score."""
    name = "logit"

    def __init__(self, model="Qwen/Qwen2.5-0.5B-Instruct", **kw):
        super().__init__(model)
        vt = [self.tok.decode([i]) for i in range(len(self.tok))]
        # " correct" and " incorrect" are single BPE tokens; the uppercase variants are not.
        self.pos = [i for i, t in enumerate(vt) if t == " correct"]
        self.neg = [i for i, t in enumerate(vt) if t == " incorrect"]
        assert self.pos and self.neg, "verdict tokens not found in vocab"

    def verdict(self, question, gold, final):
        ids = self.tok.apply_chat_template(self.prompt(question, gold, final),
                                           add_generation_prompt=True, return_tensors="pt", return_dict=True)
        with self.torch.no_grad():
            o = self.m(**ids)
        logits = o.logits[0, -1]
        lp = float(logits[self.pos].max())
        ln = float(logits[self.neg].max())
        return lp > ln, round(lp - ln, 3)  # (verdict, margin): margin > 0 = confident CORRECT


def kappa(labels_a, labels_b):
    """Cohen's kappa between two boolean label lists."""
    n = len(labels_a)
    po = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    pa = sum(labels_a) / n
    pb = sum(labels_b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0
