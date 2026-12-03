"""Unit tests for the judges: no model needed."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from judges import StrictJudge, kappa, norm_text, last_number, VERDICT_RE

J = StrictJudge()


def test_strict_numeric_exact():
    assert J.verdict("q", 351, "351")
    assert J.verdict("q", 351, "The answer is 351 USD")
    assert not J.verdict("q", 351, "351.5")            # strict: no 0.5% tolerance
    assert not J.verdict("q", 351.0, "350")
    assert not J.verdict("q", 351, None)               # no answer


def test_strict_numeric_formatting():
    assert J.verdict("q", 1157.625, "1157.625")
    assert J.verdict("q", 46, "46 days")               # last number wins
    assert J.verdict("q", 46, "about 45 or 46")        # last number is 46 (a known weakness of last-number matching)


def test_strict_text():
    assert J.verdict("q", "Zimbabwe", "zimbabwe")
    assert J.verdict("q", "19 May 1973", "19 May 1973")
    assert not J.verdict("q", "19 May 1973", "1973")           # partial date
    assert not J.verdict("q", "Zimbabwe", "The Zimbabwe dollar")  # extra words -> not equal, no endswith
    assert J.verdict("q", "Zimbabwe", "the zimbabwe")          # articles ignored


def test_norm_and_number_helpers():
    assert norm_text("The Answer, 1973!") == "answer 1973"
    assert last_number("1,000 at 5% for 3 years") == 3.0
    assert last_number("no numbers") is None


def test_verdict_regex():
    assert VERDICT_RE.search("CORRECT").group(1) == "CORRECT"
    assert VERDICT_RE.search("incorrect, because the value is wrong").group(1).upper() == "INCORRECT"
    assert VERDICT_RE.search("I cannot tell") is None


def test_kappa():
    assert kappa([True] * 10, [True] * 10) == 1.0
    assert abs(kappa([True, True, False, False], [True, False, True, False]) - 0.0) < 1e-9
    k = kappa([True] * 8 + [False] * 2, [True] * 7 + [False] * 3)
    assert -1 < k < 1
