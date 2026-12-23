import collections
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "single_model"))
import code_mix as CM  # noqa: E402

from sdg.loanwords import LoanwordLexicon  # noqa: E402


def test_level_is_a_pure_function_of_slot_and_register():
    assert CM.level_for("a-001-01", "casual") == CM.level_for("a-001-01", "casual")
    assert {CM.level_for(f"s-{i}", "casual") for i in range(300)} == set(CM.LEVELS)


def test_shares_follow_the_register_table_within_two_points():
    for reg, shares in CM.SHARES.items():
        c = collections.Counter(CM.level_for(f"slot-{i:05d}", reg) for i in range(20000))
        for level, want in shares.items():
            assert abs(c[level] / 20000 - want) < 0.02, (reg, level, c[level] / 20000)


def test_shares_sum_to_one_and_casual_mixes_more_than_formal():
    for shares in CM.SHARES.values():
        assert abs(sum(shares.values()) - 1) < 1e-9
    assert CM.SHARES["casual"][CM.ENGLISH_HEAVY] > CM.SHARES["formal"][CM.ENGLISH_HEAVY]
    assert CM.SHARES["casual"][CM.HINDI_FIRST] < CM.SHARES["formal"][CM.HINDI_FIRST]


def test_prompt_gets_only_the_level_name_no_rule():
    assert {CM.label_for(level) for level in CM.LEVELS} == {"Hindi first", "Hinglish", "English heavy"}
    assert all(len(CM.label_for(level).split()) <= 2 for level in CM.LEVELS)


def test_english_share_counts_lexicon_words_and_loan_marks_and_ignores_tags():
    lx = LoanwordLexicon.from_directory(Path(__file__).resolve().parents[1] / "data" / "resources")
    assert CM.english_share("", lx) == 0.0
    assert CM.english_share("मैं कल आऊँगा", lx) == 0.0
    assert CM.english_share("बैंक में अकाउंट खुलवाना है", lx) == 2 / 5
    assert CM.english_share("<sigh> डॉक्टर से मिलना है", lx) == 1 / 4

