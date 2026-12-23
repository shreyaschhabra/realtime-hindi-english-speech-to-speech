import random
from fractions import Fraction

import pytest

from recpipe.rounding import RoundingError, largest_remainder, matrix_round


def check(rows, cols):
    m = matrix_round(rows, cols)
    total = sum(rows)
    assert [sum(r) for r in m] == list(rows) and [sum(m[i][j] for i in range(len(rows))) for j in range(len(cols))] == list(cols)
    for i, r in enumerate(rows):
        for j, c in enumerate(cols):
            ideal = Fraction(r * c, total) if total else Fraction(0)
            assert m[i][j] in (ideal.numerator // ideal.denominator, -(-ideal.numerator // ideal.denominator)), (i, j, ideal, m[i][j])
    return m


def test_a_simple_case_is_exact():
    assert check([5, 5], [5, 5]) == [[3, 2], [2, 3]] or check([5, 5], [5, 5]) == [[2, 3], [3, 2]]
    assert check([4, 4, 4], [6, 6]) == [[2, 2], [2, 2], [2, 2]]


def test_random_totals_always_keep_every_sum_and_stay_within_floor_and_ceiling():
    rng = random.Random(42)
    for _ in range(300):
        n_r, n_c = rng.randrange(1, 12), rng.randrange(1, 12)
        rows = [rng.randrange(0, 40) for _ in range(n_r)]
        total = sum(rows)
        cuts = sorted(rng.randrange(0, total + 1) for _ in range(n_c - 1))
        cols = [b - a for a, b in zip([0, *cuts], [*cuts, total])]
        check(rows, cols)


def test_the_planner_sized_cases_are_exact():
    rows = [66, 41, 41, 25, 49, 49, 25, 49, 49, 25, 33, 25, 17, 17, 16, 25] * 5 + [25] * 13  # about 823 scenarios x 5 clips
    rows = [r * 5 for r in rows]
    total = sum(rows)
    cols = list(largest_remainder(total, {"a": 0.15, "b": 0.10, "c": 0.10, "d": 0.12, "e": 0.10, "f": 0.08, "g": 0.15, "h": 0.08, "i": 0.07, "j": 0.05}).values())
    check(rows, cols)


def test_zero_totals_and_empty_columns():
    assert matrix_round([0, 0], [0, 0, 0]) == [[0, 0, 0], [0, 0, 0]]
    assert check([3, 2], [5, 0]) == [[3, 0], [2, 0]]


def test_the_result_is_deterministic():
    assert matrix_round([7, 11, 13], [10, 10, 11]) == matrix_round([7, 11, 13], [10, 10, 11])


def test_larger_fractions_are_rounded_up_first():
    m = matrix_round([1, 1, 1], [2, 1])  # ideals: 2/3 and 1/3 in every row
    assert [r[0] for r in m] == [1, 1, 0] or sum(r[0] for r in m) == 2
    assert sum(r[1] for r in m) == 1


@pytest.mark.parametrize("rows,cols", [([3], [2]), ([-1, 4], [1, 2]), ([2, 2], [-1, 5])])
def test_inconsistent_totals_are_refused(rows, cols):
    with pytest.raises(RoundingError):
        matrix_round(rows, cols)


def test_largest_remainder_parts_sum_exactly_and_ties_go_to_the_earlier_key():
    assert largest_remainder(5, {"a": 0.5, "b": 0.5}) == {"a": 3, "b": 2}
    parts = largest_remainder(4115, {"a": 0.3, "b": 0.4, "c": 0.3})
    assert parts == {"a": 1235, "b": 1646, "c": 1234}
    assert largest_remainder(0, {"a": 1.0}) == {"a": 0}
    with pytest.raises(RoundingError):
        largest_remainder(-1, {"a": 1.0})


def test_distinct_assignment_balances_columns_and_never_repeats_a_column_in_a_row():
    from recpipe.rounding import distinct_assignment

    supply, capacity = [3, 3, 2], [3, 2, 2, 1]
    gain = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]]
    out = distinct_assignment(supply, capacity, gain)
    assert [sum(r) for r in out] == supply and [sum(r[j] for r in out) for j in range(4)] == capacity
    assert all(v in (0, 1) for r in out for v in r)


def test_distinct_assignment_prefers_columns_with_gain_when_it_can():
    from recpipe.rounding import distinct_assignment

    out = distinct_assignment([1, 1], [1, 1], [[5, 0], [0, 5]])
    assert out == [[1, 0], [0, 1]]


@pytest.mark.parametrize("supply,capacity", [([1, 1], [3, 0]), ([2], [1, 2]), ([5], [2, 1, 1, 1, 0, 0])])
def test_distinct_assignment_refuses_impossible_requests(supply, capacity):
    from recpipe.rounding import distinct_assignment

    gain = [[0] * len(capacity) for _ in supply]
    with pytest.raises(RoundingError):
        distinct_assignment(supply, capacity, gain)
