# RRF 排名融合
from LinxiAgent.rag.store import _rrf


def test_fuses_two_rankings():
    # 0: 1/61；1: 1/62+1/61；2: 1/63+1/62 → 1 > 2 > 0
    assert _rrf([[0, 1, 2], [1, 2]]) == [1, 2, 0]


def test_single_ranking_passthrough():
    assert _rrf([[3, 1, 2]]) == [3, 1, 2]


def test_empty_input():
    assert _rrf([[], []]) == []
