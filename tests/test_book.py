"""The local order book: exact price keys, snapshot and absolute-size delta semantics."""

import pytest

from hft.data.book import BookError, OrderBook, parse_fixed, to_float


def test_parse_fixed_is_exact_and_scale_independent_of_the_string():
    assert parse_fixed("94165.9") == parse_fixed("94165.90") == 9416590000000
    assert parse_fixed("94165") == 9416500000000
    assert parse_fixed("0.00000001") == 1
    assert parse_fixed("0") == 0


@pytest.mark.parametrize("text", ["0.000000001", "abc", "", "1e5", "1.2.3", " 1"])
def test_parse_fixed_rejects_what_it_cannot_represent_exactly(text):
    with pytest.raises(BookError):
        parse_fixed(text)


def test_to_float_round_trips_the_delivered_string():
    for text in ("94165.9", "0.000123", "52875.9", "1.397177"):
        assert to_float(parse_fixed(text)) == float(text)


def book(bids, asks):
    b = OrderBook()
    b.reset(bids, asks)
    return b


def test_snapshot_then_top_levels_are_sorted():
    b = book([("99", "1"), ("100", "2"), ("98", "3")], [("102", "1"), ("101", "2")])
    bp, bs, ap, as_ = b.top(2)
    assert [to_float(p) for p in bp] == [100.0, 99.0]
    assert [to_float(s) for s in bs] == [2.0, 1.0]
    assert [to_float(p) for p in ap] == [101.0, 102.0]
    assert [to_float(s) for s in as_] == [2.0, 1.0]


def test_delta_updates_inserts_and_deletes_with_absolute_sizes():
    b = book([("100", "2"), ("99", "1")], [("101", "1")])
    result = b.apply([("100", "5"), ("99.5", "7"), ("99", "0")], [])
    bp, bs, _, _ = b.top(3)
    assert [to_float(p) for p in bp] == [100.0, 99.5]  # 99 deleted, 99.5 inserted
    assert [to_float(s) for s in bs] == [5.0, 7.0]  # replaced, not added
    assert result.deleted_missing == 0
    assert b.depth() == (2, 1)


def test_delete_of_a_missing_level_is_counted_and_changes_nothing():
    b = book([("100", "2")], [("101", "1")])
    result = b.apply([("97", "0")], [("150", "0")])
    assert result.deleted_missing == 2
    assert b.depth() == (1, 1)


def test_snapshot_replaces_the_whole_book():
    b = book([("100", "2"), ("99", "1")], [("101", "1")])
    b.reset([("50", "1")], [("60", "1")])
    bp, _, ap, _ = b.top(5)
    assert [to_float(p) for p in bp] == [50.0]
    assert [to_float(p) for p in ap] == [60.0]


def test_fewer_levels_than_requested_returns_what_exists():
    b = book([("100", "2")], [])
    bp, bs, ap, as_ = b.top(10)
    assert len(bp) == len(bs) == 1
    assert ap == [] and as_ == []


def test_nonpositive_price_or_negative_size_is_counted_and_not_applied():
    b = book([("100", "2")], [("101", "1")])
    result = b.apply([("-1", "2"), ("0", "1"), ("99", "-3")], [])
    assert result.nonpositive == 3
    assert b.depth() == (1, 1)


def test_same_as_compares_exact_values():
    b = book([("100", "2")], [("101", "1")])
    assert b.same_as([("100.0", "2.00")], [("101", "1")])
    assert not b.same_as([("100", "2.000001")], [("101", "1")])
    assert not b.same_as([("100", "2")], [])


def test_best_bid_and_ask():
    b = book([("100", "2"), ("99", "1")], [("101", "1"), ("103", "1")])
    assert b.best() == (parse_fixed("100"), parse_fixed("101"))
    assert OrderBook().best() == (None, None)
