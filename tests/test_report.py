import pytest

from yanakie.report.values import Registry, UnsourcedNumberError, fill, find_bare_numbers


def test_fill_resolves_sourced_and_pends_results():
    reg = Registry.with_literature()
    text, pending = fill("{{result:x.y}}", reg)
    assert "PENDING" in text and pending


def test_unknown_literature_key_raises():
    reg = Registry.with_literature()
    with pytest.raises(UnsourcedNumberError):
        fill("{{lit:does.not.exist}}", reg)


def test_bare_numbers_flagged():
    assert find_bare_numbers("Subsidence of 25 mm/yr occurs.")
