import pytest

from spiff.completion_filters import parse_skip_completed_value


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, (False, None)),
        ("", (True, None)),
        ("true", (True, None)),
        ("false", (False, None)),
        ("0", (False, None)),
        ("2024-02-29", (True, "2024-02-29 00:00:00")),
        ("2026-08-20T12:34:56", (True, "2026-08-20 12:34:56")),
    ],
)
def test_parse_skip_completed_value(raw, expected) -> None:
    assert parse_skip_completed_value(raw) == expected


@pytest.mark.parametrize("raw", ["2023-02-29", "2026-13-01", "yesterday"])
def test_parse_skip_completed_value_rejects_invalid_values(raw) -> None:
    with pytest.raises(ValueError, match="skip-completed"):
        parse_skip_completed_value(raw)
