import pytest

from bayline.assist.extract import ParseError, parse_extraction

REPLY = '{"primary_topic":"return","topics":["billing"],"tracking_numbers":%s}'


def test_numbers_are_sorted_into_valid_invalid_and_ignored():
    result = parse_extraction(REPLY % '["RET-00051", "byl 2604 11872", "byl2604-11871"]')
    assert result.topics == ("billing", "return")
    assert result.tracking_numbers == ("BYL260411871",)
    assert result.invalid_tracking_mentions == ("byl 2604 11872",)


@pytest.mark.parametrize("numbers", ['"BYL260411871"', "[null]", "[5]", "{}"])
def test_wrong_shapes_raise_parse_error(numbers):
    with pytest.raises(ParseError):
        parse_extraction(REPLY % numbers)


@pytest.mark.parametrize("raw", [None, "[]", "{}", '{"primary_topic":[]}', '{"a":' * 100000],
                         ids=["none", "no-object", "empty", "bad-type", "too-deep"])
def test_broken_replies_raise_parse_error(raw):
    with pytest.raises(ParseError):
        parse_extraction(raw)
