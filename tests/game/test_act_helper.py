import pytest

from ai2.game import ActHelper, Key


def test_act_helper_rejects_unknown_keys() -> None:
    helper = ActHelper.from_keys([Key.W])
    with pytest.raises(KeyError):
        helper.press_keys(["nope"])


def test_keys_may_be_given_as_enum_members_or_case_insensitive_strings() -> None:
    helper = ActHelper.from_keys(Key)
    by_member = helper.press_keys([Key.W, Key.SPACE])
    by_string = helper.press_keys(["w", "SPACE"])
    assert by_member.tolist() == by_string.tolist()
    assert by_member.sum() == 2
