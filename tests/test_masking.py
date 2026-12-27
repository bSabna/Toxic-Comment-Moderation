import pytest

from moderation.masking import contains_pii, mask_pii


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("email me at jo@mail.com now", "email me at [EMAIL] now"),
        ("Jo.Smith+spam@Sub.Example.co.uk!", "[EMAIL]!"),
        ("see https://example.com/a?b=1 please", "see [URL] please"),
        ("visit www.example.org/page", "visit [URL]"),
        ("call me on 555-123-4567", "call me on [PHONE]"),
        ("call +1 (555) 123-4567 tonight", "call [PHONE] tonight"),
        ("ring +44 20 7946 0958", "ring [PHONE]"),
        ("my card 4111 1111 1111 1111 ok", "my card [CARD] ok"),
        ("server at 192.168.1.10 is down", "server at [IP] is down"),
        ("thanks @cool_user99 for this", "thanks [USER] for this"),
    ],
)
def test_masks_each_pii_type(raw, expected):
    assert mask_pii(raw).text == expected


def test_url_containing_at_sign_is_one_url_not_email_or_user():
    result = mask_pii("login http://user@site.com/x now")
    assert result.text == "login [URL] now"
    assert result.counts == {"URL": 1}


def test_email_is_not_also_masked_as_username():
    result = mask_pii("write to jo@mail.com")
    assert result.counts == {"EMAIL": 1}


def test_counts_are_reported():
    result = mask_pii("jo@a.com, @bob and 555-123-4567, also x@y.org")
    assert result.counts == {"EMAIL": 2, "PHONE": 1, "USER": 1}
    assert result.total == 4


@pytest.mark.parametrize(
    "safe",
    [
        "I give this video 10 out of 10",
        "Released in 2019 and still great",
        "The score was 3-2 after 90 minutes",
        "This is trash, delete it",
        "You are an idiot",  # toxic but contains no PII: masking must not touch it
        "",
    ],
)
def test_leaves_normal_text_alone(safe):
    assert mask_pii(safe).text == safe
    assert not contains_pii(safe)


def test_masking_is_idempotent():
    once = mask_pii("mail jo@mail.com or @bob").text
    twice = mask_pii(once).text
    assert once == twice


def test_masked_text_passes_final_privacy_check():
    masked = mask_pii("jo@mail.com 555-123-4567 https://x.com @bob").text
    assert not contains_pii(masked)


def test_raw_text_fails_final_privacy_check():
    assert contains_pii("contact jo@mail.com")


def test_none_is_rejected():
    with pytest.raises(ValueError):
        mask_pii(None)


def test_runs_of_years_are_not_phone_numbers():
    text = "I watched in 2020 2021 2022"
    assert mask_pii(text).text == text


def test_long_digit_strings_are_masked_on_purpose():
    # Documented trade-off: over-mask rather than risk leaking a card number.
    assert mask_pii("views 1234567890123").text == "views [CARD]"


def test_double_at_sign_still_masks_username():
    assert mask_pii("@@bob").text == "@[USER]"