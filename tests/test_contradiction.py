from artrag.pipeline.contradiction import check_contradictions

EV = [
    {"label": "IMG-01", "title": "A", "artist": "X", "date": "1900", "snippets": [{"text": "Painted in 1900."}]},
    {"label": "IMG-02", "title": "B", "artist": "Y", "date": "1950", "snippets": [{"text": "Painted in 1950."}]},
]


def fn_by_word(bad):
    return lambda premise, hyp: 0.95 if bad in hyp else 0.05


def test_no_flag_keeps_text():
    r = check_contradictions("Vẽ năm 1900. [IMG-01]", EV, fn_by_word("zzz"))
    assert not r.flagged and not r.abstained and r.n_checked == 1


def test_drop_removes_only_contradicted_sentence():
    ans = "Tranh vẽ vào năm 1900 tại Paris. [IMG-01] Tranh vẽ vào năm 1999 tại Rome. [IMG-02]"
    r = check_contradictions(ans, EV, fn_by_word("1999"))
    assert len(r.flagged) == 1 and not r.abstained
    assert "1999" not in r.text and "1900" in r.text


def test_all_cited_contradicted_abstains():
    r = check_contradictions("Vẽ năm 1999. [IMG-01]", EV, fn_by_word("1999"))
    assert r.abstained and r.reason == "CONTRADICTION"


def test_flag_mode_keeps_text_but_reports():
    r = check_contradictions("Vẽ năm 1999. [IMG-01]", EV, fn_by_word("1999"), mode="flag")
    assert r.flagged and not r.abstained and "1999" in r.text


def test_uncited_or_invalid_sentences_are_not_checked():
    r = check_contradictions("Vẽ năm 1999. [IMG-09]", EV, fn_by_word("1999"))
    assert r.n_checked == 0 and not r.flagged
