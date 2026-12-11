from artrag.ocr.reader import OCRLine, clean_lines, crop_regions, has_cjk, inscription_score, match_kb_name, match_kb_text


def test_clean_lines_filters_noise_and_dupes():
    lines = [OCRLine("A", 0.9), OCRLine("Gustave Courbet", 0.8), OCRLine("gustave courbet", 0.9),
             OCRLine("Rembrandt", 0.3), OCRLine("@@##!!", 0.95), OCRLine("回回国", 0.66)]
    out = clean_lines(lines)
    assert [l.text for l in out] == ["Gustave Courbet", "回回国"]


def test_has_cjk():
    assert has_cjk("山水 landscape") and not has_cjk("Landscape")


def test_inscription_score_tolerates_ocr_typos():
    assert inscription_score("TohuSloan", "Signed lower right: John Sloan -") >= 80
    assert inscription_score("random words", "Signed lower right: John Sloan") < 60
    assert inscription_score("x", "") == 0.0


def test_match_kb_name_diacritics_and_threshold():
    names = {"cma-1": "Mount Sainte-Victoire", "cma-2": "Peonies", "cma-3": "Van Gogh"}
    assert match_kb_name("Bảo tàng - Mount Sainte Victoire, c.1904", names)[0] == "cma-1"
    assert match_kb_name("totally unrelated label", names) is None
    assert match_kb_name("ab", names) is None


def test_crop_regions_sizes():
    from PIL import Image

    im = Image.new("RGB", (100, 200))
    r = crop_regions(im, ["full", "bottom", "top"])
    assert r["full"].size == (100, 200) and r["bottom"].size == (100, 70) and r["top"].size == (100, 70)


def test_asks_about_text_vietnamese_and_english():
    from artrag.ocr.kb import asks_about_text

    assert asks_about_text("Chữ ký của họa sĩ nằm ở đâu?")
    assert asks_about_text("Dòng chữ khắc trên tranh viết gì?")
    assert asks_about_text("Is there a signature?")
    assert not asks_about_text("Ai vẽ bức tranh này?")


def test_inscription_snippet_from_table():
    from unittest import mock

    from artrag.config import load_config
    from artrag.ocr import kb

    table = {"cma-1": {"inscription": "Signed lower left: EAKINS 73.", "translation": ""}}
    cfg = load_config()
    with mock.patch.object(kb, "_inscriptions", lambda _p: table):
        snip = kb.inscription_snippet(cfg, "cma-1", "Chữ ký ở đâu?")
        assert snip and "EAKINS" in snip["text"] and snip["field"] == "inscription"
        assert kb.inscription_snippet(cfg, "cma-1", "Ai vẽ?") is None
        assert kb.inscription_snippet(cfg, "cma-9", "Chữ ký ở đâu?") is None


def test_match_kb_name_handles_missing_spaces_truncation_and_ties():
    names = {"a": "Flowers and Grasses", "b": "Summer and Winter Landscapes (one of a pair)", "c": "Peonies in Spring", "d": "Peonies in Spring"}
    assert match_kb_name("FlowersandGrasses", names)[0] == "a"
    assert match_kb_name("Summer and Winter Landscapes (one of", names)[0] == "b"
    assert match_kb_name("Peonies in Spring", names) is None  # hai tranh trùng tên -> mơ hồ


def test_match_kb_text_finds_ocr_snippet_in_description():
    texts = {"a": "A hanging scroll with a poem: the wind sweeps the autumn river and geese cry over the empty hills.",
             "b": "A portrait of a seated woman in a blue dress holding a fan.",
             "c": "A portrait of a seated woman in a blue dress holding a fan."}
    assert match_kb_text("the windsweeps the autumn river and geese cry", texts)[0] == "a"
    assert match_kb_text("short", texts) is None                              # OCR quá ngắn
    assert match_kb_text("portrait of a seated woman in a blue dress", texts) is None  # hai mô tả trùng -> mơ hồ
    assert match_kb_text("completely unrelated text about volcanoes erupting", texts) is None
