from artrag.pipeline.frame import strip_vi_frame


def test_strip_leading_and_trailing():
    q = "Ai vẽ bức tranh một thiên thần nhỏ kéo vị thần chân dê đang ngồi trên đá?"
    assert strip_vi_frame(q) == "một thiên thần nhỏ kéo vị thần chân dê đang ngồi trên đá"


def test_strip_trailing_question():
    q = "Bức tranh có hai người phụ nữ ngồi bên cửa sổ thuộc nền văn hóa nào?"
    assert strip_vi_frame(q) == "có hai người phụ nữ ngồi bên cửa sổ"


def test_short_result_keeps_original():
    q = "Ai vẽ bức tranh Mùa thu?"
    assert strip_vi_frame(q) == "Ai vẽ bức tranh Mùa thu?"


def test_no_frame_unchanged():
    q = "hai người phụ nữ ngồi bên cửa sổ đọc thư"
    assert strip_vi_frame(q) == q
