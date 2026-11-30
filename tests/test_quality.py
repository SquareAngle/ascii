"""Sanity checks for the quality heuristics on hand-made pieces: python -m tests.test_quality"""
from artscii.data.quality import metrics

BOX = "+------+\n|      |\n|      |\n+------+"
TEXT = "Merry Christmas to all\nand a happy new year!!"
TWO = " /\\        /\\\n/  \\      /  \\\n----      ----"
DOTS = ".   .   .\n         \n  .   .  \n         \n.   .   ."
FILL = "##########\n##########\n##########"
CAT = " /\\_/\\\n( o.o )\n > ^ <"


def test_text_scores_high_on_alpha_window():
    assert metrics(TEXT)["max_alpha_window"] >= 8
    assert metrics(TEXT)["text_rows"] == 1.0
    assert metrics(CAT)["max_alpha_window"] <= 2


def test_box_is_strokes_with_repeated_rows():
    m = metrics(BOX)
    assert m["stroke_frac"] > 0.7 and m["dup_row_frac"] == 1.0
    assert m["enclosed_blank_frac"] > 0.3 and m["edge_ink_frac"] == 1.0


def test_side_by_side_pieces_leave_a_column_gap():
    m = metrics(TWO)
    assert m["max_col_gap"] >= 5 and m["n_components"] == 2


def test_scattered_dots_are_isolated():
    m = metrics(DOTS)
    assert m["isolated_frac"] == 1.0 and m["n_components"] == 8


def test_fill_is_one_repeated_character():
    m = metrics(FILL)
    assert m["top_char_frac"] == 1.0 and m["char_entropy"] == 0.0 and m["max_run_frac"] == 1.0


def test_symmetric_cat():
    assert metrics(CAT)["sym_lr"] > 0.8


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
