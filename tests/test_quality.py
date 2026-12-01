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


def test_prose_and_quoting_are_text():
    m = metrics("> Hello there, this is a reply to you.\n> And a second line of words here.")
    assert m["prose_rows"] == 1.0 and m["quote_prefix_frac"] == 1.0 and 0.3 < m["vowel_frac"] < 0.5


def test_two_pieces_have_a_second_component():
    m = metrics(TWO)
    assert m["n_big_comps"] == 2 and m["second_comp_frac"] > 0.3


def test_fill_has_interior_and_lines_do_not():
    assert metrics(FILL)["interior_frac"] > 0.2 and metrics(BOX)["interior_frac"] == 0.0
    assert metrics(BOX)["long_line_frac"] > 0.5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
