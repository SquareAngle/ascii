from artscii.data.captions import strip_captions
from artscii.data.clean import trim

CAT = [" /\\_/\\ ", "( o.o )", " > ^ < "]


def test_titles_and_credits_are_removed():
    lines, caps = strip_captions(["-=[ cat ]=-  5/97", ""] + CAT + ["", "Cheshire Cat Smile"], trim)
    assert lines == trim("\n".join(CAT)) and caps == ["-=[ cat ]=-  5/97", "Cheshire Cat Smile"]


def test_prose_touching_the_drawing_is_removed():
    assert strip_captions(CAT + ["Happy birthday to you"], trim)[0] == trim("\n".join(CAT))


def test_rows_with_drawing_and_text_stay():
    art = ["|\\_   \\|\\||   tobias koehler"] + CAT
    assert strip_captions(art, trim) == (art, [])


def test_labels_inside_the_drawing_stay():
    art = [".------.", "| CHI  |", "| ANTI |", "'------'"]
    assert strip_captions(art, trim) == (art, [])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
