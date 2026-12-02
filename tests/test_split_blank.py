from artscii.data.clean import trim
from artscii.data.split_blank import split_blank

CAT = [" /\\_/\\ ", "( o.o )", " > ^ < ", " /   \\ "]
SIDE_BY_SIDE = [a + "     " + b for a, b in zip(CAT, CAT)]
STACKED = CAT + ["", ""] + CAT
ONE_GAP = CAT + [""] + CAT          # a single blank row: could be one drawing, so no cut
CAPTIONED = CAT + ["", "", "  meow"]  # caption too small to stand alone: stays attached


def test_side_by_side_drawings_are_split():
    assert split_blank(SIDE_BY_SIDE, trim) == [trim("\n".join(CAT))] * 2


def test_stacked_drawings_are_split():
    assert len(split_blank(STACKED, trim)) == 2


def test_single_blank_row_and_captions_are_kept_whole():
    assert split_blank(ONE_GAP, trim) == [ONE_GAP]
    assert split_blank(CAPTIONED, trim) == [CAPTIONED]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
