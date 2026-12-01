from artscii.data.clean import trim
from artscii.data.signatures import strip_signatures

BIKE = ["   \\/|\\/   ='", "jgs `\"`      `\"`"]
SIGNED_ROW = ["  /\\_/\\", " ( o.o )", "  > ^ <", "", "   -joan"]
LETTERS_IN_ART = ["_____ bb ____ || ___ dd __", "|___________________________|"]


def test_initials_beside_the_drawing_are_removed():
    lines, sigs = strip_signatures(BIKE, trim)
    assert sigs == ["jgs"] and lines == [r"\/|\/   ='", ' `"`      `"`']


def test_signature_only_row_is_dropped():
    lines, sigs = strip_signatures(SIGNED_ROW, trim)
    assert sigs == ["-joan"] and lines == trim("\n".join(SIGNED_ROW[:3]))


def test_letters_that_are_part_of_the_drawing_stay():
    assert strip_signatures(LETTERS_IN_ART, trim) == (LETTERS_IN_ART, [])


def test_year_and_dash_names():
    assert strip_signatures(["ejm97 |   |", "      |___|"], trim)[1] == ["ejm97"]
    assert strip_signatures(["  /\\", " /  \\   -Martin Leach-"], trim)[1] == ["-Martin Leach-"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
