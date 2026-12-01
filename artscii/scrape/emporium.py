"""Import the site mirrors from THE.ASCII.ART.EMPORIUM (ascii.mozz.us, CC-BY-NC-SA 4.0),
published on Hugging Face as Csplk/THE.ASCII.ART.EMPORIUM.

The archive mirrors ~55 classic ASCII art sites as text files, organised by topic:
mirrors/<site>/<files|data|...>/<section>/<topic>.txt. The topic path is the category.
Usenet and textfiles/ folders are skipped: they carry no category labels. The archive is
read in place with tarfile (never extracted).

    curl -L -o ~/artscii_data/downloads/emporium/emporium.tar.gz \
      https://huggingface.co/datasets/Csplk/THE.ASCII.ART.EMPORIUM/resolve/main/ascii_emporium_20231114.tar.gz
    python -m artscii.scrape.emporium
"""
import re
import tarfile

from .common import DATA_ROOT, Writer, record

SOURCE = "emporium"
ARCHIVE = DATA_ROOT / "downloads" / "emporium" / "emporium.tar.gz"
URL = "https://huggingface.co/datasets/Csplk/THE.ASCII.ART.EMPORIUM"
SKIP_SITES = {"asciipr0n"}  # NSFW mirror; clean.py also drops sexual categories
GENERIC = {"files", "data", "art", "ascii", "txt", "pages", "html", "index", "misc", "other"}


def category(parts):
    """mirrors/<site>/files/animals/cats.txt -> 'animals > cats'. Single-letter or range
    folders (dictionary's ab/, mno/) and generic folder names are dropped."""
    *dirs, name = parts
    stem = re.sub(r"\.(txt|htxt)$", "", name, flags=re.I)
    keep = [d for d in dirs if d.lower() not in GENERIC and not re.fullmatch(r"[a-z]{1,3}", d)]
    return " > ".join(keep + [stem]).replace("_", " ").replace("-", " ").strip()


def main():
    out = Writer(SOURCE)
    with tarfile.open(ARCHIVE) as tar:
        for m in tar:
            parts = m.name.lstrip("./").split("/")
            if (not m.isfile() or len(parts) < 3 or parts[0] != "mirrors"
                    or parts[1] in SKIP_SITES or parts[-1].startswith("._")
                    or not re.search(r"\.(txt|htxt)$", parts[-1], re.I)):
                continue
            text = tar.extractfile(m).read().decode("utf-8", errors="replace")
            cat = category(parts[2:]).replace(parts[1], "").strip(" >")
            # date-named comic strips (asciiartfarts/2001/2001_08_21.txt) have no real label
            if (not re.search(r"[a-z]{3,}", re.sub(r"\bep\d+", "", cat.lower()))
                    or cat.lower() in {"index", "readme", "about", "faq", "links", "news"}):
                continue
            out.write(record(SOURCE, f"{URL}#{m.name}", cat, text, title=parts[1],
                             artist=""))
    print(f"{out.n} files")
    out.close()


if __name__ == "__main__":
    main()
