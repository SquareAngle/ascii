"""Scrape Christopher Johnson's ASCII art collection (chris.com/ascii, offline now) and the
Joan Stark (jgs) pages it mirrors, from the Internet Archive's Wayback Machine.

Three kinds of archived page, each giving a category:
  * /ascii/art/txt/<topic>.txt                     -> whole file is art (Usenet-style posts)
  * /ascii/index.php?art=<section>/<topic>          -> every <pre> on the page
  * /ascii/joan/www.geocities.com/SoHo/7373/<page>  -> every <pre> on the page

    python -m artscii.scrape.wayback_chris [--limit N]
"""
import argparse
import re
from urllib.parse import unquote_plus

import requests
from bs4 import BeautifulSoup

from .common import DATA_ROOT, Fetcher, Writer, record

SOURCE = "chris_com"
CDX = ("http://web.archive.org/cdx/search/cdx?url=chris.com/ascii/*&output=txt&fl=original"
       "&filter=statuscode:200&collapse=urlkey&limit=20000")
TXT = re.compile(r"/ascii/art/txt/([\w-]+)\.txt$")
PHP = re.compile(r"/ascii/index\.php\?art=([^&#]+)$")
JOAN = re.compile(r"/ascii/joan/www\.geocities\.com/SoHo/7373/([\w-]+)\.html?$")


def targets():
    """(kind, category, original url) for each archived page, one per normalised path."""
    listing = DATA_ROOT / "logs" / "cdx_chris_full.txt"
    if not listing.exists():
        text = requests.get(CDX, timeout=300).text
        if text.lstrip().startswith("<"):  # CDX server error page (it times out often)
            raise RuntimeError("CDX listing failed; retry later")
        listing.write_text(text)
    out = {}
    for url in listing.read_text().split():
        path = re.sub(r"^https?://(www\.)?chris\.com(:80)?", "", url)
        for kind, pat in (("txt", TXT), ("php", PHP), ("joan", JOAN)):
            m = pat.search(path)
            if m:
                cat = unquote_plus(m.group(1)).strip("/").replace("/", " > ").replace("_", " ")
                if cat:
                    out.setdefault(path.lower(), (kind, cat, url))
    return sorted(out.values())


def scrape(limit=None):
    fetch, out = Fetcher(SOURCE, delay=1.5), Writer(SOURCE)
    todo = targets()[:limit]
    for i, (kind, cat, url) in enumerate(todo):
        page = fetch.get(f"http://web.archive.org/web/2010id_/{url}")
        if page:
            page = page.replace("\xa0", " ").replace("&nbsp;", " ")  # jgs pages indent with nbsp
            if kind == "txt":
                out.write(record(SOURCE, url, cat, page))
            else:
                for j, pre in enumerate(BeautifulSoup(page, "lxml").find_all("pre")):
                    out.write(record(SOURCE, url, cat, pre.get_text(), idx=j))
        if i % 50 == 0:
            print(f"{i}/{len(todo)} pages, {out.n} blocks", flush=True)
    out.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    scrape(ap.parse_args().limit)
