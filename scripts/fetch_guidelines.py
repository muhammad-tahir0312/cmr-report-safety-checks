"""Download the guideline corpus into cfg.paths.guidelines. Re-runnable; verifies checksums.

    ./.venv/bin/python scripts/fetch_guidelines.py

Prints a table of what was and was not obtained and exits non-zero if anything is missing. PDFs are
stored locally and not redistributed; a SHA-256 per file makes rebuilds reproducible and exposes a
changed document.

Documents with url=None must be downloaded by hand: their hosts answer a script with HTTP 403 or a
CAPTCHA, which is not circumvented. Each entry's Source.note gives the DOI and reason. Unlicensed
mirrors are not used.

The 2023 ESC heart failure focused update is fetched from the Universidade da Coruna repository
(corpus v3 only).

Limitation: the full texts of the three AHA/ACC guidelines (aha_hf_2022, aha_chest_pain_2021,
aha_hcm_2024) are not open access, so the official AHA slide sets from professional.heart.org are
used. They reproduce the recommendation tables with COR/LOE verbatim but none of the narrative
text, and each is labelled "(AHA slide set)".
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import requests
from pypdf import PdfReader

from cmr import config
from cmr.corpus import SOURCES, Source

log = logging.getLogger("cmr.fetch")

UA = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)

# A guideline is tens of pages; anything shorter is a cover page, erratum or challenge page.
_MIN_PAGES = 8


@dataclass
class Result:
    """One row of the report table."""

    source_id: str
    state: str  # ok | cached | manual | FAILED
    pages: int = 0
    mb: float = 0.0
    sha256: str = ""
    why: str = ""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _pages(path: Path) -> int:
    """Page count, or 0 if the bytes are not a readable PDF. For JATS XML, which has no pages, the
    number of <sec> elements is used."""
    if path.suffix == ".xml":
        return path.read_text(errors="ignore").count("<sec")
    try:
        return len(PdfReader(str(path)).pages)
    except Exception as e:  # noqa: BLE001 — a corrupt download must not abort the run
        log.warning("%s is not a readable PDF: %s", path.name, e)
        return 0


def _verify(path: Path) -> tuple[bool, str]:
    """Check magic bytes and page or section count."""
    with open(path, "rb") as f:
        head = f.read(400)
    if path.suffix == ".xml":
        if b"<article" not in head:
            return False, "not a JATS article"
        n = _pages(path)
        return (True, "") if n >= _MIN_PAGES else (False, f"only {n} section(s)")
    if head[:4] != b"%PDF":
        return False, "not a PDF (bad magic bytes)"
    n = _pages(path)
    if n < _MIN_PAGES:
        return False, f"only {n} page(s) — implausible for a guideline"
    return True, ""


def _download(source_id: str, url: str, retries: int = 3) -> bytes | None:
    """Stream a PDF; return None instead of raising, so one dead host cannot abort the run.

    Some repositories are slow: the ESC deposits often take over 2 minutes for 12 MB."""
    for attempt in range(1, retries + 1):
        try:
            log.info("%-26s downloading (attempt %d/%d)", source_id, attempt, retries)
            with requests.get(
                url,
                headers={"User-Agent": UA},
                timeout=(15, 300),  # (connect, read)
                allow_redirects=True,
                stream=True,
            ) as r:
                r.raise_for_status()
                body = b"".join(r.iter_content(1 << 16))
            if not (body.startswith(b"%PDF") or (url.endswith("fullTextXML") and b"<article" in body[:400])):
                # Reject Cloudflare/Anubis challenge pages.
                log.error(
                    "%-26s served %s, not a PDF", source_id, r.headers.get("content-type")
                )
                return None
            return body
        except requests.RequestException as e:
            log.warning("%-26s %s", source_id, e)
    log.error("%-26s gave up after %d attempts", source_id, retries)
    return None


def _fetch_one(src: Source, gdir: Path, sums: dict[str, str]) -> Result:
    dest = gdir / src.filename

    if src.url is None:  # not obtainable by script; see this module's docstring
        if dest.exists():
            ok, why = _verify(dest)
            if ok:
                sums[src.filename] = _sha256(dest)
                return Result(src.source_id, "cached", _pages(dest),
                              dest.stat().st_size / 1e6, sums[src.filename])
            return Result(src.source_id, "FAILED", why=f"manual copy invalid: {why}")
        return Result(src.source_id, "manual", why="not scriptable — obtain by hand (Source.note)")

    # A file whose checksum still matches is not downloaded again.
    if dest.exists() and sums.get(src.filename) == _sha256(dest):
        return Result(src.source_id, "cached", _pages(dest),
                      dest.stat().st_size / 1e6, sums[src.filename])

    body = _download(src.source_id, src.url)
    if body is None:
        # Keep a PDF we already have even if the host is down.
        if dest.exists() and _verify(dest)[0]:
            sums[src.filename] = _sha256(dest)
            log.warning("%-26s host unreachable; keeping verified local copy", src.source_id)
            return Result(src.source_id, "cached", _pages(dest),
                          dest.stat().st_size / 1e6, sums[src.filename],
                          why="host unreachable, local copy kept")
        return Result(src.source_id, "FAILED", why="download failed and no local copy")

    dest.write_bytes(body)
    ok, why = _verify(dest)
    if not ok:
        dest.unlink()  # do not leave a bad file where corpus.py will find it
        return Result(src.source_id, "FAILED", why=why)

    sums[src.filename] = _sha256(dest)
    return Result(src.source_id, "ok", _pages(dest), len(body) / 1e6, sums[src.filename])


def _report(results: list[Result]) -> None:
    """print() rather than log(): the table is the script's output."""
    w = max(len(r.source_id) for r in results)
    print()
    print(f"  {'SOURCE':<{w}}  {'STATE':<7} {'PAGES':>5} {'MB':>6}  {'SHA-256':<16}  NOTE")
    print(f"  {'-' * w}  {'-' * 7} {'-' * 5} {'-' * 6}  {'-' * 16}  {'-' * 44}")
    for r in results:
        pages = str(r.pages) if r.pages else "-"
        mb = f"{r.mb:.1f}" if r.mb else "-"
        print(
            f"  {r.source_id:<{w}}  {r.state:<7} {pages:>5} {mb:>6}  "
            f"{r.sha256[:16] or '-':<16}  {r.why}"
        )

    got = [r for r in results if r.state in ("ok", "cached")]
    missing = [r for r in results if r.state not in ("ok", "cached")]
    print()
    print(f"  {len(got)}/{len(results)} documents present, {sum(r.pages for r in got)} pages total")
    if missing:
        print(f"  MISSING: {', '.join(r.source_id for r in missing)}")
        print("  These are NOT substituted. See the docstring of this file for why, and for")
        print("  the manual-download URL of each.")
    print()


def fetch(cfg: config.Config) -> list[Result]:
    gdir = Path(cfg.paths.guidelines)
    gdir.mkdir(parents=True, exist_ok=True)
    sums_path = gdir / "checksums.json"
    sums: dict[str, str] = json.loads(sums_path.read_text()) if sums_path.exists() else {}

    results = [_fetch_one(src, gdir, sums) for src in SOURCES]

    sums_path.write_text(json.dumps(sums, indent=2, sort_keys=True) + "\n")
    _report(results)
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)-7s %(message)s")
    rs = fetch(config.load())
    sys.exit(0 if all(r.state in ("ok", "cached") for r in rs) else 1)
