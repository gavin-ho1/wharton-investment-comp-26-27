#!/usr/bin/env python3
"""Fetch Morningstar Medalist Ratings for a list of ETFs.

Morningstar renders the current rating behind a login for anonymous
visitors ("medalist-rating--locked", aria-label="Locked"), but the page's
serialized React state still carries a `medalistRating` object. The
`previous` field inside it holds the rating tier as a plain string.

What is verifiable:
  * the `previous` tier string, and
  * the `asOfDate` the rating is dated to.

What is NOT verifiable from an anonymous fetch: the CURRENT tier, which is
locked. For a fund whose rating has been stable, `previous` equals the
current tier; for a fund that has just been upgraded it does not. The
output therefore records the tier and flags it as "previous", and the
cross-check in medalist_check.py treats it accordingly.

Usage:
    python3 fetch_medalist.py SPY IVV SCHD ... --out medalist.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

TIER_RE = re.compile(r"medalistRating\s*:\s*\{(.{0,600}?)\}\s*,\s*fundStarRating", re.S)
PREV_RE = re.compile(r"previous\s*:\s*\{\s*value\s*:\s*\"([A-Za-z]+)\"")
ASOF_RE = re.compile(r"asOfDate\s*:\s*\{\s*value\s*:\s*\"([0-9-]+)\"")
RATING_RE = re.compile(r"medalistRating\s*:\s*\{[^{}]*?\{[^{}]*?\}\s*,\s*properties")
GENERIC_RE = re.compile(r"\"medalistRating\"\s*:\s*\{(.{0,400}?)\}\s*,")
VALUE_RE = re.compile(r"medalistRating\"?\s*:\s*\{[^{}]*?(?:value\s*:\s*\"([A-Za-z]+)\"|previous\s*:\s*\{\s*value\s*:\s*\"([A-Za-z]+)\")")

VALID_TIERS = {"Gold", "Silver", "Bronze", "Neutral", "Negative"}


def fetch_html(ticker: str, *, timeout: int = 60, retries: int = 2) -> Optional[str]:
    """Fetch the Morningstar analysis page through a JS-rendering proxy."""
    import urllib.request
    url = f"https://r.jina.ai/https://www.morningstar.com/etfs/arcx/{ticker.lower()}/analysis"
    req = urllib.request.Request(url, headers={
        "x-respond-with": "html",
        "x-timeout": "30",
        "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36",
        "Accept": "text/html",
    })
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read().decode("utf-8", errors="ignore")
        except Exception as exc:  # noqa: BLE001
            if attempt >= retries:
                print(f"  {ticker}: fetch failed ({exc})", file=sys.stderr)
                return None
            time.sleep(3.0 * (attempt + 1))
    return None


def parse_rating(html: str) -> Optional[Dict[str, str]]:
    """Extract {tier, tier_type, as_of} from the page's serialized state."""
    if not html:
        return None

    # 1) The structured object: medalistRating:{isLocked:..,properties:{..
    #       previous:{value:"Gold"} ...
    out: Dict[str, str] = {}
    for m in re.finditer(r"medalistRating\s*:\s*\{", html):
        i = m.end()
        window = html[i:i + 700]
        prev = PREV_RE.search(window)
        asof = ASOF_RE.search(window)
        if prev and prev.group(1) in VALID_TIERS:
            out = {"tier": prev.group(1), "tier_type": "previous",
                   "as_of": asof.group(1) if asof else ""}
            break

    # 2) Fallback: a bare medalistRating with a direct value string.
    if not out:
        for m in re.finditer(r"\"?medalistRating\"?\s*:\s*\{", html):
            window = html[m.end():m.end() + 500]
            v = VALUE_RE.search(window)
            if v:
                tier = v.group(1) or v.group(2)
                if tier in VALID_TIERS:
                    asof = ASOF_RE.search(window)
                    out = {"tier": tier, "tier_type": "current",
                           "as_of": asof.group(1) if asof else ""}
                    break
    return out or None


def main(argv: Optional[List[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("tickers", nargs="+")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--delay", type=float, default=2.0)
    args = p.parse_args(argv)

    rows: List[Dict[str, str]] = []
    for i, t in enumerate(args.tickers, 1):
        html = fetch_html(t)
        info = parse_rating(html) if html else None
        if info:
            print(f"  [{i}/{len(args.tickers)}] {t:<7} {info['tier']:<9} "
                  f"({info['tier_type']}, as of {info['as_of'] or 'n/a'})")
            rows.append({"ticker": t.upper(), "medalist": info["tier"],
                         "tier_type": info["tier_type"],
                         "as_of": info["as_of"]})
        else:
            print(f"  [{i}/{len(args.tickers)}] {t:<7} NOT FOUND")
            rows.append({"ticker": t.upper(), "medalist": "", "tier_type": "",
                         "as_of": ""})
        time.sleep(args.delay)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["ticker", "medalist", "tier_type", "as_of"])
        w.writeheader()
        w.writerows(rows)
    found = sum(1 for r in rows if r["medalist"])
    print(f"\nWrote {found}/{len(rows)} ratings to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
