"""
translate.py — machine-translate the English training data for AISoMe 2026.

The AISoMe 2026 test set is Bengali + Hindi, but final.tsv is English. This
script translates final.tsv via the Gemini API into
    final_bn.tsv   (--lang bn)
    final_hi.tsv   (--lang hi)
keeping guid and label columns unchanged, so train.py can concatenate the
files into one English+translated training mix (see TRAIN_FILES in train.py).

Resumable: each translated batch is appended to the output file as soon as it
comes back, and on rerun any guid already present in the output is skipped —
so a crashed or rate-limited run can simply be restarted.

Usage
-----
    python translate.py --lang bn --dry-run    # show the batch plan, no API calls
    python translate.py --lang bn              # real translation (costs quota)

The Gemini key is read from the GEMINI_API_KEY environment variable, falling
back to a GEMINI_API_KEY= line in a .env file in the repo root. The .env file
is gitignored — never put the key in this file or anywhere committed.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import urllib.request

import pandas as pd

SOURCE_PATH = "final.tsv"
OUT_TEMPLATE = "final_{lang}.tsv"
COLUMNS = ["guid", "sentence", "disagree", "agree", "neutral"]

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    f"models/{GEMINI_MODEL}:generateContent"
)

BATCH_SIZE = 25
MAX_RETRIES = 5

LANG_NAMES = {"bn": "Bengali", "hi": "Hindi"}


def load_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key and os.path.exists(".env"):
        with open(".env", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line.startswith("GEMINI_API_KEY="):
                    key = line.split("=", 1)[1].strip().strip("'\"")
    if not key:
        sys.exit("GEMINI_API_KEY not set (env var or .env in repo root). Aborting.")
    return key


def build_prompt(sentences: list[str], lang: str) -> str:
    numbered = "\n".join(f"{i + 1}. {s}" for i, s in enumerate(sentences))
    return (
        f"Translate the following {len(sentences)} English social-media posts "
        f"about climate change into {LANG_NAMES[lang]}.\n"
        "Rules:\n"
        "- Keep hashtags (e.g. #SemST), @mentions and URLs exactly as they are.\n"
        "- Preserve the informal social-media tone; do not add explanations.\n"
        f"- Return ONLY a JSON array of exactly {len(sentences)} strings, one "
        "translation per input, in the same order.\n\n"
        f"{numbered}"
    )


def translate_batch(sentences: list[str], lang: str, api_key: str) -> list[str]:
    body = {
        "contents": [{"parts": [{"text": build_prompt(sentences, lang)}]}],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
        },
    }
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            req = urllib.request.Request(
                GEMINI_URL,
                data=json.dumps(body).encode("utf-8"),
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                payload = json.load(resp)
            text = payload["candidates"][0]["content"]["parts"][0]["text"]
            out = json.loads(text)
            if not isinstance(out, list) or len(out) != len(sentences):
                raise ValueError(
                    f"expected {len(sentences)} translations, got "
                    f"{len(out) if isinstance(out, list) else type(out).__name__}"
                )
            return [str(t) for t in out]
        except Exception as exc:
            if attempt == MAX_RETRIES:
                raise
            wait = 2**attempt
            print(f"    retry {attempt}/{MAX_RETRIES} after error: {exc} "
                  f"(sleeping {wait}s)")
            time.sleep(wait)
    raise RuntimeError("unreachable")


def _tsv_safe(text: str) -> str:
    # translations must stay one row per line in the TSV
    return " ".join(str(text).replace("\t", " ").splitlines()).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", required=True, choices=sorted(LANG_NAMES))
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show row/batch counts (incl. resume state) without calling the API.",
    )
    args = parser.parse_args()

    out_path = OUT_TEMPLATE.format(lang=args.lang)

    df = pd.read_csv(SOURCE_PATH, sep="\t")
    df["guid"] = df["guid"].astype(str)

    done: set[str] = set()
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        done = set(pd.read_csv(out_path, sep="\t")["guid"].astype(str))

    todo = df[~df["guid"].isin(done)].reset_index(drop=True)
    n_batches = math.ceil(len(todo) / args.batch_size)

    print(f"[plan] source: {SOURCE_PATH} ({len(df)} rows) -> {out_path}")
    print(f"[plan] already translated (skipped): {len(done)}")
    print(f"[plan] remaining: {len(todo)} rows in {n_batches} batches "
          f"of <= {args.batch_size} ({GEMINI_MODEL})")

    if args.dry_run:
        print("[dry-run] no API calls made.")
        return

    api_key = load_api_key()
    for b in range(n_batches):
        chunk = todo.iloc[b * args.batch_size : (b + 1) * args.batch_size]
        translations = translate_batch(chunk["sentence"].tolist(), args.lang, api_key)
        out = chunk.copy()
        out["sentence"] = [_tsv_safe(t) for t in translations]
        write_header = not (os.path.exists(out_path) and os.path.getsize(out_path) > 0)
        out[COLUMNS].to_csv(out_path, sep="\t", index=False, mode="a",
                            header=write_header)
        print(f"[batch {b + 1}/{n_batches}] appended {len(out)} rows to {out_path}")

    print(f"[done] {out_path} complete.")


if __name__ == "__main__":
    main()
