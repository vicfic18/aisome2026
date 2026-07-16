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
    python translate.py --lang bn --limit 10   # translate first 10 rows only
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
import random
import socket
import sys
import time
import traceback
import urllib.error
import urllib.request

import pandas as pd

SOURCE_PATH = "final.tsv"
OUT_TEMPLATE = "final_{lang}.tsv"
COLUMNS = ["guid", "sentence", "disagree", "agree", "neutral"]

# Translation is mechanical, so we default to the lite non-thinking model —
# far less contended than the flagship. "gemini-3.5-flash" is the
# higher-quality fallback if lite translations look weak (but it is heavily
# contended: expect HTTP 503 "high demand" errors).
GEMINI_MODEL = "gemini-3.1-flash-lite"
# If this pinned name gets retired, "gemini-flash-latest" is the alias fallback.
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/"
    f"models/{GEMINI_MODEL}:generateContent"
)

BATCH_SIZE = 10
MAX_RETRIES = 8
BACKOFF_CAP_SECONDS = 60  # cap each exponential sleep; survive outages, not just blips
REQUEST_TIMEOUT_SECONDS = 300
USE_THINKING_CONFIG = True

LANG_NAMES = {"bn": "Bengali", "hi": "Hindi"}


class TranslationParseError(ValueError):
    """Raised when Gemini returns JSON that cannot safely map to the batch."""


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
        "- Return one translation for each numbered input, in the same order.\n\n"
        f"{numbered}"
    )


def response_schema(count: int) -> dict[str, object]:
    return {
        "type": "ARRAY",
        "items": {"type": "STRING"},
        "minItems": count,
        "maxItems": count,
    }


def build_request_body(
    sentences: list[str],
    lang: str,
    include_thinking_config: bool = True,
) -> dict[str, object]:
    generation_config: dict[str, object] = {
        "temperature": 0.2,
        "responseMimeType": "application/json",
        "responseSchema": response_schema(len(sentences)),
    }
    if include_thinking_config:
        generation_config["thinkingConfig"] = {"thinkingBudget": 0}

    return {
        "contents": [{"parts": [{"text": build_prompt(sentences, lang)}]}],
        "generationConfig": generation_config,
    }


def _read_http_error_body(exc: urllib.error.HTTPError) -> str:
    try:
        body = exc.read().decode("utf-8", errors="replace").strip()
    except Exception as body_exc:  # pragma: no cover - defensive diagnostic path
        return f"<could not read response body: {body_exc}>"
    return body or "<empty response body>"


def _is_retryable_status(status: int) -> bool:
    return status == 429 or 500 <= status <= 599


def _is_thinking_config_error(body_text: str) -> bool:
    normalized = body_text.lower()
    return any(
        name in normalized
        for name in (
            "thinkingconfig",
            "thinking_config",
            "thinkingbudget",
            "thinking_budget",
        )
    )


def _sleep_before_retry(attempt: int, reason: str) -> None:
    # Capped exponential backoff plus jitter so parallel retries don't sync up.
    wait = min(2**attempt, BACKOFF_CAP_SECONDS) + random.uniform(0.0, 2.0)
    print(
        f"    retry {attempt}/{MAX_RETRIES} after {reason} "
        f"(sleeping {wait:.1f}s)"
    )
    time.sleep(wait)


def _strip_wrapping_markdown(text: str) -> str:
    text = text.strip()
    wrappers = ("```json", "```JSON", "```", "**", "__", "`")
    changed = True
    while changed:
        changed = False
        for marker in wrappers:
            end_marker = "```" if marker.startswith("```") else marker
            if text.startswith(marker) and text.endswith(end_marker):
                text = text[len(marker) : len(text) - len(end_marker)].strip()
                changed = True
    return text


def _clean_translation(text: object, index: int) -> str:
    if text is None:
        raise TranslationParseError(
            f"Gemini response has null translation for index {index}"
        )
    if not isinstance(text, str):
        raise TranslationParseError(
            f"Gemini response translation for index {index} is "
            f"{type(text).__name__}, expected string"
        )
    return _strip_wrapping_markdown(text)


def parse_translations(text: str, expected_count: int) -> list[str]:
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise TranslationParseError(
            f"Gemini response did not contain parseable JSON: {exc}"
        ) from exc

    if not isinstance(parsed, list):
        raise TranslationParseError(
            "Gemini response JSON must be an array of translations; "
            f"got {type(parsed).__name__}"
        )

    if len(parsed) != expected_count:
        raise TranslationParseError(
            f"Gemini response JSON array has {len(parsed)} items; "
            f"expected {expected_count} translations"
        )

    return [
        _clean_translation(value, index)
        for index, value in enumerate(parsed, start=1)
    ]


def translate_batch(
    sentences: list[str],
    lang: str,
    api_key: str,
    include_thinking_config: bool = True,
) -> list[str]:
    global USE_THINKING_CONFIG

    send_thinking_config = include_thinking_config and USE_THINKING_CONFIG
    body = build_request_body(sentences, lang, send_thinking_config)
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
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:
                payload = json.load(resp)
            text = payload["candidates"][0]["content"]["parts"][0]["text"]
            return parse_translations(text, len(sentences))
        except TranslationParseError as exc:
            if attempt == MAX_RETRIES:
                raise
            _sleep_before_retry(attempt, f"invalid Gemini JSON: {exc}")
        except urllib.error.HTTPError as exc:
            body_text = _read_http_error_body(exc)
            if (
                send_thinking_config
                and not _is_retryable_status(exc.code)
                and _is_thinking_config_error(body_text)
            ):
                USE_THINKING_CONFIG = False
                print(
                    "Gemini rejected thinkingConfig; retrying this request "
                    "without thinkingBudget=0.",
                    file=sys.stderr,
                )
                return translate_batch(
                    sentences,
                    lang,
                    api_key,
                    include_thinking_config=False,
                )
            if not _is_retryable_status(exc.code):
                print(
                    f"Gemini API failed with HTTP {exc.code} {exc.reason}:\n"
                    f"{body_text}",
                    file=sys.stderr,
                )
                raise RuntimeError(
                    f"Gemini API failed with non-retryable HTTP {exc.code}"
                ) from exc
            if attempt == MAX_RETRIES:
                print(
                    f"Gemini API still failing after {MAX_RETRIES} attempts "
                    f"with HTTP {exc.code} {exc.reason}:\n{body_text}",
                    file=sys.stderr,
                )
                raise RuntimeError(
                    f"Gemini API failed after {MAX_RETRIES} attempts "
                    f"with HTTP {exc.code}"
                ) from exc
            _sleep_before_retry(
                attempt,
                f"HTTP {exc.code} {exc.reason}: {body_text}",
            )
        except (TimeoutError, socket.timeout, urllib.error.URLError, OSError) as exc:
            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Gemini request failed after {MAX_RETRIES} attempts: {exc}"
                ) from exc
            _sleep_before_retry(attempt, f"network error: {exc}")
    raise RuntimeError("unreachable")


def count_cached_rows(out_path: str) -> int:
    if not (os.path.exists(out_path) and os.path.getsize(out_path) > 0):
        return 0
    return len(pd.read_csv(out_path, sep="\t"))


def _tsv_safe(text: str) -> str:
    # translations must stay one row per line in the TSV
    return " ".join(str(text).replace("\t", " ").splitlines()).strip()


def append_translated_rows(
    rows: pd.DataFrame,
    translations: list[str],
    out_path: str,
) -> None:
    out = rows.copy()
    out["sentence"] = [_tsv_safe(t) for t in translations]
    write_header = not (os.path.exists(out_path) and os.path.getsize(out_path) > 0)
    out[COLUMNS].to_csv(out_path, sep="\t", index=False, mode="a",
                        header=write_header)


def translate_one_by_one(
    chunk: pd.DataFrame,
    lang: str,
    api_key: str,
    out_path: str,
) -> None:
    failed_guids: list[str] = []
    for row_idx in range(len(chunk)):
        row = chunk.iloc[[row_idx]]
        guid = str(row.iloc[0]["guid"])
        sentence = str(row.iloc[0]["sentence"])
        try:
            translations = translate_batch([sentence], lang, api_key)
        except TranslationParseError as exc:
            failed_guids.append(guid)
            print(
                f"[fallback] guid {guid} failed after single-sentence retry: "
                f"{exc}",
                file=sys.stderr,
            )
            continue
        except Exception as exc:
            print(f"[fallback] guid {guid} failed: {exc}", file=sys.stderr)
            raise

        append_translated_rows(row, translations, out_path)
        print(f"[fallback] appended guid {guid} to {out_path}")

    if failed_guids:
        raise RuntimeError(
            "Fallback translation failed for guid(s): "
            + ", ".join(failed_guids)
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lang", required=True, choices=sorted(LANG_NAMES))
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--limit",
        type=int,
        help="Translate only the first N source rows for a smoke test.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show row/batch counts (incl. resume state) without calling the API.",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be a positive integer")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be a positive integer")

    out_path = OUT_TEMPLATE.format(lang=args.lang)

    df = pd.read_csv(SOURCE_PATH, sep="\t")
    df["guid"] = df["guid"].astype(str)
    source_rows = len(df)
    if args.limit is not None:
        df = df.head(args.limit).copy()

    done: set[str] = set()
    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        done = set(pd.read_csv(out_path, sep="\t")["guid"].astype(str))
        done &= set(df["guid"])

    todo = df[~df["guid"].isin(done)].reset_index(drop=True)
    n_batches = math.ceil(len(todo) / args.batch_size)

    limit_note = (
        f"{len(df)} of {source_rows} rows selected by --limit"
        if args.limit is not None
        else f"{len(df)} rows"
    )
    print(f"[plan] source: {SOURCE_PATH} ({limit_note}) -> {out_path}")
    print(f"[plan] already translated (skipped): {len(done)}")
    print(f"[plan] remaining: {len(todo)} rows in {n_batches} batches "
          f"of <= {args.batch_size} ({GEMINI_MODEL})")

    if args.dry_run:
        print("[dry-run] no API calls made.")
        return

    api_key = load_api_key()
    try:
        for b in range(n_batches):
            chunk = todo.iloc[b * args.batch_size : (b + 1) * args.batch_size]
            try:
                translations = translate_batch(
                    chunk["sentence"].tolist(),
                    args.lang,
                    api_key,
                )
            except TranslationParseError as exc:
                print(
                    f"[batch {b + 1}/{n_batches}] invalid structured JSON after "
                    f"retries: {exc}",
                    file=sys.stderr,
                )
                print("[fallback] retrying batch one sentence at a time.")
                translate_one_by_one(chunk, args.lang, api_key, out_path)
                continue

            append_translated_rows(chunk, translations, out_path)
            print(
                f"[batch {b + 1}/{n_batches}] appended {len(chunk)} rows "
                f"to {out_path}"
            )
    except Exception:
        # Print the traceback first so the resume note below is the last
        # thing on screen, not buried under it.
        traceback.print_exc()
        cached = count_cached_rows(out_path)
        print(
            f"\n[resume] {cached} of {len(df)} rows are already translated and "
            f"cached in {out_path}.\n"
            f"[resume] This run is resumable: rerun the same command and the "
            f"cached rows will be skipped.",
            file=sys.stderr,
        )
        sys.exit(1)

    print(f"[done] {out_path} complete.")


if __name__ == "__main__":
    main()
