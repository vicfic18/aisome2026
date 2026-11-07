#!/usr/bin/env python3
"""Batch Gemini augmentation for FIRE climate-change stance data.

One Gemini call processes a batch of seeds. Gemini generates five English
paraphrases, a *new* soft-label distribution, and a confidence for each. The
original human soft labels are never copied into
synthetic targets: they are retained only as provenance and a divergence audit.

Example
-------
python scripts/llm_augmentation.py --input data/processed/train.parquet --text-column text \
  --label-column hard_label --raw-response-dir raw_gemini --output data/processed/train_augmented.parquet
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd


LOG = logging.getLogger("llm_augmentation")


@dataclass(frozen=True)
class Candidate:
    seed_id: str
    seed_text: str
    text: str
    label: str
    stance_prob: dict[str, float]
    confidence: float
    seed_soft_prob: dict[str, float] | None


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/processed/train_augmented.parquet"))
    parser.add_argument("--text-column", default="text")
    parser.add_argument("--label-column", default="hard_label")
    parser.add_argument("--soft-label-columns", nargs=3, metavar=("FAVOUR", "AGAINST", "NONE"),
                        default=["favor_p", "against_p", "none_p"],
                        help="Human soft-label columns, retained as audit provenance only")
    parser.add_argument("--api-key", default=os.environ.get("GEMINI_API_KEY"))
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--batch-size", type=int, default=20)
    parser.add_argument("--variants-per-seed", type=int, default=5)
    parser.add_argument("--oversample", type=float, default=1.5)
    parser.add_argument("--target-per-class", type=int,
                        help="Final count per class; default: current largest class")
    parser.add_argument("--min-request-delay", type=float, default=1.0)
    parser.add_argument("--max-retries", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--raw-response-dir", type=Path,
                        help="Save every raw Gemini response before parsing")
    parser.add_argument("--print-gemini-response", action="store_true",
                        help="Print every raw Gemini response before parsing")
    parser.add_argument("--debug-first-response", action="store_true",
                        help="Make one request, print and save the raw response, then exit")
    parser.add_argument("--min-similarity", type=float, default=0.70)
    parser.add_argument("--max-similarity", type=float, default=0.97)
    parser.add_argument("--min-entailment", type=float, default=0.90)
    parser.add_argument("--max-soft-label-jsd", type=float,
                        help="Optional Jensen-Shannon-divergence limit versus seed human soft labels")
    parser.add_argument("--embedding-model", default="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    parser.add_argument("--nli-model", default="cross-encoder/nli-deberta-v3-base")
    parser.add_argument("--skip-model-filters", action="store_true",
                        help="Skip local SBERT and NLI checks; debugging only")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".parquet", ".pq"}:
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    raise ValueError("--input must be a CSV or Parquet file")


def clamp_probability(value: Any) -> float:
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


def normalize_probabilities(values: dict[str, Any], labels: Sequence[str]) -> dict[str, float] | None:
    cleaned = {label: clamp_probability(values.get(label)) for label in labels}
    total = sum(cleaned.values())
    if total <= 0:
        return None
    return {label: value / total for label, value in cleaned.items()}


def response_schema(labels: Sequence[str]) -> dict[str, Any]:
    """Build an exact schema after reading the dataset's actual class strings."""
    probability_schema = {
        "type": "object",
        "properties": {label: {"type": "number"} for label in labels},
        "required": list(labels),
    }
    variant = {
        "type": "object",
        "properties": {
            "text": {"type": "string"},
            "target_label": {"type": "string", "enum": list(labels)},
            "stance_prob": probability_schema,
            "confidence": {"type": "number"},
        },
        "required": ["text", "target_label", "stance_prob", "confidence"],
    }
    return {
        "type": "object",
        "properties": {
            "items": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}, "variants": {"type": "array", "items": variant}},
                    "required": ["id", "variants"],
                },
            }
        },
        "required": ["items"],
    }


def make_prompt(seeds: Sequence[dict[str, str]], labels: Sequence[str], variants: int) -> str:
    return f"""You are creating benchmark-quality data for climate-change stance detection.

For every seed below, generate exactly {variants} English paraphrases. Preserve the seed's target stance and factual
meaning, including sarcasm, emotion, and implicit meaning. Use genuinely varied syntax and colloquial YouTube
language. Do not add facts, change stance, or generate duplicates.

For EACH variant independently estimate the stance probability distribution. These are model soft labels, not copies
of any annotator labels: provide a probability for each allowed class, summing to 1. The allowed labels are exactly:
{json.dumps(list(labels), ensure_ascii=False)}.

Return JSON only. No Markdown, explanations, or text outside this exact structure:
{{"items":[{{"id":"seed id","variants":[{{"text":"English paraphrase","target_label":"one allowed label","stance_prob":{{"Favour":0.0,"Against":0.0,"None":0.0}},"confidence":0.0}}]}}]}}

Seeds:
{json.dumps(list(seeds), ensure_ascii=False)}"""


def save_raw(text: str, directory: Path | None, batch_number: int, print_response: bool) -> None:
    if print_response:
        print(f"\n{'=' * 28} RAW GEMINI RESPONSE: BATCH {batch_number} {'=' * 28}\n{text}\n{'=' * 78}\n")
    if directory:
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"batch_{batch_number:03d}.json").write_text(text, encoding="utf-8")


def call_gemini(client: Any, model: str, prompt: str, schema: dict[str, Any], retries: int,
                raw_directory: Path | None, batch_number: int, print_response: bool) -> dict[str, Any]:
    from google.genai import types

    for attempt in range(retries + 1):
        try:
            response = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.7,
                    response_mime_type="application/json",
                    response_json_schema=schema,
                    max_output_tokens=32768,
                ),
            )
            raw = response.text or ""
            save_raw(raw, raw_directory, batch_number, print_response)
            parsed = json.loads(raw)
            if not isinstance(parsed, dict) or not isinstance(parsed.get("items"), list):
                raise ValueError("response is valid JSON but does not contain an items list")
            return parsed
        except (json.JSONDecodeError, ValueError) as error:
            if attempt == retries:
                raise RuntimeError(f"Gemini returned invalid structured JSON after {retries + 1} attempts") from error
            delay = min(30.0, 2 ** attempt + random.random())
            LOG.warning("Malformed Gemini JSON for batch %s; retrying in %.1fs (%s/%s)",
                        batch_number, delay, attempt + 1, retries)
            time.sleep(delay)
        except Exception as error:
            code = getattr(error, "status_code", None) or getattr(error, "code", None)
            retryable = code in {429, 500, 502, 503, 504} or "quota" in str(error).lower() or "rate" in str(error).lower()
            if not retryable or attempt == retries:
                raise
            delay = min(60.0, 2 ** attempt + random.random())
            LOG.warning("Gemini request failed (%s); retrying in %.1fs (%s/%s)", code, delay, attempt + 1, retries)
            time.sleep(delay)
    raise AssertionError("unreachable")


def parse_candidates(payload: dict[str, Any], seeds: Sequence[dict[str, Any]], labels: Sequence[str]) -> tuple[list[Candidate], Counter[str]]:
    expected = {seed["id"]: seed for seed in seeds}
    candidates: list[Candidate] = []
    rejected: Counter[str] = Counter()
    for item in payload["items"]:
        if not isinstance(item, dict) or str(item.get("id")) not in expected:
            rejected["unknown_seed_id"] += 1
            continue
        seed = expected[str(item["id"])]
        variants = item.get("variants")
        if not isinstance(variants, list):
            rejected["missing_variants"] += 1
            continue
        for variant in variants:
            if not isinstance(variant, dict):
                rejected["non_object_variant"] += 1
                continue
            text = str(variant.get("text", "")).strip()
            if not text:
                rejected["empty_text"] += 1
                continue
            if variant.get("target_label") != seed["label"]:
                rejected["stance_label_mismatch"] += 1
                continue
            probabilities = normalize_probabilities(variant.get("stance_prob", {}), labels)
            if probabilities is None:
                rejected["invalid_stance_prob"] += 1
                continue
            candidates.append(Candidate(str(seed["id"]), seed["text"], text, seed["label"], probabilities,
                                        clamp_probability(variant.get("confidence")), seed.get("human_soft_prob")))
    return candidates, rejected


def jensen_shannon(first: dict[str, float], second: dict[str, float]) -> float:
    midpoint = {key: (first[key] + second[key]) / 2 for key in first}
    def kl(distribution: dict[str, float], reference: dict[str, float]) -> float:
        return sum(value * math.log2(value / reference[key]) for key, value in distribution.items() if value > 0)
    return (kl(first, midpoint) + kl(second, midpoint)) / 2


class Validators:
    def __init__(self, embedding_model: str, nli_model: str):
        from sentence_transformers import CrossEncoder, SentenceTransformer
        self.embedder = SentenceTransformer(embedding_model)
        self.nli = CrossEncoder(nli_model)

    def similarity(self, first: list[str], second: list[str]) -> list[float]:
        vectors = self.embedder.encode(first + second, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return [float((vectors[index] * vectors[index + len(first)]).sum()) for index in range(len(first))]

    def entailment(self, premises: list[str], hypotheses: list[str]) -> list[float]:
        scores = self.nli.predict(list(zip(premises, hypotheses)), apply_softmax=True)
        labels = self.nli.model.config.id2label
        entailment_index = next((int(index) for index, name in labels.items() if "entail" in name.lower()), None)
        if entailment_index is None:
            raise RuntimeError(f"NLI model has no entailment label: {labels}")
        return [float(row[entailment_index]) for row in scores]


def select_seeds(frame: pd.DataFrame, args: argparse.Namespace, target: int, rng: random.Random,
                 soft_columns: list[str] | None) -> dict[str, list[dict[str, Any]]]:
    planned: dict[str, list[dict[str, Any]]] = {}
    for label, group in frame.groupby(args.label_column, sort=False):
        shortfall = max(0, target - len(group))
        if not shortfall:
            continue
        seed_count = math.ceil(math.ceil(shortfall * args.oversample) / args.variants_per_seed)
        columns = [args.text_column, args.label_column] + (soft_columns or [])
        rows = group[columns].to_dict("records")
        selected = [rng.choice(rows) for _ in range(seed_count)]
        seeds = []
        for index, row in enumerate(selected):
            human = None
            if soft_columns:
                human = normalize_probabilities({"Favour": row[soft_columns[0]], "Against": row[soft_columns[1]], "None": row[soft_columns[2]]},
                                                ["Favour", "Against", "None"])
            seeds.append({"id": f"{label}-{index}", "text": str(row[args.text_column]).strip(), "label": str(row[args.label_column]),
                          "human_soft_prob": human})
        planned[str(label)] = seeds
    return planned


def main() -> None:
    args = arguments()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.batch_size < 1 or args.variants_per_seed < 1 or args.oversample < 1:
        raise ValueError("batch-size, variants-per-seed, and oversample must be positive")
    frame = read_table(args.input).copy()
    required = {args.text_column, args.label_column}
    if missing := required - set(frame.columns):
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    frame = frame.dropna(subset=[args.text_column, args.label_column]).copy()
    frame[args.text_column] = frame[args.text_column].astype(str).str.strip()
    frame = frame[frame[args.text_column] != ""]
    frame[args.label_column] = frame[args.label_column].astype(str)
    labels = list(frame[args.label_column].drop_duplicates())
    if len(labels) != 3:
        raise ValueError(f"Expected exactly three stance labels; found {labels}")
    soft_columns = args.soft_label_columns if all(column in frame for column in args.soft_label_columns) else None
    if args.soft_label_columns and soft_columns is None:
        raise ValueError(f"Missing human soft-label columns: {args.soft_label_columns}")
    counts = Counter(frame[args.label_column])
    target = args.target_per_class or max(counts.values())
    plan = select_seeds(frame, args, target, random.Random(args.seed), soft_columns)
    calls = sum(math.ceil(len(seeds) / args.batch_size) for seeds in plan.values())
    LOG.info("Class counts: %s; target per class: %s", dict(counts), target)
    LOG.info("Plan: %s seed comments in %s Gemini calls", sum(map(len, plan.values())), calls)
    if args.dry_run or not plan:
        return
    if not args.api_key:
        raise ValueError("Set GEMINI_API_KEY or pass --api-key")
    from google import genai
    client, schema = genai.Client(api_key=args.api_key), response_schema(labels)
    candidates: list[Candidate] = []
    previous_request, batch_number = 0.0, 0
    for label, seeds in plan.items():
        for offset in range(0, len(seeds), args.batch_size):
            batch_number += 1
            batch = seeds[offset:offset + args.batch_size]
            delay = args.min_request_delay - (time.monotonic() - previous_request)
            if delay > 0:
                time.sleep(delay)
            payload = call_gemini(client, args.model, make_prompt(batch, labels, args.variants_per_seed), schema,
                                  args.max_retries, args.raw_response_dir, batch_number,
                                  args.print_gemini_response or args.debug_first_response)
            previous_request = time.monotonic()
            if args.debug_first_response:
                LOG.info("First raw Gemini response printed/saved; exiting without parsing or writing data.")
                return
            accepted, rejected = parse_candidates(payload, batch, labels)
            candidates.extend(accepted)
            LOG.info("Batch %s (%s): accepted=%s; rejected=%s", batch_number, label, len(accepted), dict(rejected))
    if not candidates:
        raise RuntimeError("No Gemini candidates passed JSON/stance validation. Raw responses are available for inspection; no local models were downloaded.")
    data = pd.DataFrame([{
        "seed_id": item.seed_id, "seed_text": item.seed_text, "text": item.text,
        "hard_label": item.label, "gemini_confidence": item.confidence,
        "gemini_stance_prob": json.dumps(item.stance_prob), "human_seed_stance_prob": json.dumps(item.seed_soft_prob),
        "favor_p": item.stance_prob.get("Favour"), "against_p": item.stance_prob.get("Against"), "none_p": item.stance_prob.get("None"),
    } for item in candidates]).drop_duplicates(subset=["text", "hard_label"])
    if soft_columns:
        data["soft_label_jsd"] = [jensen_shannon(json.loads(model), json.loads(human)) if human != "null" else float("nan")
                                  for model, human in zip(data.gemini_stance_prob, data.human_seed_stance_prob)]
        if args.max_soft_label_jsd is not None:
            data = data[data.soft_label_jsd <= args.max_soft_label_jsd].copy()
    if args.skip_model_filters:
        data["semantic_similarity"] = data["nli_entailment"] = 1.0
    else:
        LOG.info("Loading SBERT and DeBERTa validation models")
        validator = Validators(args.embedding_model, args.nli_model)
        data["semantic_similarity"] = validator.similarity(data.seed_text.tolist(), data.text.tolist())
        data["nli_entailment"] = validator.entailment(data.seed_text.tolist(), data.text.tolist())
        data = data[data.semantic_similarity.between(args.min_similarity, args.max_similarity) & (data.nli_entailment >= args.min_entailment)].copy()
    if data.empty:
        raise RuntimeError("All candidates were filtered out; no output was written. Review raw responses and thresholds.")
    data["quality_score"] = 0.45 * data.semantic_similarity.fillna(1) + 0.35 * data.nli_entailment.fillna(1) + 0.20 * data.gemini_confidence
    chosen = []
    for label, current in counts.items():
        chosen.append(data[data.hard_label == label].nlargest(max(0, target - current), "quality_score"))
    synthetic = pd.concat(chosen, ignore_index=True)
    synthetic = synthetic.rename(columns={"text": args.text_column, "hard_label": args.label_column})
    synthetic["is_synthetic"] = True
    original = frame.copy()
    original["is_synthetic"] = False
    for column in set(synthetic.columns) - set(original.columns):
        original[column] = pd.NA
    for column in set(original.columns) - set(synthetic.columns):
        synthetic[column] = pd.NA
    output = pd.concat([original[synthetic.columns], synthetic], ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() in {".parquet", ".pq"}:
        output.to_parquet(args.output, index=False)
    elif args.output.suffix.lower() == ".csv":
        output.to_csv(args.output, index=False)
    else:
        raise ValueError("--output must end in .parquet, .pq, or .csv")
    LOG.info("Wrote %s original and %s synthetic rows to %s", len(original), len(synthetic), args.output)


if __name__ == "__main__":
    main()
