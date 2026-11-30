"""Run one model on one study dataset as a Phoenix experiment.

Usage: run_experiment.py <dataset> <model> [--limit N] [--concurrency N] [--tag TAG] [--label-only]

Model outputs are cached in results/<dataset>/<model><tag>.jsonl so a rerun
replays finished items instead of calling the model again.
"""

import argparse
import asyncio
import json
import os
import pathlib
from typing import Any

import httpx
from models import (
    LLM_REASONING_EFFORTS,
    REQUESTED_MODEL_IDS,
    map_xy_result_to_ab,
    rename_ab_to_xy,
    reverse_choices,
    run_timed,
    to_drop_in,
)
from phoenix.client import AsyncClient

PHOENIX_BASE_URL = os.environ.get("PHOENIX_BASE_URL", "http://localhost:6006")
PHOENIX_DATASET_NAMES = {
    "judgebench": "decision-confidence/judgebench-both-orders",
    "proofwriter": "decision-confidence/proofwriter-owa-depth5",
    "halubench": "decision-confidence/halubench-sample",
    "halubench-extra": "decision-confidence/halubench-extra-sample",
}
DATASET_DESCRIPTIONS = {
    "judgebench": (
        "JudgeBench (ScalerLab, 620 response pairs with objective correctness labels), "
        "each pair shown in both A/B orders. Task: pick the correct response."
    ),
    "proofwriter": (
        "ProofWriter OWA depth-5 test split, 30 items per (proof depth 0-5 x label). "
        "Labels come from a theorem prover. Task: True / False / Unknown."
    ),
    "halubench": (
        "HaluBench (PatronusAI) faithfulness benchmark, 50 items per (source dataset x label). "
        "Task: is the answer faithful to the document, PASS or FAIL."
    ),
    "halubench-extra": (
        "HaluBench (PatronusAI) faithfulness benchmark, up to 170 more items per (source dataset x label), "
        "none of them in the first sample. Task: is the answer faithful to the document, PASS or FAIL."
    ),
}


def load_items(dataset: str) -> list[dict[str, Any]]:
    with open(f"data/{dataset}.jsonl") as f:
        return [json.loads(line) for line in f]


async def get_or_create_phoenix_dataset(client: AsyncClient, dataset: str, items: list[dict[str, Any]]) -> Any:
    name = PHOENIX_DATASET_NAMES[dataset]
    try:
        return await client.datasets.get_dataset(dataset=name)
    except (ValueError, httpx.HTTPStatusError):
        return await client.datasets.create_dataset(
            name=name,
            dataset_description=DATASET_DESCRIPTIONS[dataset],
            inputs=[
                {"state": item["state"], "instructions": item["instructions"], "choices": item["choices"]}
                for item in items
            ],
            outputs=[{"label": item["expected"]} for item in items],
            metadata=[{"item_id": item["id"], **item["metadata"]} for item in items],
        )


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=sorted(PHOENIX_DATASET_NAMES))
    parser.add_argument("model", choices=sorted(REQUESTED_MODEL_IDS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--tag", default="", help="suffix for a repeat run, for example -rep2")
    parser.add_argument("--drop-in", action="store_true", help="send the prompt the way phoenix-evals does")
    parser.add_argument(
        "--variant",
        choices=["reversed", "xy"],
        default=None,
        help="reversed: list the answer options in the opposite order. xy: rename JudgeBench A/B to X/Y",
    )
    parser.add_argument(
        "--label-only",
        action="store_true",
        help="ask an LLM for the label with no self-reported confidence; use --tag=1 to --tag=5 for repeats",
    )
    args = parser.parse_args()

    is_llm = args.model in LLM_REASONING_EFFORTS
    if args.label_only and not is_llm:
        parser.error("--label-only applies to LLMs only")
    items = load_items(args.dataset)
    if args.label_only:
        args.tag = f"-vote{args.tag}"
    if args.drop_in:
        args.tag = f"-dropin{args.tag}"
    if args.variant:
        args.tag = f"-{args.variant}{args.tag}"
    cache_path = pathlib.Path(f"results/{args.dataset}/{args.model}{args.tag}.jsonl")
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        with open(cache_path) as f:
            for line in f:
                row = json.loads(line)
                cache[row["id"]] = row["result"]
    cache_lock = asyncio.Lock()

    client = AsyncClient(base_url=PHOENIX_BASE_URL)
    phoenix_dataset = await get_or_create_phoenix_dataset(client, args.dataset, items)

    async def task(example: Any) -> dict[str, Any]:
        item_id = example["metadata"]["item_id"]
        if item_id in cache:
            return cache[item_id]
        item = {"id": item_id, **example["input"]}
        if args.variant == "reversed":
            item = reverse_choices(item)
        elif args.variant == "xy":
            item = rename_ab_to_xy(item)
        if args.drop_in:
            item = to_drop_in(item)
        if args.label_only:
            item = {**item, "label_only": True}
        result = await run_timed(args.model, item)
        if args.variant == "xy":
            result = map_xy_result_to_ab(result)
        async with cache_lock:
            cache[item_id] = result
            with open(cache_path, "a") as f:
                f.write(json.dumps({"id": item_id, "result": result}) + "\n")
        return result

    def correct(output: dict[str, Any], expected: dict[str, Any]) -> bool:
        return output.get("label") == expected["label"]

    def confidence(output: dict[str, Any]) -> float:
        return float(output.get("confidence") or 0.0)

    if not is_llm:
        confidence_definition = "probability of chosen label"
    elif args.label_only:
        confidence_definition = "none (label only)"
    else:
        confidence_definition = "self-reported"
    evaluators: dict[str, Any] = {"correct": correct}
    if not args.label_only:
        evaluators["confidence"] = confidence
    await client.experiments.run_experiment(
        dataset=phoenix_dataset,
        task=task,
        evaluators=evaluators,
        experiment_name=f"{args.model}{args.tag}",
        experiment_description=(
            f"{REQUESTED_MODEL_IDS[args.model]} on {args.dataset}; "
            + (f"LLM, {confidence_definition} confidence" if is_llm else "decision model, native choice question")
        ),
        experiment_metadata={
            "study": "decision-model-confidence",
            "model": REQUESTED_MODEL_IDS[args.model],
            "kind": "llm" if is_llm else "decision",
            "reasoning_effort": LLM_REASONING_EFFORTS.get(args.model),
            "confidence_definition": confidence_definition,
            "prompt_form": "drop-in (phoenix-evals style)" if args.drop_in else "native",
            "variant": args.variant,
        },
        dry_run=args.limit if args.limit else False,
        concurrency=args.concurrency,
        timeout=900,
        retries=1,
    )


if __name__ == "__main__":
    asyncio.run(main())
