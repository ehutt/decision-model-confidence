"""Model runners. Each answers one choice question and returns a common result dict.

Decision models (Jev, Luna) return per-label probabilities in a single call.
Frontier LLMs (Opus 5.5, Sol 6.1) reason first, then return a label and a
self-reported confidence through structured output.
"""

import asyncio
import json
import os
import random
import time
from typing import Any, Awaitable, Callable

Result = dict[str, Any]
Runner = Callable[[dict[str, Any]], Awaitable[Result]]

REASONING_EFFORT = "high"
# Override with the model ID your key has access to, for example GEMINI_DECISION_MODEL=gemini-decision-1.
GEMINI_DECISION_MODEL = os.environ.get("GEMINI_DECISION_MODEL", "gemini-decision-1")
MAX_ATTEMPTS = 6

_clients: dict[str, Any] = {}


def _client(name: str) -> Any:
    if name not in _clients:
        if name == "typesafe":
            from typesafe_sdk import AsyncTypeSafeClient

            _clients[name] = AsyncTypeSafeClient()
        elif name == "openai":
            import openai

            _clients[name] = openai.AsyncOpenAI(timeout=900.0, max_retries=0)
        elif name == "anthropic":
            import anthropic

            _clients[name] = anthropic.AsyncAnthropic(timeout=900.0, max_retries=0)
        elif name == "google":
            from google import genai

            _clients[name] = genai.Client(api_key=os.environ["GOOGLE_GENERATIVE_AI_API_KEY"])
    return _clients[name]


def _is_retryable(error: Exception) -> bool:
    status = getattr(error, "status_code", None)
    if status is None:
        return type(error).__name__ in {
            "APIConnectionError",
            "APITimeoutError",
            "TypeSafeAPIConnectionError",
            "TimeoutError",
            "ReadTimeout",
            "ConnectError",
        }
    return status in (408, 409, 429) or status >= 500


async def _with_retries(call: Callable[[], Awaitable[Any]]) -> Any:
    for attempt in range(MAX_ATTEMPTS):
        try:
            return await call()
        except Exception as error:  # re-raised below unless retryable
            if attempt == MAX_ATTEMPTS - 1 or not _is_retryable(error):
                raise
            await asyncio.sleep(min(60.0, 2.0**attempt + random.random()))
    raise RuntimeError("unreachable")


def _decision_result(
    *, label: str, probabilities: dict[str, float], provider_confidence: Any
) -> Result:
    return {
        "label": label,
        "probabilities": probabilities,
        # Study-wide confidence definition: the probability of the chosen label.
        "confidence": probabilities.get(label),
        "provider_confidence": provider_confidence,
    }


async def run_jev(item: dict[str, Any]) -> Result:
    from typesafe_sdk import Choice

    response = await _with_retries(
        lambda: _client("typesafe").system_one(
            state=item["state"],
            questions={
                "label": Choice(instructions=item["instructions"], criteria=item["choices"])
            },
            model="jev-latest",
        )
    )
    answer = response.choices["label"]
    result = _decision_result(
        label=answer.choice,
        probabilities=dict(answer.probabilities),
        provider_confidence=getattr(answer, "confidence", None),
    )
    usage = getattr(response, "usage", None)
    result["model_id"] = response.model
    result["usage"] = {"input_tokens": getattr(usage, "input_tokens", None)}
    return result


async def run_luna(item: dict[str, Any]) -> Result:
    response = await _with_retries(
        lambda: _client("openai").decisions.create(
            model="gpt-6-luna",
            input=item["state"],
            questions=[
                {
                    "type": "choice",
                    "name": "label",
                    "instructions": item["instructions"],
                    "choices": [
                        {"value": value, "description": description} if description else {"value": value}
                        for value, description in item["choices"].items()
                    ],
                }
            ],
        )
    )
    answer = response.answers[0]
    if answer.type == "refusal":
        return {"label": None, "error": "refusal", "model_id": response.model}
    result = _decision_result(
        label=answer.choice,
        probabilities={option.value: option.probability for option in answer.probabilities},
        provider_confidence=getattr(answer, "confidence", None),
    )
    result["model_id"] = response.model
    result["usage"] = {"input_tokens": response.usage.input_tokens}
    return result


async def run_gemini(item: dict[str, Any]) -> Result:
    """Asks Gemini's decision model. Untested: the endpoint returned 404 for the key available on 2026-11-26."""
    response = await _with_retries(
        lambda: _client("google").aio.decisions.create(
            model=f"models/{GEMINI_DECISION_MODEL}",
            input=item["state"],
            questions={
                "label": {
                    "type": "choice",
                    "instructions": item["instructions"],
                    # Gemini requires a string description for every option.
                    "criteria": {value: description or "" for value, description in item["choices"].items()},
                }
            },
        )
    )
    answer = (response.answers or {}).get("label")
    if answer is None or getattr(answer, "type", None) != "choice":
        return {"label": None, "error": f"no choice answer: {response.prompt_feedback}", "model_id": GEMINI_DECISION_MODEL}
    result = _decision_result(
        label=answer.choice,
        probabilities=dict(answer.probabilities),
        provider_confidence=answer.confidence,
    )
    result["model_id"] = GEMINI_DECISION_MODEL
    result["usage"] = {"input_tokens": getattr(response.usage, "total_input_tokens", None)}
    return result


def to_drop_in(item: dict[str, Any]) -> dict[str, Any]:
    """Reshapes an item the way phoenix-evals sends a classification prompt to a decision model.

    The whole rendered prompt becomes the input, the question carries a fixed generic
    instruction, and the labels have no descriptions.
    """
    choices = "\n".join(f"- {value}: {description}" for value, description in item["choices"].items())
    return {
        **item,
        "state": f"{item['instructions']}\n\n{item['state']}\n\nLabels:\n{choices}",
        "instructions": "Select the single best label for the input.",
        "choices": {value: None for value in item["choices"]},
    }


def reverse_choices(item: dict[str, Any]) -> dict[str, Any]:
    """Lists the answer options in the opposite order. The input text is unchanged."""
    return {**item, "choices": dict(reversed(list(item["choices"].items())))}


def rename_ab_to_xy(item: dict[str, Any]) -> dict[str, Any]:
    """Renames JudgeBench responses and labels from A/B to X/Y, to separate letter bias from position bias."""
    state = item["state"].replace("response_A>", "response_X>").replace("response_B>", "response_Y>")
    instructions = item["instructions"].replace("(A and B)", "(X and Y)")
    choices = {"X": "Response X is the correct response.", "Y": "Response Y is the correct response."}
    return {**item, "state": state, "instructions": instructions, "choices": choices}


XY_TO_AB = {"X": "A", "Y": "B"}


def map_xy_result_to_ab(result: Result) -> Result:
    """Maps an X/Y answer back to A/B so that scoring against the dataset label still works."""
    mapped = dict(result)
    if result.get("label") in XY_TO_AB:
        mapped["label"] = XY_TO_AB[result["label"]]
    if result.get("probabilities"):
        mapped["probabilities"] = {XY_TO_AB.get(key, key): value for key, value in result["probabilities"].items()}
    return mapped


def _llm_prompt(item: dict[str, Any]) -> str:
    choices = "\n".join(
        f"- {value}: {description}" for value, description in item["choices"].items()
    )
    return (
        f"{item['instructions']}\n\n{item['state']}\n\nLabels:\n{choices}\n\n"
        "Work through the problem carefully, then answer with the label and your "
        "confidence: the probability, from 0 to 1, that your label is correct."
    )


def _llm_schema(item: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "label": {"type": "string", "enum": list(item["choices"])},
            "confidence": {"type": "number"},
        },
        "required": ["label", "confidence"],
        "additionalProperties": False,
    }


def _llm_result(*, text: str, model_id: str, usage: dict[str, Any]) -> Result:
    parsed = json.loads(text)
    return {
        "label": parsed["label"],
        "probabilities": None,
        "confidence": parsed["confidence"],
        "provider_confidence": None,
        "model_id": model_id,
        "usage": usage,
    }


async def run_opus(item: dict[str, Any]) -> Result:
    # Thinking is always on for Opus 5.5; effort is the only depth control.
    response = await _with_retries(
        lambda: _client("anthropic").messages.create(
            model="claude-opus-5-5",
            max_tokens=16000,
            output_config={
                "effort": REASONING_EFFORT,
                "format": {"type": "json_schema", "schema": _llm_schema(item)},
            },
            messages=[{"role": "user", "content": _llm_prompt(item)}],
        )
    )
    if response.stop_reason != "end_turn":
        return {
            "label": None,
            "error": f"stop_reason={response.stop_reason}",
            "model_id": response.model,
        }
    text = next(block.text for block in response.content if block.type == "text")
    return _llm_result(
        text=text,
        model_id=response.model,
        usage={
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        },
    )


async def run_sol(item: dict[str, Any]) -> Result:
    response = await _with_retries(
        lambda: _client("openai").responses.create(
            model="gpt-6.1-sol",
            input=_llm_prompt(item),
            reasoning={"effort": REASONING_EFFORT},
            text={
                "format": {
                    "type": "json_schema",
                    "name": "verdict",
                    "schema": _llm_schema(item),
                    "strict": True,
                }
            },
        )
    )
    if response.status != "completed":
        return {"label": None, "error": f"status={response.status}", "model_id": response.model}
    return _llm_result(
        text=response.output_text,
        model_id=response.model,
        usage={
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
        },
    )


RUNNERS: dict[str, Runner] = {
    "jev": run_jev,
    "luna": run_luna,
    "gemini": run_gemini,
    "opus-5.5": run_opus,
    "sol-6.1": run_sol,
}
REQUESTED_MODEL_IDS = {
    "jev": "jev-latest",
    "luna": "gpt-6-luna",
    "gemini": GEMINI_DECISION_MODEL,
    "opus-5.5": "claude-opus-5-5",
    "sol-6.1": "gpt-6.1-sol",
}


async def run_timed(model: str, item: dict[str, Any]) -> Result:
    started = time.monotonic()
    result = await RUNNERS[model](item)
    result["latency_s"] = round(time.monotonic() - started, 3)
    return result


if __name__ == "__main__":
    import sys

    dataset, model, count = sys.argv[1], sys.argv[2], int(sys.argv[3])
    with open(f"data/{dataset}.jsonl") as f:
        items = [json.loads(line) for line in f][:count]

    async def main() -> None:
        for item in items:
            result = await run_timed(model, item)
            print(item["id"], "expected", item["expected"], "->", json.dumps(result))

    assert os.environ.get("OPENAI_API_KEY"), "set the model API keys in the environment"
    asyncio.run(main())
