"""Check the factual claims in an answer against a supplied policy."""

import argparse
import json
import os
import re
from functools import cache
from pathlib import Path

from deadlines import check_deadline


MODEL_ID = "lytang/MiniCheck-Flan-T5-Large"
MODEL_REVISION = "9695d056fa6916aa428533a540c03caa6a8b78cf"
MAX_INPUT_TOKENS = 2048
SENTENCE_BOUNDARY = re.compile(r"\n+|(?<=[.!?])[ \t]+")
# Look for an explicit second clause after a comma and conjunction.
CLAUSE_BOUNDARY = re.compile(
    r",\s+(?:and|but)\s+"
    r"(?=[^.!?,\n]+\b(?:is|are|can|may|must|will|do|does|has|have)\b)",
    re.IGNORECASE,
)
SMALL_NUMBERS = dict(zip("zero one two three four five six seven eight nine ten".split(), range(11)))
NUMBER_WORD = re.compile(r"\b(?:" + "|".join(SMALL_NUMBERS) + r")(?=\s+(?:hours?|days?|weeks?)\b)")


def split_claims(text):
    return [
        part.strip()
        for sentence in SENTENCE_BOUNDARY.split(text)
        for part in CLAUSE_BOUNDARY.split(sentence)
        if part.strip()
    ]


def normalized(text):
    text = " ".join(text.casefold().split()).rstrip(".!?")
    return NUMBER_WORD.sub(lambda match: str(SMALL_NUMBERS[match[0]]), text)


def exact_match_scores(reference, claims):
    sentences = {normalized(sentence) for sentence in SENTENCE_BOUNDARY.split(reference)}
    return [float(normalized(claim) in sentences) for claim in claims]


class MiniCheck:
    def __init__(self):
        os.environ.setdefault("DISABLE_SAFETENSORS_CONVERSION", "1")
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, revision=MODEL_REVISION)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_ID, revision=MODEL_REVISION).eval()

    def __call__(self, reference, claims):
        # Follow MiniCheck's published T5 input format and label token IDs.
        separator = self.tokenizer.eos_token
        scores = []
        for start in range(0, len(claims), 8):
            prompts = [f"predict: {reference}{separator}{claim}" for claim in claims[start : start + 8]]
            inputs = self.tokenizer(prompts, padding=True, return_tensors="pt")
            if inputs.input_ids.shape[1] > MAX_INPUT_TOKENS:
                raise ValueError(f"Policy and claim exceed MiniCheck's {MAX_INPUT_TOKENS}-token limit.")
            decoder_start = inputs.input_ids.new_full(
                (len(prompts), 1), self.model.config.decoder_start_token_id
            )
            with self.torch.inference_mode():
                logits = self.model(**inputs, decoder_input_ids=decoder_start).logits
                support = logits[:, 0, [3, 209]].softmax(dim=-1)[:, 1]
            scores.extend(support.tolist())
        return scores


def check_answer(reference, answer, score_claims, *, use_deadlines=False):
    """Return one verdict per claim in answer order."""
    if not reference.strip():
        raise ValueError("The reference policy is empty.")
    claims = split_claims(answer)
    if not claims:
        raise ValueError("The answer is empty.")
    results = []
    pending = []
    for claim in claims:
        result = {"claim": claim}
        decision = check_deadline(reference, claim) if use_deadlines else None
        if decision is None:
            pending.append(result)
        else:
            result.update(
                verdict="supported" if decision.supported else "unsupported",
                method="deadline", evidence=decision.evidence, explanation=decision.explanation,
            )
        results.append(result)
    if pending:
        scores = score_claims(reference.strip(), [item["claim"] for item in pending])
        for result, score in zip(pending, scores, strict=True):
            result.update(verdict="supported" if score > 0.5 else "unsupported", support_score=score)
            if use_deadlines:
                result["method"] = "minicheck"
    return results


def evaluate(path, score_claims, *, use_deadlines=False):
    suite = json.loads(path.read_text(encoding="utf-8"))
    correct = 0
    for case in suite["cases"]:
        results = check_answer(
            suite["policies"][case["policy"]], case["answer"], score_claims,
            use_deadlines=use_deadlines,
        )
        actual = [[item["claim"], item["verdict"]] for item in results]
        passed = actual == case["expected"]
        correct += passed
        print(f"{'PASS' if passed else 'FAIL'}  {case['name']}")
        for item in results:
            detail = item.get("explanation")
            if detail is None:
                detail = f"{item['support_score']:.4f}"
            print(f"  {item['verdict']} ({detail})  {item['claim']}")
        if not passed:
            print(f"  Expected {json.dumps(case['expected'], ensure_ascii=False)}")
    print(f"\n{correct}/{len(suite['cases'])} cases matched")
    return int(correct != len(suite["cases"]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("hybrid", "minicheck", "exact"), default="hybrid")
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Check an answer against a policy file")
    check.add_argument("policy", type=Path)
    check.add_argument("answer", type=Path)
    demo = commands.add_parser("demo", help="Compare verdicts with the labeled workshop cases")
    demo.add_argument("suite", type=Path, nargs="?", default=Path(__file__).with_name("examples.json"))
    args = parser.parse_args()

    # Load the checkpoint only when a claim needs a model verdict.
    load_model = cache(MiniCheck)

    def model_scores(reference, claims):
        return load_model()(reference, claims)

    score_claims = exact_match_scores if args.backend == "exact" else model_scores
    use_deadlines = args.backend == "hybrid"
    try:
        if args.command == "demo":
            return evaluate(args.suite, score_claims, use_deadlines=use_deadlines)
        reference = args.policy.read_text(encoding="utf-8-sig")
        answer = args.answer.read_text(encoding="utf-8-sig")
        results = check_answer(reference, answer, score_claims, use_deadlines=use_deadlines)
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0
    except ImportError as exc:
        parser.exit(2, f"MiniCheck requires the model dependencies. Run with `uv run --extra model`.\n{exc}\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(2, f"Grounding check failed: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
