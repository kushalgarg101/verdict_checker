"""Compare an exact lead time with an explicitly bounded policy duration."""

import operator
import re
from dataclasses import dataclass
from fractions import Fraction


WORD_VALUES = {
    word: value for value, word in enumerate(
        "zero one two three four five six seven eight nine ten eleven twelve".split()
    )
}
MINUTES = {"minute": 1, "hour": 60, "day": 1440, "week": 10080}
COMPARISONS = {
    "at least": (">=", operator.ge),
    "more than": (">", operator.gt),
    "at most": ("<=", operator.le),
    "less than": ("<", operator.lt),
}
NUMBER = r"(?P<number>\d+(?:\.\d+)?|" + "|".join(WORD_VALUES) + ")"
DURATION = NUMBER + r" (?P<unit>minute|hour|day|week)s?"
BOUND = r"(?P<bound>at least|more than|at most|less than)"
ACTION = r"(?P<action>cancel|reschedule|return|renew|transfer)"
NOUN = r"[a-z]+(?: [a-z]+){0,2}"
TARGET = r"(?:a|an|the) (?P<target>" + NOUN + r")"
EVENT = r"(?P<direction>before|after) (?:the )?(?P<event>" + NOUN + ")"
PERMISSION = r"(?:you|customers) (?:can|may) " + ACTION + " " + TARGET + " "
POINT = re.compile(PERMISSION + DURATION + " " + EVENT)
WINDOW = re.compile(PERMISSION + BOUND + " " + DURATION + " " + EVENT)
NOTICE = re.compile(
    r"(?:you|customers) must give " + BOUND + " " + DURATION
    + r"(?:'s|')? notice to " + ACTION + " " + TARGET
)
# A policy may also describe a different action on the same object. Track
# its event as context for bare notice periods. "Up to" has ambiguous
# direction in deadline prose, so it cannot decide a claim about that action.
UP_TO = re.compile(PERMISSION + r"(?:to another person )?up to " + DURATION + " " + EVENT)


def words(text):
    return " ".join(text.casefold().replace("’", "'").split()).removesuffix(".")


def minutes(match):
    number = match["number"]
    value = WORD_VALUES[number] if number in WORD_VALUES else Fraction(number)
    return value * MINUTES[match["unit"]]


@dataclass(frozen=True)
class DeadlineDecision:
    supported: bool
    evidence: str
    explanation: str


def check_deadline(reference, claim):
    """Return None when the reference or claim exceeds the supported grammar."""
    point = POINT.fullmatch(words(claim))
    if not point:
        return None

    candidates = []
    events = set()
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", reference.strip()):
        if not sentence.strip():
            continue
        text = words(sentence)
        rule = WINDOW.fullmatch(text) or NOTICE.fullmatch(text) or UP_TO.fullmatch(text)
        if not rule:
            # An unparsed sentence might narrow or override a permission.
            return None
        if rule.re is not NOTICE and point["target"].split()[-1] == rule["target"].split()[-1]:
            events.add(rule["event"])
        if rule["action"] == point["action"]:
            if rule["target"] == point["target"]:
                candidates.append((rule, sentence.strip()))
            elif (
                rule["target"].endswith(" " + point["target"])
                or point["target"].endswith(" " + rule["target"])
            ):
                return None  # General and specific scopes can both apply.

    if len(candidates) != 1:
        return None
    rule, evidence = candidates[0]
    if rule.re is UP_TO:
        return None
    if rule.re is NOTICE:
        # Interpret advance notice relative to the one event named for this
        # type of object. Without that context the anchor is ambiguous.
        if point["direction"] != "before" or events != {point["event"]}:
            return None
    elif rule["direction"] != point["direction"] or rule["event"] != point["event"]:
        return None
    actual, limit = minutes(point), minutes(rule)
    symbol, compare = COMPARISONS[rule["bound"]]
    return DeadlineDecision(
        compare(actual, limit), evidence,
        f"{point['action']} {point['target']}: test {actual} {symbol} {limit} minutes "
        f"{point['direction']} {point['event']}.",
    )
