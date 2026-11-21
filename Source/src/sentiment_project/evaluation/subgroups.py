"""Frozen lexical flags for descriptive negation and contrast analysis."""

import re


NEGATION = re.compile(r"(?<![가-힣])(?:안(?!타까|은|에|쪽|으로)|못)(?=[가-힣\s])|않|없|아니|별로|싫")
CONTRAST = re.compile(r"하지만|그러나|그런데|그렇지만|그치만|반면|지만")


def flags(text):
    return {"negation": bool(NEGATION.search(text)), "contrast": bool(CONTRAST.search(text))}


def groups(text):
    found = flags(text)
    return ["all", *(name for name, present in found.items() if present),
            *(["both"] if all(found.values()) else ["neither"] if not any(found.values()) else [])]
