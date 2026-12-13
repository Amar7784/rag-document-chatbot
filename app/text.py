"""Tiny, dependency-free text helpers shared by the TF-IDF embedder and the extractive answerer."""
import re

STOP_WORDS = set(
    """a an the and or of to in on for with is are was were be been it its this that these those
    what which who whom how when where why do does did can could should would will i you we they my
    your our their me us them about from at by as if not no any all some there here than then so
    please tell know get much many has have had into out up""".split()
)


def stem(word: str) -> str:
    """Very light stemming: plans -> plan, policies -> policy, refunded -> refund."""
    for suffix, repl in (("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            if suffix == "es" and not word.endswith(("ses", "xes", "zes", "ches", "shes")):
                continue
            return word[: -len(suffix)] + repl
    return word


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [stem(w) for w in words if w not in STOP_WORDS and len(w) > 1]
