"""Runnable clinical NLP demo: entity extraction, negation and dosage parsing.

Public demo only: the notes in ``NOTES`` are synthetic and the vocabularies are
small illustrative lists, not a clinical terminology. No downloads, no PHI.

Pipeline (same stages as production, simplified):
    normalise -> sentence split -> dictionary NER (conditions, medications)
    -> dosage/frequency parsing -> NegEx-style negation -> structured JSON
and an evaluation of precision/recall against hand-labelled gold entities.

Usage:
    python nlp_demo.py "Pt denies chest pain. Started metformin 500 mg BID for diabetes."
    python nlp_demo.py --eval
"""
from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass

CONDITIONS = {
    "type 2 diabetes": ["type 2 diabetes", "t2dm", "diabetes mellitus", "diabetes"],
    "hypertension": ["hypertension", "htn", "high blood pressure"],
    "chest pain": ["chest pain"],
    "shortness of breath": ["shortness of breath", "sob", "dyspnea"],
    "pneumonia": ["pneumonia"],
    "atrial fibrillation": ["atrial fibrillation", "afib", "a-fib"],
    "fever": ["fever", "febrile"],
    "chronic kidney disease": ["chronic kidney disease", "ckd"],
}
MEDICATIONS = ["metformin", "lisinopril", "insulin glargine", "atorvastatin", "warfarin", "apixaban",
               "furosemide", "amoxicillin", "aspirin"]
NEGATION_TRIGGERS = ["no", "denies", "denied", "without", "negative for", "ruled out", "no evidence of", "not"]
ABBREVIATIONS = {r"\bpt\b": "patient", r"\bhx\b": "history", r"\bc/o\b": "complains of"}

DOSE_RE = re.compile(r"(?P<dose>\d+(?:\.\d+)?)\s*(?P<unit>mg|mcg|g|units?|ml)\b(?:\s+(?P<freq>daily|bid|tid|qid|qhs|prn|once daily|twice daily))?",
                     re.IGNORECASE)


@dataclass
class Entity:
    text: str
    label: str            # CONDITION | MEDICATION
    normalized: str
    negated: bool = False
    dose: str | None = None
    frequency: str | None = None


def normalise(note: str) -> str:
    note = note.lower()
    for pattern, repl in ABBREVIATIONS.items():
        note = re.sub(pattern, repl, note)
    return note


def sentences(note: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.;!?])\s+|\n+", note) if s.strip()]


def _is_negated(sentence: str, start: int) -> bool:
    """NegEx-style: a trigger within 5 tokens before the entity, not crossing 'but'."""
    window = sentence[:start].split(" but ")[-1]
    tokens = window.split()[-5:]
    window_text = " " + " ".join(tokens) + " "
    return any(f" {t} " in window_text for t in NEGATION_TRIGGERS)


def extract(note: str) -> list[Entity]:
    entities: list[Entity] = []
    for sent in sentences(normalise(note)):
        taken: list[tuple[int, int]] = []
        for canonical, synonyms in CONDITIONS.items():
            for syn in sorted(synonyms, key=len, reverse=True):
                for m in re.finditer(rf"\b{re.escape(syn)}\b", sent):
                    if any(m.start() < e and m.end() > s for s, e in taken):
                        continue
                    taken.append((m.start(), m.end()))
                    entities.append(Entity(m.group(0), "CONDITION", canonical, _is_negated(sent, m.start())))
        for med in MEDICATIONS:
            for m in re.finditer(rf"\b{re.escape(med)}\b", sent):
                dose = DOSE_RE.search(sent[m.end(): m.end() + 30])
                entities.append(Entity(
                    m.group(0), "MEDICATION", med, _is_negated(sent, m.start()),
                    f"{dose['dose']} {dose['unit']}" if dose else None,
                    dose["freq"].lower() if dose and dose["freq"] else None,
                ))
    return entities


# Synthetic notes with gold labels: (label, normalized, negated)
NOTES = [
    ("Pt c/o chest pain and SOB since yesterday. Denies fever. Hx of HTN and T2DM.",
     {("CONDITION", "chest pain", False), ("CONDITION", "shortness of breath", False), ("CONDITION", "fever", True),
      ("CONDITION", "hypertension", False), ("CONDITION", "type 2 diabetes", False)}),
    ("Started metformin 500 mg BID. Continue lisinopril 10 mg daily.",
     {("MEDICATION", "metformin", False), ("MEDICATION", "lisinopril", False)}),
    ("Chest x-ray negative for pneumonia. Patient is afebrile and without dyspnea.",
     {("CONDITION", "pneumonia", True), ("CONDITION", "shortness of breath", True)}),
    ("New onset afib; started apixaban 5 mg BID. Not on warfarin.",
     {("CONDITION", "atrial fibrillation", False), ("MEDICATION", "apixaban", False), ("MEDICATION", "warfarin", True)}),
    ("CKD stage 3, no evidence of fluid overload but has hypertension. Furosemide 40 mg daily.",
     {("CONDITION", "chronic kidney disease", False), ("CONDITION", "hypertension", False),
      ("MEDICATION", "furosemide", False)}),
    ("Patient denies chest pain. Prescribed amoxicillin 875 mg BID for 7 days.",
     {("CONDITION", "chest pain", True), ("MEDICATION", "amoxicillin", False)}),
]


def evaluate() -> dict[str, float]:
    tp = fp = fn = 0
    for note, gold in NOTES:
        pred = {(e.label, e.normalized, e.negated) for e in extract(note)}
        tp += len(pred & gold)
        fp += len(pred - gold)
        fn += len(gold - pred)
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    return {"precision": precision, "recall": recall, "f1": 2 * precision * recall / (precision + recall)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("note", nargs="?")
    parser.add_argument("--eval", action="store_true", help="score against the labelled synthetic notes")
    args = parser.parse_args()
    if args.eval:
        for name, value in evaluate().items():
            print(f"{name:>9}: {value:.2f}")
    else:
        note = args.note or NOTES[0][0]
        print(json.dumps([asdict(e) for e in extract(note)], indent=2))


if __name__ == "__main__":
    main()
