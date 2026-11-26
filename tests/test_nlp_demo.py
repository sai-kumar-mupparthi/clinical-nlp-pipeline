import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nlp_demo import evaluate, extract  # noqa: E402


def test_scores():
    scores = evaluate()
    assert scores["precision"] >= 0.9 and scores["recall"] >= 0.9


def test_negation():
    (ent,) = extract("Patient denies chest pain.")
    assert ent.normalized == "chest pain" and ent.negated


def test_dose_and_frequency():
    (med,) = [e for e in extract("Started metformin 500 mg BID.") if e.label == "MEDICATION"]
    assert med.dose == "500 mg" and med.frequency == "bid"


def test_negation_stops_at_but():
    ents = {e.normalized: e.negated for e in extract("No fever but has hypertension.")}
    assert ents == {"fever": True, "hypertension": False}
