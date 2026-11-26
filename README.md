# Clinical NLP Pipeline

**Repo name on GitHub:** `clinical-nlp-pipeline`
**Context:** Machine Learning Engineer @ Kaiser Permanente (Feb 2024 – Present)

> Case study of production work. This repo describes the system design and results — it contains no employer code, data, or patient information.

> ▶ **Includes a runnable demo on synthetic data:** see [Run the demo](#run-the-demo) below.

## What it is
NLP pipelines that extract structured, meaningful clinical information from unstructured physician notes and medical documents at daily production scale.

## What I built
- Text processing and information extraction pipelines for clinical notes
- NLP models covering named entity recognition, text classification, and clinical concept extraction
- Production processing workflow handling daily document volume reliably

## Results
- **10,000+ clinical records processed daily**
- **94% precision** on extracted information

## Tech stack
Python · NLP · Named Entity Recognition (NER) · Text Classification · Pandas · PostgreSQL

## Skills demonstrated
Clinical NLP · Information extraction · Unstructured data processing · Production ML pipelines

---

## Run the demo

[![tests](https://github.com/sai-kumar-mupparthi/clinical-nlp-pipeline/actions/workflows/tests.yml/badge.svg)](https://github.com/sai-kumar-mupparthi/clinical-nlp-pipeline/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

> **About this demo.** The production system above is described as a case study and contains no employer code or data. This repo also includes a small, runnable demo that applies the same approach at laptop scale on **synthetic / sample data**. Its numbers come from that synthetic data and are not the production results.

```bash
pip install -r requirements-demo.txt
python nlp_demo.py "New onset afib; started apixaban 5 mg BID. Not on warfarin."
python nlp_demo.py --eval
pytest -q
```

**Sample output**

```text
$ python nlp_demo.py "New onset afib; started apixaban 5 mg BID. Not on warfarin."
[
  {
    "text": "afib",
    "label": "CONDITION",
    "normalized": "atrial fibrillation",
    "negated": false,
    "dose": null,
    "frequency": null
  },
  {
    "text": "apixaban",
    "label": "MEDICATION",
    "normalized": "apixaban",
    "negated": false,
    "dose": "5 mg",
    "frequency": "bid"
  },
  {
    "text": "warfarin",
    "label": "MEDICATION",
    "normalized": "warfarin",
    "negated": true,
    "dose": null,
    "frequency": null
  }
]
$ python nlp_demo.py --eval
precision: 1.00
   recall: 1.00
       f1: 1.00
```

**What's inside `nlp_demo.py`**

- Note normalisation (abbreviations like *pt*, *hx*, *c/o*) and sentence splitting
- Dictionary-based NER for conditions and medications, with synonyms mapped to one normalised concept (*afib* -> *atrial fibrillation*)
- Dosage and frequency parsing (`500 mg BID`)
- NegEx-style negation detection (*denies*, *negative for*, *no evidence of*) that stops at *but*
- Structured JSON output and precision/recall/F1 against hand-labelled **synthetic** notes (a small gold set, so treat the score as a sanity check)
