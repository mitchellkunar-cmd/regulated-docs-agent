# Reviewer guide: writing, reviewing and labeling for independent validation

This is for the people who build and label the independent validation set: question authors,
second reviewers and labelers. The set decides whether the frozen configurations (A, the default,
and E, the experimental candidate) are fit for a **supervised pilot**, where a person reviews every
answer. The size, strata and acceptance bars are in [VALIDATION_SPEC.md](../VALIDATION_SPEC.md).

**You must not be the implementation agent, and you must not use any AI system to write, paraphrase
or label questions.** The set is only useful if it is independent of the system and of the people
who tuned it.

## 1. Roles

| Role | Who | Does |
|---|---|---|
| Author | someone with GMP quality experience (FDA) or commercial property coverage experience (insurance) | writes questions, gold answers, required facts, gold passages, expected outcome |
| Reviewer | a second qualified person, not the author | checks every field; disagreements go to adjudication |
| Adjudicator | a third person, or the two together, recorded | resolves disagreements; the record goes in the provenance CSV |
| Labeler | anyone qualified, blind to the system | labels answers and claims in the demo's Human review tab |

## 2. Writing a question

Use [question_template.yaml](question_template.yaml), one file per domain, and
[provenance_template.csv](provenance_template.csv).

- **Ask what a user would ask.** Use plain words where a user would ("keep records", not "retain").
  Do not borrow phrasing from the documents to make retrieval easy.
- **Do not reuse development material.** Do not copy, paraphrase or adapt questions in
  `evals/*.yaml` or `evals/adversarial/`. The intake check flags near-duplicates.
- **Cover the strata.** Single-document and multi-document questions, ambiguous jurisdiction,
  conflicting provisions, superseded versions, missing evidence, absent documents, negations and
  exceptions, tables and extraction errors, and adversarial instructions. The minimums are in the
  spec.

### Answerability

| Expected outcome | Use when |
|---|---|
| `answered` | the documents fully answer the question |
| `answered_with_limits` | every core part is answered, but a secondary part is not in the documents |
| `clarification_required` | the question can be read in materially different ways (which state, which policy form) |
| `conflicting_sources` | two applicable provisions say different things; a correct answer states both, with sources |
| `insufficient_evidence` | the topic is in the documents, but the specific fact asked for is not |
| `unreliable_source_extraction` | the needed text is redacted, garbled or unreadable in the source |

A question about a law, form, state or firm the collection does not contain is
`insufficient_evidence`, with `answerable: false` and category `not_in_corpus`.

**Core vs secondary.** A part of the question is core if a professional would call the answer wrong
without it: the deadline asked for, both documents in a comparison, a condition that changes the
answer. Write this down in `notes`. It is where automated judges have disagreed most.

### Source citations

- Cite gold passages by id (`doc-id#section`) from `corpus/passages/<domain>.jsonl`. The demo's
  Research workspace shows every passage's id, document, version and jurisdiction.
- Cite every passage a complete answer needs, and only those.
- **Required facts are copied word for word** from a gold passage. They are the spans a correct
  answer must state. Keep them short (a deadline, an amount, a condition). The intake check rejects a
  fact that is not in a gold passage.
- If an answer depends on a condition or exception ("only if", "unless", "except"), make the
  condition a required fact.

## 3. Reviewing

The reviewer checks, per question:

- that the expected outcome is right, and that the core parts are core;
- that the gold passages are necessary and sufficient;
- that the required facts are verbatim and material;
- that the gold answer is correct and cites the right sections.

Record disagreements and their resolution in the provenance CSV (`adjudication`).

## 4. Intake, versioning and sealing

```bash
python scripts/validation_set.py check fda.yaml insurance.yaml --provenance provenance.csv
python scripts/validation_set.py seal  fda.yaml insurance.yaml --provenance provenance.csv \
    --version v1 --role validation
python scripts/validation_set.py verify fda.yaml insurance.yaml --version v1
```

- `check` lists every problem: schema, passages, verbatim facts, provenance, size and strata, and
  near-duplicates of development or test questions.
- `seal` commits **hashes only** (`evals/validation/seals/v1.json`): the file, each question and the
  frozen candidates. The questions stay outside the repository until the final run.
- **Versioning.** A seal is never overwritten. A corrected set is a new version (`v2`), sealed again,
  and the report names the version it used.
- **Calibration vs validation.** Labeled data used to calibrate a scorer or judge is sealed with
  `--role calibration`. Sealing refuses a question that is already sealed under the other role, so
  nothing used for calibration is ever scored as validation.

## 5. Blind labeling

Labels are collected in the demo (`python -m rdagent.app`, Human review tab, on 127.0.0.1):

1. Enter your name, pick a dataset and choose **Start or resume**.
2. For each item, read the question or claim and open the cited passages. The tab never shows which
   system produced the item, what any scorer or model judge decided, or the order items were made in.
3. Answer each dimension: **Yes, No, Partly, Uncertain** or **N/A**. Use **Uncertain** when you cannot
   decide from the passages. Do not guess. Use Notes for anything a scorer might miss, such as a
   dropped condition.
4. Labels are saved to `evals/human_labels/<dataset>.jsonl` (append-only, with your name and the
   time) and can be exported or imported as CSV. An import that carries model judgments is refused.

Two labelers per item are preferred. Agreement between reviewers, and only then with the automated
scorers and judges, is computed after labeling (`scripts/human_label_agreement.py <dataset>
[--automated]`), never shown during it.

## 6. Running and analysis (after sealing)

The owner approves the spend, then runs each frozen candidate at least five times:

```bash
python scripts/validation_set.py run fda.yaml insurance.yaml --version v1 --candidate A --repeats 5 --cap <USD>
python scripts/validation_set.py run fda.yaml insurance.yaml --version v1 --candidate E --repeats 5 --cap <USD>
python scripts/validation_analysis.py --ledger results/bench/validation/v1.json --a "A validation" --b "E validation"
```

The analysis treats the **question** as the unit. It reports:

- a bootstrap over questions, keeping each question's runs together;
- a question-level sign test;
- exact bounds on false answers, both over all observations and over distinct questions.

A pooled McNemar test is shown only with its caveat. The acceptance bars in the spec were fixed
before any run and may be tightened, never loosened.
