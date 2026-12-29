# Knowledge Conflict Checker

Finds conflicting and outdated company documents so AI agents give accurate answers.

AI agents answer from a company's own documents, and those documents often disagree. One guide says restaurants with deep fryers are eligible, a newer one says they are not, and the agent repeats whichever it finds first. This tool finds those pairs and shows them side by side with their owners and dates.

![The review page, showing two flagged pairs and the choices made](docs/review.png)

## How it works

1. **Ingest.** Split each markdown document into sections, keeping its source, owner and last updated date.
2. **Match.** Embed every section and pair it with its three closest sections from other documents.
3. **Judge.** Decide whether each pair agrees, contradicts or is unrelated.
4. **Label.** A contradiction is `outdated` if the documents were updated more than 180 days apart, otherwise `conflict`. This is a date rule, not a model decision.
5. **Review.** The document owner sees both versions side by side and picks the one to keep. Rejected versions are hidden from the agent.
6. **Answer.** A simple Q&A agent combines keyword search (BM25) with embeddings and replies with the closest section.
7. **Measure.** Score the findings against the planted answers, then score the agent before and after the cleanup.

## Sample data

30 documents (79 sections) for a fictional insurance broker, with 13 planted contradictions: 8 outdated and 5 conflicts. Another 8 pairs state the same rule in different words, to catch tools that flag any difference in wording. The answers are in `data/ground_truth.json`.

`data/questions.json` has 50 employee style questions with expected answers: 26 on the contradictions, 8 on rules that two documents agree on, and 16 ordinary ones. `data/questions_holdout.json` has 42 more that were kept aside to test the search fairly.

## Run it

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m kcc
python -m pytest
```

Results go to `output/`: `report.md` to read, `findings.json` and `metrics.json` for code.

Review the conflicts in a browser at http://127.0.0.1:8000, ask a question, or measure the effect of the cleanup:

```
python -m kcc.review --reviewer "Your Name"
python -m kcc.answer "How long do we keep client files?"
python -m kcc.compare
```

`kcc.compare` simulates the owner by default. Add `--decisions output/decisions.json` to use your own choices from the review page.

The default judge is a free rule based baseline. To use an LLM instead, set `ANTHROPIC_API_KEY` and run:

```
python -m kcc --judge llm
```

This makes one API call per pair, 166 on the sample data. Set `KCC_MODEL` to change the model.

## Results

### Finding conflicts

| Embeddings | Judge | Planted pairs matched | Precision | Recall | F1 |
|---|---|---|---|---|---|
| spaCy vectors | Rules | 100% | 77% | 77% | 77% |
| TF-IDF | Rules | 100% | 77% | 77% | 77% |
| spaCy vectors | LLM | 100% | not run yet | not run yet | not run yet |

Matching finds every planted pair, so all remaining errors come from the judge. The rules miss contradictions such as "eligible if serviced within 12 months" against "we no longer place", because they compare numbers and negation, not meaning.

### Agent accuracy before and after

The search was built using the 50 questions in `data/questions.json`. The 42 in `data/questions_holdout.json` were written before the new search and scored once, after it was finished. The fresh questions are the fairer test.

| Questions | Search | Stage | Correct | Contradicted | Off topic | Accuracy |
|---|---|---|---|---|---|---|
| Fresh 42 | Original | Before | 16 | 5 | 21 | 38% |
| Fresh 42 | Original | After | 18 | 2 | 22 | 43% |
| Fresh 42 | Combined | Before | 27 | 7 | 8 | 64% |
| Fresh 42 | Combined | After | 33 | 2 | 7 | **79%** |
| Original 50 | Original | Before | 15 | 8 | 27 | 30% |
| Original 50 | Original | After | 18 | 1 | 31 | 36% |
| Original 50 | Combined | Before | 24 | 11 | 15 | 48% |
| Original 50 | Combined | After | 34 | 1 | 15 | 68% |

"Before" and "after" mean before and after the conflicts are resolved. "Contradicted" means the agent used the version that disagrees with the right one. "Off topic" means it picked a section about something else.

- **Resolving conflicts helps.** With the combined search, contradicted answers fell from 7 to 2 on the fresh questions, and accuracy rose from 64% to 79%.
- **Better search helps too.** After cleanup, the combined search scored 79% against 43% for the original.
- **Search alone does not fix conflicts.** Before cleanup, the combined search gave more contradicted answers than the original (7 against 5), because it finds the right topic more often and then has two versions to choose from.

The "after" rows only use the 10 real conflicts the rule based judge found. A simulated owner kept the newer version of each, and kept both versions for the 3 false alarms.

To repeat the fresh test, run `python -m kcc.compare --questions data/questions_holdout.json`. Add `--search basic` for the original search.

## Limits

- The sample is small and synthetic, and the questions were written for these documents. Expect lower scores on real ones.
- TF-IDF matches sections as well as embeddings do here, which may not hold on real documents.
- The fresh questions are somewhat easier than the original 50: the original search also scored higher on them.
- Precision and recall count whether a contradiction was found. The outdated or conflict label follows from dates, so it is not scored separately.
- The newer version is assumed to be the correct one, both in the test answers and by the simulated owner. Real owners may disagree.
- The agent returns the closest section and does not write an answer, so accuracy means it found the right section.
- With 42 to 50 questions, one question is worth about 2 points. Small differences should not be read as meaningful.
- Only markdown files with a metadata block are supported.

## Next

- Run the LLM judge and add its scores. It may catch the 3 conflicts the rules miss.
- Try sentence embeddings (`--embed minilm`) in the combined search.
- Test on real documents with real owners.
