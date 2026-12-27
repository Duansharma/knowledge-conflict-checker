# Knowledge Conflict Checker

Finds conflicting and outdated company documents so AI agents give accurate answers.

AI agents answer from a company's own documents, and those documents often disagree. One guide says restaurants with deep fryers are eligible, a newer one says they are not, and the agent repeats whichever it finds first. This tool finds those pairs and shows them side by side with their owners and dates.

## How it works

1. **Ingest.** Split each markdown document into sections, keeping its source, owner and last updated date.
2. **Match.** Embed every section and pair it with its three closest sections from other documents.
3. **Judge.** Decide whether each pair agrees, contradicts or is unrelated.
4. **Label.** A contradiction is `outdated` if the documents were updated more than 180 days apart, otherwise `conflict`. This is a date rule, not a model decision.
5. **Score.** Compare the findings with the planted answers.

## Sample data

30 documents (79 sections) for a fictional insurance broker, with 13 planted contradictions: 8 outdated and 5 conflicts. Another 8 pairs state the same rule in different words, to catch tools that flag any difference in wording. The answers are in `data/ground_truth.json`.

## Run it

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m kcc
python -m pytest
```

Results go to `output/`: `report.md` to read, `findings.json` and `metrics.json` for code.

The default judge is a free rule based baseline. To use an LLM instead, set `ANTHROPIC_API_KEY` and run:

```
python -m kcc --judge llm
```

This makes one API call per pair, 166 on the sample data. Set `KCC_MODEL` to change the model.

## Results

| Embeddings | Judge | Planted pairs matched | Precision | Recall | F1 |
|---|---|---|---|---|---|
| spaCy vectors | Rules | 100% | 77% | 77% | 77% |
| TF-IDF | Rules | 100% | 77% | 77% | 77% |
| spaCy vectors | LLM | 100% | not run yet | not run yet | not run yet |

Matching finds every planted pair, so all remaining errors come from the judge. The rules miss contradictions such as "eligible if serviced within 12 months" against "we no longer place", because they compare numbers and negation, not meaning.

## Limits

- The sample is small and synthetic. TF-IDF does as well as embeddings here, which may not hold on real documents.
- Precision and recall count whether a contradiction was found. The outdated or conflict label follows from dates, so it is not scored separately.
- Only markdown files with a metadata block are supported.

## Next

A review page where the document owner picks the correct version, and a before and after test of agent accuracy.
