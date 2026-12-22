# Swiggy Care Copilot

## Overview
This project uses synthetic orders, tickets and a care policy handbook to predict refund requests, route support tickets, answer policy questions with citations, and run a care agent with tools and memory. It is served through a FastAPI app.

## Setup
Create a virtual environment and run `python -m pip install -r requirements.txt` inside it. The first run downloads the all-MiniLM-L6-v2 embedding model (about 90 MB) from Hugging Face.

## How to reproduce
Run these from the project folder, in this order:

1. `python src/generate_data.py` (writes data/raw)
2. `python -m src.data` (writes data/processed/orders_clean.csv)
3. `python -m src.features` (writes data/processed/orders_features.csv)
4. `python -m src.eda` (writes docs/eda_findings.md)
5. `python -m src.reports` (writes docs/data_audit.md)
6. `python -m src.segments` (customer segments, data/processed/orders_model.csv, models/segmenter.pkl)
7. `python -m src.train` (Part B models, threshold, models/model_v1.pkl, models/model_v2.pkl, models/model_registry.md)
8. `python -c "from src.reports import write_modelling_report; write_modelling_report()"` (docs/modelling_report.md)
9. `python -c "from src.reports import write_text_report; write_text_report()"` (both ticket classifiers, models/ticket_*, docs/text_report.md)
10. `python -c "from src.rag import *; t = read_handbook(); build_store(section_chunks(t), SECTION_STORE); build_store(fixed_chunks(t), FIXED_STORE)"` (policy stores in data/processed)
11. `python -c "from src.reports import write_rag_report; write_rag_report()"` (docs/rag_report.md, prompts/system_prompt.md)
12. `python -c "from src.reports import write_agent_report; write_agent_report()"` (docs/agent_report.md)
13. `python -m src.predict` (data/processed/batch_predictions.csv and timings)
14. `python -m uvicorn app:app --port 8000`, then in a second terminal `python -m src.api_log` (docs/api_log.md)

## Repository layout
`src` holds the code (`python -m src.agent_eval` reruns the agent tests), `app.py` the API, `data/raw` the generated files, `data/processed` the cleaned data, features, policy stores and batch predictions, `models` the saved models and registry, `prompts` the system prompt, and `docs` the reports.

## Versions used
Python 3.13.5, NumPy 2.3.5 and pandas 2.2.3 on Windows. Every package is pinned in requirements.txt. The generated data matches the counts in the brief.

Retraining XGBoost on Linux with the same versions gives slightly different numbers (for example INR 6,465 instead of INR 6,300 at threshold 0.2). The champion and the threshold stay the same. The reports describe the saved models in `models`.

## Results summary

| Part | Measure | Result | Source |
|---|---|---|---|
| B | Champion | Tuned XGBoost (model_v2) | docs/modelling_report.md, B5 |
| B | Champion CV average precision | 0.405 | B5 |
| B | Champion test ROC AUC | 0.781 | B5, B9 |
| B | Champion test precision / recall / F1 at 0.5 | 0.944 / 0.200 / 0.330 | B5 |
| B | At RISK_THRESHOLD 0.2: precision / recall / F1 | 0.429 / 0.459 / 0.443 | B6 |
| B | At RISK_THRESHOLD 0.2: cost | INR 6,300 (cheapest of 0.2 to 0.5) | B6 |
| C | TF-IDF + logistic regression macro-F1 | 0.9500 | docs/text_report.md, C4 |
| C | Sentence embeddings + PyTorch MLP macro-F1 (chosen) | 0.9778 | C5, C6 |
| D | Semantic search, section chunks: hit@1 / hit@3 | 10/12 (83.3%) / 11/12 (91.7%) | docs/rag_report.md, D4 |
| D | Semantic search, fixed-size chunks: hit@1 / hit@3 | 10/12 (83.3%) / 11/12 (91.7%) | D4 |
| D | Keyword baseline: hit@1 / hit@3 (2 of the hit@3 are zero-score ties) | 5/12 (41.7%) / 8/12 (66.7%) | D4 |
| D | Grounded answers: in-scope correct / out-of-scope refused | 10 of 12 / 3 of 3 (MIN_SCORE 0.162) | D6 |
| E | Agent scenarios matching the expected result | 8 of 8 | docs/agent_report.md, E6 |

## Model card

- **Intended use:** help a food-delivery care team. The refund-risk model flags orders that may end in a refund so a person can check them early; the ticket classifier routes messages; retrieval answers policy questions with a cited policy ID; the agent combines them for a care chat. It is a decision aid, not an automatic decision maker.
- **Data:** all data is synthetic, made by src/generate_data.py with a fixed seed: 4,000 orders (with duplicates and missing values added on purpose and then cleaned), 900 tickets in 6 balanced categories, and a 12-section policy handbook. No real customer data is used.
- **Metrics:** see the Results summary above. The refund model is tuned on 5-fold cross-validated average precision; the threshold 0.2 was chosen from a cost table on the test set, which is stated as a limitation in docs/modelling_report.md.
- **Fairness findings (Part B):** at threshold 0.2, Tier-2 orders are flagged more often than Metro orders (16.3% against 10.1%, a 6.17 point parity gap). Recall is similar (0.50 against 0.45, gap 0.05) and precision differs by 0.14. Tier-2 orders are later on average, which explains part of the gap, but Tier-2 has only 18 refunds in the test set, so the gaps are only indicative.
- **Known limitations:** the data is synthetic and may not match real customer behaviour; the refund model catches under half of refunds at 0.2; the test set is small (85 refunds); the threshold was chosen on the test set; the mock LLM only repeats the first context chunk; retrieval can confidently pick the wrong policy (2 of 12 questions); the agent's rules are keyword based and memory lives only in the running process.
- **Human oversight rule:** no order is refused or penalised automatically. Every order flagged at or above RISK_THRESHOLD and any ticket the agent refuses or cannot match to a policy goes to a care executive for review, as policy P12 also requires before any automatic rejection.

## Monitoring and retraining

| Signal | How it is measured | Trigger that starts retraining or review |
|---|---|---|
| Refund rate | Weekly share of orders with refund_requested = 1 (training data: about 10.7%) | Weekly rate moves outside 8% to 14% for two weeks in a row |
| Delivery delay distribution | Weekly mean and 90th percentile of delay_min, compared with the training data | Mean delay shifts by more than 5 minutes, or a population stability index above 0.2 |
| Ticket category mix | Weekly share of each of the 6 categories from classify_ticket (training: about 16.7% each) | Any category changes by more than 10 percentage points, or average classifier confidence drops below 0.8 |
| Model quality | Precision and recall of flagged orders, once real outcomes are known | Recall at 0.2 falls below 0.35, or the cost at 0.2 rises 20% above INR 6,300 per 800 orders |
| Retrieval quality | Share of /ask questions refused, and the average top-1 score | Refusals rise above 20%, or the policy handbook changes (rebuild the store the same day) |

## Versioning

Git holds what is small and written by hand: the code in src and app.py, the prompts, the reports in docs, requirements.txt, the model registry and the generator script. A data-and-model version control system such as DVC should hold the large or generated artefacts: data/raw, data/processed (cleaned orders, features, policy stores, batch predictions) and the model files in models (model_v1.pkl, model_v2.pkl, segmenter.pkl, ticket_tfidf_v1.pkl, ticket_mlp_v1.pt). Git would then store only small pointer files that say which data version each model came from. In this project they are kept in Git as well, because the brief asks for everything inside one repository. A model trained on one data version cannot be reproduced from code alone: the same code trained on different data (new orders, a changed policy text, a different cleaning step) gives different weights, thresholds and scores, so the exact data version must be saved and linked to each model version.

## Responsible AI checklist

| Item | Status | Where it is shown |
|---|---|---|
| Data representativeness | not met | The data is synthetic and has not been checked against real Swiggy customers; Tier-2 cities have only 166 test orders. The class balance is reported in docs/data_audit.md and docs/text_report.md (C3). |
| Missing data and outliers handled | met | docs/data_audit.md: duplicates removed, restaurant_rating and customer_age filled with the median, high-value orders flagged with IQR fences instead of deleted. |
| Bias evaluated on all groups | met | docs/modelling_report.md, B8: parity and equalized-odds gaps for Metro and Tier-2. |
| Stability under cross-validation | met | docs/modelling_report.md, B4 and B5: 5-fold stratified CV with mean and standard deviation. |
| Explainability | met | docs/modelling_report.md, B7: L1/L2 coefficients, impurity and permutation importance; answers cite policy IDs (docs/rag_report.md); the agent writes a Thought, Action, Observation trace (docs/agent_report.md). |
| Privacy | met | All data is synthetic; the model inputs contain no names or phone numbers; the agent keeps a customer's name only in memory for one session and nothing is written to disk. |
| Human oversight for high-risk decisions | met | Model card above: flagged orders and refused tickets go to a person; docs/agent_report.md, E7. |
| Continuous monitoring | met | The Monitoring and retraining section above lists five signals with triggers. |