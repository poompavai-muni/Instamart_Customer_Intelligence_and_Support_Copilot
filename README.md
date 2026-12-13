# Instamart Customer Intelligence & Support Copilot

A capstone project built as one repository in four connected Parts: a trusted analytical database (Part A), customer segments and a lapse model (Part B), a safe support-ticket triage pipeline (Part C), and a policy question-answering assistant with a refund agent (Part D).

All data is synthetic and fictional, produced by the supplied `generate_data.py`. All monetary values are in Indian Rupees (INR). All language-model calls go through the supplied offline `mock_llm.py`, so no network, API key or paid service is used anywhere.

## Overview

| Part | What it builds | Main outputs |
|---|---|---|
| A | Audits and cleans three raw exports, stores them in SQLite, validates them, answers seven SQL questions and cross-checks in pandas | `data/clean/*.csv`, `data/instamart.db`, `sql/queries.sql` |
| B | RFM table, K-means segments (K = 4), PCA, leakage-aware lapse prediction, class-imbalance experiment, feature interpretation and a historical Premium retention list | `outputs/customer_segments.csv`, `outputs/lapse_model.joblib`, `outputs/retention_list.csv`, `outputs/retention_list_evaluation.csv` |
| C | Input guardrails, PII redaction, zero-shot and few-shot prompts, retries, output validation, a token budget and routing | `outputs/triage_results.csv`, `outputs/triage_budget_demo.csv` |
| D | TF-IDF retrieval over five policies, a grounded answer function, five tools, a ReAct refund agent with safety limits and crash recovery | `outputs/agent_runs.jsonl`, `outputs/refund_ledger.jsonl`, `state/` |
|Model Deployment | Saved Random Forest pipeline integrated with FastAPI and Streamlit for customer lapse prediction | `reports/Instamart_Dashboard_Demo.pdf` |

How the Parts connect: Part B reads Part A's clean orders and customers. Part C reads Part B's segment file to route tickets. Part D's agent reads Part A's database.

## Table of Contents
- [Project Overview](#project-overview)
- [Repository Layout](#repository-layout)
- [Reproduction Instructions](#reproduce)
- [Part A – Data Foundation](#part-a---data-foundation-clean-store-query)
- [Part B – Customer Intelligence](#part-b---customer-segments-and-lapse-prediction)
- [Part C – Support Ticket Triage](#part-c---support-ticket-triage-with-guardrails)
- [Part D – Policy RAG Assistant](#part-d---policy-rag-assistant-and-refund-agent)
- [Dashboard Demonstration](#dashboard-demonstration)
- [Limitations and Next Steps](#limitations-and-next-steps)

## System Architecture

The following flowchart illustrates the four components of the Instamart Customer Intelligence and Support Copilot and the separate model deployment workflow.

```mermaid
graph LR
    A["Part A: Data Foundation<br/>Data Cleaning<br/>SQLite and SQL"]

    B["Part B: Customer Intelligence<br/>RFM Analysis<br/>K-Means Segmentation<br/>Random Forest Prediction"]

    C["Part C: Support Ticket Triage<br/>PII Redaction<br/>Guardrails<br/>Mock LLM Classification"]

    D["Part D: Policy RAG Assistant<br/>TF-IDF Retrieval<br/>Question Answering<br/>Refund Agent"]

    E["Saved Model<br/>lapse_model.joblib"]

    F["FastAPI<br/>Prediction API"]

    G["Streamlit<br/>Customer Dashboard"]

    H["Project Outputs<br/>Customer Insights<br/>Lapse Predictions<br/>Support Automation"]

    A --> B
    B --> E
    E --> F
    F --> G
    G --> H

    C --> H
    D --> H

    style A fill:#e3f2fd,stroke:#1565c0
    style B fill:#e8f5e9,stroke:#2e7d32
    style C fill:#fff3e0,stroke:#ef6c00
    style D fill:#f3e5f5,stroke:#7b1fa2
    style E fill:#e0f2f1,stroke:#00796b
    style F fill:#e0f2f1,stroke:#00796b
    style G fill:#e0f2f1,stroke:#00796b
    style H fill:#fce4ec,stroke:#c2185b
```

**Repository layout**

| Path | Purpose |
|---|---|
| `generate_data.py`, `mock_llm.py` | The two supplied files, unmodified |
| `requirements.txt`, `.gitignore` | Dependencies and Git exclusions |
| `src/part_A_data_foundation_clean_store_query.py` | Part A scripts (audit, clean and store, validate, SQLite storage, pandas analysis) |
| `sql/queries.sql` | The seven SQL queries |
| `src/part_B_customer_intelligence_segments_and_lapse_prediction.py` | Part B RFM analysis, customer segmentation and lapse prediction|
| `src/part_C_support_ticket_triage.py` | Part C guarded support-ticket classification and routing|
| `src/part_D_policy_rag_assistant_and_refund_agent.py` | Part D policy retrieval, grounded answers and refund agent|
| `data/raw/`, `data/clean/`, `data/policies/`, `data/instamart.db` | Raw, cleaned and policy data, and the SQLite database |
| `outputs/charts`, `state/` | Generated analysis and evaluation charts , Agent checkpoints and recovery state |
| `notebooks/` | Optional companion notebooks with explanations; the scripts above are the reproducible pipeline |
| `tools/`  |Project tool definitions, if applicable  |
| `reports/Instamart_Dashboard_Demo.pdf` | PDF demonstration of three customer predictions |
| `app.py' | Streamlit customer lapse prediction dashboard |

Rules followed throughout: only the Python standard library, pandas, numpy, scikit-learn, joblib, fastapi, uvicorn, streamlit, requests and pydantic are used; every random step uses seed 42; no chart is committed; no image is included.

## Reproduction Instructions

Run the following commands from a clean clone of the repository, in order.

**Requirements:** Python 3.11 or newer (tested with Python 3.12 and 3.13).

### 1. Clone the repository

```bash
git clone https://github.com/poompavai-muni/Instamart_Customer_Intelligence_and_Support_Copilot.git
cd Instamart_Customer_Intelligence_and_Support_Copilot
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Activate the environment:

**Linux / macOS:**
```bash
source .venv/bin/activate
```

**Windows:**
```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Generate the project data

```bash
python generate_data.py
```

### 5. Run Part A – Data Foundation

```bash
python -m src.part_A_data_foundation_clean_store_query
```

### 6. Run Part B – Customer Intelligence and Lapse Prediction

```bash
python -m src.part_B_customer_intelligence_segments_and_lapse_prediction
```

### 7. Run Part C – Support Ticket Triage

```bash
python -m src.part_C_support_ticket_triage
```

### 8. Run Part D – Policy RAG Assistant and Refund Agent

```bash
python -m src.part_D_policy_rag_assistant_and_refund_agent
```

### Expected Results

| Command | Expected evidence |
|---|---|
| Data generation | `generated: customers=1200 products=40 orders_raw=13084 tickets=164` |
| Part A | `ALL CHECKPOINTS PASSED` |
| Part B | Customer segmentation and lapse prediction outputs are generated; model is saved. |
| Part C | All applicable `CHECK PASSED` validation messages appear. |
| Part D | Agent execution and validation complete without errors; expected outputs are generated. |

### Expected Output Files

After successfully running the scripts, verify the following generated files and folders:

```text
data/clean/customers.csv
data/clean/products.csv
data/clean/orders.csv
data/instamart.db
sql/queries.sql
outputs/customer_segments.csv
outputs/lapse_model.joblib
outputs/retention_list.csv
outputs/triage_results.csv
outputs/triage_budget_demo.csv
outputs/agent_runs.jsonl
outputs/refund_ledger.jsonl
state/
```

The dashboard demonstration PDF is available separately in the repository:

```text
reports/Instamart_Dashboard_Demo.pdf
```

### Important Notes

- Run all commands from the repository root because the scripts use relative paths.
- The `requirements.txt` file specifies the project dependencies.
- Load the saved `.joblib` model using a compatible scikit-learn version, preferably the version used during model training.
- The FastAPI and Streamlit deployment workflow is a separate step from running the four core project modules.
## Part A - Data Foundation: Clean, Store, Query

**Setup.** The repository is on branch `main`. A virtual environment holds the libraries; `requirements.txt` pins them. `.gitignore` lists `.env`, `.venv/`, `venv/` and `__pycache__/`. The two supplied files are committed unmodified and `python generate_data.py` regenerates all raw data with a fixed seed.

### Audit of the raw data

Shapes: customers (1200, 5), products (40, 4), orders (13084, 9). Data types: identifiers, city, gender, status and timestamps are text; age and delivery_minutes are floats; quantity, discount_pct and price_inr are integers; order_amount is text because it holds non-numeric entries (exact dtype names depend on the pandas version).

Missing values (count and percentage), as pandas reads the files: customers `age` 61 (5.08%), `gender` 30 (2.50%); orders `order_amount` 53 (0.41%), `delivery_minutes` 2,541 (19.42%); every other column 0 (0.00%). Note that pandas silently reads the text `N/A` as missing, which is why `order_amount` shows 53 missing here although 120 entries cannot be used (see the table).

| Audit figure | Value |
|---|---|
| Raw orders rows | 13,084 |
| Exact duplicate rows | 119 |
| Rows with status `pending` | 656 |
| Distinct `order_id` | 12,309 |
| `order_amount` entries that cannot be converted to a number | 120 (67 `error` + 53 `N/A`) |
| Negative `delivery_minutes` | 106 |
| Blank `delivery_minutes` | 2,541 |
| Customers: blank `age` | 61 |
| Customers: `age` outside 10-100 | 6 |
| Customers: distinct raw `city` spellings | 24 |
| Customers: distinct non-blank raw `gender` spellings | 10 |
| Customers: blank `gender` | 30 |

The difference between 13,084 rows and 12,309 order ids is 775 rows: 119 exact duplicates plus 656 older `pending` records.

### Cleaning rules and what each one changed

**Customers**

| Rule | Values changed |
|---|---|
| City: strip spaces, title case | 24 spellings become 6 cities |
| Gender: lower-case, map `m`/`male` to male and `f`/`female` to female, anything else to unknown | 10 spellings become 3 values; the 30 blanks become unknown |
| Age: values outside 10-100 set to missing, then every missing age filled with the median age of the customer's city (`groupby` and `transform`) | 6 invalid + 61 blank = 67 ages filled; filled values are exact medians (Hyderabad 37.5, Mumbai 38.5), not rounded |
| `signup_date` converted to a datetime | all 1,200 rows |

**Orders** (applied in this order)

| # | Rule | Rows or values changed |
|---|---|---|
| 1 | Convert `order_ts` to a datetime | all rows |
| 2 | Remove exact duplicate rows | 119 removed |
| 3 | For each `order_id` keep only the record with the latest `order_ts` | 656 older records removed |
| 4 | Convert `order_amount` to numeric (unparseable becomes missing), then fill missing amounts with `round(price_inr x quantity x (1 - discount_pct / 100), 2)` | 112 amounts filled |
| 5 | Set negative `delivery_minutes` to missing; fill missing times of completed orders with the median of that order's product category among completed orders; leave cancelled orders missing | 105 negatives set to missing; 774 completed times filled; 1,199 cancelled left missing |

The cleaning counts (112, 105) are smaller than the raw audit counts (120, 106) because some bad values sat on rows that rules 2 and 3 had already removed. The order of the rules matters for the same reason: removing duplicates first avoids repairing rows that are about to be deleted. Cancelled orders keep a missing delivery time because they were never delivered, and a filled value would be invented data.

Result after cleaning: 12,309 orders (one per `order_id`), 11,110 completed and 1,199 cancelled, no pending rows, 0 missing `order_amount`, 0 missing delivery times among completed orders, and completed revenue of INR 2,998,668.80. Cities: Pune 227, Delhi 210, Bengaluru 197, Chennai 191, Hyderabad 191, Mumbai 184. Genders: female 610, male 560, unknown 30. No missing ages; every age is between 18 and 60.

### Store and validate

The clean tables are written to `data/clean/customers.csv`, `products.csv`, `orders.csv` and to `data/instamart.db` (tables `customers`, `products`, `orders`; `order_ts` stored as text `YYYY-MM-DD HH:MM:SS`). `src/a3_validate.py` asserts 15 reference checkpoints (row counts, unique ids, status counts, no pending rows, missing-value counts, revenue, city and gender counts, age range) and prints exactly `ALL CHECKPOINTS PASSED`.

### SQL analysis (`sql/queries.sql`, run from Python with `pd.read_sql_query`)

| Query | Result |
|---|---|
| Q1 `WHERE` then `HAVING`: completed orders above 500, customers with a total above 8000 | 30 customers |
| Q2 three-table join: revenue by city and category | 30 rows; they add up to INR 2,998,668.80; largest cell Bengaluru / Electronics INR 233,909.45 |
| Q3 scalar subquery: products priced above the average | 11 products |
| Q4 `LEFT JOIN`: customers with no completed order | 25 customers |
| Q5 two CTEs: customers above the average total spend | 550 customers; average INR 2,552.06 |
| Q6 `RANK`, `DENSE_RANK`, `ROW_NUMBER` per city | 8 rows where `RANK()` differs from `ROW_NUMBER()` |
| Q7 daily revenue with a running total | 183 daily rows; last cumulative value INR 2,998,668.80 |

Top customer per city (Q6): Bengaluru C0082 (INR 12,856.20), Chennai C0930 (10,151.40), Delhi C0291 (13,742.60), Hyderabad C0743 (12,730.05), Mumbai C0693 (14,766.55), Pune C0426 (10,377.10).

Why ties make `RANK()` differ from `ROW_NUMBER()`: customers with equal total spend share the same `RANK()`, while `ROW_NUMBER()` always gives every row a different number.

### pandas cross-check and exploratory analysis

The pivot table (`pd.pivot_table(..., margins=True)`) has a grand total of INR 2,998,668.80, equal to the SQL total from Q2 and Q7. Completed orders per city:

| City | Sum (INR) | Mean (INR) | Count |
|---|---|---|---|
| Bengaluru | 523,643.40 | 276.47 | 1,894 |
| Chennai | 463,629.15 | 272.72 | 1,700 |
| Delhi | 502,829.80 | 243.62 | 2,064 |
| Hyderabad | 528,589.90 | 284.95 | 1,855 |
| Mumbai | 479,058.50 | 297.00 | 1,613 |
| Pune | 500,918.05 | 252.48 | 1,984 |

Statistics of completed `order_amount`: mean 269.91, median 135.00, skewness 4.61, Q1 64.80, Q3 297.00, IQR 232.20. The 1.5 x IQR fences are -283.50 and 645.30: 0 outliers below the lower fence and 897 above the upper fence. The correlation matrix over completed orders (`order_amount`, `discount_pct`, `quantity`, `delivery_minutes`) has its largest absolute value for `order_amount` with `discount_pct` at -0.095; `order_amount` with `quantity` is +0.087.

**Analysis (under 200 words).** The data describes 11,110 completed quick-commerce orders in six Indian cities, in INR, with quantity, discount and delivery time. Order values are strongly right-skewed: the mean (269.91) is almost double the median (135.00) and skewness is 4.61, so a few large baskets pull the average up and the median is the better typical order. 897 orders lie above the upper fence of 645.30 and none below the lower one, which is expected for a positive, skewed quantity; they are most likely expensive products or large quantities, not errors. All correlations are very weak. The strongest, between order amount and discount (-0.095), is small, and a correlation of this size does not establish causation. Revenue is spread fairly evenly across the cities, with Hyderabad highest in total and Mumbai highest per order.

## Part B - Customer Segments and Lapse Prediction

Part B uses completed customer orders from Part A to build RFM metrics, identify customer segments, and predict the likelihood of customer lapse.

The workflow includes K-means clustering, PCA, Logistic Regression and Random Forest model training, hyperparameter tuning, class-imbalance experimentation, feature-importance analysis, and a historical Premium customer retention list.

The lapse prediction uses a cutoff date of 2025-09-01. Features are calculated only from information available before this cutoff. The September 2025 period is used only to define the lapse outcome.

### RFM table (snapshot 2025-10-01 00:00:00)

Recency is whole days from the snapshot to the last completed order, frequency is the number of distinct completed orders, and monetary is the sum of completed `order_amount`. Result: 1,175 customers (the other 25 never completed an order). Recency median 19, minimum 0, maximum 180; frequency mean 9.46, maximum 33; monetary mean 2,552.06, maximum 14,766.55.

### K-means (StandardScaler, `KMeans(n_clusters=K, n_init=10, random_state=42)`)

| K | Inertia | Silhouette | Inertia drop vs previous K |
|---|---|---|---|
| 2 | 1820.8 | 0.465 | - |
| 3 | 1268.2 | 0.445 | 30.3% |
| 4 | 743.1 | **0.526** | **41.4%** |
| 5 | 617.4 | 0.480 | 16.9% |
| 6 | 503.2 | 0.482 | 18.5% |
| 7 | 408.5 | 0.416 | 18.8% |
| 8 | 366.5 | 0.412 | 10.3% |

All values are inside the stated tolerances. **Why inertia alone cannot pick K:** inertia is the total squared distance from each point to its cluster centre, so adding clusters can only move centres closer to points; K=8 is therefore always lower than K=2, and it would reach zero when K equals the number of customers. This happens even for pure noise, so a lower inertia does not show that the extra clusters are real; the choice needs the elbow, the silhouette score and business interpretability.

**Final K = 4**, chosen from {3, 4, 5}:

| Criterion | K=3 | K=4 | K=5 |
|---|---|---|---|
| Elbow (inertia drop) | 30.3% | **41.4%, the sharpest bend** | 16.9% |
| Silhouette | 0.445 | **0.526, the highest of all K** | 0.480 |
| Smallest segment | 185 (15.7%) | 138 (11.7%) | 95 (8.1%) |
| Business reading | hides the high-basket customers inside the frequent buyers | four distinct groups, each with a clear action | splits the inactive group further without a new action |

### Segment profile, names and actions

Cluster numbers are only labels with no ordering; segments are named from their profile.

| Segment | Customers | Mean recency (days) | Mean frequency | Mean monetary (INR) | Recommended action |
|---|---|---|---|---|---|
| **Premium** | 138 | 24.12 | 6.77 | 7,129.70 | VIP perks, early access and free-delivery thresholds; protect from churn |
| Frequent loyal | 419 | 8.77 | 19.40 | 3,410.02 | Loyalty rewards or a subscription to lock in the habit |
| Occasional low-value | 436 | 28.86 | 3.77 | 1,057.62 | Bundles and nudges to raise order frequency |
| Lapsing | 182 | 109.04 | 2.20 | 685.99 | Time-limited win-back offer |

Premium is the segment with the highest mean monetary value, and `is_premium` is true for exactly that segment. PCA on the scaled RFM matrix (`PCA(n_components=2)`): explained variance ratios 0.634 and 0.218, total 0.852. `outputs/customer_segments.csv` has the columns `customer_id, recency, frequency, monetary, segment_id, segment_name, is_premium` (1,175 rows).

### The lapse problem (cutoff 2025-09-01)

The cohort is every customer with at least one completed order before the cutoff: **1,156 customers**. `lapsed = 1` if the customer has no completed order from 2025-09-01 through 2025-09-30: **443 lapsed (38.32%)** and 713 not lapsed (61.68%). Features (built only from orders before the cutoff plus the clean customer table): `recency` (days from the cutoff), `frequency`, `monetary`, `avg_disc_pct`, `cancellation_rate` (cancelled divided by completed plus cancelled orders), `avg_delivery`, `favourite_category` (ties go to the first alphabetically), `city`, `age`, `gender` and `tenure_days`. The split is `train_test_split(test_size=0.2, stratify=y, random_state=42)`: 924 training and 232 test rows. Baseline (always predict not lapsed): accuracy 61.6%, lapsed-class F1 0.0.

### Preprocessing without leakage

Every feature column has 0 missing values (checked by an assertion). Numeric columns are standardised and `city`, `gender`, `favourite_category` are one-hot encoded with k-1 columns each (5 + 2 + 4 = 11 dummy columns plus 8 numeric = 19), inside a scikit-learn `Pipeline` fitted on the training rows only. The scaler's learned mean of `frequency` is 8.1147, while the full-cohort mean is 8.0285; they differ because the scaler is fitted only on the 924 training rows, not on the 232 test rows.

### Training, tuning and evaluation

| Model | Search | Best setting | Best CV F1 |
|---|---|---|---|
| Logistic regression (`max_iter=1000`) | `C` in {0.01, 0.1, 1, 10, 100}, `cv=5`, `scoring="f1"` | `C = 100` (the edge of the grid) | 0.651 |
| Random forest (`n_estimators=100`, `random_state=42`) | `max_depth` in {3, 5, 8} x `min_samples_leaf` in {5, 10, 20}, `cv=5` (45 fits) | depth 5, leaf 10 | 0.687 |

Test-set results for the lapsed class (confusion matrix is [[TN, FP], [FN, TP]]):

| Model | Confusion matrix | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic regression | [[111, 32], [31, 58]] | 0.644 | 0.652 | 0.648 |
| Random forest | [[110, 33], [29, 60]] | 0.645 | 0.674 | **0.659** |

**Selected model: Random Forest**

Random Forest achieved a cross-validation F1 score of 0.687, compared with 0.651 for Logistic Regression. On the test set, Random Forest achieved an F1 score of 0.659, while Logistic Regression achieved 0.648.

The difference between the test results is small. Random Forest was selected because it had the higher cross-validation F1 and slightly higher recall for the lapsed class (0.674 compared with 0.652). It identified 60 of the 89 customers who actually lapsed, with 33 false positives.

The model was selected using cross-validation performance, not by choosing whichever model happened to score higher on the test set. The test set was kept separate for final evaluation.

### Class-balance experiment

Only the training set was over-sampled: every original training row was kept and randomly chosen duplicates of lapsed rows (with replacement, `random_state=42`) were added until both classes had 570 rows (1,140 rows). The best logistic regression was refitted and evaluated on the original, unchanged 232-row test set.

| Lapsed-class metric | Un-balanced | Over-sampled | Change |
|---|---|---|---|
| Precision | 0.644 | 0.589 | -0.055 |
| Recall | 0.652 | 0.854 | **+0.202** |
| F1 | 0.648 | 0.697 | +0.049 |

Confusion matrices: un-balanced [[111, 32], [31, 58]]; over-sampled [[90, 53], [13, 76]]. Recall moved most. For the retention team this means the over-sampled model catches 76 of the 89 customers who really lapsed instead of 58 (18 more at-risk customers receive an offer), at the price of 21 extra loyal customers contacted (53 false alarms instead of 32); that is a good trade when an offer costs much less than losing a customer. Over-sampling inflates predicted probabilities, so they should be read as a ranking.

### Interpretation, saved model and retention list

| Rank | Random forest feature | Importance | Business reading |
|---|---|---|---|
| 1 | `frequency` | 0.366 | Ordering often builds a habit: the strongest sign that a customer stays |
| 2 | `monetary` | 0.229 | High total spend goes with commitment (it overlaps with frequency) |
| 3 | `recency` | 0.090 | A longer gap since the last order signals a fading customer |
| 4 | `cancellation_rate` | 0.084 | Many cancelled orders point to service friction |
| 5 | `avg_delivery` | 0.052 | Slower deliveries suggest dissatisfaction |

| Logistic regression feature | Coefficient | Reading |
|---|---|---|
| `frequency` | -1.698 | Strongly lowers the chance of lapsing |
| `recency` | +0.040 | Raises it, but the size is almost zero |
| `cancellation_rate` | -0.124 | Small and counter-intuitive; probably overlaps with frequency, so it should not be over-read |

The selected model is saved with `joblib.dump` to `outputs/lapse_model.joblib`; the reloaded model reproduces the original test predictions exactly. Among the 40 Premium customers in the test set, the top 10 by predicted lapse probability (0.4565 to 0.5048) are written to `outputs/retention_list.csv` (columns `customer_id, lapse_probability, actually_lapsed`); 1 of these 10 truly lapsed. The retention list is illustrative and not a leakage-free evaluation, because the Premium flag comes from the whole-window RFM, which includes the September window that defines the lapse label.

### Leakage statement

No encoder, scaler or resampler saw test rows: the split came first, the scaler and encoder were fitted on training rows only inside the pipeline, and over-sampling duplicated training rows only. No data dated 2025-09-01 or later entered the features (asserted in code); the September window was used only to build the label. The segment labels from the clustering were not used as features.

**Part B visualizations**

Five Matplotlib visualizations are generated to make the customer segmentation and lapse-model results easier to interpret.

|Chart                    | File name                     | What it communicates|
|----|----|-----|
|Customer count by segment| customer_count_by_segment.png | Distribution of customers across the four K-means segments|
|Average monetary value by segment| average_monetary_by_segment.png| Comparison of average customer spending across segments|
|Confusion matrix| random_forest_confusion_matrix.png|True negatives, false positives, false negatives and true positives for the selected model|
|Model performance comparison| model_performance_comparison.png| Test precision, recall and F1-score for Logistic Regression and Random Forest|
|Random Forest feature importance| random_forest_feature_importance.png| Features that contributed most to the Random Forest predictions|

The charts are saved in: outputs/charts/

## Part C - Support Ticket Triage with Guardrails

`src/part_C_support_ticket_triage.py` processes `data/raw/tickets.csv` (164 tickets, read with `keep_default_na=False`) in file order.

**Input guardrails.** Before any model call, a ticket whose text is empty or whitespace gets `skipped_empty`, and a ticket with `est_tokens(text) > 400` gets `flagged_long`. Result: 4 empty tickets, 4 long tickets (each estimated at 734 tokens) and 156 eligible tickets. An assertion shows that none of them can reach the model.

**Redaction.** The three patterns are applied in this order to every ticket before it goes into a prompt; the user message is exactly the redacted text.

| Type | Pattern | Placeholder | Substitutions |
|---|---|---|---|
| Email | `[\w.+-]+@[\w-]+\.[\w.]+` | `[EMAIL]` | 55 |
| Phone | `\b[6-9]\d{9}\b` | `[PHONE]` | 91 |
| Order id | `ORD-\d{6}` | `[ORDER_ID]` | 132 |
| Total | | | **278** |

Re-applying the three patterns to the redacted texts finds 0 matches (asserted). An assertion inside the run loop also checks that no email, phone or order id appears in any message sent to the model.

**Prompts.** Both prompts contain `CLASSIFY`, the four categories (billing, delivery, technical, fraud) and the JSON-only reply form `{"category": "...", "reason": "..."}`. The zero-shot prompt (38 estimated tokens) has no `EXAMPLES:` line. The few-shot prompt (119 estimated tokens) is the same text plus an `EXAMPLES:` line with four labelled examples, one per category including fraud.

**Resilient calls.** Every model call goes through a retry function: at most 3 retries, with a wait of `BASE_DELAY * 2**n * random.uniform(0.9, 1.15)` before retry number n (`BASE_DELAY = 0.05` s), one log line per retry, and `mock_llm.reset()` before each full run. A full run over the 156 eligible tickets produces exactly 19 `TransientLLMError`s, all recovered by a retry, and no permanent error. With this mock every retry is retry number 0, so every wait lies between 0.045 and 0.0575 seconds (checked in code). Sample log lines:

```
[retry] ticket=T0002 retry_number=0 wait=0.053s
[retry] ticket=T0116 retry_number=0 wait=0.045s
[retry] ticket=T0153 retry_number=0 wait=0.048s
```

**Output validation.** A reply that is valid JSON with an allowed category is `classified_json`. Otherwise the lowercase words are taken with `re.findall(r"[a-z]+", text.lower())` and the reply is `classified_keyword` if exactly one allowed category word is present. Everything else, including valid JSON with a category outside the list, is `flagged_invalid_output` and goes to human review. A full run gives 135 `classified_json`, 12 `classified_keyword` (the mock's chatty replies such as "The customer appears to have a billing-related problem.") and 9 `flagged_invalid_output` (all `{"category": "shipping", ...}`). A plain whitespace split would give 135 / 0 / 21, because it would not separate `billing-related`.

### Zero-shot against few-shot (full run, no token budget)

| Run | classified_json | classified_keyword | Classified | Correct | Accuracy | Total tokens | Tokens per classified ticket |
|---|---|---|---|---|---|---|---|
| Zero-shot | 135 | 12 | 147 | 126 | 85.7% | 10,336 | 70.3 |
| Few-shot | 135 | 12 | 147 | 147 | 100.0% | 22,972 | 156.3 |

Total tokens is the sum of `response.usage.total_tokens` over the 156 successful replies. Confusion table for the zero-shot run (rows are the true category, columns the predicted one):

| true \ predicted | billing | delivery | technical | fraud |
|---|---|---|---|---|
| billing | 38 | 0 | 0 | 0 |
| delivery | 0 | 36 | 0 | 0 |
| technical | 10 | 0 | 29 | 0 |
| fraud | 11 | 0 | 0 | 23 |

Few-shot raised accuracy from 85.7% (126 of 147) to 100%, but it cost 22,972 tokens against 10,336, which is 156.3 tokens per classified ticket instead of 70.3. The 12,636 extra tokens bought 21 more correct tickets, about 602 tokens each. All 21 zero-shot errors were fraud or technical tickets sent to billing, and misrouting a fraud ticket is costly because it delays the security team, so the extra tokens are worth paying when errors are expensive. When wrong labels are cheap, or when the budget is tight and the labels are easy, zero-shot at roughly 45% of the cost is the better choice.

### Budget, routing and output files

- **Budget demo** (`outputs/triage_budget_demo.csv`): the zero-shot pipeline with `TOKEN_BUDGET = 6000` stopped after 6,036 tokens; the budget is checked before each call, so the last call can push the total slightly over. **65 tickets** ended as `budget_exhausted` (the first was T0093), and none of them, nor any empty or long ticket, caused a model call (the mock's own call counter equals the calls the code made).
- **Final results** (`outputs/triage_results.csv`): a few-shot run with `TOKEN_BUDGET = 100000`, 164 rows with the columns `ticket_id, customer_id, status, category, segment_name, priority, route, tokens_used`. Routing reads `outputs/customer_segments.csv`: statuses `skipped_empty`, `flagged_long`, `flagged_invalid_output` and `budget_exhausted` go to `human_review` (NORMAL); otherwise `fraud` goes to `security_team` (HIGH); otherwise a Premium customer goes to `premium_desk` (HIGH); otherwise `support_queue` (NORMAL). A customer with no segment row counts as not premium (0 such tickets here).

| Route | Priority | Tickets |
|---|---|---|
| `security_team` | HIGH | 34 |
| `premium_desk` | HIGH | 11 |
| `support_queue` | NORMAL | 102 |
| `human_review` | NORMAL | 17 |

**Which outputs were rule-validated and which went to humans.** 147 of the 156 model replies passed automatic rules (135 strict JSON, 12 by the single-category-word rule). 17 tickets went to human review in the final run: 9 invalid model outputs, 4 empty tickets and 4 over-long tickets; in the budget demo a further 65 tickets were stopped by the budget. The few-shot prompt costs 156.3 tokens per classified ticket against 70.3 for zero-shot.

### Part C visualizations

The following charts summarize the distribution and routing of support tickets processed by the triage system.

| Chart | What it communicates |
|---|---|
| Ticket category distribution | Distribution of support tickets across billing, delivery, technical and fraud categories. |
| Ticket priority distribution | Distribution of tickets across priority levels, highlighting the urgency of customer issues. |
| Ticket routing distribution | Distribution of tickets across their assigned routing destinations, showing how the triage system directs support requests. |

All three charts are saved in `outputs/charts/`.

## Part D - Policy RAG Assistant and Refund Agent

`src/part_D_policy_rag_assistant_and_refund_agent.py` builds retrieval over the five policies in `data/policies/` and a refund agent that uses the SQLite database at `data/instamart.db`.

The system combines TF-IDF retrieval, grounded policy responses, tool calling, refund calculations, human escalation and checkpoint-based crash recovery.

**Chunking.** Each document is split into chunks of 40 words with an overlap of 10 (a new chunk starts 30 words later; the file name is stored with every chunk): 15 chunks in total.

| Document | Words | Chunks |
|---|---|---|
| refund_policy.txt | 119 | 4 |
| delivery_policy.txt | 100 | 3 |
| escalation_policy.txt | 78 | 3 |
| payment_policy.txt | 86 | 3 |
| privacy_policy.txt | 68 | 2 |

**Retrieval.** `TfidfVectorizer()` is fitted on the 15 chunk texts (vocabulary of 200 words); a query is transformed with the same fitted vectorizer and chunks are ranked by cosine similarity. `retrieve(query, k=3)` returns dictionaries with `source`, `score` and `text`. For `refund policy late delivery` the top three chunks all come from `refund_policy.txt` (scores 0.2719, 0.2514, 0.2454).

TF (term frequency) measures how often a word occurs inside one chunk, so a chunk that repeats a word is treated as more about it. IDF (inverse document frequency) measures how rare a word is across all chunks, so distinctive words such as "refund" count for more than words that appear everywhere. **Limitation:** TF-IDF matches exact words only, so paraphrases and different word forms are missed; the query "how do I escalate a complaint to a manager" ranked the refund policy first because "escalate" is not in the vocabulary (the policy says "escalation"), and "money back because my groceries arrived slowly" retrieved the escalation policy through the single shared word "back".

**Answer.** `answer(question)` retrieves three chunks and sends two messages to `mock_llm.chat`: a system message containing `POLICY ASSISTANT` (answer only from the context, otherwise say the information could not be found) and a user message of the form `CONTEXT:`, the three chunks each preceded by `[<source file name>]` on its own line, `QUESTION:` and the question. It returns the model's text and the sources used.

### Evaluation of retrieval and grounding (`data/raw/policy_eval.csv`, 14 questions)

| Overlap | Chunks | Answerable: expected document in top 3 | Answerable: expected fact in answer | Unanswerable: fallback "I could not find" |
|---|---|---|---|---|
| 10 | 15 | 12/12 | 12/12 | 2/2 |
| 0 | 13 | 12/12 | 10/12 | 2/2 |

### Chunk overlap comparison

The grouped bar chart compares the retrieval and answer-grounding performance of the two chunking configurations ![Chunk Overlap Comparison](outputs/charts/chunk_overlap_comparison.png)

The 10-word overlap configuration achieved 100% expected-fact accuracy (12/12), compared with 83.33% (10/12) without overlap. Both configurations achieved 100% expected-document retrieval and fallback correctness.

The two failures without overlap occurred because important policy sentences were split across adjacent chunks. The 10-word overlap preserved the required sentence context and improved answer grounding.

The 10-word overlap configuration was therefore retained for the final RAG evaluation.

With zero overlap two questions break. "What delivery time makes a completed order eligible for a full refund?" (expected fact `more than 45 minutes`) returns only "receives a full refund of the order amount." because the sentence "If a completed order is delivered in more than 45 minutes, the customer receives a full refund of the order amount." starts in chunk 0 and ends in chunk 1 of `refund_policy.txt`, so no chunk holds it whole. "How soon is money returned when a payment fails but is deducted?" (expected fact `48 hours`) fails for the same reason: the sentence is cut after "returned automatically" and "within 48 hours" falls into the next chunk. The 10-word overlap keeps such sentences whole.

### Tools

| Tool | Behaviour |
|---|---|
| `get_order(order_id)` | Reads `data/instamart.db`; returns `order_id`, `status`, `order_amount`, `delivery_minutes`, or `{"error": "order not found"}` (parameterised SQL) |
| `search_policy(query)` | Returns the `retrieve` output under the key `results` |
| `calculate_refund(order_amount, delivery_minutes)` | More than 45 minutes: 100% of `order_amount`; 45 minutes or less, or no delivery time: 0 |
| `issue_refund(order_id, refund_inr)` | Appends one JSON line (timestamp, tool name) to `outputs/refund_ledger.jsonl`; refuses amounts above INR 1000 as a safety guard |
| `escalate_to_human(order_id, refund_inr)` | Appends one JSON line to the ledger |

`TOOLS_SPEC` lists the five tools with a one-sentence description and a JSON-style parameter specification, and `TOOL_MAP` maps each tool name to its Python function; the agent looks the model's requested name up in `TOOL_MAP` and calls the function with the `arguments` dictionary.

### ReAct agent: the seven scenarios

`run_agent(user_message, scenario_id, max_iterations=6, token_limit=6000, time_limit_seconds=10)` starts with a system message containing `AGENT`, calls the model, executes requested tools (assistant message with `tool_calls`, then a `tool` message with a JSON string) and loops until a final answer. Each run is appended as one JSON line to `outputs/agent_runs.jsonl` with every step's tool, arguments and observation.

### Agent scenario performance

The chart compares the number of model calls required for each agent scenario and displays the resulting status ![Agent Scenario Performance](outputs/charts/agent_scenario_performance.png)

The scenarios demonstrate successful refunds, human escalation, refund denial, order-not-found handling and a maximum-iteration fallback. Scenario S7 demonstrates that the agent stops safely when it reaches its iteration limit.

| Scenario | Status | Refund (INR) | Model calls | Tokens used |
|---|---|---|---|---|
| S1 | REFUND | 128.25 | 5 | 1,152 |
| S2 | REFUND | 135.00 | 5 | 1,152 |
| S3 | ESCALATE | 1,999.00 | 5 | 1,134 |
| S4 | DENIED | 0.00 | 4 | 805 |
| S5 | DENIED | 0.00 | 3 | 487 |
| S6 | NOT_FOUND | 0.00 | 2 | 172 |
| S7 | FALLBACK_MAX_ITERATIONS | 0.00 | 6 | 3,300 |

Every refund amount equals `expected_refund_inr` within 0.01, and S1 takes 5 model calls. The ledger `outputs/refund_ledger.jsonl` holds exactly the three refund actions: `issue_refund` for ORD-100048 (128.25), `issue_refund` for ORD-100067 (135.00) and `escalate_to_human` for ORD-100145 (1,999.00).

### Stop-safely demonstrations

| Demonstration | Status | Model calls | Tokens |
|---|---|---|---|
| S7 under the default `token_limit=6000` | `FALLBACK_MAX_ITERATIONS` | 6 | 3,300 |
| S1 with `token_limit=200` | `FALLBACK_TOKEN_LIMIT` | 2 | 202 |
| S1 with `time_limit_seconds=0` | `FALLBACK_TIMEOUT` | 0 | 0 |

The token limit is checked after each model call and before the requested tool runs (the tool just requested is not executed); the time limit is checked at the top of each iteration with `time.monotonic()`. Every fallback returns the steps completed so far and a handoff summary in `final_answer`, for example: "FALLBACK_TOKEN_LIMIT: used 202 tokens, above the limit of 200; the tool just requested (search_policy) was not executed. Steps completed: get_order. A human should take over this request (order ORD-100048)."

### Crash and resume (scenario S1)

After every tool observation the run writes `state/<run_id>.json` (run id, scenario id, full message list, `tokens_used`, step number, tools executed, and the loop settings). The demo raises a simulated crash right after the second tool execution (after its checkpoint is saved) and then calls `resume_agent("demo_resume_S1")`.

| Part of the run | Tools executed, in order |
|---|---|
| Before the crash | `get_order`, `search_policy` |
| After the resume | `calculate_refund`, `issue_refund` |
| **Across both parts** | `get_order`, `search_policy`, `calculate_refund`, `issue_refund` (four executions, none repeated) |

The final status is `REFUND` with 128.25, using 5 model calls and 1,147 tokens, identical to the uninterrupted run, and the ledger holds a single line for the refund. A crash after tool 1, 2, 3 or 4 always resumes to the same result, and resuming a finished run returns the saved result without running anything again. `state/` holds `run_S1.json` to `run_S7.json` and `demo_resume_S1.json`.

### ReAct versus plan-and-execute

My ReAct agent asks the model before every action. It needed 5 model calls for S1 (1,147 tokens), 3 for S5 (487) and 2 for S6 (172). Cost grows faster than calls because every call resends the history: S1's calls cost 89, 113, 302, 317 and 326 tokens, as the policy passages are resent three times. A plan-and-execute design asks for the whole step list once and runs the tools in code, so S1 would need about 1 to 2 calls and roughly 130 to 450 tokens (estimated, not built).

The price is flexibility. ReAct sees every observation: for S6, "order not found" ended the run after 2 calls, and for S5 the cancelled status led straight to DENIED with no refund calculated. A planner replans only on an error, so NOT_FOUND would trigger a replan (about 2 calls, like ReAct), but a cancelled order is a valid result, not an error, so a fixed plan would go on to calculate and issue unless extra checks stopped it.

I would choose ReAct here. The next action depends on data (status, delivery minutes, amounts above INR 1,000 go to a human), and a wrong step can pay money. Checking each observation before acting is safer, and with at most five tools and hard limits (6 iterations, 6,000 tokens, 10 seconds) the extra calls cost little. At scale I would plan the fixed lookups once and keep ReAct for the decision.

No real network call and no API key is used anywhere in this Part.

### Part D visualizations

The following charts evaluate policy retrieval quality, answer grounding, agent scenario performance and token consumption.

| Chart | What it communicates |
|---|---|
| RAG evaluation performance | Summarizes policy retrieval and answer-grounding evaluation results, including expected document retrieval, expected facts in answers and fallback correctness. |
| Chunk overlap comparison | Compares 0-word overlap and 10-word overlap configurations using correct document retrieval, expected fact in answer and fallback correctness. |
| Agent scenario performance | Compares agent performance across seven scenarios, showing the number of LLM calls and the resulting scenario status, including refunds, denials, escalation and fallback handling. |
| Agent token consumption (Expected vs Actual) | Compares expected token usage with actual token consumption across the seven agent scenarios to identify differences between the token budget and actual usage. |

All Part D charts are saved in `outputs/charts/`.

### Model Deployment – FastAPI and Streamlit

The selected Random Forest pipeline from Part B is integrated into a deployment workflow using FastAPI and Streamlit.

**Deployment components:**

- **Saved model:** `outputs/lapse_model.joblib`
- **API:** FastAPI exposes endpoints for health checks and customer lapse predictions.
- **Dashboard:** Streamlit provides an interactive interface for entering customer information and viewing predictions.
- **Input validation:** Pydantic validates incoming customer data before prediction.
- **Prediction output:** The application displays the predicted customer status (Lapsed / Not Lapsed) and lapse probability.

**API endpoints:**

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome response |
| GET | `/health` | Check API health |
| GET | `/docs` | Interactive Swagger documentation |
| POST | `/predict` | Generate a customer lapse prediction |

**Integration testing:**

- API health check returned HTTP 200.
- Valid prediction requests returned HTTP 200.
- Invalid input returned HTTP 422.
- API predictions matched direct model predictions, allowing for probability rounding.

**Deployment note:** The application was tested using Google Colab. The Colab environment provides temporary access and is not permanent public hosting.

### Dashboard Demonstration

The Streamlit dashboard provides an interactive interface for predicting customer lapse using the trained Random Forest pipeline. It accepts customer details, generates a lapse prediction, and displays the predicted class and lapse probability.

The following PDF demonstrates the dashboard using three sample customer profiles, including both Lapsed and Not Lapsed prediction outcomes.

**[View / Download Instamart Dashboard Demo (PDF)](reports/Instamart_Dashboard_Demo.pdf)**

## Limitations and Next Steps

**Limitations**

- **Retention-list temporal leakage:** The lapse prediction model uses features calculated before the 2025-09-01 cutoff. However, the illustrative Premium retention list uses the `is_premium` flag from the RFM segmentation snapshot dated 2025-10-01. Because this snapshot includes activity from the September lapse-label period, the Premium selection is not leakage-free. The top-10 retention result should be treated as an illustrative retrospective analysis, not as evidence of future campaign effectiveness.
- **Synthetic data and simulated language model:** The dataset is synthetic and contains intentionally planted defects. The mock_llm.py module uses scripted responses. Therefore, Part C accuracy results and Part D agent execution demonstrate pipeline functionality, guardrails and workflow control rather than the reasoning ability of a real language model.
- **Small test set.** The lapse prediction test set contains 232 customers, including 89 lapsed customers. Model performance differences should be interpreted cautiously and require validation on larger, independent datasets.
- **Over-sampling affects the precision-recall trade-off.** It improved recall in the Logistic Regression experiment but increased false positives. Its predicted probabilities require calibration before being used as real-world risk estimates.
- **Median imputation** Median imputation for age and delivery-time features is simple and auditable but may not capture complex relationships in the data.
- **Retrieval is word-based.** TF-IDF misses paraphrases and word forms, and word-count chunking can cut a sentence in two (visible in the zero-overlap run); answers can begin mid-sentence.
- **PII redaction limitations:** Regular-expression-based redaction only detects predefined patterns. Names, addresses and phone numbers in unexpected formats may not be detected.
- **Crash recovery and idempotency:** The agent saves checkpoints after tool observations. However, a crash between executing a side-effecting tool and saving its checkpoint can cause that tool to execute again after resume. Refund operations therefore require idempotency protection to prevent duplicate financial actions.
- **Version and prompt sensitivity:** Budget-demo counts and token totals depend on exact prompt wording and implementation details. Results may vary slightly across library versions.
- **Deployment limitations:** The FastAPI and Streamlit applications were tested in Google Colab. The current deployment is a functional demonstration, not permanent public hosting or a production deployment.

**Next steps**

- Validate lapse prediction across multiple time-based cutoffs.
- Calibrate predicted probabilities and select a retention-contact threshold using a business cost model.
- Evaluate the historical Premium retention strategy on a later, unseen time period.
- Compare additional classification models and monitor precision-recall trade-offs.
- Replace TF-IDF with stemming or embedding-based retrieval and chunk on sentence boundaries.
- Implement idempotency protection for refund operations to prevent duplicate transactions.
- Add automated unit and integration tests for data cleaning, ticket routing, API validation and agent workflows.
- Integrate a real hosted language model behind the existing interface while keeping API keys in environment variables and excluding .env from Git.
- Deploy the FastAPI service and Streamlit dashboard to a persistent hosting environment.
- Add API authentication, input security, error logging and prediction monitoring before production use.
