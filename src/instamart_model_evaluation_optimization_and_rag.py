"""# 1.Instamart — Model Evaluation and Optimization

## Objective
Compare Logistic Regression, Decision Tree, and Random Forest
for customer lapse prediction.

## Evaluation strategy
- Use the existing cleaned project dataset.
- Maintain a stratified 80:20 train-test split.
- Apply preprocessing within each model pipeline.
- Compare models using 5-fold cross-validation.
- Tune the selected model using GridSearchCV.
- Evaluate final performance on the held-out test set.
"""

# Connect to your GitHub project
import os
import subprocess

REPO_URL = "https://github.com/poompavai-muni/Instamart_Customer_Intelligence_and_Support_Copilot.git"

PROJECT_DIR = "/content/Instamart_Customer_Intelligence_and_Support_Copilot"

if not os.path.exists(PROJECT_DIR):
    subprocess.run(
        ["git", "clone", REPO_URL, PROJECT_DIR],
        check=True
    )

os.chdir(PROJECT_DIR)

print("Project directory:", os.getcwd())
print("Project connected successfully!")

import os
import sys

REPO_NAME = "Instamart_Customer_Intelligence_and_Support_Copilot"
CANDIDATE_ROOTS = [
    os.path.join("/content", REPO_NAME),
    os.getcwd(),
]

PROJECT_ROOT = None
for candidate in CANDIDATE_ROOTS:
    if os.path.isfile(os.path.join(candidate, "mock_llm.py")):
        PROJECT_ROOT = candidate
        break

if PROJECT_ROOT is None:
    raise FileNotFoundError(
        "Project folder not found. Clone your existing GitHub repository into /content, "
        "then rerun this cell."
    )

os.chdir(PROJECT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

print("Project root:", PROJECT_ROOT)
print("Part B model exists:", os.path.isfile("outputs/lapse_model.joblib"))
print("Part D source exists:", os.path.isfile("src/part_D_policy_rag_assistant_and_refund_agent.py"))
print("Policy folder exists:", os.path.isdir("data/policies"))

"""

## Load the selected model safely

The selected model is the Random Forest pipeline saved by Part B at `outputs/lapse_model.joblib`. Load it for inspection only. No training, refitting, threshold change or file overwrite occurs here."""

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_score, recall_score, f1_score, accuracy_score

MODEL_PATH = os.path.join(PROJECT_ROOT, "outputs", "lapse_model.joblib")
if not os.path.isfile(MODEL_PATH):
    raise FileNotFoundError("Saved model not found. Complete Part B before running this notebook.")

lapse_model = joblib.load(MODEL_PATH)

print("Loaded model type:", type(lapse_model).__name__)
print("Pipeline steps:", list(lapse_model.named_steps.keys()) if hasattr(lapse_model, "named_steps") else "Not a Pipeline")

"""## Review the verified test-set evaluation

These are the results recorded from the completed Part B experiment. The confusion matrix uses the order `[[TN, FP], [FN, TP]]`, and precision, recall and F1 refer to the positive class (`lapsed = 1`).


"""

evaluation_results = pd.DataFrame([
    {
        "Model": "Always predict not lapsed (baseline)",
        "Confusion matrix": "[[143, 0], [89, 0]]",
        "Precision": 0.000,  # zero_division=0 convention
        "Recall": 0.000,
        "F1": 0.000,
        "Accuracy": 0.616
    },
    {
        "Model": "Tuned Logistic Regression",
        "Confusion matrix": "[[111, 32], [31, 58]]",
        "Precision": 0.644,
        "Recall": 0.652,
        "F1": 0.648,
        "Accuracy": 169 / 232
    },
    {
        "Model": "Selected Random Forest",
        "Confusion matrix": "[[110, 33], [29, 60]]",
        "Precision": 0.645,
        "Recall": 0.674,
        "F1": 0.659,
        "Accuracy": 170 / 232
    }
])

print(evaluation_results)

"""### Interpretation

- The majority-class baseline has 61.6% accuracy but an F1 of zero for lapsed customers: it fails to identify any positive cases.
- The tuned Random Forest achieved test F1 **0.659**, above the project's required 0.55.
- Compared with Logistic Regression, the forest found two additional lapsed customers (60 versus 58) while producing one additional false positive (33 versus 32).
- The models are close; the choice is supported by the slightly stronger cross-validated F1 and the business importance of identifying customers at risk of lapsing.

## Review the completed hyperparameter search

The searches below are the already-completed Part B results.
"""

search_results = pd.DataFrame([
    {
        "Model": "Logistic Regression",
        "Search": "C = [0.01, 0.1, 1, 10, 100]; 5-fold CV; F1",
        "Best parameters": "C = 100",
        "Best CV F1": 0.651
    },
    {
        "Model": "Random Forest",
        "Search": "max_depth = [3, 5, 8]; min_samples_leaf = [5, 10, 20]; 5-fold CV; F1",
        "Best parameters": "max_depth = 5, min_samples_leaf = 10",
        "Best CV F1": 0.687
    }
])

search_results

"""## Inspect the loaded Random Forest feature importance

The saved estimator is a preprocessing-and-model pipeline. This cell retrieves the fitted Random Forest and its feature-importance values. If the fitted preprocessing step expands categorical variables, the transformed feature names are used where the scikit-learn version supports them.
"""

if not hasattr(lapse_model, "named_steps"):
    raise TypeError("Expected the saved artifact to be a scikit-learn Pipeline.")

print("Pipeline steps:", list(lapse_model.named_steps.keys()))
print("Final estimator:", type(lapse_model.steps[-1][1]).__name__)

forest = lapse_model.steps[-1][1]
if not hasattr(forest, "feature_importances_"):
    raise AttributeError("The final pipeline step does not expose feature_importances_.")

importance_values = forest.feature_importances_

feature_names = None
try:
    feature_names = lapse_model[:-1].get_feature_names_out()
except Exception:
    pass

if feature_names is None or len(feature_names) != len(importance_values):
    feature_names = [f"transformed_feature_{i}" for i in range(len(importance_values))]

importance_table = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_values
}).sort_values("Importance", ascending=False)

importance_table.head(10)

"""### Business interpretation from the completed Part B analysis

The original Part B report identified frequency, monetary value, recency, cancellation rate and average delivery time as the five leading Random Forest features. Feature importance describes how much a feature contributed to the fitted forest's split decisions; it does not prove that the feature causes churn.

## 6. Class-balance experiment — completed results

Oversampling was performed on the training set only in Part B. The unchanged test set was used for comparison.
"""

balance_results = pd.DataFrame([
    {"Metric": "Precision", "Original training balance": 0.644, "Oversampled training": 0.589},
    {"Metric": "Recall", "Original training balance": 0.652, "Oversampled training": 0.854},
    {"Metric": "F1", "Original training balance": 0.648, "Oversampled training": 0.697},
])
balance_results["Change"] = (
    balance_results["Oversampled training"] - balance_results["Original training balance"]
)
balance_results

"""### What changed?

Recall increased by 0.202, while precision decreased by 0.055. The oversampled Logistic Regression identified 76 of 89 lapsed customers instead of 58, but also flagged more loyal customers. This may be useful when missing an at-risk customer is more costly than sending an unnecessary retention offer.

## Optimization recommendations

1. **Validate over time:** use multiple chronological cutoffs rather than relying on one random split.
2. **Tune the decision threshold on validation data:** select a threshold using retention-offer cost, expected customer value and contact capacity. Do not choose it using the final test set.
3. **Calibrate probabilities:** evaluate calibration before interpreting predicted probabilities as actual lapse likelihoods, especially after oversampling.
4. **Monitor precision and recall together:** a higher recall may increase unnecessary offers and campaign cost.
5. **Check feature availability:** ensure every feature is available at the moment a retention decision is made.
6. **Reassess the retention list:** the Premium segment flag is derived from whole-window RFM and includes the September label window. The existing Premium retention list is illustrative, not a leakage-free evaluation.

---

# Part D — Demonstration: How the Existing Policy RAG Assistant Works

## Load the existing RAG implementation without rerunning the full Part D script

It reuses the project's own `build_index`, `retrieve`, `build_policy_messages` and `answer` functions, plus the supplied `mock_llm.py`.
"""

import ast
import inspect
import mock_llm

PART_D_SOURCE = os.path.join(
    PROJECT_ROOT, "src", "part_D_policy_rag_assistant_and_refund_agent.py"
)

if not os.path.isfile(PART_D_SOURCE):
    raise FileNotFoundError(PART_D_SOURCE)

with open(PART_D_SOURCE, "r", encoding="utf-8") as source_file:
    part_d_source_text = source_file.read()

part_d_tree = ast.parse(part_d_source_text)

# Select only the existing policy-RAG definitions. Do not execute the script's
# scenario runner, evaluation loop, refund tools, or checkpoint demonstrations.
wanted_names = {
    "chunk_document",
    "load_chunks",
    "build_index",
    "retrieve",
    "build_policy_messages",
    "answer",
}

selected_nodes = []
for node in part_d_tree.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in wanted_names:
        selected_nodes.append(node)
    elif isinstance(node, ast.Assign):
        assigned_names = {
            target.id for target in node.targets if isinstance(target, ast.Name)
        }
        if assigned_names.intersection({"POLICY_DIR", "CHUNK_SIZE", "OVERLAP", "STEP"}):
            selected_nodes.append(node)

if not any(isinstance(n, ast.FunctionDef) and n.name == "retrieve" for n in selected_nodes):
    raise RuntimeError("Could not locate the existing retrieve() function in the Part D source.")
if not any(isinstance(n, ast.FunctionDef) and n.name == "answer" for n in selected_nodes):
    raise RuntimeError("Could not locate the existing answer() function in the Part D source.")

rag_namespace = {
    "__builtins__": __builtins__,
    "os": os,
    "mock_llm": mock_llm,
    "np": np,
    "pd": pd,
}
exec(compile(ast.Module(body=selected_nodes, type_ignores=[]), PART_D_SOURCE, "exec"), rag_namespace)

print("Loaded existing RAG functions:", sorted(wanted_names.intersection(rag_namespace)))

"""## Build the in-memory index using the existing implementation

This calls the project's existing `build_index()` function to prepare the policy chunks and TF-IDF matrix for this demonstration.
"""

from sklearn.feature_extraction.text import TfidfVectorizer

# Make the import available to the extracted Part D functions.
rag_namespace["TfidfVectorizer"] = TfidfVectorizer

# Initialize the global index storage used by Part D.
rag_namespace["_INDEX"] = {
    "chunks": None,
    "vectorizer": None,
    "matrix": None
}

print("RAG dependencies initialized.")

if "build_index" not in rag_namespace:
    raise RuntimeError("build_index() was not found in the selected Part D definitions.")

# Build the TF-IDF policy index.
rag_chunks, rag_vectorizer, rag_matrix = rag_namespace["build_index"]()

print("Policy index built successfully.")
print("Policy chunks:", len(rag_chunks))
print("TF-IDF matrix shape:", rag_matrix.shape)
print(
    "Policy source files:",
    sorted({chunk["source"] for chunk in rag_chunks})
)

# Verify the stored index
index = rag_namespace["_INDEX"]

print("RAG INDEX VERIFICATION")
print("----------------------")
print("Chunks stored:", len(index["chunks"]))
print("Vectorizer stored:", index["vectorizer"] is not None)
print("Matrix shape:", index["matrix"].shape)
print("Vocabulary size:", len(index["vectorizer"].vocabulary_))

"""## Ask a policy question and inspect retrieval

RAG has two main stages:

1. **Retrieval:** transform the question with the same fitted TF-IDF vectorizer, calculate cosine similarity against each policy chunk and return the highest-ranked passages.
2. **Generation:** place the retrieved passages into a context message and ask the configured language-model interface to answer using only that context.

A similarity score is a ranking signal, not a probability that the passage is correct.
"""

from sklearn.metrics.pairwise import cosine_similarity

# Make cosine_similarity available to the extracted Part D functions.
rag_namespace["cosine_similarity"] = cosine_similarity

print("cosine_similarity added to RAG namespace.")

question = "What delivery time makes a completed order eligible for a full refund?"

retrieved_chunks = rag_namespace["retrieve"](question, k=3)

print("CUSTOMER QUESTION")
print(question)

print("\nRETRIEVED POLICY CHUNKS")
for i, chunk in enumerate(retrieved_chunks, start=1):
    print(f"\nResult {i}")
    print("Source:", chunk["source"])
    print("Score:", round(chunk["score"], 4))
    print("Text:", chunk["text"])

"""## Inspect the exact context sent to the model

The assistant does not send every policy document to the model. It sends the top three retrieved chunks, each labelled with its source file, along with a system instruction that restricts the answer to the supplied context.
"""

import ast

part_d_path = (
    "/content/Instamart_Customer_Intelligence_and_Support_Copilot/"
    "src/part_D_policy_rag_assistant_and_refund_agent.py"
)

with open(part_d_path, "r", encoding="utf-8") as file:
    part_d_source = file.read()

part_d_tree = ast.parse(part_d_source)

for node in part_d_tree.body:
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "POLICY_SYSTEM_PROMPT":
                rag_namespace["POLICY_SYSTEM_PROMPT"] = ast.literal_eval(node.value)
                break

if "POLICY_SYSTEM_PROMPT" not in rag_namespace:
    raise RuntimeError("Could not find POLICY_SYSTEM_PROMPT in Part D source.")

print("Original Part D policy system prompt loaded.")

messages = rag_namespace["build_policy_messages"](question, retrieved_chunks)

print("SYSTEM MESSAGE")
print(messages[0]["content"])
print("\nUSER MESSAGE — CONTEXT + QUESTION")
print(messages[1]["content"])

"""## Generate the answer through the existing assistant

This invokes the existing `answer()` function. That function performs retrieval again, constructs the two messages and calls the project's `mock_llm.chat()` interface. It is an offline scripted/mock model call, not a live external LLM.
"""

rag_reply = rag_namespace["answer"](question)

print("QUESTION:", question)
print("\nASSISTANT ANSWER:")
print(rag_reply["answer"])
print("\nSOURCES RETURNED:")
for source in rag_reply["sources"]:
    print("-", source)

"""## Try an unsupported question and observe the fallback

A grounded assistant should not invent an answer when the policy context does not contain the requested information. The existing assistant's fallback wording is shown below.
"""

unsupported_question = "What is the capital of France?"
unsupported_reply = rag_namespace["answer"](unsupported_question)

print("QUESTION:", unsupported_question)
print("\nASSISTANT RESPONSE:")
print(unsupported_reply["answer"])
print("\nRETRIEVED SOURCES:")
for source in unsupported_reply["sources"]:
    print("-", source)

"""## Understand the RAG flow

```text
Customer question
       |
       v
Existing retrieve(question, k=3)
       |
       v
TF-IDF query vector
       |
       v
Cosine similarity against policy chunks
       |
       v
Top 3 chunks + source filenames
       |
       v
build_policy_messages()
       |
       v
System instruction + CONTEXT + QUESTION
       |
       v
mock_llm.chat(messages)
       |
       v
Answer + source list
```

### What this demonstration proves

- The question is converted into a retrieval query.
- The assistant selects relevant chunks from the existing policy index.
- The source labels are carried into the prompt context.
- The system prompt instructs the assistant to answer only from the context.
- The answer function returns both the response text and the source filenames.

### Limitations

- TF-IDF is lexical retrieval: it can miss synonyms, paraphrases and different word forms.
- A high cosine-similarity score is not a calibrated confidence score.
- The mock LLM demonstrates the software flow; it does not establish real-world answer quality.
- Retrieval quality depends on the policy text, chunk boundaries and query wording.

---

# Part B — Threshold Analysis and Extended Model Evaluation

This section extends the existing Instamart Customer Lapse Prediction project.

The objective is to evaluate the saved Random Forest model, understand its classification performance, and examine which customer attributes influence its predictions.

### Topics covered

1. Threshold analysis using training out-of-fold predictions.
2. Comparison of default and provisional classification thresholds.
3. Confusion matrix comparison.
4. ROC curve and ROC-AUC score.
5. Precision–Recall curve and Average Precision.
6. Random Forest feature importance.
7. Permutation importance.
"""

# Check whether the variables required for model evaluation are available

required_variables = [
    "PROJECT_ROOT",
    "X_train",
    "X_test",
    "y_train",
    "y_test",
    "best_model"
]

for variable in required_variables:
    status = "Available" if variable in globals() else "Not available"
    print(f"{variable}: {status}")

"""## Prepare the Modelling Data and Load the Saved Model

The threshold analysis requires the training and testing datasets, along with the existing trained Random Forest pipeline.

In this section, we will:

- Recreate the training and testing datasets using the original project data and split settings.
- Load the previously saved Random Forest pipeline.
- Verify that the model and datasets are ready for evaluation.


"""

# ==========================================
# Recreate the modelling data and load model
# ==========================================

import os
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

# 1. Load cleaned datasets
customers = pd.read_csv(os.path.join(CLEAN, "customers.csv"))
orders = pd.read_csv(os.path.join(CLEAN, "orders.csv"))
products = pd.read_csv(os.path.join(CLEAN, "products.csv"))

# 2. Convert date columns
customers["signup_date"] = pd.to_datetime(customers["signup_date"])
orders["order_ts"] = pd.to_datetime(orders["order_ts"])

# 3. Define observation and prediction periods
cutoff = pd.Timestamp("2025-09-01")
window_end = pd.Timestamp("2025-10-01")

# 4. Identify completed orders before the cutoff
before = orders[orders["order_ts"] < cutoff]
before_completed = before[before["status"].eq("completed")]

# 5. Identify eligible customers
cohort_ids = before_completed["customer_id"].unique()

# 6. Create lapse labels
window_orders = orders[
    (orders["order_ts"] >= cutoff) &
    (orders["order_ts"] < window_end) &
    (orders["status"].eq("completed"))
]

active_ids = window_orders["customer_id"].unique()

labels = pd.DataFrame({"customer_id": cohort_ids})
labels["lapsed"] = (~labels["customer_id"].isin(active_ids)).astype(int)

# 7. Create customer-level transaction features
features = before_completed.groupby("customer_id").agg(
    frequency=("order_id", "nunique"),
    monetary=("order_amount", "sum"),
    avg_disc_pct=("discount_pct", "mean"),
    avg_delivery=("delivery_minutes", "mean"),
    last_order_ts=("order_ts", "max")
)

features["recency"] = (
    cutoff - features["last_order_ts"]
).dt.days

# 8. Calculate cancellation rate
customer_orders = before[
    before["customer_id"].isin(cohort_ids)
]

total_orders = customer_orders.groupby("customer_id")["order_id"].nunique()

cancelled_orders = customer_orders[
    customer_orders["status"].eq("cancelled")
].groupby("customer_id")["order_id"].nunique()

features["cancellation_rate"] = (
    cancelled_orders.reindex(total_orders.index, fill_value=0)
    / total_orders
)

# 9. Find each customer's favourite product category
fav_data = before_completed.merge(
    products[["product_id", "category"]],
    on="product_id",
    suffixes=("_order", "_product")
)

fav = (
    fav_data.groupby("customer_id")["category_product"]
    .agg(lambda x: x.mode().iloc[0])
    .rename("favourite_category")
)

features = features.join(fav)

# 10. Add customer demographic information
customer_info = customers.set_index("customer_id")[
    ["city", "age", "gender", "signup_date"]
]

features = features.join(customer_info)

features["tenure_days"] = (
    cutoff - features["signup_date"]
).dt.days

# 11. Combine features and target
model_data = features.join(
    labels.set_index("customer_id")["lapsed"]
)

model_data = model_data.dropna()

X = model_data.drop(
    columns=["lapsed", "last_order_ts", "signup_date"]
)

y = model_data["lapsed"]

# 12. Recreate the original train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

# 13. Load the existing saved model
model_path = os.path.join(
    PROJECT_ROOT, "outputs", "lapse_model.joblib"
)

best_model = joblib.load(model_path)

# 14. Display verification details
print("Data preparation completed successfully.")
print("Training data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
print("Training target distribution:")
print(y_train.value_counts())
print("\nModel loaded from:", model_path)
print("Model type:", type(best_model).__name__)

"""## Threshold Analysis Using Out-of-Fold Predictions

The default classification threshold is 0.50. However, changing this threshold can influence how many potentially lapsed customers the model identifies.

Generate out-of-fold (OOF) probabilities using five-fold stratified cross-validation on the training dataset.

This approach produces predictions for training observations using models that did not train on those particular observations.


"""

# ==========================================
# Generate out-of-fold training probabilities
# ==========================================

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold, cross_val_predict

# 1. Configure five-fold stratified cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 2. Generate out-of-fold probability predictions
oof_probabilities = cross_val_predict(
    clone(best_model),
    X_train,
    y_train,
    cv=cv,
    method="predict_proba"
)[:, 1]

# 3. Verify the generated probabilities
print("Out-of-fold predictions generated successfully.")
print("Number of predictions:", len(oof_probabilities))
print("Minimum probability:", round(oof_probabilities.min(), 4))
print("Maximum probability:", round(oof_probabilities.max(), 4))
print("First 10 probabilities:")
print(oof_probabilities[:10])

# ==========================================
# Compare classification metrics at different thresholds
# ==========================================

import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score
)

# Thresholds to evaluate
thresholds = [
    0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50, 0.55, 0.60, 0.65,
    0.70, 0.75, 0.80
]

threshold_results = []

# Calculate metrics for each threshold
for threshold in thresholds:

    # Convert probabilities into class predictions
    oof_predictions = (
        oof_probabilities >= threshold
    ).astype(int)

    threshold_results.append({
        "Threshold": threshold,
        "Precision": precision_score(
            y_train, oof_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_train, oof_predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_train, oof_predictions, zero_division=0
        ),
        "Accuracy": accuracy_score(
            y_train, oof_predictions
        )
    })

# Create and display the comparison table
threshold_df = pd.DataFrame(threshold_results)

print("Training OOF Threshold Comparison:")
print(
    threshold_df.round(3).to_string(index=False)
)

# ==========================================
# Visualize precision, recall and F1 by threshold
# ==========================================

import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))

plt.plot(
    threshold_df["Threshold"],
    threshold_df["Precision"],
    marker="o",
    label="Precision"
)

plt.plot(
    threshold_df["Threshold"],
    threshold_df["Recall"],
    marker="o",
    label="Recall"
)

plt.plot(
    threshold_df["Threshold"],
    threshold_df["F1 Score"],
    marker="o",
    label="F1 Score"
)

# Highlight the provisional threshold
plt.axvline(
    x=0.35,
    linestyle="--",
    label="Provisional Threshold (0.35)"
)

plt.title("Precision, Recall and F1 Across Classification Thresholds")
plt.xlabel("Classification Threshold")
plt.ylabel("Score")
plt.xticks(thresholds)
plt.ylim(0, 1)
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()
plt.savefig(
    os.path.join(PROJECT_ROOT, "outputs", "charts", "threshold_performance.png"),
    dpi=300,
    bbox_inches="tight"
)

# ==========================================
# Select the provisional classification threshold
# ==========================================

# Prioritize identifying more potentially lapsed customers
selected_threshold = 0.35

# Calculate OOF predictions using the selected threshold
oof_selected_predictions = (
    oof_probabilities >= selected_threshold
).astype(int)

# Display the selected threshold and its performance
from sklearn.metrics import classification_report

print("Provisional Threshold:", selected_threshold)

print("\nTraining OOF Classification Report:")
print(
    classification_report(
        y_train,
        oof_selected_predictions,
        target_names=["Not Lapsed", "Lapsed"],
        zero_division=0
    )
)

"""## Evaluate the Selected Threshold on the Unseen Test Set

After selecting the provisional threshold using training out-of-fold predictions, evaluate the saved model on the unseen test dataset.

Compare:

- Default threshold: 0.50
- Provisional threshold: 0.35

The test dataset will be used only for final evaluation, not for selecting or adjusting the threshold.

This comparison will help to understand how the threshold choice affects customer lapse identification on unseen data.
"""

# ==========================================
# Evaluate both thresholds on the test dataset
# ==========================================

from sklearn.metrics import precision_score, recall_score, f1_score, accuracy_score

# 1. Generate lapse probabilities using the saved model
test_probabilities = best_model.predict_proba(X_test)[:, 1]

# 2. Define the two thresholds
test_thresholds = {
    "Default (0.50)": 0.50,
    "Provisional (0.35)": selected_threshold
}

test_results = []

# 3. Calculate performance metrics
for threshold_name, threshold in test_thresholds.items():

    test_predictions = (
        test_probabilities >= threshold
    ).astype(int)

    test_results.append({
        "Threshold": threshold_name,
        "Precision": precision_score(
            y_test, test_predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, test_predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, test_predictions, zero_division=0
        ),
        "Accuracy": accuracy_score(
            y_test, test_predictions
        )
    })

# 4. Display comparison
test_comparison_df = pd.DataFrame(test_results)

print("Test Set Threshold Comparison:")
print(test_comparison_df.round(3).to_string(index=False))

"""### Confusion Matrix Comparison — Default vs Provisional Threshold

A confusion matrix shows how many predictions are correct and incorrect for each class.

Compare the confusion matrices at thresholds 0.50 and 0.35 to understand:

- True Negatives (TN): Correctly identified customers who did not lapse.
- False Positives (FP): Customers incorrectly predicted as lapsed.
- False Negatives (FN): Lapsed customers missed by the model.
- True Positives (TP): Correctly identified lapsed customers.

This comparison helps evaluate the practical impact of changing the classification threshold.
"""

# ==========================================
# Compare confusion matrices at both thresholds
# ==========================================

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

# 1. Generate predictions at both thresholds
predictions_050 = (test_probabilities >= 0.50).astype(int)
predictions_035 = (test_probabilities >= 0.35).astype(int)

# 2. Calculate confusion matrices
cm_050 = confusion_matrix(y_test, predictions_050)
cm_035 = confusion_matrix(y_test, predictions_035)

# 3. Print the confusion matrix values
print("Confusion Matrix — Threshold 0.50")
print(cm_050)

print("\nConfusion Matrix — Threshold 0.35")
print(cm_035)

# 4. Plot both confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

sns.heatmap(
    cm_050,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Not Lapsed", "Lapsed"],
    yticklabels=["Not Lapsed", "Lapsed"],
    ax=axes[0]
)
axes[0].set_title("Default Threshold (0.50)")
axes[0].set_xlabel("Predicted Label")
axes[0].set_ylabel("Actual Label")

sns.heatmap(
    cm_035,
    annot=True,
    fmt="d",
    cmap="Greens",
    xticklabels=["Not Lapsed", "Lapsed"],
    yticklabels=["Not Lapsed", "Lapsed"],
    ax=axes[1]
)
axes[1].set_title("Provisional Threshold (0.35)")
axes[1].set_xlabel("Predicted Label")
axes[1].set_ylabel("Actual Label")

plt.tight_layout()
plt.show()
plt.savefig(
    os.path.join(PROJECT_ROOT, "outputs", "charts", "confusion_matrix_comparison.png"),
    dpi=300,
    bbox_inches="tight"
)

"""## Evaluate Model Discrimination Using the ROC Curve

The ROC (Receiver Operating Characteristic) curve evaluates how well the model distinguishes between lapsed and not-lapsed customers across different classification thresholds.

Calculate:

- ROC curve
- ROC-AUC score

ROC-AUC measures the model's ability to rank a randomly selected lapsed customer above a randomly selected non-lapsed customer.

Unlike precision and recall at a particular threshold, ROC-AUC evaluates performance across multiple thresholds.
"""

# ==========================================
# ROC Curve and ROC-AUC Evaluation
# ==========================================

import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score

# 1. Calculate ROC curve values
fpr, tpr, roc_thresholds = roc_curve(
    y_test,
    test_probabilities
)

# 2. Calculate ROC-AUC score
roc_auc = roc_auc_score(
    y_test,
    test_probabilities
)

# 3. Display ROC-AUC
print("ROC-AUC Score:", round(roc_auc, 3))

# 4. Plot ROC curve
plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Random Forest (AUC = {roc_auc:.3f})"
)

# Random classifier reference line
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve — Customer Lapse Prediction")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()
plt.savefig(
    os.path.join(PROJECT_ROOT, "outputs", "charts", "roc_curve.png"),
    dpi=300,
    bbox_inches="tight"
)

"""## Evaluate Model Performance Using the Precision–Recall Curve

The Precision–Recall (PR) curve illustrates the relationship between precision and recall across different classification thresholds.

This evaluation is particularly useful when identifying the positive class (lapsed customers) is important.

Calculate:

- Precision–Recall curve
- Average Precision (AP) score

Average Precision summarizes the precision–recall curve into a single score. Also consider the positive-class prevalence as a baseline reference.
"""

# ==========================================
# Precision-Recall Curve and Average Precision
# ==========================================

import matplotlib.pyplot as plt
from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score
)

# 1. Calculate precision-recall values
precision_values, recall_values, pr_thresholds = (
    precision_recall_curve(
        y_test,
        test_probabilities
    )
)

# 2. Calculate Average Precision
average_precision = average_precision_score(
    y_test,
    test_probabilities
)

# 3. Calculate positive-class prevalence
positive_prevalence = y_test.mean()

# 4. Display evaluation results
print("Average Precision:", round(average_precision, 3))
print("Positive-class prevalence:", round(positive_prevalence, 3))

# 5. Plot Precision-Recall curve
plt.figure(figsize=(8, 6))

plt.plot(
    recall_values,
    precision_values,
    label=f"Random Forest (AP = {average_precision:.3f})"
)

# Baseline reference
plt.axhline(
    y=positive_prevalence,
    linestyle="--",
    label=f"Positive-class prevalence = {positive_prevalence:.3f}"
)

plt.title("Precision-Recall Curve — Customer Lapse Prediction")
plt.xlabel("Recall")
plt.ylabel("Precision")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(
    os.path.join(PROJECT_ROOT, "outputs", "charts", "precision_recall_curve.png"),
    dpi=300,
    bbox_inches="tight"
)
plt.show()

"""## Understand the Model Using Random Forest Feature Importance

Feature importance helps us understand which input features contribute most to the Random Forest model's predictions.

Extract the impurity-based feature importance scores from the trained Random Forest model.

This analysis will help identify the customer attributes that have the greatest influence on the model's decision-making process.

**Note:** Feature importance indicates relative contribution to model splits. It does not establish causation or explain whether a feature increases or decreases the probability of customer lapse.
"""

# ==========================================
# Extract Random Forest feature importance
# ==========================================

import pandas as pd

# 1. Access the fitted preprocessing and Random Forest steps
preprocessor = best_model.named_steps["prep"]
rf_model = best_model.named_steps["model"]

# 2. Retrieve feature names after preprocessing
feature_names = preprocessor.get_feature_names_out()

# 3. Extract feature importance scores
importance_scores = rf_model.feature_importances_

# 4. Create a feature importance DataFrame
feature_importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance_scores
})

# 5. Sort features by importance
feature_importance_df = feature_importance_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

# 6. Display the top 15 features
print("Top 15 Random Forest Features:")
print(
    feature_importance_df.head(15).to_string(
        index=False,
        formatters={"Importance": "{:.4f}".format}
    )
)

# ==========================================
# Visualize the top 8 Random Forest features
# ==========================================

import matplotlib.pyplot as plt

# Select the eight most important features
top_features = feature_importance_df.head(8).sort_values(
    by="Importance",
    ascending=True
)

# Create horizontal bar chart
plt.figure(figsize=(10, 6))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.title("Top 8 Random Forest Feature Importances")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()
plt.savefig(
    os.path.join(PROJECT_ROOT, "outputs", "charts", "random_forest_feature_importance.png"),
    dpi=300,
    bbox_inches="tight"
)

"""## Evaluate Feature Importance Using Permutation Importance

Impurity-based feature importance shows how much each feature contributes to splits within the Random Forest.

Permutation importance provides another perspective by measuring how model performance changes when the values of one feature are randomly shuffled.

Use the F1 score as the evaluation metric.

A larger positive importance score indicates that shuffling the feature reduces model performance. A negative score indicates that performance improved slightly after shuffling.

**Important:** This is an additional exploratory analysis on the test dataset.
"""

# ==========================================
# Calculate permutation importance
# ==========================================

from sklearn.inspection import permutation_importance
import pandas as pd

# 1. Calculate permutation importance using the test dataset
permutation_result = permutation_importance(
    best_model,
    X_test,
    y_test,
    scoring="f1",
    n_repeats=10,
    random_state=42,
    n_jobs=-1
)

# 2. Create a DataFrame with importance results
permutation_df = pd.DataFrame({
    "Feature": X_test.columns,
    "Importance Mean": permutation_result.importances_mean,
    "Importance Std": permutation_result.importances_std
})

# 3. Sort features by mean importance
permutation_df = permutation_df.sort_values(
    by="Importance Mean",
    ascending=False
).reset_index(drop=True)

# 4. Display the results
print("Permutation Importance Results:")
print(permutation_df.round(4).to_string(index=False))

# ==========================================
# Visualize permutation importance
# ==========================================

import matplotlib.pyplot as plt

# Select the top 10 features
top_permutation = permutation_df.head(10).sort_values(
    by="Importance Mean",
    ascending=True
)

# Create horizontal bar chart
plt.figure(figsize=(10, 6))

plt.barh(
    top_permutation["Feature"],
    top_permutation["Importance Mean"],
    xerr=top_permutation["Importance Std"],
    capsize=4
)

plt.axvline(
    x=0,
    linestyle="--",
    linewidth=1
)

plt.title("Top 10 Permutation Feature Importances")
plt.xlabel("Mean Decrease in F1 Score")
plt.ylabel("Feature")
plt.grid(axis="x", alpha=0.3)

plt.tight_layout()
plt.show()
plt.savefig(
    os.path.join(PROJECT_ROOT, "outputs", "charts", "permutation_importance.png"),
    dpi=300,
    bbox_inches="tight"
)

"""## Final Model Evaluation Summary

### Model Performance

| Evaluation Metric | Result |
|---|---:|
| ROC-AUC | 0.797 |
| Average Precision | 0.651 |
| Positive-Class Prevalence | 0.384 |

### Threshold Comparison on Test Data

| Metric | Threshold 0.50 | Threshold 0.35 |
|---|---:|---:|
| Precision | 0.645 | 0.558 |
| Recall | 0.674 | 0.921 |
| F1 Score | 0.659 | 0.695 |
| Accuracy | 0.733 | 0.690 |

### Key Findings

1. The model demonstrates useful discrimination with a ROC-AUC of 0.797.
2. Average Precision is 0.651, above the positive-class prevalence of 0.384.
3. The provisional threshold of 0.35 increases recall to 92.1%.
4. The lower threshold reduces false negatives from 29 to 7.
5. Monetary and frequency are the most influential features in permutation importance.
6. Both feature importance methods highlight purchasing behaviour as important to lapse prediction.

### Business Interpretation

The provisional threshold of 0.35 is suitable for a retention-focused strategy where identifying more potentially lapsed customers is a priority.

However, it also increases false positives. The final threshold should depend on customer outreach capacity, campaign cost, and the business impact of missed lapsed customers.

### Important Limitations

- The dataset is synthetic and may not represent real customer behaviour.
- Feature importance does not establish causation.
- The selected threshold is provisional and should be validated against actual business outcomes.
- The evaluation results describe this particular test split.

**Conclusion:** The existing Random Forest pipeline was evaluated without retraining or overwriting the saved model. Threshold analysis and feature importance provide additional insight into its predictive behaviour and potential business application.
"""