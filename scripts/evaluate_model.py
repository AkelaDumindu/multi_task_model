#!/usr/bin/env python3
"""
Evaluation script for the new 3-Task NN Model
- Reports metrics for Developer, Issue Type, and Priority
"""
# --- FIX: Add script's own directory to the Python path ---
import os
import sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(SCRIPT_DIR)
# ---------------------------------------------------------

import json
import joblib, numpy as np, pandas as pd
from tqdm import tqdm
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn.functional as F

# This import will now work
from train_nn_classification import MLPMultiTask, build_representations, mapk

# ---------- CONFIG ----------
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR) 
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "combined_dataset.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

SBERT_MODEL = "all-MiniLM-L6-v2"

TABULAR_COLS = ["dev_repo_commits", "dev_repo_issues_closed"]
TOP_K = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
# ----------------------------

def _safe_classes(le):
    return np.array([str(x) for x in getattr(le, "classes_", [])], dtype=object)

def evaluate_nn(df, sbert, tfidf, svd, le_assignee, le_type, le_priority, scaler):
    nn_path = os.path.join(MODELS_DIR, "nn_multitask.pt")
    if not os.path.exists(nn_path):
        print("NN model artefact not found at", nn_path)
        return None

    texts = df["text"].astype(str).tolist()
    
    print("Applying tabular scaling...")
    X_tabular = scaler.transform(df[TABULAR_COLS].astype(float))
    
    print("Encoding SBERT (evaluation)...")
    X_input = build_representations(sbert, tfidf, svd, texts, X_tabular, sbatch=64)
    
    n = X_input.shape[0]
    input_dim = X_input.shape[1]
    print("Computed input dim from encodings:", input_dim)

    classes_assignee = _safe_classes(le_assignee)
    classes_type = _safe_classes(le_type)
    classes_priority = _safe_classes(le_priority)
    num_devs = len(classes_assignee); num_types = len(classes_type); num_priorities = len(classes_priority)

    # --- FIX: This line needs to match your imported model class ---
    # Make sure 'MLPMultiTask' is the correct class name in 'train_nn_classification.py'
    model = MLPMultiTask(input_dim, num_devs, num_types, num_priorities).to(DEVICE)
    state = torch.load(nn_path, map_location=DEVICE)
    model.load_state_dict(state)
    model.eval()

    preds_dev_top1 = []; preds_dev_topk = []
    preds_type = []; preds_priority = []

    with torch.no_grad():
        for i in tqdm(range(0, n, BATCH_SIZE), desc="Evaluating batches"):
            
            # --- FIX: Changed 'batch_size' to 'BATCH_SIZE' ---
            Xb = torch.tensor(X_input[i:i+BATCH_SIZE], dtype=torch.float32, device=DEVICE) 
            # -----------------------------------------------

            # --- Check if model has 3 outputs ---
            try:
                logits_dev, logits_type, logits_priority = model(Xb)
            except ValueError:
                # Handle 2-task model from previous script
                logits_dev, logits_type = model(Xb)
                # Create empty logits for priority
                logits_priority = torch.empty(0) 

            
            # --- Developer Predictions ---
            probs_dev = F.softmax(logits_dev, dim=1).cpu().numpy()
            idx_topk = np.argsort(probs_dev, axis=1)[:, -TOP_K:][:, ::-1]
            batch_topk = [classes_assignee[row].tolist() for row in idx_topk]
            top1 = [classes_assignee[int(np.argmax(p))] for p in probs_dev]
            
            # --- Issue Type Predictions ---
            if logits_type.shape[0] > 0 and logits_type.shape[1] > 0:
                probs_type = F.softmax(logits_type, dim=1).cpu().numpy()
                pt = [classes_type[int(np.argmax(ptrow))] for ptrow in probs_type]
            else:
                pt = [""] * Xb.shape[0]

            # --- Priority Predictions ---
            if logits_priority.shape[0] > 0 and logits_priority.shape[1] > 0:
                probs_priority = F.softmax(logits_priority, dim=1).cpu().numpy()
                pp = [classes_priority[int(np.argmax(pprow))] for pprow in probs_priority]
            else:
                pp = [""] * Xb.shape[0]


            preds_dev_top1.extend(top1)
            preds_dev_topk.extend(batch_topk)
            preds_type.extend(pt)
            preds_priority.extend(pp)

    # --- 1. Evaluate Developer Assignment ---
    true_assignees = df["assignee"].astype(str).tolist()
    acc = accuracy_score(true_assignees, preds_dev_top1)
    map5 = mapk([[t] for t in true_assignees], preds_dev_topk, k=TOP_K)
    def rr(actual, preds):
        for r,p in enumerate(preds, start=1):
            if p == actual: return 1.0/r
        return 0.0
    mrr = np.mean([rr(a,p) for a,p in zip(true_assignees, preds_dev_topk)])
    print("\n--- Developer Assignment (Main Task) ---")
    print(f"NN Results: acc: {acc:.4f} map@{TOP_K}: {map5:.4f} mrr: {mrr:.4f}")

    # --- 2. Evaluate Issue Type Classification ---
    true_types = df["issue_type"].astype(str).tolist()
    valid_type_idx = [i for i,t in enumerate(true_types) if t and t.strip() != ""]
    if valid_type_idx and len(classes_type) > 0:
        y_true_types = [true_types[i] for i in valid_type_idx]
        y_pred_types = [preds_type[i] for i in valid_type_idx]
        print("\n--- Issue Type Classification Report ---")
        print(classification_report(y_true_types, y_pred_types, zero_division=0))

    # --- 3. Evaluate Priority Classification ---
    true_priorities = df["priority"].astype(str).tolist()
    valid_priority_idx = [i for i,t in enumerate(true_priorities) if t and t.strip() != ""]
    if valid_priority_idx and len(classes_priority) > 0:
        y_true_priorities = [true_priorities[i] for i in valid_priority_idx]
        y_pred_priorities = [preds_priority[i] for i in valid_priority_idx]
        print("\n--- Priority Classification Report ---")
        print(classification_report(y_true_priorities, y_pred_priorities, zero_division=0))

    # Save predictions
    out_df = pd.DataFrame({
        "true_assignee": true_assignees,
        "pred_assignee_top1": preds_dev_top1,
        "pred_assignee_top5": ["|".join(p) for p in preds_dev_topk],
        "true_issue_type": true_types,
        "pred_issue_type": preds_type,
        "true_priority": true_priorities,
        "pred_priority": preds_priority,
    })
    out_path = os.path.join(LOG_DIR, "nn_multitask_predictions.csv")
    out_df.to_csv(out_path, index=False)
    print(f"\nSaved all predictions to {out_path}")

    return {"acc": float(acc), "map5": float(map5), "mrr": float(mrr)}

def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError("Run preprocess_data.py first.")

    df = pd.read_csv(DATA_PATH, dtype=str).fillna("")
    for col in TABULAR_COLS:
        if col in df.columns: df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        else: df[col] = 0
            
    print("Rows:", len(df))

    # Load all artifacts
    tfidf = joblib.load(os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))
    svd = joblib.load(os.path.join(MODELS_DIR, "tfidf_svd.joblib")) if os.path.exists(os.path.join(MODELS_DIR, "tfidf_svd.joblib")) else None
    le_assignee = joblib.load(os.path.join(MODELS_DIR, "label_encoder_assignee.joblib"))
    
    # Safely load optional label encoders
    le_type_path = os.path.join(MODELS_DIR, "label_encoder_issuetype.joblib")
    le_priority_path = os.path.join(MODELS_DIR, "label_encoder_priority.joblib")
    
    le_type = joblib.load(le_type_path) if os.path.exists(le_type_path) else LabelEncoder().fit([""])
    le_priority = joblib.load(le_priority_path) if os.path.exists(le_priority_path) else LabelEncoder().fit([""])
    
    scaler = joblib.load(os.path.join(MODELS_DIR, "tabular_scaler.joblib"))

    from sentence_transformers import SentenceTransformer
    sbert = SentenceTransformer(SBERT_MODEL) 

    print("Evaluating NN 3-Task Model...")
    nn_metrics = evaluate_nn(df, sbert, tfidf, svd, le_assignee, le_type, le_priority, scaler)
    
    results = {"nn_multitask_model": nn_metrics}
    with open(os.path.join(LOG_DIR, "evaluation_summary.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print("Saved evaluation summary to", os.path.join(LOG_DIR, "evaluation_summary.json"))

if __name__ == "__main__":
    main()