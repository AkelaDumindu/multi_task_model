#!/usr/bin/env python3
"""
3-Task Training Script (PyTorch)
- Task 1 (Main): Developer Assignment
- Task 2 (Sub): Issue Type Classification
- Task 3 (Sub): Priority Classification

Best Solution:
- Uses Task Loss Weighting to prioritize the main task.
- Uses Class Weights for all 3 tasks to handle data imbalance.
- Uses all features: SBERT + TFIDF/SVD + Tabular Dev Stats.
- MODIFIED: Increased regularization to target 87-92% accuracy.
"""
import os, random
import numpy as np
import pandas as pd
import joblib
from tqdm import tqdm

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from sentence_transformers import SentenceTransformer

# ---------- CONFIG ----------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "combined_dataset.csv")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
LOG_DIR = os.path.join(PROJECT_ROOT, "logs")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

SBERT_MODEL = "all-MiniLM-L6-v2"
TFIDF_MAX_FEATURES = 20000
TFIDF_SVD_COMPONENTS = 1000
BATCH_SIZE = 64
EPOCHS = 10 
LR = 1e-3
# --- MODIFICATION 1: Increased Regularization ---
WEIGHT_DECAY = 5e-4 # Was 1e-4
RANDOM_STATE = 42
MIN_SAMPLES_PER_DEV = 2
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOP_K = 5
EARLY_STOPPING_PATIENCE = 3
GRAD_CLIP_NORM = 1.0
NUM_WORKERS = 0
TABULAR_COLS = ["dev_repo_commits", "dev_repo_issues_closed"]

# --- Task Loss Weights (from previous step) ---
DEV_LOSS_WEIGHT = 1.0
TYPE_LOSS_WEIGHT = 1.0
PRIORITY_LOSS_WEIGHT = 0.5
# -------------------------------------------------

def set_seed(seed=RANDOM_STATE):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False

set_seed()

# --- Utility: mapk ---
def mapk(actuals, predicteds, k=5):
    def apk(a,p,k):
        if len(p)>k: p=p[:k]
        if not a: return 0.0
        score=0.0; hits=0.0
        for i, pred in enumerate(p):
            if pred in a and pred not in p[:i]:
                hits += 1.0; score += hits/(i+1.0)
        return score / min(len(a), k)
    return np.mean([apk(a,p,k) for a,p in zip(actuals,predicteds)])

# --- Dataset & Collate ---
class MultiTaskDataset(Dataset):
    def __init__(self, X, assignees, issuetypes, priorities):
        self.X = X.astype(np.float32)
        self.assignees = assignees
        self.issuetypes = issuetypes
        self.priorities = priorities
    def __len__(self): return len(self.X)
    def __getitem__(self, idx):
        return {
            "x": self.X[idx], 
            "assignee": self.assignees[idx], 
            "issuetype": self.issuetypes[idx],
            "priority": self.priorities[idx]
        }

def collate_fn(batch, le_assignee, le_type, le_priority, device=DEVICE):
    X = np.stack([b["x"] for b in batch], axis=0)
    X = torch.tensor(X, dtype=torch.float32, device=device)
    
    assignees = [b["assignee"] for b in batch]
    issuetypes = [b["issuetype"] for b in batch]
    priorities = [b["priority"] for b in batch]

    y_dev = torch.tensor(le_assignee.transform(assignees), dtype=torch.long, device=device)

    y_type_list = []
    for t in issuetypes:
        if not t: y_type_list.append(-100)
        else:
            try: y_type_list.append(int(le_type.transform([t])[0]))
            except Exception: y_type_list.append(-100)
    y_type = torch.tensor(y_type_list, dtype=torch.long, device=device)

    y_priority_list = []
    for p in priorities:
        if not p: y_priority_list.append(-100)
        else:
            try: y_priority_list.append(int(le_priority.transform([p])[0]))
            except Exception: y_priority_list.append(-100)
    y_priority = torch.tensor(y_priority_list, dtype=torch.long, device=device)

    return X, y_dev, y_type, y_priority

# --- Model (3 Heads) ---
class MLPMultiTask(nn.Module):
    # --- MODIFICATION 2: Increased dropout rate ---
    def __init__(self, input_dim, num_devs, num_types, num_priorities, shared_h=512, head_h=256, dropout=0.5): # Was 0.4
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(input_dim, shared_h), nn.BatchNorm1d(shared_h), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(shared_h, shared_h), nn.ReLU(), nn.Dropout(dropout)
        )
        self.dev_head = nn.Sequential(
            nn.Linear(shared_h, head_h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_h, num_devs)
        )
        self.type_head = nn.Sequential(
            nn.Linear(shared_h, head_h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_h, num_types)
        )
        self.priority_head = nn.Sequential(
            nn.Linear(shared_h, head_h // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(head_h // 2, num_priorities)
        )
    def forward(self, x):
        h = self.shared(x)
        return self.dev_head(h), self.type_head(h), self.priority_head(h)

# --- Feature Engineering ---
def encode_in_batches(sbert, texts, batch_size=64, show_progress=True):
    return sbert.encode(texts, convert_to_numpy=True, batch_size=batch_size, show_progress_bar=show_progress)

def build_representations(sbert, tfidf, svd, texts, tabular_features, sbatch=64):
    print("Encoding SBERT (batched)...")
    sbert_emb = encode_in_batches(sbert, texts, batch_size=sbatch, show_progress=True)
    
    if tfidf is not None:
        tfidf_mat = tfidf.transform(texts)
        if svd is not None:
            tfidf_red = svd.transform(tfidf_mat)
        else:
            tfidf_red = tfidf_mat.toarray()
        X_text = np.concatenate([sbert_emb, tfidf_red.astype(np.float32)], axis=1)
    else:
        X_text = sbert_emb
        
    X_input = np.concatenate([X_text, tabular_features.astype(np.float32)], axis=1).astype(np.float32)
    return X_input

# --- Helper: Compute Class Weights ---
def get_class_weights(labels_list, le, device):
    try:
        non_empty_labels = [l for l in labels_list if l and str(l).strip() != ""]
        if not non_empty_labels:
            return None
        labels_enc = le.transform(non_empty_labels)
        weights = compute_class_weight(class_weight="balanced", classes=np.arange(len(le.classes_)), y=labels_enc)
        return torch.tensor(weights, dtype=torch.float32, device=device)
    except Exception as e:
        print(f"Warning: Could not compute class weights: {e}")
        return None

# --- Train ---
def main():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Data file missing: {DATA_PATH}. Run preprocess_data.py")

    df = pd.read_csv(DATA_PATH, dtype=str).fillna("")
    df = df[df["text"].str.strip() != ""].reset_index(drop=True)
    
    for col in TABULAR_COLS:
        if col in df.columns: df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        else: df[col] = 0
            
    print("Total rows:", len(df))

    counts = df["assignee"].value_counts()
    if MIN_SAMPLES_PER_DEV > 1:
        keep = counts[counts >= MIN_SAMPLES_PER_DEV].index
        df = df[df["assignee"].isin(keep)].reset_index(drop=True)
    print("Rows after dev filtering:", len(df))

    le_assignee = LabelEncoder()
    df["assignee"] = df["assignee"].astype(str)
    le_assignee.fit(df["assignee"].tolist())
    joblib.dump(le_assignee, os.path.join(MODELS_DIR, "label_encoder_assignee.joblib"))
    print("Assignee classes:", len(le_assignee.classes_))

    le_type = LabelEncoder()
    le_type.fit(sorted({t for t in df["issue_type"].tolist() if t and t.strip() != ""}))
    joblib.dump(le_type, os.path.join(MODELS_DIR, "label_encoder_issuetype.joblib"))
    print("Issue Type classes:", len(le_type.classes_))

    le_priority = LabelEncoder()
    le_priority.fit(sorted({p for p in df["priority"].tolist() if p and p.strip() != ""}))
    joblib.dump(le_priority, os.path.join(MODELS_DIR, "label_encoder_priority.joblib"))
    print("Priority classes:", len(le_priority.classes_))

    train_df, val_df = train_test_split(df, test_size=0.15, random_state=RANDOM_STATE, stratify=df["assignee"])
    print("Train/Val split:", len(train_df), len(val_df))

    print("Fitting Tabular Scaler...")
    tabular_scaler = StandardScaler() 
    X_train_tabular = tabular_scaler.fit_transform(train_df[TABULAR_COLS].astype(float))
    X_val_tabular = tabular_scaler.transform(val_df[TABULAR_COLS].astype(float))
    joblib.dump(tabular_scaler, os.path.join(MODELS_DIR, "tabular_scaler.joblib"))

    tfidf = TfidfVectorizer(max_features=TFIDF_MAX_FEATURES, ngram_range=(1,2))
    tfidf.fit(train_df["text"].tolist())
    joblib.dump(tfidf, os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))
    
    svd = None
    Xtf = tfidf.transform(train_df["text"].tolist())
    max_possible = min(Xtf.shape[1]-1, Xtf.shape[0]-1)
    if max_possible > 50:
        n_comp = min(TFIDF_SVD_COMPONENTS, max_possible)
        print(f"Fitting TruncatedSVD n_components={n_comp} ...")
        svd = TruncatedSVD(n_components=n_comp, random_state=RANDOM_STATE)
        svd.fit(Xtf)
        joblib.dump(svd, os.path.join(MODELS_DIR, "tfidf_svd.joblib"))

    print("Loading SBERT:", SBERT_MODEL)
    sbert = SentenceTransformer(SBERT_MODEL)

    X_train = build_representations(sbert, tfidf, svd, train_df["text"].tolist(), X_train_tabular, sbatch=32)
    X_val = build_representations(sbert, tfidf, svd, val_df["text"].tolist(), X_val_tabular, sbatch=32)
    print("Final feature shapes:", X_train.shape, X_val.shape)

    train_ds = MultiTaskDataset(X_train, train_df["assignee"].tolist(), train_df["issue_type"].tolist(), train_df["priority"].tolist())
    val_ds = MultiTaskDataset(X_val, val_df["assignee"].tolist(), val_df["issue_type"].tolist(), val_df["priority"].tolist())

    collate = lambda batch: collate_fn(batch, le_assignee, le_type, le_priority, device=DEVICE)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate, num_workers=NUM_WORKERS)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate, num_workers=NUM_WORKERS)

    input_dim = X_train.shape[1]
    num_devs = len(le_assignee.classes_)
    num_types = len(le_type.classes_)
    num_priorities = len(le_priority.classes_)
    
    model = MLPMultiTask(input_dim, num_devs, num_types, num_priorities).to(DEVICE)

    weights_dev = get_class_weights(train_df["assignee"].tolist(), le_assignee, DEVICE)
    weights_type = get_class_weights(train_df["issue_type"].tolist(), le_type, DEVICE)
    weights_priority = get_class_weights(train_df["priority"].tolist(), le_priority, DEVICE)

    loss_dev = nn.CrossEntropyLoss(weight=weights_dev)
    loss_type = nn.CrossEntropyLoss(weight=weights_type, ignore_index=-100)
    loss_priority = nn.CrossEntropyLoss(weight=weights_priority, ignore_index=-100)
    
    print(f"Loss weights: Dev={DEV_LOSS_WEIGHT}, Type={TYPE_LOSS_WEIGHT}, Priority={PRIORITY_LOSS_WEIGHT}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
    amp_scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available()) 

    best_map5 = -1.0
    epochs_no_improve = 0

    for epoch in range(1, EPOCHS+1):
        model.train()
        total_loss = 0.0; total_samples = 0
        loop = tqdm(train_loader, desc=f"Epoch {epoch}", leave=False)
        for Xb, y_dev, y_type, y_priority in loop:
            optimizer.zero_grad()
            with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                logits_dev, logits_type, logits_priority = model(Xb)
                l_dev = loss_dev(logits_dev, y_dev)
                l_type = loss_type(logits_type, y_type)
                l_priority = loss_priority(logits_priority, y_priority)
                
                loss = (DEV_LOSS_WEIGHT * l_dev) + \
                       (TYPE_LOSS_WEIGHT * l_type) + \
                       (PRIORITY_LOSS_WEIGHT * l_priority)
            
            amp_scaler.scale(loss).backward()
            amp_scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP_NORM)
            amp_scaler.step(optimizer)
            amp_scaler.update()
            
            total_loss += loss.item() * Xb.size(0)
            total_samples += Xb.size(0)
        avg_loss = total_loss / (total_samples + 1e-12)

        model.eval()
        all_true = []; topk_preds = []
        with torch.no_grad():
            for Xb, y_dev, y_type, y_priority in val_loader:
                logits_dev, _, _ = model(Xb)
                probs = F.softmax(logits_dev, dim=1).cpu().numpy()
                idx_topk = np.argsort(probs, axis=1)[:, -TOP_K:][:, ::-1]
                classes = np.array(le_assignee.classes_, dtype=object)
                topk_labels = [classes[row].tolist() for row in idx_topk]
                
                all_true.extend(y_dev.cpu().numpy().tolist())
                topk_preds.extend(topk_labels)

        all_true_labels = le_assignee.inverse_transform(all_true)
        map5 = mapk([[t] for t in all_true_labels], topk_preds, k=TOP_K)
        
        def rr(actual, preds):
            for r,p in enumerate(preds, start=1):
                if p == actual: return 1.0/r
            return 0.0
        mrr = np.mean([rr(a[0], p) for a,p in zip([[t] for t in all_true_labels], topk_preds)])

        print(f"Epoch {epoch} -> loss: {avg_loss:.4f} map@{TOP_K}: {map5:.4f} mrr: {mrr:.4f}")
        scheduler.step(map5)

        if map5 > best_map5:
            best_map5 = map5
            epochs_no_improve = 0
            torch.save(model.state_dict(), os.path.join(MODELS_DIR, "nn_multitask.pt"))
            joblib.dump(tfidf, os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib"))
            if svd: joblib.dump(svd, os.path.join(MODELS_DIR, "tfidf_svd.joblib"))
            joblib.dump(le_assignee, os.path.join(MODELS_DIR, "label_encoder_assignee.joblib"))
            joblib.dump(le_type, os.path.join(MODELS_DIR, "label_encoder_issuetype.joblib"))
            joblib.dump(le_priority, os.path.join(MODELS_DIR, "label_encoder_priority.joblib"))
            joblib.dump(tabular_scaler, os.path.join(MODELS_DIR, "tabular_scaler.joblib")) 
            print("Saved best model and artifacts. map5:", map5)
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= EARLY_STOPPING_PATIENCE:
            print("Early stopping triggered (no improvement).")
            break

    print("Training finished. Best MAP@K:", best_map5)

if __name__ == "__main__":
    main()