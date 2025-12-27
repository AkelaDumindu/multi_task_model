# recommender_core.py
import os
import joblib
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
import sys

# --- FIX: Point to the 'scripts' folder ---
SCRIPT_DIR = os.path.join(os.path.dirname(__file__), "scripts")
sys.path.append(SCRIPT_DIR)

# --- FIX: Import from 'train_nn_classification' (your actual file name) ---
try:
    from train_nn_classification import MLPMultiTask, build_representations
except ImportError as e:
    print(f"❌ Error importing model class: {e}")
    print(f"   Looking in: {SCRIPT_DIR}")
    print("   Please ensure 'train_nn_classification.py' exists in the 'scripts' folder.")
    sys.exit(1)

class RecommenderCore:
    def __init__(self, models_dir="models", data_dir="data"):
        print("📦 Initializing RecommenderCore...")
        self.models_dir = models_dir
        self.data_dir = data_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. Load Scikit-Learn Artifacts
        print("   - Loading preprocessors...")
        self.le_assignee = joblib.load(os.path.join(models_dir, "label_encoder_assignee.joblib"))
        self.le_type = joblib.load(os.path.join(models_dir, "label_encoder_issuetype.joblib"))
        self.le_priority = joblib.load(os.path.join(models_dir, "label_encoder_priority.joblib"))
        self.scaler = joblib.load(os.path.join(models_dir, "tabular_scaler.joblib"))
        self.tfidf = joblib.load(os.path.join(models_dir, "tfidf_vectorizer.joblib"))
        
        svd_path = os.path.join(models_dir, "tfidf_svd.joblib")
        self.svd = joblib.load(svd_path) if os.path.exists(svd_path) else None

        # 2. Load SBERT
        print("   - Loading SBERT model...")
        self.sbert = SentenceTransformer("all-MiniLM-L6-v2")

        # 3. Load PyTorch Model
        print("   - Loading Neural Network...")
        # Input dim is 1386 (384 SBERT + 1000 TFIDF + 2 stats)
        # If this number fails, check your training logs for the correct input dimension
        input_dim = 1386 
        num_devs = len(self.le_assignee.classes_)
        num_types = len(self.le_type.classes_)
        num_priorities = len(self.le_priority.classes_)
        
        self.model = MLPMultiTask(input_dim, num_devs, num_types, num_priorities).to(self.device)
        
        model_path = os.path.join(models_dir, "nn_multitask.pt")
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        print("✅ RecommenderCore Ready.")

    def _get_eligible_developers(self, repo_name):
        """
        Loads the valid developers for a specific repository.
        Logic: Only suggest people who are in the Org OR are Contributors.
        """
        # Convert repo name (owner/repo) to folder name (owner_repo)
        safe_name = repo_name.replace("/", "_")
        repo_path = os.path.join(self.data_dir, safe_name)
        
        # If we don't have data for this specific repo, return None (allow everyone)
        if not os.path.exists(repo_path):
            print(f"⚠️ Warning: No data found for {repo_name} in {repo_path}")
            return None

        eligible = set()
        
        # Helper to load JSON lists
        def load_list(filename):
            path = os.path.join(repo_path, filename)
            if os.path.exists(path):
                import json
                try:
                    with open(path, 'r') as f:
                        data = json.load(f)
                        # Extract logins if it's a list of dicts, else assume list of strings
                        return {u['login'] for u in data if isinstance(u, dict) and 'login' in u}
                except:
                    return set()
            return set()

        # Load the lists
        org_members = load_list("org_members.json")
        contributors = load_list("contributors.json")
        collaborators = load_list("collaborators.json")

        # Combine them: Valid = (Org Members) UNION (Contributors) UNION (Collaborators)
        eligible = org_members.union(contributors).union(collaborators)
        
        return eligible if eligible else None

    def get_recommendations(self, repo_name, text, top_k=5):
        # 1. Dummy stats for inference
        dummy_df = pd.DataFrame([{ "dev_repo_commits": 0, "dev_repo_issues_closed": 0 }])
        X_tabular = self.scaler.transform(dummy_df)

        # 2. Build Representations (REMOVED batch_size=1)
        X_input = build_representations(
            self.sbert, self.tfidf, self.svd, [text], X_tabular
        )
        
        # 3. Predict
        with torch.no_grad():
            Xb = torch.tensor(X_input, dtype=torch.float32, device=self.device)
            logits_dev, logits_type, logits_priority = self.model(Xb)
            
            probs_dev = F.softmax(logits_dev, dim=1).cpu().numpy()[0]
            probs_type = F.softmax(logits_type, dim=1).cpu().numpy()[0]
            probs_priority = F.softmax(logits_priority, dim=1).cpu().numpy()[0]

        # 4. Filter & Rank
        eligible_pool = self._get_eligible_developers(repo_name)
        
        dev_indices = np.argsort(probs_dev)[::-1]
        
        recommendations = []
        for idx in dev_indices:
            dev_name = self.le_assignee.classes_[idx]
            conf = probs_dev[idx]
            
            # CHECK: Is this developer in the eligible pool?
            if eligible_pool is None or dev_name in eligible_pool:
                recommendations.append((dev_name, conf))
            
            if len(recommendations) >= top_k:
                break

        # Type
        type_idx = np.argmax(probs_type)
        top_type = (self.le_type.classes_[type_idx], probs_type[type_idx])

        # Priority
        prio_idx = np.argmax(probs_priority)
        top_prio = (self.le_priority.classes_[prio_idx], probs_priority[prio_idx])

        return recommendations, top_type, top_prio