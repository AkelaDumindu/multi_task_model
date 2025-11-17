# github_app_backend/recommender.py
import os, joblib, numpy as np, torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")

# expected artifact names (adjust if yours differ)
NN_MODEL = os.path.join(MODELS_DIR, "nn_multitask.pt")
TFIDF_VECT = os.path.join(MODELS_DIR, "tfidf_vectorizer.joblib")
SVD_FILE = os.path.join(MODELS_DIR, "tfidf_svd.joblib")
ASSIGNEE_LE = os.path.join(MODELS_DIR, "label_encoder_assignee.joblib")
TYPE_LE = os.path.join(MODELS_DIR, "label_encoder_issuetype.joblib")
PRIORITY_LE = os.path.join(MODELS_DIR, "label_encoder_priority.joblib")
TABULAR_SCALER = os.path.join(MODELS_DIR, "tabular_scaler.joblib")
SBERT_DUMMY = os.path.join(MODELS_DIR, "sbert_dummy.joblib")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TOP_K_DEFAULT = 5

# load artifacts lazily (for faster startup in dev)
class ModelContainer:
    def __init__(self):
        self._loaded = False

    def load(self):
        if self._loaded:
            return
        # joblib artifacts
        self.tfidf = joblib.load(TFIDF_VECT) if os.path.exists(TFIDF_VECT) else None
        self.svd = joblib.load(SVD_FILE) if os.path.exists(SVD_FILE) else None
        self.le_assignee = joblib.load(ASSIGNEE_LE) if os.path.exists(ASSIGNEE_LE) else None
        self.le_type = joblib.load(TYPE_LE) if os.path.exists(TYPE_LE) else None
        self.le_priority = joblib.load(PRIORITY_LE) if os.path.exists(PRIORITY_LE) else None
        self.tabular_scaler = joblib.load(TABULAR_SCALER) if os.path.exists(TABULAR_SCALER) else None

        # SBERT: prefer local saved sbert_model folder, else fallback to HF id saved in sbert_dummy
        sbert_model_id = "all-MiniLM-L6-v2"
        if os.path.exists(SBERT_DUMMY):
            info = joblib.load(SBERT_DUMMY)
            sbert_model_id = info.get("sbert_model_name_or_path", sbert_model_id)
        # if you saved sbert locally as directory in models/, SentenceTransformer will load from it
        try:
            self.sbert = SentenceTransformer(os.path.join(MODELS_DIR, "sbert_model")) if os.path.exists(os.path.join(MODELS_DIR, "sbert_model")) else SentenceTransformer(sbert_model_id)
        except Exception:
            # fallback
            self.sbert = SentenceTransformer("all-MiniLM-L6-v2")

        # load PyTorch model architecture: we must import the class from train script
        # to avoid circular import, import on demand
        from scripts.train_nn_classification import MLPMultiTask  # ensure pythonpath includes project root
        # determine input dim from artifacts: SBERT dim + tfidf_svd components + tabular scaler dims
        sbert_dim = self.sbert.get_sentence_embedding_dimension()
        tfidf_dim = 0
        if self.tfidf:
            if self.svd:
                tfidf_dim = self.svd.n_components
            else:
                # fallback to number of tfidf features
                tfidf_dim = len(self.tfidf.get_feature_names_out())
        tab_dim = self.tabular_scaler.mean_.shape[0] if self.tabular_scaler is not None else 0
        input_dim = sbert_dim + tfidf_dim + tab_dim

        num_devs = len(self.le_assignee.classes_) if self.le_assignee is not None else 0
        num_types = len(self.le_type.classes_) if self.le_type is not None else 0
        num_priorities = len(self.le_priority.classes_) if self.le_priority is not None else 0

        # instantiate and load weights
        self.model = MLPMultiTask(input_dim, num_devs, num_types, num_priorities).to(DEVICE)
        state = torch.load(NN_MODEL, map_location=DEVICE)
        self.model.load_state_dict(state)
        self.model.eval()

        self._loaded = True

    def predict_for_texts(self, texts, tabular_features=None, top_k=TOP_K_DEFAULT):
        """
        texts: list[str]
        tabular_features: (n x tab_dim) numpy array or None
        returns: list of top_k lists (str usernames), top1 list, and arrays for type/priority predictions
        """
        if not self._loaded:
            self.load()

        # SBERT encode
        emb = self.sbert.encode(texts, convert_to_numpy=True, show_progress_bar=False)
        # TF-IDF transform + SVD reduce
        if self.tfidf:
            tfidf_mat = self.tfidf.transform(texts)
            if self.svd:
                tfidf_red = self.svd.transform(tfidf_mat)
            else:
                tfidf_red = tfidf_mat.toarray()
            text_repr = np.concatenate([emb.astype(np.float32), tfidf_red.astype(np.float32)], axis=1)
        else:
            text_repr = emb.astype(np.float32)

        if tabular_features is None:
            tabular_features = np.zeros((len(texts), self.tabular_scaler.mean_.shape[0] if self.tabular_scaler is not None else 0), dtype=np.float32)
        else:
            tabular_features = tabular_features.astype(np.float32)

        # scale tabular
        if self.tabular_scaler is not None:
            tab = self.tabular_scaler.transform(tabular_features)
        else:
            tab = tabular_features

        X_input = np.concatenate([text_repr, tab], axis=1).astype(np.float32)

        # batch inference
        batch_size = 64
        all_topk = []
        all_top1 = []
        all_type = []
        all_priority = []

        for i in range(0, len(X_input), batch_size):
            Xb = torch.tensor(X_input[i:i+batch_size], dtype=torch.float32, device=DEVICE)
            with torch.no_grad():
                logits_dev, logits_type, logits_priority = self.model(Xb)
                probs = F.softmax(logits_dev, dim=1).cpu().numpy()
                idx_topk = np.argsort(probs, axis=1)[:, -top_k:][:, ::-1]
                classes = np.array(self.le_assignee.classes_, dtype=object)
                batch_topk = [[str(classes[idx]) if 0 <= idx < len(classes) else "" for idx in row] for row in idx_topk]
                batch_top1 = [str(classes[int(np.argmax(p))]) if len(classes) > 0 else "" for p in probs]

                # types
                if logits_type.shape[1] > 0:
                    probs_type = F.softmax(logits_type, dim=1).cpu().numpy()
                    type_classes = np.array(self.le_type.classes_)
                    batch_types = [str(type_classes[int(np.argmax(pt))]) for pt in probs_type]
                else:
                    batch_types = [""] * Xb.size(0)

                # priorities
                if logits_priority.shape[1] > 0:
                    probs_priority = F.softmax(logits_priority, dim=1).cpu().numpy()
                    pri_classes = np.array(self.le_priority.classes_)
                    batch_pris = [str(pri_classes[int(np.argmax(pp))]) for pp in probs_priority]
                else:
                    batch_pris = [""] * Xb.size(0)

                all_topk.extend(batch_topk)
                all_top1.extend(batch_top1)
                all_type.extend(batch_types)
                all_priority.extend(batch_pris)

        return all_topk, all_top1, all_type, all_priority

# single global container
MODEL = ModelContainer()
