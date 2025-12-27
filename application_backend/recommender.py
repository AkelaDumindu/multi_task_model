# application_backend/recommender.py
import os
import joblib
import threading
from pathlib import Path

# model artifact paths (update if your structure differs)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
TFIDF_PATH = MODELS_DIR / "tfidf_vectorizer.joblib"
SVD_PATH = MODELS_DIR / "tfidf_svd.joblib"
NN_MODEL_PATH = MODELS_DIR / "nn_multitask.pt"
LABEL_ASSIGNEE = MODELS_DIR / "label_encoder_assignee.joblib"
LABEL_TYPE = MODELS_DIR / "label_encoder_issuetype.joblib"
LABEL_PRIORITY = MODELS_DIR / "label_encoder_priority.joblib"
TABULAR_SCALER = MODELS_DIR / "tabular_scaler.joblib"
SBERT_LOCAL = MODELS_DIR / "sbert_model"  # optional saved local SBERT: models/sbert_model

# lazy imports / singletons
_lock = threading.Lock()
_SBERT = None
_TFIDF = None
_SVD = None
_LE_ASSIGNEE = None
_LE_TYPE = None
_LE_PRIORITY = None
_TAB_SCALER = None
_NN_STATE = None

def _load_joblibs():
    global _TFIDF, _SVD, _LE_ASSIGNEE, _LE_TYPE, _LE_PRIORITY, _TAB_SCALER
    if _TFIDF is None and TFIDF_PATH.exists():
        _TFIDF = joblib.load(TFIDF_PATH)
    if _SVD is None and SVD_PATH.exists():
        _SVD = joblib.load(SVD_PATH)
    if _LE_ASSIGNEE is None and LABEL_ASSIGNEE.exists():
        _LE_ASSIGNEE = joblib.load(LABEL_ASSIGNEE)
    if _LE_TYPE is None and LABEL_TYPE.exists():
        _LE_TYPE = joblib.load(LABEL_TYPE)
    if _LE_PRIORITY is None and LABEL_PRIORITY.exists():
        _LE_PRIORITY = joblib.load(LABEL_PRIORITY)
    if _TAB_SCALER is None and TABULAR_SCALER.exists():
        _TAB_SCALER = joblib.load(TABULAR_SCALER)

def _lazy_load_sbert():
    """
    Attempt to lazily load SentenceTransformer.
    If a local SBERT path exists, prefer it.
    """
    global _SBERT
    if _SBERT is not None:
        return _SBERT

    with _lock:
        if _SBERT is not None:
            return _SBERT

        try:
            # import here to avoid import-time errors in app start
            from sentence_transformers import SentenceTransformer
        except Exception as e:
            # Provide actionable error message
            raise RuntimeError(
                "Could not import sentence_transformers. "
                "Either install a compatible version or pin huggingface-hub. "
                "Quick fix: pip install \"huggingface-hub==0.12.0\" \"sentence-transformers==2.2.2\". "
                f"Original error: {e}"
            ) from e

        # If user saved a local model directory, load it first
        if SBERT_LOCAL.exists():
            _SBERT = SentenceTransformer(str(SBERT_LOCAL))
        else:
            # fallback to small HF model id (network required)
            _SBERT = SentenceTransformer("all-MiniLM-L6-v2")

        return _SBERT

def load_all_artifacts():
    """
    Loads all joblib artifacts and prepares for inference.
    Call this once at app startup (safe).
    """
    _load_joblibs()
    # NN state (optional) - load lazy so missing NN file doesn't prevent app startup
    global _NN_STATE
    if NN_MODEL_PATH.exists():
        try:
            import torch
            _NN_STATE = torch.load(str(NN_MODEL_PATH), map_location="cpu")
        except Exception:
            _NN_STATE = None

def get_vector_for_texts(texts, use_sbert=True, batch_size=64):
    """
    Returns numpy array of combined features (SBERT + tfidf(+svd)).
    """
    import numpy as np
    _load_joblibs()

    parts = []
    if use_sbert:
        sbert = _lazy_load_sbert()
        sbert_emb = sbert.encode(texts, convert_to_numpy=True, show_progress_bar=False, batch_size=batch_size)
        parts.append(sbert_emb)
    if _TFIDF is not None:
        tf_mat = _TFIDF.transform(texts)
        if _SVD is not None:
            tf_red = _SVD.transform(tf_mat)
        else:
            tf_red = tf_mat.toarray()
        parts.append(tf_red.astype("float32"))
    if len(parts) == 0:
        raise RuntimeError("No text encoders available (SBERT or TF-IDF). Please ensure models exist.")
    import numpy as _np
    X = _np.concatenate(parts, axis=1).astype("float32")
    return X

# small infer helper - will be used by app
def recommend_developers_for_text(text, top_k=5):
    """
    Returns top_k assignee usernames with confidences. Uses NN model when available.
    If NN not available, fallback to TF-IDF + sklearn/xgboost baseline if present.
    """
    _load_joblibs()
    sbert = None
    try:
        sbert = _lazy_load_sbert()
    except RuntimeError as e:
        # allow fallback to TF-IDF only if TFIDF is present
        if _TFIDF is None:
            raise

    X = get_vector_for_texts([text], use_sbert=(sbert is not None))
    # try to use torch NN
    try:
        import torch
        from torch.nn import functional as F
        if _NN_STATE is None and NN_MODEL_PATH.exists():
            _NN_STATE = torch.load(str(NN_MODEL_PATH), map_location="cpu")
        if _NN_STATE is not None:
            # we require the model architecture to be present in application to load state - keep model class in app
            # The app should import MLPMultiTask from your train script and instantiate same arch
            from train_nn_classification import MLPMultiTask  # ensure your path allows this
            num_devs = len(_LE_ASSIGNEE.classes_) if _LE_ASSIGNEE is not None else None
            num_types = len(_LE_TYPE.classes_) if _LE_TYPE is not None else 0
            num_prior = len(_LE_PRIORITY.classes_) if _LE_PRIORITY is not None else 0
            model = MLPMultiTask(X.shape[1], num_devs, num_types, num_prior)
            model.load_state_dict(_NN_STATE)
            model.eval()
            with torch.no_grad():
                xb = torch.tensor(X, dtype=torch.float32)
                logits_dev, *_ = model(xb)
                probs = F.softmax(logits_dev, dim=1).cpu().numpy()[0]
            # map top-k
            if _LE_ASSIGNEE is None:
                raise RuntimeError("Assignee label encoder missing.")
            idxs = probs.argsort()[-top_k:][::-1]
            labels = _LE_ASSIGNEE.inverse_transform(idxs)
            confidences = probs[idxs].tolist()
            return list(zip(labels, confidences))
    except Exception as e:
        # fallback path if NN inference fails; we'll try sklearn/xgboost baseline if available
        pass

    # fallback to tfidf + baseline (xgboost/similar)
    try:
        import joblib as _jl
        xgb_model_path = MODELS_DIR / "xgb_baseline.joblib"
        if xgb_model_path.exists():
            m = _jl.load(str(xgb_model_path))
            # try model.predict_proba
            try:
                probs = m.predict_proba(X)
            except Exception:
                probs = m.predict_proba(X if hasattr(X, "toarray") else X)
            idxs = probs[0].argsort()[-top_k:][::-1]
            labels = _LE_ASSIGNEE.inverse_transform(idxs)
            confidences = probs[0, idxs].tolist()
            return list(zip(labels, confidences))
    except Exception:
        pass

    # If nothing available, return empty suggestion
    return []

# Load artifacts at import time safely (optional)
try:
    load_all_artifacts()
except Exception:
    # don't crash import — app will call functions which attempt lazy-load
    pass

# Export a simple MODEL object mapping to helper functions for app usage
MODEL = {
    "recommend": recommend_developers_for_text,
    "get_vector_for_texts": get_vector_for_texts,
    "load_artifacts": load_all_artifacts
}
