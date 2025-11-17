# download_and_save_sbert.py
from sentence_transformers import SentenceTransformer
import os

os.makedirs("models", exist_ok=True)
model_id = "all-MiniLM-L6-v2"   # small & fast; change if you prefer a larger model
print("Downloading SBERT:", model_id)
sbert = SentenceTransformer(model_id)   # requires internet
sbert.save("models/sbert_model")
print("Saved SBERT to: models/sbert_model")
