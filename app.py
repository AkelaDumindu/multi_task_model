# app.py
import os
import hmac
import hashlib
import logging
from flask import Flask, request, jsonify, abort
from dotenv import load_dotenv
from github import Github, Auth, GithubIntegration
from recommender_core import RecommenderCore

# --- 1. Setup Logging & Config ---
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
load_dotenv()

GITHUB_APP_ID = os.getenv("GITHUB_APP_ID")
GITHUB_PRIVATE_KEY_PATH = os.getenv("GITHUB_PRIVATE_KEY_PATH")
WEBHOOK_SECRET = os.getenv("GITHUB_WEBHOOK_SECRET") # Changed to match your .env
TOP_K = int(os.getenv("TOP_K", "5"))

if not (GITHUB_APP_ID and GITHUB_PRIVATE_KEY_PATH and WEBHOOK_SECRET):
    logging.error("❌ Missing keys in .env. Please check GITHUB_APP_ID, WEBHOOK_SECRET, etc.")

# --- 2. Initialize Model (Load ONCE at startup) ---
print("⏳ Loading Recommender System... (This may take a moment)")
try:
    # This loads the heavy model into memory immediately
    recommender = RecommenderCore(models_dir="models", data_dir="data")
    logging.info("✅ Recommender System Loaded Successfully.")
except Exception as e:
    logging.error(f"⚠️ Failed to load RecommenderCore: {e}")
    recommender = None

app = Flask(__name__)

# --- 3. Helper Functions ---
def verify_github_signature(payload, signature_header, secret):
    if not signature_header: return False
    sha_name, signature = signature_header.split('=')
    if sha_name != 'sha256': return False
    mac = hmac.new(secret.encode(), msg=payload, digestmod=hashlib.sha256)
    return hmac.compare_digest(mac.hexdigest(), signature)

def get_github_client(installation_id):
    """Authenticates as the GitHub App"""
    with open(GITHUB_PRIVATE_KEY_PATH, 'r') as f:
        private_key = f.read()
    integration = GithubIntegration(GITHUB_APP_ID, private_key)
    access_token = integration.get_access_token(installation_id).token
    return Github(auth=Auth.Token(access_token))

# --- 4. Routes ---

@app.route("/health", methods=["GET"])
def health():
    """Simple check to see if server is running"""
    status = "healthy" if recommender else "degraded (model failed)"
    return jsonify({"status": status})

@app.route("/webhook", methods=["POST"])
def webhook():
    # 1. Verify Signature
    signature = request.headers.get("X-Hub-Signature-256")
    if not verify_github_signature(request.data, signature, WEBHOOK_SECRET):
        logging.warning("⚠️ Invalid webhook signature")
        abort(403, "Invalid signature")

    event = request.headers.get("X-GitHub-Event", "ping")
    payload = request.json

    if event == "ping":
        return jsonify({"msg": "pong"}), 200

    # 2. Handle Issue Open
    if event == "issues" and payload.get("action") == "opened":
        if not recommender:
            return jsonify({"error": "Model not loaded"}), 500

        try:
            process_issue(payload)
            return jsonify({"status": "success"}), 200
        except Exception as e:
            logging.error(f"❌ Error processing issue: {e}")
            return jsonify({"error": str(e)}), 500

    return jsonify({"msg": "Event ignored"}), 200

def process_issue(payload):
    """Extracts data, predicts, and comments"""
    issue = payload.get("issue", {})
    repo = payload.get("repository", {})
    installation_id = payload.get("installation", {}).get("id")

    repo_name = repo.get("full_name")
    issue_number = issue.get("number")
    title = issue.get("title", "")
    body = issue.get("body", "") or ""
    text = f"{title} {body}"

    logging.info(f"📩 Processing Issue #{issue_number} in {repo_name}")

    # --- PREDICT ---
    # The recommender already filters candidates internally based on your JSON files
    recommendations, type_pred, priority_pred = recommender.get_recommendations(
        repo_name, text, top_k=TOP_K
    )

    # --- FORMAT COMMENT ---
    lines = [
        "### 🤖 AI Triage Assistant",
        "",
        "Based on the issue description, here are my recommendations:",
        "",
        f"**Top-{TOP_K} Recommended Developers:**",
        "| Rank | Developer | Confidence |",
        "| :--- | :--- | :--- |"
    ]
    
    if recommendations:
        for i, (dev, conf) in enumerate(recommendations, 1):
            lines.append(f"| {i} | @{dev} | {conf*100:.1f}% |")
    else:
        lines.append("| - | *No eligible developers found* | - |")

    lines.append("")
    lines.append("---")
    lines.append("**Issue Analysis:**")
    lines.append(f"- 🏷️ **Type:** `{type_pred[0]}` ({type_pred[1]*100:.1f}%)")
    lines.append(f"- ⚡ **Priority:** `{priority_pred[0]}` ({priority_pred[1]*100:.1f}%)")

    comment_body = "\n".join(lines)

    # --- POST TO GITHUB ---
    gh = get_github_client(installation_id)
    repo_obj = gh.get_repo(repo_name)
    issue_obj = repo_obj.get_issue(issue_number)
    issue_obj.create_comment(comment_body)
    
    logging.info(f"✅ Comment posted to {repo_name} #{issue_number}")

# --- 5. Run Server ---
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)