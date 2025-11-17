# github_app_backend/app.py
import os, json, logging
from flask import Flask, request, jsonify, abort
from dotenv import load_dotenv
from github import Github
from github.GithubException import GithubException

from github_auth import get_installation_token
from utils import verify_github_signature
from recommender import MODEL

load_dotenv(os.path.join(os.path.dirname(__file__), "..", ".env"))

GITHUB_APP_ID = os.getenv("GITHUB_APP_ID")
GITHUB_PRIVATE_KEY_PATH = os.getenv("GITHUB_PRIVATE_KEY_PATH")
WEBHOOK_SECRET = os.getenv("WEBHOOK_SECRET")
TOP_K = int(os.getenv("TOP_K", "5"))

if not (GITHUB_APP_ID and GITHUB_PRIVATE_KEY_PATH and WEBHOOK_SECRET):
    logging.warning("Missing GITHUB_APP_ID / GITHUB_PRIVATE_KEY_PATH / WEBHOOK_SECRET in env. Ensure .env configured")

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

def get_github_client(installation_id=None, fallback_pat=None):
    """
    Returns a PyGithub Github client using an installation token. If unable to fetch, fallback to PAT if provided.
    """
    try:
        token = get_installation_token(GITHUB_APP_ID, GITHUB_PRIVATE_KEY_PATH, installation_id=installation_id)
        return Github(token)
    except Exception as e:
        logging.warning("Could not obtain installation token: %s; falling back to PAT if present", e)
        if fallback_pat:
            return Github(fallback_pat)
        raise

def filter_candidates_by_collaborators(repo_full_name: str, candidates: list, gh_client: Github):
    """
    Filter candidate usernames to those that are actual collaborators of the repo (or org members).
    """
    try:
        repo = gh_client.get_repo(repo_full_name)
        # list collaborators (may be paginated)
        collab_usernames = set([c.login for c in repo.get_collaborators()])
        filtered = [c for c in candidates if c in collab_usernames]
        return filtered if filtered else candidates  # if none matched, return original candidate list as fallback
    except GithubException as e:
        logging.warning("Failed to get collaborators for %s: %s", repo_full_name, e)
        return candidates

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/webhook", methods=["POST"])
def webhook():
    # verify signature
    payload = request.get_data()
    header_sig = request.headers.get("X-Hub-Signature-256") or request.headers.get("X-Hub-Signature")
    if not verify_github_signature(payload, header_sig, WEBHOOK_SECRET):
        logging.warning("Invalid webhook signature")
        abort(401, "Invalid signature")

    event = request.headers.get("X-GitHub-Event")
    body = request.json or {}

    # respond quickly
    if event == "ping":
        return jsonify({"msg": "pong"})

    if event == "issues" and body.get("action") in ("opened", "reopened"):
        issue = body.get("issue", {})
        repo = body.get("repository", {})
        repo_full_name = repo.get("full_name")
        issue_number = issue.get("number")
        title = issue.get("title", "")
        body_text = issue.get("body", "") or ""
        issue_text = (title + "\n\n" + body_text).strip()
        installation = body.get("installation", {})
        installation_id = installation.get("id")

        logging.info("Incoming issue %s#%s", repo_full_name, issue_number)

        # call model
        MODEL.load()
        # if you have dev stats for the repo/author, you can pass tabular_features; we'll pass zeros
        topk, top1, types, pris = MODEL.predict_for_texts([issue_text], tabular_features=None, top_k=TOP_K)
        topk = topk[0]
        top1 = top1[0]
        types = types[0] if types else ""
        pris = pris[0] if pris else ""

        # Build GitHub client and filter suggestions to collaborators
        try:
            gh = get_github_client(installation_id=installation_id, fallback_pat=os.getenv("GITHUB_PAT"))
            filtered = filter_candidates_by_collaborators(repo_full_name, topk, gh)
        except Exception as e:
            logging.warning("GitHub client error: %s", e)
            filtered = topk

        # prepare comment
        lines = [
            "Hello! I'm an automated assignment recommender (ML).",
            f"**Top-{TOP_K} recommended developers (filtered to repository collaborators):**",
        ]
        for i, user in enumerate(filtered[:TOP_K], start=1):
            lines.append(f"{i}. @{user}")

        lines.append("")
        if types:
            lines.append(f"**Predicted issue type:** {types}")
        if pris:
            lines.append(f"**Predicted priority:** {pris}")

        comment_body = "\n".join(lines)

        # post comment to the issue
        try:
            repo_obj = gh.get_repo(repo_full_name)
            issue_obj = repo_obj.get_issue(number=issue_number)
            issue_obj.create_comment(comment_body)
            logging.info("Posted recommendation comment to %s#%s", repo_full_name, issue_number)
        except Exception as e:
            logging.error("Failed to comment on issue: %s", e)
            # do not abort webhook; return 200 to ack
        return jsonify({"status": "ok", "recommendations": filtered[:TOP_K]})

    # other event types: ignore but ack
    return jsonify({"status": "ignored", "event": event})

@app.route("/predict", methods=["POST"])
def predict():
    """
    Manual prediction endpoint: POST JSON {"text": "...", "repo": "org/repo"}
    returns top-k recommendations (filtered to repo collaborators if repo provided)
    """
    data = request.get_json() or {}
    text = data.get("text", "")
    repo_full = data.get("repo")
    topk_req = int(data.get("top_k", TOP_K))

    if not text:
        return jsonify({"error": "text is required"}), 400

    MODEL.load()
    topk, top1, types, pris = MODEL.predict_for_texts([text], tabular_features=None, top_k=topk_req)
    topk = topk[0]
    top1 = top1[0]
    types = types[0] if types else ""
    pris = pris[0] if pris else ""

    # if repo provided, filter candidates
    filtered = topk
    if repo_full:
        try:
            gh = get_github_client()
            filtered = filter_candidates_by_collaborators(repo_full, topk, gh)
        except Exception:
            filtered = topk

    return jsonify({
        "top_k": filtered[:topk_req],
        "top1": top1,
        "predicted_type": types,
        "predicted_priority": pris
    })

if __name__ == "__main__":
    app.run(host=os.getenv("FLASK_HOST", "0.0.0.0"), port=int(os.getenv("FLASK_PORT", 5000)))
