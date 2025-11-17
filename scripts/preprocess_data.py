#!/usr/bin/env python3
"""
Preprocess per-repo JSON files into a single combined CSV for training.

Improvements:
 - Calculates developer-specific features (commit count, issue count)
 - robust label handling (list/dict/string)
 - simple heuristics for issue_type and priority
 - normalize assignee extraction
 - skip PRs, skip empty text
 - avoid duplicate issues
"""
import os, glob, json
import pandas as pd
from collections import defaultdict
from tqdm import tqdm

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
OUTPUT_CSV = os.path.join(DATA_DIR, "combined_dataset.csv")

# --- Feature Extraction Helpers (NEW) ---

def load_json_data(file_path):
    """Safely load a JSON file, returning an empty list on failure."""
    if not os.path.exists(file_path):
        return []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"Warning: Failed to load {file_path}: {e}")
        return []

def calculate_dev_stats(repo_folder_path):
    """
    Calculates commit and closed issue counts for each developer in a repo.
    """
    dev_commits = defaultdict(int)
    dev_issues_closed = defaultdict(int)
    
    # 1. Count commits
    commits = load_json_data(os.path.join(repo_folder_path, "commits.json"))
    for commit in commits:
        author_login = commit.get("author")
        if isinstance(author_login, dict): # Handle nested author object
             author_login = author_login.get("login")
        if author_login:
            dev_commits[author_login] += 1
            
    # 2. Count closed issues (to measure experience)
    all_issues = load_json_data(os.path.join(repo_folder_path, "issues.json"))
    for issue in all_issues:
        assignee = normalize_assignee(issue)
        if assignee and issue.get("state") == "closed":
            dev_issues_closed[assignee] += 1
            
    return {"commits": dev_commits, "issues_closed": dev_issues_closed}

# --- Original Helper Functions ---

def infer_issue_type_from_labels(labels):
    if not labels: return ""
    labels_lower = [l.lower() for l in labels]
    for l in labels_lower:
        if any(k in l for k in ["bug", "defect", "crash", "error", "fix"]): return "bug"
    for l in labels_lower:
        if any(k in l for k in ["feature", "enhancement", "proposal", "improvement"]): return "feature"
    for l in labels_lower:
        if any(k in l for k in ["doc", "documentation", "readme", "docs"]): return "documentation"
    for l in labels_lower:
        if any(k in l for k in ["question", "help", "howto", "qs"]): return "question"
    return ""

def infer_priority_from_labels(labels, title, body):
    txt = " ".join([title or "", body or ""]).lower()
    labels_lower = [l.lower() for l in (labels or [])]
    for l in labels_lower:
        if any(k in l for k in ["priority: critical", "priority: high", "critical", "high"]): return "high"
        if any(k in l for k in ["priority: low", "low", "minor"]): return "low"
        if "priority" in l and "medium" in l: return "medium"
    if any(k in txt for k in ["urgent", "critical", "blocker", "severe"]): return "high"
    if any(k in txt for k in ["low priority", "minor", "trivial"]): return "low"
    return ""

def normalize_assignee(issue):
    a = ""
    try:
        assignee = issue.get("assignee")
        if assignee:
            if isinstance(assignee, dict): a = assignee.get("login") or assignee.get("name") or ""
            else: a = str(assignee)
        else:
            assignees = issue.get("assignees") or []
            if isinstance(assignees, list) and len(assignees) > 0:
                first = assignees[0]
                if isinstance(first, dict): a = first.get("login") or first.get("name") or ""
                else: a = str(first)
    except Exception: a = ""
    return (a or "").strip()

def extract_labels(issue):
    labels = issue.get("labels", []) or []
    names = []
    if isinstance(labels, list):
        for lb in labels:
            if isinstance(lb, dict): names.append(lb.get("name", "") or "")
            else: names.append(str(lb) or "")
    elif isinstance(labels, str):
        names = [l.strip() for l in labels.split(",") if l.strip()]
    return [n for n in names if n]

def extract_text(issue):
    if issue.get("text"): return str(issue.get("text")).strip()
    title = issue.get("title") or ""
    body = issue.get("body") or ""
    return f"{title} {body}".strip()

def load_issues_from_repo(repo_folder):
    issues_path = os.path.join(repo_folder, "issues.json")
    return load_json_data(issues_path) # Use safe loader

def main():
    rows = []
    seen_keys = set()
    if not os.path.exists(DATA_DIR):
        print("Data folder not found:", DATA_DIR)
        return

    repo_folders = sorted([f for f in glob.glob(os.path.join(DATA_DIR, "*")) if os.path.isdir(f)])
    print(f"Found {len(repo_folders)} repository folders.")

    for repo_folder in tqdm(repo_folders, desc="Processing Repos"):
        repo_name = os.path.basename(repo_folder)
        
        # --- NEW: Calculate dev stats for this repo ---
        dev_stats = calculate_dev_stats(repo_folder)
        dev_commits = dev_stats["commits"]
        dev_issues_closed = dev_stats["issues_closed"]
        
        issues = load_issues_from_repo(repo_folder)
        if not issues:
            continue

        for issue in issues:
            try:
                if issue.get("pull_request") or issue.get("pull_request_url") or issue.get("is_pull_request"):
                    continue
                txt = extract_text(issue)
                if not txt or not txt.strip():
                    continue
                
                number = issue.get("number") or issue.get("id") or ""
                key = f"{repo_name}::{number}"
                if key in seen_keys:
                    continue
                seen_keys.add(key)

                labels = extract_labels(issue)
                issue_type = infer_issue_type_from_labels(labels)
                priority = infer_priority_from_labels(labels, issue.get("title", ""), issue.get("body", ""))

                assignee = normalize_assignee(issue)
                
                # --- NEW: Get the features for this specific assignee ---
                dev_repo_commits = dev_commits.get(assignee, 0)
                dev_repo_issues_closed = dev_issues_closed.get(assignee, 0)

                rows.append({
                    "repo": repo_name,
                    "number": number,
                    "text": txt,
                    "title": issue.get("title", ""),
                    "body": issue.get("body", ""),
                    "assignee": assignee,
                    "labels": "|".join(labels),
                    "issue_type": issue_type,
                    "priority": priority,
                    "state": issue.get("state") or "",
                    "created_at": issue.get("created_at") or issue.get("createdAt") or "",
                    "closed_at": issue.get("closed_at") or issue.get("closedAt") or "",
                    "url": issue.get("html_url") or issue.get("url") or "",
                    # --- NEW FEATURE COLUMNS ---
                    "dev_repo_commits": dev_repo_commits,
                    "dev_repo_issues_closed": dev_repo_issues_closed
                })
            except Exception as e:
                print(f"Skipping issue in {repo_name} due to error: {e}")
                continue

    if not rows:
        print("No issues found to combine. Check data/<repo>/issues.json files.")
        return

    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["repo", "number", "text"])
    
    # Define column types
    str_cols = ["text", "assignee", "issue_type", "priority", "labels", "title", "body", "repo"]
    num_cols = ["dev_repo_commits", "dev_repo_issues_closed"]

    for c in str_cols:
        if c in df.columns:
            df[c] = df[c].astype(str)
    for c in num_cols:
         if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0).astype(int)

    os.makedirs(DATA_DIR, exist_ok=True)
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"Saved combined dataset to: {OUTPUT_CSV} (rows: {len(df)})")

if __name__ == "__main__":
    main()