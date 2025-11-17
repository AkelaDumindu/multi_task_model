# github_app_backend/github_auth.py
import time, jwt, requests, os
from typing import Optional

GITHUB_API = "https://api.github.com"

def load_private_key(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()

def generate_jwt(app_id: str, private_key_path: str, expire_seconds: int = 540) -> str:
    """
    Generate a signed JSON Web Token for GitHub App authentication.
    expire_seconds default 9 minutes (must be <= 10 minutes)
    """
    private_key = load_private_key(private_key_path)
    now = int(time.time())
    payload = {
        "iat": now - 60,
        "exp": now + expire_seconds,
        "iss": int(app_id)
    }
    token = jwt.encode(payload, private_key, algorithm="RS256")
    if isinstance(token, bytes):
        token = token.decode("utf-8")
    return token

def get_installation_token(app_id: str, private_key_path: str, installation_id: Optional[int] = None) -> str:
    """
    Exchange App JWT for an installation token.
    If installation_id is None, we try to get the first installation for the App.
    Returns the installation access token string.
    """
    jwt_token = generate_jwt(app_id, private_key_path)
    headers = {"Authorization": f"Bearer {jwt_token}", "Accept": "application/vnd.github+json"}
    if installation_id is None:
        # list installations
        r = requests.get(f"{GITHUB_API}/app/installations", headers=headers)
        r.raise_for_status()
        installs = r.json()
        if not installs:
            raise RuntimeError("No installations found for this GitHub App.")
        installation_id = installs[0]["id"]

    # create installation access token
    r2 = requests.post(f"{GITHUB_API}/app/installations/{installation_id}/access_tokens", headers=headers)
    r2.raise_for_status()
    token = r2.json().get("token")
    if not token:
        raise RuntimeError("Failed to obtain installation token.")
    return token
