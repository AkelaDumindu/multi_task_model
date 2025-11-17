# github_app_backend/utils.py
import hmac, hashlib, os
from flask import request

def verify_github_signature(payload_body: bytes, header_signature: str, secret: str) -> bool:
    """
    Verify GitHub webhook signature.
    header_signature is like "sha256=..." or "sha1=..."
    """
    if not header_signature:
        return False
    sha_name, signature = header_signature.split("=", 1)
    if sha_name not in ("sha1", "sha256"):
        return False
    if sha_name == "sha1":
        mac = hmac.new(secret.encode(), msg=payload_body, digestmod=hashlib.sha1)
    else:
        mac = hmac.new(secret.encode(), msg=payload_body, digestmod=hashlib.sha256)
    expected = mac.hexdigest()
    # use hmac.compare_digest to prevent timing attacks
    return hmac.compare_digest(expected, signature)
