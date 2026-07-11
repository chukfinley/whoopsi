"""Whoop authentication — Cognito login, JWT decode, token persistence."""

import json
import base64
import os
import time
from pathlib import Path

import requests

COGNITO_URL = "https://api.prod.whoop.com/auth-service/v3/whoop/"

DEFAULT_APP_VERSION = "5.443.0"
DEFAULT_APP_VERSION_CODE = "426233"

# Real headers used by Whoop Android app. Cloudflare blocks if UA looks suspicious.
COGNITO_HEADERS = {
    "Content-Type": "application/x-amz-json-1.1",
    "X-Amz-Target": "AWSCognitoIdentityProviderService.InitiateAuth",
    "User-Agent": (
        "aws-sdk-kotlin/1.6.2 ua/2.1 api/cognito-identity-provider#1.6.2 "
        "os/android#4.14.190 lang/kotlin#2.3.0 md/javaVersion#0 md/jvmName#Dalvik "
        "md/jvmVersion#2.1.0 md/androidApiVersion#33 md/androidRelease#13 m/E,N, "
        f"Whoop-Android\\{DEFAULT_APP_VERSION}"
    ),
    "X-Amz-User-Agent": "aws-sdk-kotlin/1.6.2",
    "amz-sdk-invocation-id": "00000000-0000-0000-0000-000000000000",
    "amz-sdk-request": "attempt=1; max=1",
    "Accept-Encoding": "identity",
    "x-whoop-package-name": "com.whoop.android",
    "x-whoop-app-version": DEFAULT_APP_VERSION,
    "x-whoop-app-version-code": DEFAULT_APP_VERSION_CODE,
    "x-whoop-device-platform": "ANDROID",
}

TOKEN_DIR = Path.home() / ".whoop"
TOKEN_FILE = TOKEN_DIR / "token.json"


def _resolve_client_id(token_data: dict | None = None) -> str:
    """Pick ClientId from env > token.json > JWT claim. Raise with hint if none."""
    cid = os.environ.get("WHOOP_COGNITO_CLIENT_ID", "").strip()
    if cid:
        return cid
    if token_data:
        cid = token_data.get("client_id", "").strip()
        if cid:
            return cid
        # Last resort: extract from existing access_token
        claims = decode_jwt(token_data.get("access_token", ""))
        cid = claims.get("client_id", "").strip()
        if cid:
            return cid
    raise RuntimeError(
        "Cognito ClientId missing. Set WHOOP_COGNITO_CLIENT_ID env var "
        "or run `whoop login` (extracts ClientId from JWT)."
    )


def _post_cognito(payload: dict) -> dict:
    """POST to Cognito with real Whoop headers. Surface useful errors."""
    try:
        resp = requests.post(
            COGNITO_URL, json=payload, headers=COGNITO_HEADERS, timeout=30
        )
    except requests.RequestException as e:
        raise RuntimeError(f"Cognito request failed: {e}")

    ct = resp.headers.get("Content-Type", "")
    if "json" not in ct:
        snippet = resp.text[:200].replace("\n", " ")
        raise RuntimeError(
            f"Cognito non-JSON response (HTTP {resp.status_code}, {ct}). "
            f"Likely Cloudflare block. Body: {snippet}"
        )

    try:
        body = resp.json()
    except ValueError:
        raise RuntimeError(f"Cognito JSON parse failed (HTTP {resp.status_code})")

    if resp.status_code != 200:
        error = body.get("message") or body.get("__type") or "Unknown error"
        raise RuntimeError(f"Cognito HTTP {resp.status_code}: {error}")

    return body


def decode_jwt(token: str) -> dict:
    """Decode JWT payload without verification."""
    if not token:
        return {}
    parts = token.split(".")
    if len(parts) != 3:
        return {}
    payload = parts[1] + "=" * (-len(payload := parts[1]) % 4)
    try:
        return json.loads(base64.urlsafe_b64decode(payload))
    except Exception:
        return {}


def login(email: str, password: str) -> dict:
    """Authenticate via Cognito. Returns token dict for persistence."""
    client_id = _resolve_client_id()
    body = _post_cognito({
        "AuthFlow": "USER_PASSWORD_AUTH",
        "ClientId": client_id,
        "AuthParameters": {"USERNAME": email, "PASSWORD": password},
    })

    if body.get("ChallengeName"):
        raise RuntimeError(f"Auth challenge required: {body['ChallengeName']}")

    result = body.get("AuthenticationResult", {})
    access = result.get("AccessToken")
    refresh_tok = result.get("RefreshToken")
    if not access:
        raise RuntimeError("Login succeeded but no access token returned")

    claims = decode_jwt(access)
    user_id = claims.get("custom:user_id") or claims.get("sub", "")
    expires_at = claims.get("exp", int(time.time()) + 86400)

    token_data = {
        "access_token": access,
        "refresh_token": refresh_tok,
        "user_id": user_id,
        "email": email,
        "expires_at": expires_at,
        "client_id": claims.get("client_id", client_id),
    }
    save_token(token_data)
    return token_data


def refresh(token_data: dict) -> dict:
    """Refresh an expired access token using the refresh token."""
    rt = token_data.get("refresh_token")
    if not rt:
        raise RuntimeError("No refresh token available. Run: whoop login")

    client_id = _resolve_client_id(token_data)
    body = _post_cognito({
        "AuthFlow": "REFRESH_TOKEN_AUTH",
        "ClientId": client_id,
        "AuthParameters": {"REFRESH_TOKEN": rt},
    })

    result = body.get("AuthenticationResult", {})
    access = result.get("AccessToken")
    if not access:
        raise RuntimeError("Refresh succeeded but no new access token")

    claims = decode_jwt(access)
    token_data["access_token"] = access
    token_data["user_id"] = claims.get("custom:user_id") or token_data.get(
        "user_id", ""
    )
    token_data["expires_at"] = claims.get("exp", int(time.time()) + 86400)
    token_data["client_id"] = claims.get("client_id", client_id)
    # Refresh token stays the same (long-lived)
    save_token(token_data)
    return token_data


def save_token(token_data: dict):
    """Persist token to ~/.whoop/token.json."""
    TOKEN_DIR.mkdir(parents=True, exist_ok=True)
    TOKEN_FILE.write_text(json.dumps(token_data, indent=2))
    TOKEN_FILE.chmod(0o600)


def load_token() -> dict | None:
    """Load persisted token, return None if missing."""
    if not TOKEN_FILE.exists():
        return None
    try:
        return json.loads(TOKEN_FILE.read_text())
    except (json.JSONDecodeError, OSError):
        return None


def get_token() -> dict:
    """Get a valid token — load from disk, auto-refresh if expired."""
    td = load_token()
    if not td:
        raise RuntimeError("Not logged in. Run: whoop login")

    # Backfill client_id from access_token JWT if missing (one-time migration)
    if not td.get("client_id"):
        claims = decode_jwt(td.get("access_token", ""))
        cid = claims.get("client_id")
        if cid:
            td["client_id"] = cid
            save_token(td)

    # Check expiry (refresh 5 min before actual expiry)
    if td.get("expires_at", 0) < time.time() + 300:
        try:
            td = refresh(td)
        except RuntimeError as e:
            raise RuntimeError(
                f"Token expired and refresh failed: {e}\nRun: whoop login"
            )

    return td


def resolve_user_id(token: str) -> str:
    """Get user_id from JWT or API fallback."""
    claims = decode_jwt(token)
    uid = claims.get("custom:user_id")
    if uid:
        return uid
    from whoop_cli.api import api_get

    data = api_get("developer/v1/user/profile/basic", token)
    return str(data.get("user_id", "")) if data else ""
