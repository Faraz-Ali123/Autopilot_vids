"""YouTube Shorts publisher using google-api-python-client with OAuth and dry-run support."""

from __future__ import annotations

import json
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

logger = logging.getLogger("reel_autopilot.publisher")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)

YOUTUBE_UPLOAD_SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]
YOUTUBE_OAUTH_SCOPES = [
    "https://www.googleapis.com/auth/youtube.upload",
    "https://www.googleapis.com/auth/youtube.readonly",
]


class PublishError(RuntimeError):
    """Raised when YouTube Shorts publishing fails."""


class PublishConfigError(PublishError):
    """Raised when required OAuth credentials or client secrets are missing."""


def parse_dry_run_env() -> bool | None:
    """Return True/False when DRY_RUN is explicitly set, or None if unset."""
    load_dotenv()
    raw = os.getenv("DRY_RUN", "").strip().lower()
    if raw in {"1", "true", "yes", "on"}:
        return True
    if raw in {"0", "false", "no", "off"}:
        return False
    return None


def build_caption(draft: dict[str, Any]) -> str:
    """Assemble a clean YouTube Shorts description including #Shorts."""
    explicit_desc = (draft.get("description") or "").strip()
    if explicit_desc:
        if "#shorts" not in explicit_desc.lower():
            return f"{explicit_desc}\n\n#Shorts"
        return explicit_desc

    parts: list[str] = []
    hook = (draft.get("hook") or "").strip()
    narration = (draft.get("narration") or "").strip()
    title = (draft.get("title") or "").strip()

    if hook:
        parts.append(hook)
    if narration and narration != hook:
        if hook and narration.startswith(hook):
            remainder = narration[len(hook) :].strip()
            if remainder:
                parts.append(remainder)
        else:
            parts.append(narration)
    elif title and not parts:
        parts.append(title)

    tags = [str(t).strip().lstrip("#").replace(" ", "") for t in (draft.get("tags") or []) if str(t).strip()]
    hashtags = [f"#{t}" for t in tags[:8]]
    if "#Shorts" not in hashtags and "#shorts" not in hashtags:
        hashtags.insert(0, "#Shorts")
    if hashtags:
        parts.append(" ".join(hashtags))

    return "\n\n".join(parts).strip()


def resolve_first_existing(candidates: list[Path], default_path: Path) -> Path:
    for path in candidates:
        if path.is_file():
            return path
    return default_path


def materialize_env_json(env_var: str, filename: str) -> Path | None:
    """Write a JSON credential payload from an environment variable into /tmp if valid."""
    raw = os.getenv(env_var, "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return None
    except Exception as exc:
        logger.warning("Ignoring invalid JSON in %s: %s", env_var, exc)
        return None

    target = Path(tempfile.gettempdir()) / filename
    target.write_text(json.dumps(parsed), encoding="utf-8")
    try:
        os.chmod(target, 0o600)
    except OSError:
        pass
    return target


class YouTubeShortsPublisher:
    """Uploads vertical MP4 drafts to YouTube Shorts via google-api-python-client."""

    name = "youtube"

    def __init__(
        self,
        client_secret_file: Path | None = None,
        token_file: Path | None = None,
        privacy_status: str | None = None,
        category_id: str | None = None,
    ) -> None:
        load_dotenv()
        env_secret = os.getenv("YOUTUBE_CLIENT_SECRET_FILE", "").strip()
        if client_secret_file:
            self.client_secret_file = Path(client_secret_file)
        elif env_secret:
            self.client_secret_file = Path(env_secret)
        else:
            local_secret = resolve_first_existing(
                [Path("credentials/client_secret.json"), Path("client_secret.json")],
                Path("credentials/client_secret.json"),
            )
            if local_secret.is_file():
                self.client_secret_file = local_secret
            else:
                env_mat_secret = materialize_env_json("GOOGLE_CLIENT_SECRET_JSON", "google_client_secret.json")
                self.client_secret_file = env_mat_secret or local_secret

        env_token = os.getenv("YOUTUBE_TOKEN_FILE", "").strip()
        if token_file:
            self.token_file = Path(token_file)
        elif env_token:
            self.token_file = Path(env_token)
        else:
            local_token = resolve_first_existing(
                [Path("data/token.json"), Path("token.json"), Path("data/youtube_token.json")],
                Path("data/token.json"),
            )
            if local_token.is_file():
                self.token_file = local_token
            else:
                env_mat_token = materialize_env_json("GOOGLE_TOKEN_JSON", "google_token.json")
                self.token_file = env_mat_token or local_token

        self.privacy_status = (privacy_status or os.getenv("YOUTUBE_PRIVACY_STATUS", "public")).strip() or "public"
        self.category_id = (category_id or os.getenv("YOUTUBE_CATEGORY_ID", "22")).strip() or "22"

    def is_configured(self) -> bool:
        return self.token_file.is_file() or self.client_secret_file.is_file()

    def status_summary(self) -> dict[str, Any]:
        return {
            "configured": self.is_configured(),
            "has_token": self.token_file.is_file(),
            "has_client_secret": self.client_secret_file.is_file(),
            "client_secret_file": str(self.client_secret_file),
            "token_file": str(self.token_file),
            "privacy_status": self.privacy_status,
        }

    def get_account_status(self, fetch_channel: bool = True) -> dict[str, Any]:
        """Inspect token.json and optionally read the authorized YouTube channel title/id."""
        summary = self.status_summary()
        summary["channel_id"] = None
        summary["channel_title"] = None
        summary["auth_error"] = None

        if not self.token_file.is_file():
            return summary

        if not fetch_channel:
            return summary

        try:
            creds = Credentials.from_authorized_user_file(str(self.token_file))
            if creds and creds.expired and creds.refresh_token:
                creds.refresh(Request())
                self._save_credentials(creds)
            if creds and creds.valid:
                youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)
                resp = youtube.channels().list(part="snippet", mine=True).execute()
                items = resp.get("items") or []
                if items:
                    summary["channel_id"] = items[0].get("id")
                    summary["channel_title"] = (items[0].get("snippet") or {}).get("title")
        except Exception as exc:
            err_str = str(exc)
            if "insufficientPermissions" in err_str:
                summary["channel_title"] = "Authorized (upload scope)"
            else:
                summary["auth_error"] = err_str

        return summary

    def disconnect_token(self) -> bool:
        """Remove saved token.json safely so the next upload prompts for OAuth."""
        removed = False
        env_token = os.getenv("YOUTUBE_TOKEN_FILE", "").strip()
        targets = (self.token_file,) if env_token else (
            self.token_file,
            Path("data/token.json"),
            Path("token.json"),
            Path("data/youtube_token.json"),
            Path(tempfile.gettempdir()) / "google_token.json",
        )
        for candidate in dict.fromkeys(targets):
            if candidate.is_file():
                try:
                    candidate.unlink()
                    removed = True
                except OSError as exc:
                    logger.warning("Could not remove token file %s: %s", candidate, exc)
        return removed

    def switch_account(self) -> dict[str, Any]:
        """Disconnect current OAuth token and return refreshed account status."""
        removed = self.disconnect_token()
        status = self.get_account_status(fetch_channel=False)
        status["disconnected"] = removed
        status["message"] = (
            "Disconnected saved YouTube token. A Google OAuth browser consent prompt will open on your next upload."
        )
        return status

    def get_credentials(self) -> Credentials:
        """Load saved token.json, refresh when expired, or authorize via client_secret.json."""
        creds: Credentials | None = None
        if self.token_file.is_file():
            creds = Credentials.from_authorized_user_file(str(self.token_file))

        if creds and creds.valid:
            return creds

        if creds and creds.expired and creds.refresh_token:
            logger.info("Refreshing expired YouTube OAuth token from %s", self.token_file)
            creds.refresh(Request())
            self._save_credentials(creds)
            return creds

        if not self.client_secret_file.is_file():
            raise PublishConfigError(
                f"YouTube OAuth client secret not found at '{self.client_secret_file}' "
                f"and no valid token exists at '{self.token_file}'."
            )

        logger.info("Starting OAuth InstalledAppFlow using %s", self.client_secret_file)
        flow = InstalledAppFlow.from_client_secrets_file(str(self.client_secret_file), YOUTUBE_OAUTH_SCOPES)
        creds = flow.run_local_server(port=0)
        self._save_credentials(creds)
        return creds

    def _save_credentials(self, creds: Credentials) -> None:
        self.token_file.parent.mkdir(parents=True, exist_ok=True)
        self.token_file.write_text(creds.to_json(), encoding="utf-8")

    def build_video_metadata(self, video_path: Path, draft: dict[str, Any]) -> dict[str, Any]:
        raw_title = (draft.get("title") or video_path.stem).strip()
        if "#shorts" not in raw_title.lower() and len(raw_title) <= 92:
            video_title = f"{raw_title} #Shorts"
        else:
            video_title = raw_title[:100]

        tags = [str(t).strip() for t in (draft.get("tags") or []) if str(t).strip()]
        if "Shorts" not in tags:
            tags.append("Shorts")

        return {
            "snippet": {
                "title": video_title,
                "description": build_caption(draft),
                "tags": tags[:15],
                "categoryId": self.category_id,
            },
            "status": {
                "privacyStatus": self.privacy_status,
                "selfDeclaredMadeForKids": False,
            },
        }

    def dry_run_upload(self, video_path: Path, draft: dict[str, Any], reason: str) -> dict[str, Any]:
        body = self.build_video_metadata(video_path, draft)
        video_id = f"dryrun-yt-{video_path.stem}"
        url = f"https://youtube.com/shorts/{video_id}"
        logger.info(
            "[DRY RUN][YouTube] Would upload %s (%s) | title=%r | url=%s",
            video_path,
            reason,
            body["snippet"]["title"],
            url,
        )
        return {
            "platform": self.name,
            "dry_run": True,
            "reason": reason,
            "title": body["snippet"]["title"],
            "privacy_status": self.privacy_status,
            "video_id": video_id,
            "url": url,
        }

    def upload(self, video_path: Path, draft: dict[str, Any]) -> dict[str, Any]:
        """Insert a video into YouTube Shorts using resumable upload."""
        if not video_path.is_file():
            raise FileNotFoundError(f"Video file not found: {video_path}")

        creds = self.get_credentials()
        youtube = build("youtube", "v3", credentials=creds, cache_discovery=False)
        body = self.build_video_metadata(video_path, draft)

        media = MediaFileUpload(str(video_path), mimetype="video/mp4", chunksize=4 * 1024 * 1024, resumable=True)
        request = youtube.videos().insert(part="snippet,status", body=body, media_body=media)

        response: dict[str, Any] | None = None
        while response is None:
            _, response = request.next_chunk()

        video_id = response["id"]
        url = f"https://youtube.com/shorts/{video_id}"
        logger.info("[YouTube] Uploaded %s -> %s", video_path.name, url)
        return {
            "platform": self.name,
            "dry_run": False,
            "video_id": video_id,
            "url": url,
            "privacy_status": self.privacy_status,
        }


def publisher_status() -> dict[str, Any]:
    """Return YouTube Shorts configuration readiness and dry-run flag."""
    dry_run_env = parse_dry_run_env()
    yt = YouTubeShortsPublisher()
    yt_summary = yt.status_summary()
    return {
        "youtube": yt_summary,
        "dry_run": True if dry_run_env is True else (False if dry_run_env is False else not yt_summary["configured"]),
    }


def publish_draft(
    video_path: Path,
    draft: dict[str, Any],
) -> dict[str, Any]:
    """Publish a draft video to YouTube Shorts (or simulate in dry-run mode)."""
    if not video_path.is_file():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    pub = YouTubeShortsPublisher()
    dry_run_flag = parse_dry_run_env()

    if dry_run_flag is True:
        yt_res = pub.dry_run_upload(video_path, draft, reason="DRY_RUN=true")
        return {
            "dry_run": True,
            "youtube_video_id": yt_res["video_id"],
            "youtube_url": yt_res["url"],
            "published": {"youtube": yt_res},
            "errors": {},
        }

    if not pub.is_configured():
        msg = "Missing YouTube OAuth credentials (client_secret.json or token.json)"
        if dry_run_flag is False:
            logger.error("[Publish] %s and DRY_RUN=false; aborting.", msg)
            raise PublishConfigError(msg)
        logger.warning("[Publish] %s; falling back to dry-run mode.", msg)
        yt_res = pub.dry_run_upload(video_path, draft, reason="credentials_missing")
        return {
            "dry_run": True,
            "youtube_video_id": yt_res["video_id"],
            "youtube_url": yt_res["url"],
            "published": {"youtube": yt_res},
            "errors": {},
        }

    try:
        yt_res = pub.upload(video_path, draft)
    except PublishError:
        raise
    except Exception as exc:
        logger.error("[Publish] YouTube Shorts upload failed: %s", exc)
        raise PublishError(f"YouTube Shorts upload failed: {exc}") from exc

    return {
        "dry_run": False,
        "youtube_video_id": yt_res["video_id"],
        "youtube_url": yt_res["url"],
        "published": {"youtube": yt_res},
        "errors": {},
    }
