from __future__ import annotations

import threading
import time
from typing import Any, Callable, Dict, Optional, Protocol, runtime_checkable

import httpx

from loambase_osdk.errors import LoambaseApiError


@runtime_checkable
class TokenProvider(Protocol):
    """Supplies bearer access tokens for authenticating LoamBase API requests."""

    def get_token(self) -> str: ...


class PatTokenProvider:
    """Static TokenProvider backed by a Personal Access Token (PAT) or bearer JWT."""

    def __init__(self, token: str) -> None:
        cleaned = (token or "").strip()
        if not cleaned:
            raise ValueError("PAT token must not be empty")
        self._token = cleaned

    def get_token(self) -> str:
        return self._token


class ServicePrincipalTokenProvider:
    """
    Thread-safe OAuth2 ``client_credentials`` TokenProvider with in-memory caching
    and automatic pre-expiry refresh.
    """

    def __init__(
        self,
        token_url: str,
        client_id: str,
        client_secret: str,
        *,
        scope: Optional[str] = None,
        tenant_id: str = "",
        refresh_skew_seconds: float = 30.0,
        timeout: float = 30.0,
        http_client: Optional[httpx.Client] = None,
        clock: Optional[Callable[[], float]] = None,
    ) -> None:
        cleaned_url = (token_url or "").strip()
        cleaned_id = (client_id or "").strip()
        cleaned_secret = (client_secret or "").strip()
        if not cleaned_url:
            raise ValueError("token_url must not be empty")
        if not cleaned_id:
            raise ValueError("client_id must not be empty")
        if not cleaned_secret:
            raise ValueError("client_secret must not be empty")
        if refresh_skew_seconds < 0:
            raise ValueError("refresh_skew_seconds must be >= 0")

        self.token_url = cleaned_url
        self.client_id = cleaned_id
        self.client_secret = cleaned_secret
        self.scope = scope.strip() if isinstance(scope, str) and scope.strip() else None
        self.tenant_id = (tenant_id or "").strip()
        self.refresh_skew_seconds = float(refresh_skew_seconds)
        self.timeout = float(timeout)
        self._http_client = http_client
        self._clock: Callable[[], float] = clock or time.monotonic

        self._lock = threading.RLock()
        self._access_token: Optional[str] = None
        self._expires_at: float = 0.0

    def invalidate(self) -> None:
        """Clear any cached access token so the next ``get_token()`` refreshes immediately."""
        with self._lock:
            self._access_token = None
            self._expires_at = 0.0

    def get_token(self) -> str:
        """Return a cached valid OAuth2 access token, or request a fresh one when absent/expiring."""
        with self._lock:
            now = self._clock()
            if self._access_token is not None and now < self._expires_at:
                return self._access_token

            token, expires_in = self._fetch_token()
            effective_ttl = max(0.0, expires_in - self.refresh_skew_seconds)
            self._access_token = token
            self._expires_at = now + effective_ttl
            return token

    def _fetch_token(self) -> tuple[str, float]:
        form: Dict[str, str] = {
            "grant_type": "client_credentials",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
        }
        if self.scope:
            form["scope"] = self.scope

        headers: Dict[str, str] = {
            "Accept": "application/json",
            "Content-Type": "application/x-www-form-urlencoded",
        }
        if self.tenant_id:
            headers["X-Tenant-Id"] = self.tenant_id

        if self._http_client is not None:
            resp = self._http_client.post(
                self.token_url,
                data=form,
                headers=headers,
                timeout=self.timeout,
            )
        else:
            with httpx.Client(timeout=self.timeout, trust_env=False) as client:
                resp = client.post(self.token_url, data=form, headers=headers)

        if resp.status_code < 200 or resp.status_code >= 300:
            raise self._parse_error(resp)

        try:
            body: Any = resp.json()
        except Exception as exc:
            raise LoambaseApiError(
                resp.status_code,
                f"Failed to decode OAuth2 token response JSON: {exc}",
                body=resp.text,
                code="OAUTH_TOKEN_INVALID",
            ) from exc

        payload: Any = body
        if isinstance(body, dict) and "data" in body and isinstance(body["data"], dict):
            code = body.get("code")
            if code not in (None, 0, 200, "0", "200", "OK", "SUCCESS"):
                raise self._parse_error(resp, parsed=body)
            payload = body["data"]

        if not isinstance(payload, dict):
            raise LoambaseApiError(
                resp.status_code,
                "OAuth2 token response must be a JSON object",
                body=body,
                code="OAUTH_TOKEN_INVALID",
            )

        raw_token = payload.get("access_token") or payload.get("accessToken")
        access_token = str(raw_token).strip() if raw_token is not None else ""
        if not access_token:
            raise LoambaseApiError(
                resp.status_code,
                "OAuth2 token response missing access_token",
                body=body,
                code="OAUTH_TOKEN_INVALID",
            )

        raw_expires = payload.get("expires_in")
        if raw_expires is None:
            raw_expires = payload.get("expiresIn")
        expires_in = 300.0
        if raw_expires is not None:
            try:
                parsed_ttl = float(raw_expires)
                if parsed_ttl > 0:
                    expires_in = parsed_ttl
            except (TypeError, ValueError):
                pass

        return access_token, expires_in

    @staticmethod
    def _parse_error(resp: httpx.Response, parsed: Any = None) -> LoambaseApiError:
        trace_id = resp.headers.get("X-Trace-Id") or resp.headers.get("x-trace-id")
        if parsed is None:
            try:
                parsed = resp.json()
            except Exception:
                parsed = None
        if isinstance(parsed, dict):
            nested_err = parsed.get("error") if isinstance(parsed.get("error"), dict) else None
            code_val: Any = None
            if nested_err is not None and isinstance(nested_err.get("code"), str) and nested_err["code"].strip():
                code_val = nested_err["code"].strip()
            elif isinstance(parsed.get("code"), str) and parsed["code"].strip():
                code_val = parsed["code"].strip()
            elif nested_err is not None and nested_err.get("code") is not None:
                code_val = nested_err["code"]
            elif parsed.get("code") is not None:
                code_val = parsed["code"]
            elif isinstance(parsed.get("error"), str) and parsed["error"].strip():
                code_val = parsed["error"].strip()

            msg = (
                (nested_err.get("message") if nested_err else None)
                or parsed.get("error_description")
                or parsed.get("message")
                or (parsed.get("error") if isinstance(parsed.get("error"), str) else None)
                or resp.text[:400]
            )
            trace_id = parsed.get("traceId") or parsed.get("trace_id") or trace_id
            raw_details = (
                nested_err.get("details")
                if (nested_err is not None and "details" in nested_err)
                else parsed.get("details")
            )
            details = raw_details if isinstance(raw_details, (dict, list)) else None
            return LoambaseApiError(
                resp.status_code,
                str(msg),
                body=parsed,
                code=str(code_val) if code_val is not None else "OAUTH_TOKEN_ERROR",
                trace_id=str(trace_id) if trace_id is not None else None,
                details=details,
            )
        return LoambaseApiError(
            resp.status_code,
            resp.text[:400] or f"HTTP {resp.status_code}",
            body=resp.text,
            code="OAUTH_TOKEN_ERROR",
            trace_id=trace_id,
        )


__all__ = ["TokenProvider", "PatTokenProvider", "ServicePrincipalTokenProvider"]
