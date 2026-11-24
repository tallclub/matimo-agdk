"""Tool governance: /v1/tools/check, /check/status, /result
(docs/SERVER-CONTRACT.md section 8).

All three routes always require the Matimo-Agent-Signature JWS and use the
bare identity token (X-Matimo-Agent-Identity-Token), never the session
token -- tool checks are identity-scoped, not session-scoped.

The idempotency/dedup key is entirely server-derived from
(identityToken, toolName, argHash) -- AGDK only ever computes argHash (a
hash of its own choosing over the tool's actual arguments, consistent for
the same logical call) and never invents or trusts a client-side dedup
key (docs/SERVER-CONTRACT.md section 11 point 11).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import time
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import quote

from ._outage import OutageGuard, is_transport_failure
from ._redact import redact, scrub_string
from .exceptions import GatewayError, ToolCheckTimeout, ToolCheckUnavailable
from .transport import AsyncGatewayHTTP, GatewayHTTP

Decision = Literal["ALLOW", "DENY", "PENDING"]

IDENTITY_TOKEN_HEADER = "X-Matimo-Agent-Identity-Token"

_MAX_ARG_VALUE_LEN = 2000

# TRD section 4.3's decided polling posture: 3s initial, doubling to a 60s
# ceiling, with +/-10% jitter, bounded by the server's own 4-hour approval TTL
# (docs/SERVER-CONTRACT.md section 8.1).
DEFAULT_POLL_INTERVAL_SECONDS = 3.0
DEFAULT_POLL_MAX_INTERVAL_SECONDS = 60.0
DEFAULT_MAX_WAIT_SECONDS = 4 * 3600.0

# Gateway can hold a /tools/check/status request open until a pending approval
# is decided (`waitSeconds`, server cap 25). 20 stays under the HTTP client's
# 30 s read timeout. 0 turns it off (plain polling). A Gateway that predates the
# field answers 400 validation_failed naming it; the governor then stops asking.
DEFAULT_WAIT_SECONDS = 20
MAX_WAIT_SECONDS_SERVER_CAP = 25
WAIT_FIELD = "waitSeconds"


def clamp_wait_seconds(value: int | float | None) -> int:
    if value is None:
        return 0
    return max(0, min(int(value), MAX_WAIT_SECONDS_SERVER_CAP))


def _wait_unsupported(exc: GatewayError) -> bool:
    return exc.status_code == 400 and exc.code == "validation_failed" and WAIT_FIELD in exc.message


# Gateway answers PENDING with *no* resumeToken when an identical check is
# already in flight (reason "duplicate_check_in_flight"): the caller has
# nothing to poll. The in-flight check's answer is cached server-side for
# 15 minutes, so re-sending the same check shortly after returns it (with
# the token). Re-check after each of these delays; if it is still tokenless
# after the last one, fail closed rather than run an unapproved tool.
DEFAULT_RECHECK_DELAYS = (0.5, 1.0, 2.0, 4.0)
NO_RESUME_TOKEN_DENY_REASON = "tool_check_pending_without_resume_token"

# The contract's decision enum is exactly ALLOW | DENY | PENDING. Anything else
# (server drift, a proxy rewriting the body, a missing field) is treated as a DENY:
# a governance check that cannot be understood must never let the tool run.
UNRECOGNIZED_DECISION_DENY_REASON = "unrecognized_tool_check_decision"
_VALID_DECISIONS = frozenset({"ALLOW", "DENY", "PENDING"})


def redact_args(args: dict[str, Any]) -> dict[str, Any]:
    """Recursive key-based redaction of a tool's arguments before they are
    sent to POST /v1/tools/check (see matimo_agdk._redact)."""
    return redact(args, max_string=_MAX_ARG_VALUE_LEN)


def hash_args(args: dict[str, Any]) -> str:
    """A stable fingerprint of these exact arguments. Gateway's own dedup
    key is derived server-side from (identityToken, toolName, argHash) --
    this function only needs to be a consistent hash of its choosing for
    the same logical call, never a value AGDK trusts as an idempotency key
    on its own."""
    canonical = json.dumps(args, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass
class ToolDecision:
    decision: Decision
    reason: str | None = None
    resume_token: str | None = None
    request_id: str | None = None
    # True for an ALLOW the SDK granted itself because Gateway could not answer
    # and tool_check_failure_mode="fail_open_bounded" permitted it. Never set
    # for a decision Gateway actually rendered. `degraded_age_seconds` is how
    # long ago Gateway was last heard from.
    degraded: bool = False
    degraded_age_seconds: float | None = None

    @property
    def allowed(self) -> bool:
        return self.decision == "ALLOW"

    @property
    def denied(self) -> bool:
        return self.decision == "DENY"

    @property
    def pending(self) -> bool:
        return self.decision == "PENDING"

    @property
    def pending_without_token(self) -> bool:
        """PENDING but nothing to poll -- see DEFAULT_RECHECK_DELAYS."""
        return self.pending and not self.resume_token


def _check_body(
    tool_name: str, args: dict[str, Any] | None, category_hint: str | None, include_args: bool
) -> dict[str, Any]:
    body: dict[str, Any] = {"toolName": tool_name, "argHash": hash_args(args or {})}
    if category_hint:
        body["toolCategory"] = category_hint
    if include_args and args:
        body["args"] = redact_args(args)
    return body


def _decision_from(data: dict[str, Any]) -> ToolDecision:
    decision = data.get("decision")
    if decision not in _VALID_DECISIONS:
        return ToolDecision(
            decision="DENY",
            reason=UNRECOGNIZED_DECISION_DENY_REASON,
            request_id=data.get("requestId"),
        )
    return ToolDecision(
        decision=decision,
        reason=data.get("reason"),
        resume_token=data.get("resumeToken"),
        request_id=data.get("requestId"),
    )


def _is_recognized(data: dict[str, Any]) -> bool:
    return data.get("decision") in _VALID_DECISIONS


def _report_body(
    resume_token: str, status: str, duration_ms: int | None, error: str | None
) -> dict[str, Any]:
    body: dict[str, Any] = {"resumeToken": resume_token, "status": status}
    if duration_ms is not None:
        body["durationMs"] = duration_ms
    if error is not None:
        # Exception messages routinely carry connection strings and tokens.
        body["error"] = scrub_string(error)[:2000]
    return body


def _category_path(tool_name: str) -> str:
    # Percent-encode everything, "/" and "." segments included: an unquoted tool
    # name such as "../identities/x" would otherwise be normalised by the HTTP
    # client into a different route, sent with the org API key.
    return f"/tools/{quote(tool_name, safe='')}/category"


class ToolGovernor:
    """Synchronous tool-check client."""

    def __init__(
        self,
        http: GatewayHTTP,
        *,
        identity_token: str,
        identity_id: str,
        tenant_id: str,
        external_framework: str | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
        poll_max_interval: float = DEFAULT_POLL_MAX_INTERVAL_SECONDS,
        max_wait_seconds: float = DEFAULT_MAX_WAIT_SECONDS,
        recheck_delays: tuple[float, ...] = DEFAULT_RECHECK_DELAYS,
        outage: OutageGuard | None = None,
        wait_seconds: int = DEFAULT_WAIT_SECONDS,
    ) -> None:
        self.wait_seconds = clamp_wait_seconds(wait_seconds)
        self._http = http
        self._identity_token = identity_token
        self._identity_id = identity_id
        self._tenant_id = tenant_id
        self._external_framework = external_framework
        self.poll_interval = poll_interval
        self.poll_max_interval = poll_max_interval
        self.max_wait_seconds = max_wait_seconds
        self.recheck_delays = recheck_delays
        # Circuit breaker and fail-open policy for when Gateway cannot answer a
        # check; the default is fail_closed with a 3-failure, 30s breaker.
        self.outage = outage or OutageGuard()

    def rebind(
        self,
        *,
        identity_token: str,
        identity_id: str,
        tenant_id: str,
        external_framework: str | None = None,
    ) -> None:
        """Adopts a rotated identity in place, so a `guard()`-wrapped callable
        that captured this object keeps working after `rotate_key()`."""
        self._identity_token = identity_token
        self._identity_id = identity_id
        self._tenant_id = tenant_id
        self._external_framework = external_framework

    def _headers(self) -> dict[str, str]:
        # Deferred import: governor.py imports ToolGovernor/AsyncToolGovernor
        # (see tools.py's own module docstring context and _outage.py for the
        # same pattern), so a top-of-file `from .governor import ...` here
        # would be circular. RUN_ID_HEADER/current_run_id are already defined
        # by the time this runs.
        from .governor import RUN_ID_HEADER, current_run_id

        headers = {IDENTITY_TOKEN_HEADER: self._identity_token}
        run_id = current_run_id()
        if run_id:
            headers[RUN_ID_HEADER] = run_id
        return headers

    def _sign_kwargs(self) -> dict[str, Any]:
        return dict(
            sign=True,
            identity_id=self._identity_id,
            tenant_id=self._tenant_id,
            external_framework=self._external_framework,
        )

    def check_and_wait(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        category_hint: str | None = None,
    ) -> ToolDecision:
        """check(), then whatever it takes to reach a final ALLOW or DENY.

        PENDING with a resume token is polled to a decision. PENDING with no
        token is re-checked (see DEFAULT_RECHECK_DELAYS) and, if it never
        yields one, becomes a DENY -- never a PENDING the caller might treat
        as "not denied" and run the tool on."""
        decision = self.check(tool_name, args, category_hint=category_hint)
        if decision.degraded:
            return decision
        for delay in self.recheck_delays:
            if not decision.pending_without_token:
                break
            time.sleep(delay * random.uniform(0.9, 1.1))
            # A PENDING is never failed open: re-check without the outage fallback.
            decision = self._check_raw(tool_name, args, category_hint=category_hint)
        if decision.pending_without_token:
            return ToolDecision(decision="DENY", reason=NO_RESUME_TOKEN_DENY_REASON)
        if decision.pending and decision.resume_token:
            return self.await_decision(decision.resume_token)
        return decision

    def check(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        category_hint: str | None = None,
        include_args: bool = True,
    ) -> ToolDecision:
        """One /tools/check call. If Gateway cannot answer at all (a connection
        error, timeout or 5xx, or the circuit breaker is open), the configured
        `tool_check_failure_mode` decides: raise ToolCheckUnavailable
        (`fail_closed`, the default), or return a degraded ALLOW
        (`fail_open_bounded`, only when every condition in matimo_agdk._outage
        holds). A DENY, an unrecognized decision and any 4xx are never softened."""
        try:
            return self._check_raw(
                tool_name, args, category_hint=category_hint, include_args=include_args
            )
        except ToolCheckUnavailable as exc:
            return self.outage.degrade(tool_name, exc)

    def _check_raw(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        category_hint: str | None = None,
        include_args: bool = True,
    ) -> ToolDecision:
        """check() without the fail-open fallback: breaker-gated, and a
        transport-level failure raises ToolCheckUnavailable."""
        self.outage.before_call()
        try:
            resp = self._http.request(
                "POST",
                "/tools/check",
                json_body=_check_body(tool_name, args, category_hint, include_args),
                headers=self._headers(),
                idempotent=True,
                **self._sign_kwargs(),
            )
        except GatewayError as exc:
            if is_transport_failure(exc):
                raise self.outage.transport_failed(exc) from exc
            self.outage.reachable()
            raise
        except BaseException:
            self.outage.aborted()
            raise
        self.outage.reachable()
        data = resp.data or {}
        decision = _decision_from(data)
        self.outage.record_decision(tool_name, decision.decision, recognized=_is_recognized(data))
        return decision

    def status(self, resume_token: str, *, wait_seconds: int | None = None) -> ToolDecision:
        """One /tools/check/status call. With wait_seconds > 0 (default: the
        governor's setting) Gateway holds the request until the approval is
        decided or the time is up, and then answers PENDING as usual."""
        wait = clamp_wait_seconds(self.wait_seconds if wait_seconds is None else wait_seconds)
        body: dict[str, Any] = {"resumeToken": resume_token}
        if wait > 0:
            body[WAIT_FIELD] = wait
        try:
            resp = self._http.request(
                "POST",
                "/tools/check/status",
                json_body=body,
                headers=self._headers(),
                idempotent=True,
                **self._sign_kwargs(),
            )
        except GatewayError as exc:
            if wait > 0 and _wait_unsupported(exc):
                self.wait_seconds = 0
                return self.status(resume_token, wait_seconds=0)
            raise
        self.outage.record_contact()
        return _decision_from(resp.data or {})

    def await_decision(
        self,
        resume_token: str,
        *,
        poll_interval: float | None = None,
        max_wait_seconds: float | None = None,
    ) -> ToolDecision:
        """Blocking poll with exponential backoff and +/-10% jitter."""
        interval = poll_interval if poll_interval is not None else self.poll_interval
        budget = max_wait_seconds if max_wait_seconds is not None else self.max_wait_seconds
        deadline = time.monotonic() + budget
        while True:
            started = time.monotonic()
            waited = self.wait_seconds
            decision = self.status(resume_token)
            if not decision.pending:
                return decision
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ToolCheckTimeout(
                    f"tool check {resume_token} did not resolve within {budget:.0f}s"
                )
            if waited > 0 and self.wait_seconds > 0 and time.monotonic() - started >= waited - 1:
                # Gateway held the request for the whole wait: ask again at once.
                continue
            time.sleep(min(interval * random.uniform(0.9, 1.1), remaining))
            interval = min(interval * 2, self.poll_max_interval)

    def report_result(
        self,
        resume_token: str,
        *,
        status: str,
        duration_ms: int | None = None,
        error: str | None = None,
    ) -> None:
        """Fire-and-forget: persists nothing queryable server-side today
        (docs/SERVER-CONTRACT.md section 8.3). Swallows GatewayError."""
        body = _report_body(resume_token, status, duration_ms, error)
        try:
            self._http.request(
                "POST",
                "/tools/result",
                json_body=body,
                headers=self._headers(),
                **self._sign_kwargs(),
            )
        except GatewayError:
            pass

    def set_category(self, tool_name: str, category: str) -> None:
        """Tenant-wide admin action, identity:manage scoped, unsigned."""
        self._http.request(
            "PUT",
            _category_path(tool_name),
            json_body={"category": category},
            sign=False,
        )


class AsyncToolGovernor:
    """Async twin of ToolGovernor."""

    def __init__(
        self,
        http: AsyncGatewayHTTP,
        *,
        identity_token: str,
        identity_id: str,
        tenant_id: str,
        external_framework: str | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
        poll_max_interval: float = DEFAULT_POLL_MAX_INTERVAL_SECONDS,
        max_wait_seconds: float = DEFAULT_MAX_WAIT_SECONDS,
        recheck_delays: tuple[float, ...] = DEFAULT_RECHECK_DELAYS,
        outage: OutageGuard | None = None,
        wait_seconds: int = DEFAULT_WAIT_SECONDS,
    ) -> None:
        self.wait_seconds = clamp_wait_seconds(wait_seconds)
        self._http = http
        self._identity_token = identity_token
        self._identity_id = identity_id
        self._tenant_id = tenant_id
        self._external_framework = external_framework
        self.poll_interval = poll_interval
        self.poll_max_interval = poll_max_interval
        self.max_wait_seconds = max_wait_seconds
        self.recheck_delays = recheck_delays
        # Circuit breaker and fail-open policy for when Gateway cannot answer a
        # check; the default is fail_closed with a 3-failure, 30s breaker.
        self.outage = outage or OutageGuard()

    def rebind(
        self,
        *,
        identity_token: str,
        identity_id: str,
        tenant_id: str,
        external_framework: str | None = None,
    ) -> None:
        """Adopts a rotated identity in place, so a `guard()`-wrapped callable
        that captured this object keeps working after `rotate_key()`."""
        self._identity_token = identity_token
        self._identity_id = identity_id
        self._tenant_id = tenant_id
        self._external_framework = external_framework

    def _headers(self) -> dict[str, str]:
        # See ToolGovernor._headers() -- same deferred-import circularity fix.
        from .governor import RUN_ID_HEADER, current_run_id

        headers = {IDENTITY_TOKEN_HEADER: self._identity_token}
        run_id = current_run_id()
        if run_id:
            headers[RUN_ID_HEADER] = run_id
        return headers

    def _sign_kwargs(self) -> dict[str, Any]:
        return dict(
            sign=True,
            identity_id=self._identity_id,
            tenant_id=self._tenant_id,
            external_framework=self._external_framework,
        )

    async def check_and_wait(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        category_hint: str | None = None,
    ) -> ToolDecision:
        """Async twin of ToolGovernor.check_and_wait()."""
        decision = await self.check(tool_name, args, category_hint=category_hint)
        if decision.degraded:
            return decision
        for delay in self.recheck_delays:
            if not decision.pending_without_token:
                break
            await asyncio.sleep(delay * random.uniform(0.9, 1.1))
            # A PENDING is never failed open: re-check without the outage fallback.
            decision = await self._check_raw(tool_name, args, category_hint=category_hint)
        if decision.pending_without_token:
            return ToolDecision(decision="DENY", reason=NO_RESUME_TOKEN_DENY_REASON)
        if decision.pending and decision.resume_token:
            return await self.await_decision(decision.resume_token)
        return decision

    async def check(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        category_hint: str | None = None,
        include_args: bool = True,
    ) -> ToolDecision:
        """One /tools/check call. If Gateway cannot answer at all (a connection
        error, timeout or 5xx, or the circuit breaker is open), the configured
        `tool_check_failure_mode` decides: raise ToolCheckUnavailable
        (`fail_closed`, the default), or return a degraded ALLOW
        (`fail_open_bounded`, only when every condition in matimo_agdk._outage
        holds). A DENY, an unrecognized decision and any 4xx are never softened."""
        try:
            return await self._check_raw(
                tool_name, args, category_hint=category_hint, include_args=include_args
            )
        except ToolCheckUnavailable as exc:
            return self.outage.degrade(tool_name, exc)

    async def _check_raw(
        self,
        tool_name: str,
        args: dict[str, Any] | None = None,
        *,
        category_hint: str | None = None,
        include_args: bool = True,
    ) -> ToolDecision:
        """See ToolGovernor._check_raw()."""
        self.outage.before_call()
        try:
            resp = await self._http.request(
                "POST",
                "/tools/check",
                json_body=_check_body(tool_name, args, category_hint, include_args),
                headers=self._headers(),
                idempotent=True,
                **self._sign_kwargs(),
            )
        except GatewayError as exc:
            if is_transport_failure(exc):
                raise self.outage.transport_failed(exc) from exc
            self.outage.reachable()
            raise
        except BaseException:
            self.outage.aborted()
            raise
        self.outage.reachable()
        data = resp.data or {}
        decision = _decision_from(data)
        self.outage.record_decision(tool_name, decision.decision, recognized=_is_recognized(data))
        return decision

    async def status(self, resume_token: str, *, wait_seconds: int | None = None) -> ToolDecision:
        """Async twin of ToolGovernor.status()."""
        wait = clamp_wait_seconds(self.wait_seconds if wait_seconds is None else wait_seconds)
        body: dict[str, Any] = {"resumeToken": resume_token}
        if wait > 0:
            body[WAIT_FIELD] = wait
        try:
            resp = await self._http.request(
                "POST",
                "/tools/check/status",
                json_body=body,
                headers=self._headers(),
                idempotent=True,
                **self._sign_kwargs(),
            )
        except GatewayError as exc:
            if wait > 0 and _wait_unsupported(exc):
                self.wait_seconds = 0
                return await self.status(resume_token, wait_seconds=0)
            raise
        self.outage.record_contact()
        return _decision_from(resp.data or {})

    async def await_decision(
        self,
        resume_token: str,
        *,
        poll_interval: float | None = None,
        max_wait_seconds: float | None = None,
    ) -> ToolDecision:
        interval = poll_interval if poll_interval is not None else self.poll_interval
        budget = max_wait_seconds if max_wait_seconds is not None else self.max_wait_seconds
        deadline = time.monotonic() + budget
        while True:
            started = time.monotonic()
            waited = self.wait_seconds
            decision = await self.status(resume_token)
            if not decision.pending:
                return decision
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ToolCheckTimeout(
                    f"tool check {resume_token} did not resolve within {budget:.0f}s"
                )
            if waited > 0 and self.wait_seconds > 0 and time.monotonic() - started >= waited - 1:
                continue
            await asyncio.sleep(min(interval * random.uniform(0.9, 1.1), remaining))
            interval = min(interval * 2, self.poll_max_interval)

    async def report_result(
        self,
        resume_token: str,
        *,
        status: str,
        duration_ms: int | None = None,
        error: str | None = None,
    ) -> None:
        body = _report_body(resume_token, status, duration_ms, error)
        try:
            await self._http.request(
                "POST",
                "/tools/result",
                json_body=body,
                headers=self._headers(),
                **self._sign_kwargs(),
            )
        except GatewayError:
            pass

    async def set_category(self, tool_name: str, category: str) -> None:
        await self._http.request(
            "PUT",
            _category_path(tool_name),
            json_body={"category": category},
            sign=False,
        )
