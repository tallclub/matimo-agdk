from __future__ import annotations

import json

import httpx
import pytest
import respx

from matimo_agdk.config import GatewayConfig
from matimo_agdk.identity import IdentityCredentials
from matimo_agdk.tools import clamp_wait_seconds

from .conftest import BASE_URL
from .test_tools import make_async_governor, make_governor

STATUS = f"{BASE_URL}/tools/check/status"
_UNSUPPORTED = httpx.Response(
    400,
    json={"error": "validation_failed", "message": "Unrecognized key(s) in object: 'waitSeconds'"},
)


def _bodies(route: respx.Route) -> list[dict[str, object]]:
    return [json.loads(c.request.content) for c in route.calls]


def test_clamp() -> None:
    assert clamp_wait_seconds(None) == 0
    assert clamp_wait_seconds(-3) == 0
    assert clamp_wait_seconds(10) == 10
    assert clamp_wait_seconds(99) == 25


def test_config_default_and_env() -> None:
    assert GatewayConfig(base_url=BASE_URL, api_key="k").tool_check_wait_seconds == 20


@respx.mock
def test_status_sends_wait_seconds(identity: IdentityCredentials) -> None:
    route = respx.post(STATUS).mock(
        return_value=httpx.Response(200, json={"data": {"decision": "ALLOW"}})
    )
    make_governor(identity).status("rt-1")
    assert _bodies(route) == [{"resumeToken": "rt-1", "waitSeconds": 20}]


@respx.mock
def test_status_wait_zero_sends_plain_body(identity: IdentityCredentials) -> None:
    route = respx.post(STATUS).mock(
        return_value=httpx.Response(200, json={"data": {"decision": "ALLOW"}})
    )
    make_governor(identity).status("rt-1", wait_seconds=0)
    assert _bodies(route) == [{"resumeToken": "rt-1"}]


@respx.mock
def test_older_gateway_falls_back_to_polling(identity: IdentityCredentials) -> None:
    route = respx.post(STATUS).mock(
        side_effect=[
            _UNSUPPORTED,
            httpx.Response(200, json={"data": {"decision": "PENDING"}}),
            httpx.Response(200, json={"data": {"decision": "ALLOW"}}),
        ]
    )
    gov = make_governor(identity)
    assert gov.await_decision("rt-1").allowed
    bodies = _bodies(route)
    assert bodies[0]["waitSeconds"] == 20
    assert all("waitSeconds" not in b for b in bodies[1:])
    assert gov.wait_seconds == 0


@respx.mock
def test_other_400_is_not_swallowed(identity: IdentityCredentials) -> None:
    from matimo_agdk.exceptions import GatewayError

    respx.post(STATUS).mock(
        return_value=httpx.Response(
            400, json={"error": "validation_failed", "message": "resumeToken invalid"}
        )
    )
    gov = make_governor(identity)
    with pytest.raises(GatewayError):
        gov.status("rt-1")
    assert gov.wait_seconds == 20


@pytest.mark.asyncio
@respx.mock
async def test_async_falls_back_and_sends_wait(identity: IdentityCredentials) -> None:
    route = respx.post(STATUS).mock(
        side_effect=[
            _UNSUPPORTED,
            httpx.Response(200, json={"data": {"decision": "ALLOW"}}),
        ]
    )
    gov = make_async_governor(identity)
    assert (await gov.await_decision("rt-1")).allowed
    bodies = _bodies(route)
    assert bodies[0]["waitSeconds"] == 20
    assert "waitSeconds" not in bodies[1]
