"""requireSignedRequests on POST /v1/identities (Gateway ID-1, unreleased)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
import pytest
import respx

from matimo_agdk import cli
from matimo_agdk.config import GatewayConfig
from matimo_agdk.exceptions import GatewayError
from matimo_agdk.governor import AsyncGovernor, Governor

from .conftest import BASE_URL


def _created(private_pem: str) -> httpx.Response:
    return httpx.Response(
        201,
        json={
            "data": {
                "id": "new-id",
                "identityToken": "me-id-newtoken",
                "tenantId": "tenant-x",
                "displayName": "fresh-agent",
                "externalFramework": "custom",
                "privateKeyPem": private_pem,
            }
        },
    )


def _config(credentials_dir: Path, **kw: object) -> GatewayConfig:
    return GatewayConfig(
        base_url=BASE_URL,
        api_key="org-key",
        agent_name="fresh-agent",
        credentials_dir=credentials_dir,
        **kw,  # type: ignore[arg-type]
    )


def _sent(route: respx.Route) -> dict:
    return json.loads(route.calls.last.request.content)


@respx.mock
def test_register_sends_flag_true_by_default(credentials_dir, keypair) -> None:
    route = respx.post(f"{BASE_URL}/identities").mock(return_value=_created(keypair[0]))
    Governor(_config(credentials_dir)).register()
    assert _sent(route)["requireSignedRequests"] is True


@respx.mock
def test_register_opt_out_sends_false(credentials_dir, keypair) -> None:
    route = respx.post(f"{BASE_URL}/identities").mock(return_value=_created(keypair[0]))
    Governor(_config(credentials_dir)).register(require_signed_requests=False)
    assert _sent(route)["requireSignedRequests"] is False


@respx.mock
def test_register_none_omits_the_key(credentials_dir, keypair) -> None:
    route = respx.post(f"{BASE_URL}/identities").mock(return_value=_created(keypair[0]))
    Governor(_config(credentials_dir)).register(require_signed_requests=None)
    assert "requireSignedRequests" not in _sent(route)


@respx.mock
async def test_async_register_default_and_opt_out(credentials_dir, keypair) -> None:
    route = respx.post(f"{BASE_URL}/identities").mock(return_value=_created(keypair[0]))
    await AsyncGovernor(_config(credentials_dir)).register()
    assert _sent(route)["requireSignedRequests"] is True
    await AsyncGovernor(_config(credentials_dir)).register(
        require_signed_requests=False, overwrite=True
    )
    assert _sent(route)["requireSignedRequests"] is False


@respx.mock
def test_old_gateway_400_gets_actionable_error_and_nothing_persists(
    credentials_dir, keypair
) -> None:
    route = respx.post(f"{BASE_URL}/identities").mock(
        return_value=httpx.Response(
            400,
            json={
                "error": "validation_failed",
                "message": "Unrecognized key(s) in object: 'requireSignedRequests'",
            },
        )
    )
    governor = Governor(_config(credentials_dir))
    with pytest.raises(GatewayError) as info:
        governor.register()
    assert route.call_count == 1  # no silent retry without the flag
    assert "tenant-default" in info.value.message
    assert info.value.status_code == 400
    assert governor.identity is None
    assert list(credentials_dir.iterdir()) == []


@respx.mock
def test_unrelated_400_is_passed_through_unchanged(credentials_dir) -> None:
    respx.post(f"{BASE_URL}/identities").mock(
        return_value=httpx.Response(
            400, json={"error": "validation_failed", "message": "displayName too long"}
        )
    )
    with pytest.raises(GatewayError) as info:
        Governor(_config(credentials_dir)).register()
    assert info.value.message == "displayName too long"


@respx.mock
def test_other_error_paths_unchanged(credentials_dir) -> None:
    respx.post(f"{BASE_URL}/identities").mock(
        return_value=httpx.Response(401, json={"error": "invalid_api_key"})
    )
    with pytest.raises(GatewayError) as info:
        Governor(_config(credentials_dir)).register()
    assert info.value.status_code == 401


def test_required_with_signing_disabled_is_rejected_before_any_request(credentials_dir) -> None:
    with respx.mock:
        route = respx.post(f"{BASE_URL}/identities")
        with pytest.raises(ValueError, match="signing_enabled"):
            Governor(_config(credentials_dir, signing_enabled=False)).register()
        assert route.call_count == 0


@pytest.mark.parametrize(
    ("flag", "expected"),
    [
        (None, True),
        ("required", True),
        ("optional", False),
        ("tenant-default", "absent"),
    ],
)
@respx.mock
def test_cli_register_signed_requests_modes(
    credentials_dir, keypair, monkeypatch, flag, expected
) -> None:
    monkeypatch.setattr("matimo_agdk.identity.DEFAULT_CREDENTIALS_DIR", credentials_dir)
    route = respx.post(f"{BASE_URL}/identities").mock(return_value=_created(keypair[0]))
    argv = ["register", "--name", "fresh-agent", "--gateway-url", BASE_URL, "--api-key", "k"]
    if flag:
        argv += ["--signed-requests", flag]
    args = cli.build_parser().parse_args(argv)
    assert isinstance(args, argparse.Namespace)
    assert args.func(args) == 0
    body = _sent(route)
    if expected == "absent":
        assert "requireSignedRequests" not in body
    else:
        assert body["requireSignedRequests"] is expected
