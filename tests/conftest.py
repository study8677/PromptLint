"""Block outbound HTTP and allow only the test's local server."""

import httpx
import pytest


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    original = httpx.AsyncHTTPTransport.handle_async_request
    loopback_ports = set()
    monkeypatch.setenv("NO_PROXY", "*")
    monkeypatch.setenv("no_proxy", "*")

    async def block(self, request):
        if request.url.host == "127.0.0.1" and request.url.port in loopback_ports:
            return await original(self, request)
        pytest.fail("Network access is forbidden in tests")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", block)
    return loopback_ports
