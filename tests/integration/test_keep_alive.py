import asyncio
import gzip
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from promptlint.core import ModelSpec, Prompt, ProviderConfig, SamplingConfig
from promptlint.providers import OpenAICompatibleProvider


def test_keep_alive_across_sync_calls_and_async_reopen(offline):
    connections = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            connections.append(self.client_address)
            body = gzip.compress(b'{"content":"hello","usage":null}')
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        offline.add(server.server_port)
        thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.02})
        thread.start()
        config = ProviderConfig(
            "local",
            api_base=f"http://127.0.0.1:{server.server_port}",
            timeout_s=2,
            max_retries=0,
        )
        provider = OpenAICompatibleProvider(config)
        args = (Prompt("p", "hello"), ModelSpec("local", "m", 1), SamplingConfig())

        async def exercise():
            for _ in range(2):
                try:
                    for _ in range(2):
                        assert (await provider.generate_async(*args)).text == "hello"
                finally:
                    await provider.aclose()
                assert provider._client is None

        try:
            for _ in range(2):
                assert provider.generate(*args).text == "hello"
                assert provider._client is None
            asyncio.run(exercise())
            assert len(connections) == 6
            assert connections[2] == connections[3] and connections[4] == connections[5]
        finally:
            server.shutdown()
            thread.join()
