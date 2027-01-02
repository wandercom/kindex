"""Check the remote listener and HTTP Host settings without opening a socket."""

import unittest
from contextlib import contextmanager
from importlib.util import find_spec
from types import SimpleNamespace
from unittest.mock import Mock, patch

import kindex


@contextmanager
def remote_module():
    if find_spec("mcp") is not None:
        from kindex import mcp_remote
        yield mcp_remote
        return

    # Keep the same checks runnable without the optional SDK. Restore both
    # the import cache and package attributes so other tests see no doubles.
    mcp = Mock()
    modules = {
        "mcp": mcp,
        "mcp.server": mcp.server,
        "mcp.server.fastmcp": mcp.server.fastmcp,
        "mcp.server.transport_security": SimpleNamespace(TransportSecuritySettings=SimpleNamespace),
        "uvicorn": Mock(),
    }
    with (
        patch.dict("sys.modules", modules),
        patch.dict(vars(kindex), mcp_lite=SimpleNamespace(LOCAL_TOOLS=()), mcp_server=Mock()),
    ):
        from kindex import mcp_remote
        yield mcp_remote


class TestRemoteLoopbackHost(unittest.TestCase):
    def check_listener(self, host, *local_hosts, port=8767):
        public_host = "graph.example.test"
        argv = [
            "kindex-remote", "--access-team-domain", "access.example.test",
            "--access-aud", "test-audience", "--public-host", public_host,
            "--port", str(port),
        ]
        if host is not None:
            argv.extend(["--host", host])

        with (
            remote_module() as mcp_remote,
            patch("sys.argv", argv),
            patch.object(mcp_remote, "AccessVerifier"),
            patch("mcp.server.fastmcp.FastMCP") as fast_mcp,
            patch("uvicorn.run") as run,
            patch.object(mcp_remote, "mcp_server"),
            patch.object(mcp_remote, "logging"),
            patch.object(mcp_remote, "log"),
        ):
            mcp_remote.main()

        for call in (run, fast_mcp):
            call.assert_called_once()
            self.assertEqual(call.call_args.kwargs["host"], host or "127.0.0.1")
            self.assertEqual(call.call_args.kwargs["port"], port)
        transport = fast_mcp.call_args.kwargs["transport_security"]
        self.assertTrue(transport.enable_dns_rebinding_protection)
        self.assertCountEqual(transport.allowed_hosts, [
            public_host, f"127.0.0.1:{port}", f"localhost:{port}", *local_hosts,
        ])
        self.assertEqual(transport.allowed_origins, [f"https://{public_host}"])

    def test_default_loopback(self):
        self.check_listener(None)

    def test_ipv6_loopback(self):
        self.check_listener("::1", "[::1]:8767")

    def test_expanded_ipv6_loopback_accepts_compressed_host_header(self):
        self.check_listener("0:0:0:0:0:0:0:1", "[0:0:0:0:0:0:0:1]:8767", "[::1]:8767")

    def test_scoped_loopback_http_header(self):
        # http.client omits the zone ID from Host even on a scoped connection.
        self.check_listener("::1%0", "[::1%0]:8767", "[::1]:8767")

    def test_expanded_scoped_ipv6_loopback_on_http_port(self):
        literals = ("[0:0:0:0:0:0:0:1%0]", "[0:0:0:0:0:0:0:1]", "[::1%0]", "[::1]")
        self.check_listener(
            "0:0:0:0:0:0:0:1%0", *(f"{name}:80" for name in literals),
            *literals, "127.0.0.1", "localhost", port=80,
        )

    def test_ipv4_loopback_alias(self):
        self.check_listener("127.0.0.2", "127.0.0.2:8767")

    def test_ipv4_loopback_alias_with_custom_port(self):
        self.check_listener("127.23.45.67", "127.23.45.67:49153", port=49153)

    def test_ipv6_custom_port(self):
        self.check_listener("::1", "[::1]:9001", port=9001)

    def test_ipv6_default_http_port(self):
        self.check_listener("::1", "[::1]:80", "[::1]", "127.0.0.1", "localhost", port=80)

    def test_expanded_ipv6_default_http_port(self):
        self.check_listener(
            "0:0:0:0:0:0:0:1", "[0:0:0:0:0:0:0:1]:80", "[::1]:80",
            "[0:0:0:0:0:0:0:1]", "[::1]", "127.0.0.1", "localhost", port=80,
        )

    def test_ipv4_alias_default_http_port(self):
        self.check_listener("127.0.0.2", "127.0.0.2:80", "127.0.0.2", "127.0.0.1", "localhost", port=80)

    def test_default_loopback_on_http_port(self):
        self.check_listener(None, "127.0.0.1", "localhost", port=80)

    def test_cli_rejects_non_loopback_and_invalid_literals(self):
        for host in ("192.0.2.1", "fe80::1%0", "localhost", "[::1]"):
            with self.subTest(host=host):
                with self.assertRaises(SystemExit) as error:
                    self.check_listener(host)
                self.assertEqual(error.exception.code, 2)

    def test_direct_server_rejects_non_loopback(self):
        with remote_module() as mcp_remote, self.assertRaisesRegex(ValueError, "loopback"):
            mcp_remote.create_server(public_host="graph.example.test", host="::", port=8767)
