"""Check the remote listener and HTTP Host settings without opening a socket."""

import unittest
from unittest.mock import patch

from kindex import mcp_remote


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
            public_host, *local_hosts, f"localhost:{port}",
        ])
        self.assertEqual(transport.allowed_origins, [f"https://{public_host}"])

    def test_default_loopback(self):
        self.check_listener(None, "127.0.0.1:8767")

    def test_ipv6_loopback(self):
        self.check_listener("::1", "[::1]:8767")

    def test_expanded_ipv6_loopback_accepts_compressed_host_header(self):
        self.check_listener("0:0:0:0:0:0:0:1", "[0:0:0:0:0:0:0:1]:8767", "[::1]:8767")

    def test_ipv4_loopback_alias(self):
        self.check_listener("127.0.0.2", "127.0.0.2:8767")

    def test_ipv6_custom_port(self):
        self.check_listener("::1", "[::1]:9001", port=9001)

    def test_direct_server_rejects_non_loopback(self):
        with self.assertRaisesRegex(ValueError, "loopback"):
            mcp_remote.create_server(public_host="graph.example.test", host="::", port=8767)
