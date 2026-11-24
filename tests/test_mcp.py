import importlib.util
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from evidencelens.core import build_indexes


@unittest.skipUnless(importlib.util.find_spec("mcp"), "MCP extra not installed")
class MCPSmokeTest(unittest.IsolatedAsyncioTestCase):
    async def test_stdio_tool_lists_and_retrieves_from_synthetic_index(self):
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        body = textwrap.dedent("""
            import sys
            from unittest.mock import patch
            from evidencelens import cli
            from evidencelens.core import LocalIndex
            class SyntheticEncoder:
                def query(self, query):
                    return [[1, 0]]
            with patch.object(cli, "_live_index", return_value=(LocalIndex(sys.argv[1]), SyntheticEncoder())):
                cli._serve(sys.argv[1], "cpu")
        """)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "index"
            pages = [(dict(page_id="A", source="toy", page=1), [[1, 0], [0, 1]]),
                     (dict(page_id="B", source="toy", page=2), [[0.8, 0.6], [0.8, 0.6]])]
            build_indexes(path, pages, encoder={"model": "synthetic"}, factors=(2,))
            config = StdioServerParameters(command=sys.executable, args=["-c", body, str(path / "2x")])
            async with stdio_client(config) as (reader, writer):
                async with ClientSession(reader, writer) as session:
                    await session.initialize()
                    tools = await session.list_tools()
                    self.assertEqual([tool.name for tool in tools.tools], ["search_evidence"])
                    result = await session.call_tool("search_evidence", {"query": "synthetic", "k": 1})
                    self.assertFalse(result.isError)
                    self.assertEqual(result.structuredContent["result"][0]["page_id"], "B")
