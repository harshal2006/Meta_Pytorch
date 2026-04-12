"""
Client for the AI Code Review Environment.

Provides a Pythonic interface for interacting with the Code Review
Environment server over HTTP using MCP JSON-RPC sessions.
"""

import json
from typing import Any, Dict, List, Optional

import httpx


class CodeReviewEnv:
    """
    Client for the AI Code Review environment.

    Uses MCP JSON-RPC sessions over HTTP POST /mcp for
    persistent multi-step interactions.

    Usage:
        env = CodeReviewEnv(server_url="http://localhost:8000")
        env.create_session()
        env.reset_task(task_id="easy_001")
        result = env.read_file("processor.py")
        result = env.report_bug(
            file="processor.py", line=4,
            bug_type="off_by_one",
            description="Loop goes past end",
            severity="high"
        )
        result = env.submit_review("Found off-by-one bug")
        env.close_session()
    """

    def __init__(self, server_url: str = "http://localhost:8000"):
        self.server_url = server_url.rstrip("/")
        self.client = httpx.Client(timeout=60.0)
        self.session_id: Optional[str] = None
        self._request_id = 0

    def _next_id(self) -> int:
        self._request_id += 1
        return self._request_id

    def _mcp_call(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        """Make a JSON-RPC call to the /mcp endpoint."""
        if self.session_id:
            params["session_id"] = self.session_id

        try:
            resp = self.client.post(
                f"{self.server_url}/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": self._next_id(),
                    "method": method,
                    "params": params,
                },
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.RequestError as e:
            raise RuntimeError(f"Network error during MCP call: {e}")
        except Exception as e:
            raise RuntimeError(f"Parsing or other error: {e}")

        if "error" in data:
            raise RuntimeError(f"MCP error: {data['error']}")

        return data.get("result", {})

    # ─── Session Management ───────────────────────────────────────────

    def create_session(self) -> str:
        """Create a persistent MCP session."""
        result = self._mcp_call("openenv/session/create", {})
        self.session_id = result.get("session_id", "")
        return self.session_id

    def close_session(self):
        """Close the current MCP session."""
        if self.session_id:
            self._mcp_call("openenv/session/close", {"session_id": self.session_id})
            self.session_id = None

    def close(self):
        """Close session and HTTP client."""
        self.close_session()
        self.client.close()

    # ─── Tool Calls ───────────────────────────────────────────────────

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        """Call an MCP tool and return the text result."""
        result = self._mcp_call("tools/call", {
            "name": tool_name,
            "arguments": arguments,
        })
        # Extract text from MCP content array
        content = result.get("content", [])
        if content and isinstance(content, list):
            return content[0].get("text", str(result))
        return str(result)

    def list_tools(self) -> List[Dict[str, Any]]:
        """List available MCP tools."""
        result = self._mcp_call("tools/list", {})
        return result.get("tools", [])

    # ─── Convenience Methods ──────────────────────────────────────────

    def reset_task(self, task_id: str = "", difficulty: str = "",
                   seed: int = -1) -> str:
        """Reset the environment with a new task."""
        return self.call_tool("reset_task", {
            "task_id": task_id,
            "difficulty": difficulty,
            "seed": seed,
        })

    def read_file(self, file: str, start_line: int = 0,
                  end_line: int = 0) -> str:
        """Read a source file under review."""
        return self.call_tool("read_file", {
            "file": file,
            "start_line": start_line,
            "end_line": end_line,
        })

    def search_code(self, query: str, file: str = "") -> str:
        """Search for a pattern across files."""
        return self.call_tool("search_code", {"query": query, "file": file})

    def report_bug(self, file: str, line: int, bug_type: str,
                   description: str, severity: str) -> str:
        """Report a found bug."""
        return self.call_tool("report_bug", {
            "file": file,
            "line": line,
            "bug_type": bug_type,
            "description": description,
            "severity": severity,
        })

    def propose_fix(self, file: str, original_code: str,
                    fixed_code: str, explanation: str) -> str:
        """Propose a code fix."""
        return self.call_tool("propose_fix", {
            "file": file,
            "original_code": original_code,
            "fixed_code": fixed_code,
            "explanation": explanation,
        })

    def run_tests(self) -> str:
        """Run the test suite."""
        return self.call_tool("run_tests", {})

    def submit_review(self, summary: str) -> str:
        """Submit the final review (ends episode)."""
        return self.call_tool("submit_review", {"summary": summary})

    # ─── HTTP API (stateless) ─────────────────────────────────────────

    def health(self) -> Dict[str, Any]:
        """Check server health."""
        resp = self.client.get(f"{self.server_url}/health")
        resp.raise_for_status()
        return resp.json()

    def reset(self, seed: Optional[int] = None, **kwargs) -> Dict[str, Any]:
        """Reset via HTTP API (stateless — use MCP sessions for multi-step)."""
        params = {}
        if seed is not None:
            params["seed"] = seed
        params.update(kwargs)
        resp = self.client.post(f"{self.server_url}/reset", json=params)
        resp.raise_for_status()
        return resp.json()
