#!/usr/bin/env python3
"""
Smoke Test Suite for the AI Code Review Environment.

Validates end-to-end system health: task loading, every MCP tool,
grading, and the full agent-environment loop.

Usage:
    # Against a running server:
    python smoke_test.py --server-url http://localhost:8000

    # Offline (direct module import, no server needed):
    python smoke_test.py --offline

Exit codes:
    0 — All checks passed
    1 — One or more checks failed
"""

import argparse
import json
import sys
import time
import traceback
from typing import Any, Callable, Dict, List, Optional, Tuple


# ═══════════════════════════════════════════════════════════════════════════════
# TEST HARNESS
# ═══════════════════════════════════════════════════════════════════════════════

class SmokeTestResult:
    def __init__(self, name: str, passed: bool, duration_ms: float,
                 detail: str = "", error: str = ""):
        self.name = name
        self.passed = passed
        self.duration_ms = duration_ms
        self.detail = detail
        self.error = error


class SmokeTestSuite:
    """Collects and runs smoke tests, reporting results."""

    def __init__(self, verbose: bool = True):
        self.results: List[SmokeTestResult] = []
        self.verbose = verbose

    def run_test(self, name: str, fn: Callable[[], str]):
        """Run a single test function. fn should return a detail string or raise."""
        start = time.monotonic()
        try:
            detail = fn()
            duration = (time.monotonic() - start) * 1000
            result = SmokeTestResult(name, True, duration, detail=detail or "")
        except Exception as e:
            duration = (time.monotonic() - start) * 1000
            result = SmokeTestResult(
                name, False, duration,
                error=f"{type(e).__name__}: {e}",
            )

        self.results.append(result)
        if self.verbose:
            icon = "✅" if result.passed else "❌"
            print(f"  {icon} {name} ({result.duration_ms:.0f}ms)")
            if result.detail:
                print(f"     ↳ {result.detail}")
            if result.error:
                print(f"     ↳ ERROR: {result.error}")

    def summary(self) -> Tuple[int, int]:
        """Print summary and return (passed, failed) counts."""
        passed = sum(1 for r in self.results if r.passed)
        failed = sum(1 for r in self.results if not r.passed)
        total = len(self.results)
        total_time = sum(r.duration_ms for r in self.results)

        print(f"\n{'═' * 60}")
        if failed == 0:
            print(f"  🎉 ALL {total} CHECKS PASSED ({total_time:.0f}ms)")
        else:
            print(f"  ⚠️  {passed}/{total} passed, {failed} FAILED ({total_time:.0f}ms)")
            for r in self.results:
                if not r.passed:
                    print(f"     ❌ {r.name}: {r.error}")
        print(f"{'═' * 60}")
        return passed, failed


# ═══════════════════════════════════════════════════════════════════════════════
# OFFLINE TESTS (no server needed)
# ═══════════════════════════════════════════════════════════════════════════════

def run_offline_tests(suite: SmokeTestSuite):
    """Run tests that validate modules directly without a live server."""

    # ── 1. Task Loader ────────────────────────────────────────────────
    def test_load_all_tasks():
        from server.task_loader import load_all_tasks, get_task_ids_by_difficulty
        tasks = load_all_tasks()
        by_diff = get_task_ids_by_difficulty()
        total = len(tasks)
        breakdown = {k: len(v) for k, v in by_diff.items()}
        assert total == 33, f"Expected 33 tasks, got {total}"
        assert "easy" in breakdown and "expert" in breakdown
        return f"{total} tasks loaded: {breakdown}"

    suite.run_test("Task Loader: load all 33 tasks", test_load_all_tasks)

    # ── 2. Task Schema Validation ─────────────────────────────────────
    def test_task_schema():
        from server.task_loader import load_all_tasks
        tasks = load_all_tasks()
        for tid, task in tasks.items():
            assert task.id, f"Task {tid} missing id"
            assert task.difficulty in ("easy", "medium", "hard", "expert")
            assert task.max_steps > 0
            assert len(task.buggy_files) > 0
            assert len(task.correct_files) > 0
            assert len(task.bugs) > 0
            for bug in task.bugs:
                assert bug.file in task.buggy_files, \
                    f"Bug in {tid} references unknown file: {bug.file}"
                assert bug.fix is not None, \
                    f"Bug in {tid} at {bug.file}:{bug.line} missing fix"
        return f"All {len(tasks)} tasks pass schema validation"

    suite.run_test("Task Schema: validate all task fields", test_task_schema)

    # ── 3. Grader (deterministic) ─────────────────────────────────────
    def test_grader_perfect():
        from graders.grader import grade
        from models import AgentFinding, AgentPatch, BugEntry, BugFix
        bug = BugEntry(
            file="test.py", line=10, bug_type="off_by_one",
            description="test bug", severity="high",
            fix=BugFix(original="range(n+1)", fixed="range(n)"),
        )
        finding = AgentFinding(
            file="test.py", line=10, bug_type="off_by_one",
            description="found it", severity="high",
        )
        patch = AgentPatch(
            file="test.py",
            original_code="range(n+1)",
            fixed_code="range(n)",
            explanation="fix off by one",
        )
        score = grade(
            task_id="test", agent_findings=[finding],
            agent_patches=[patch], bug_manifest=[bug],
            correct_files={"test.py": ""}, submitted=True,
        )
        assert 0.9 <= score <= 1.0, f"Perfect submission scored {score}, expected ~1.0"
        return f"Perfect submission score: {score}"

    suite.run_test("Grader: perfect submission ≈ 1.0", test_grader_perfect)

    def test_grader_empty():
        from graders.grader import grade
        from models import BugEntry, BugFix
        bug = BugEntry(
            file="test.py", line=5, bug_type="logic_error",
            description="bug", severity="high",
            fix=BugFix(original="x", fixed="y"),
        )
        score = grade(
            task_id="test", agent_findings=[], agent_patches=[],
            bug_manifest=[bug], correct_files={"test.py": ""},
            submitted=False,
        )
        assert score == 0.0, f"Empty submission scored {score}, expected 0.0"
        return f"Empty submission score: {score}"

    suite.run_test("Grader: empty submission = 0.0", test_grader_empty)

    def test_grader_deterministic():
        from graders.grader import grade
        from models import AgentFinding, BugEntry, BugFix
        bug = BugEntry(
            file="a.py", line=3, bug_type="null_reference",
            description="NPE", severity="critical",
            fix=BugFix(original="x", fixed="y"),
        )
        finding = AgentFinding(
            file="a.py", line=3, bug_type="null_reference",
            description="found", severity="critical",
        )
        scores = set()
        for _ in range(5):
            s = grade("t", [finding], [], [bug], {"a.py": ""}, True)
            scores.add(s)
        assert len(scores) == 1, f"Non-deterministic: got {scores}"
        return f"5 identical runs → consistent score: {scores.pop()}"

    suite.run_test("Grader: determinism (5x same inputs)", test_grader_deterministic)

    # ── 4. Reward Computation ─────────────────────────────────────────
    def test_reward_computation():
        from server.reward import compute_step_reward
        from models import EnvState, BugEntry, BugFix, AgentFinding

        bug = BugEntry(
            file="main.py", line=10, bug_type="off_by_one",
            description="obo", severity="high",
            fix=BugFix(original="x", fixed="y"),
        )
        state = EnvState(
            episode_id="test", task_id="test", task_difficulty="easy",
            bug_manifest=[bug], files_read={}, agent_findings=[],
        )

        # Reading a file with a bug should give positive reward
        r1 = compute_step_reward("read_file", state, action_result={"file": "main.py"})
        assert r1 > 0, f"Reading buggy file should be positive, got {r1}"

        # Exact finding should give positive reward
        finding = AgentFinding(
            file="main.py", line=10, bug_type="off_by_one",
            description="found", severity="high",
        )
        state.agent_findings = [finding]
        r2 = compute_step_reward("report_bug", state, finding=finding)
        assert r2 > r1, f"Exact finding reward ({r2}) should exceed read reward ({r1})"

        return f"read_buggy={r1}, exact_finding={r2}"

    suite.run_test("Reward: positive for buggy file + exact match", test_reward_computation)

    # ── 5. AST Equivalence ────────────────────────────────────────────
    def test_ast_equivalence():
        from graders.grader import _is_ast_equivalent

        assert _is_ast_equivalent("x = 1", "x  =  1"), "Whitespace should match"
        assert _is_ast_equivalent("x = 1  # comment", "x = 1"), "Comments ignored"
        assert not _is_ast_equivalent("x = 1", "x = 2"), "Different values differ"
        assert not _is_ast_equivalent("x = 1", "invalid syntax !!!"), "Syntax error"
        return "whitespace=OK, comments=OK, values=OK, syntax_error=OK"

    suite.run_test("AST: equivalence edge cases", test_ast_equivalence)

    # ── 6. Full Episode Simulation ────────────────────────────────────
    def test_full_episode_offline():
        from server.task_loader import get_task
        from graders.grader import grade

        task = get_task(task_id="easy_001")
        assert task.id == "easy_001"

        # Simulate: agent finds the exact bug and submits
        from models import AgentFinding, AgentPatch
        bug = task.bugs[0]
        finding = AgentFinding(
            file=bug.file, line=bug.line, bug_type=bug.bug_type,
            description="found it", severity=bug.severity,
        )
        patch = AgentPatch(
            file=bug.file,
            original_code=bug.fix.original,
            fixed_code=bug.fix.fixed,
            explanation="fix applied",
        )
        score = grade(
            task_id=task.id,
            agent_findings=[finding],
            agent_patches=[patch],
            bug_manifest=task.bugs,
            correct_files=task.correct_files,
            submitted=True,
        )
        assert score >= 0.8, f"Perfect agent on easy_001 scored {score}, expected >= 0.8"
        return f"easy_001 full episode → score={score}"

    suite.run_test("Episode: full easy_001 simulation", test_full_episode_offline)


# ═══════════════════════════════════════════════════════════════════════════════
# ONLINE TESTS (require a running server)
# ═══════════════════════════════════════════════════════════════════════════════

def run_online_tests(suite: SmokeTestSuite, server_url: str):
    """Run tests against a live server."""
    import httpx

    # ── 1. Health Endpoint ────────────────────────────────────────────
    def test_health():
        resp = httpx.get(f"{server_url}/health", timeout=10)
        assert resp.status_code == 200, f"Health returned {resp.status_code}"
        return f"GET /health → {resp.status_code}"

    suite.run_test("Server: /health endpoint", test_health)

    # ── 2. MCP Session Lifecycle ──────────────────────────────────────
    def test_session_lifecycle():
        from client import CodeReviewEnv
        env = CodeReviewEnv(server_url)
        try:
            sid = env.create_session()
            assert sid, "Session ID is empty"

            tools = env.list_tools()
            tool_names = [t["name"] for t in tools]
            expected = {"read_file", "search_code", "report_bug",
                        "propose_fix", "run_tests", "submit_review", "reset_task"}
            missing = expected - set(tool_names)
            assert not missing, f"Missing tools: {missing}"

            return f"session={sid[:8]}…, tools={tool_names}"
        finally:
            env.close()

    suite.run_test("MCP: session + list tools", test_session_lifecycle)

    # ── 3. Full Agent Loop via Client ─────────────────────────────────
    def test_full_loop():
        from client import CodeReviewEnv
        env = CodeReviewEnv(server_url)
        try:
            env.create_session()

            # Reset to a known task
            reset_out = env.reset_task(task_id="easy_001")
            assert "easy_001" in reset_out, f"Reset didn't load easy_001: {reset_out[:100]}"

            # Read the file
            read_out = env.read_file("processor.py")
            assert "processor.py" in read_out
            assert "range" in read_out

            # Search
            search_out = env.search_code("range")
            assert "match" in search_out.lower() or "range" in search_out.lower()

            # Report bug
            report_out = env.report_bug(
                file="processor.py", line=4,
                bug_type="off_by_one",
                description="Loop iterates one past the end",
                severity="high",
            )
            assert "recorded" in report_out.lower()

            # Propose fix
            fix_out = env.propose_fix(
                file="processor.py",
                original_code="    for i in range(len(items) + 1):",
                fixed_code="    for i in range(len(items)):",
                explanation="Remove +1 to fix off-by-one",
            )
            assert "recorded" in fix_out.lower()

            # Submit review
            submit_out = env.submit_review("Found off-by-one in loop bounds")
            assert "score" in submit_out.lower() or "Score" in submit_out

            # Parse score
            for line in submit_out.split("\n"):
                if "Final Score" in line:
                    score = float(line.split(":")[-1].strip())
                    assert score >= 0.5, f"Score too low: {score}"
                    return f"Full loop → score={score}"

            return f"Full loop completed. Output: {submit_out[:120]}"
        finally:
            env.close()

    suite.run_test("E2E: full agent loop (easy_001)", test_full_loop)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Smoke tests for the AI Code Review Environment",
    )
    parser.add_argument(
        "--server-url", default="http://localhost:8000",
        help="URL of the running server (for online tests)",
    )
    parser.add_argument(
        "--offline", action="store_true",
        help="Run only offline tests (no server required)",
    )
    parser.add_argument(
        "--quiet", action="store_true",
        help="Suppress per-test output",
    )
    args = parser.parse_args()

    suite = SmokeTestSuite(verbose=not args.quiet)

    print(f"\n{'═' * 60}")
    print("  🔍 AI Code Review Environment — Smoke Tests")
    print(f"{'═' * 60}\n")

    # Always run offline tests
    print("── Offline Tests (no server) ────────────────────────────\n")
    run_offline_tests(suite)

    # Run online tests if not --offline
    if not args.offline:
        print(f"\n── Online Tests ({args.server_url}) ────────────────────\n")
        try:
            import httpx
            httpx.get(f"{args.server_url}/health", timeout=5)
            run_online_tests(suite, args.server_url)
        except Exception:
            print(f"  ⏭️  Server not reachable at {args.server_url}, skipping online tests.\n")

    passed, failed = suite.summary()
    sys.exit(1 if failed > 0 else 0)


if __name__ == "__main__":
    main()
