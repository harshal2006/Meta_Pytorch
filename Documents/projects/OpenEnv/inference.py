#!/usr/bin/env python3
"""
Baseline Inference Script for AI Code Review Environment.

Implements a structured agent that uses an OpenAI-compatible LLM
to interact with the code review environment via MCP tools.

Usage:
    OPENAI_API_KEY=sk-... python inference.py --server-url http://localhost:8000

Logging Format (required by OpenEnv spec):
    [START] task_id={task_id} timestamp={ts}
    [STEP]  step={n} action={tool} reward={r}
    [END]   task_id={task_id} score={s} steps={n}
"""

import argparse
import json
import os
import re
import sys
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from client import CodeReviewEnv


# ═══════════════════════════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════════════════════════

def log_start(task_id: str, difficulty: str = "unknown"):
    ts = datetime.now().isoformat()
    print(f"[START] task_id={task_id} difficulty={difficulty} timestamp={ts}")


def log_step(step: int, action: str, detail: str = ""):
    ts = datetime.now().isoformat()
    extra = f" detail={detail}" if detail else ""
    print(f"[STEP]  step={step} action={action}{extra} timestamp={ts}")


def log_end(task_id: str, score: float, steps: int):
    ts = datetime.now().isoformat()
    print(f"[END]   task_id={task_id} score={score} steps={steps} timestamp={ts}")


def _parse_score(text: str) -> float:
    """Parse the final score from submit_review output."""
    for line in text.split("\n"):
        if "Final Score:" in line:
            parts = line.split(":")
            if len(parts) >= 2:
                try:
                    return float(parts[-1].strip())
                except ValueError:
                    pass
    return 0.0


def _parse_file_list(text: str) -> List[str]:
    """Parse file list from reset_task output."""
    match = re.search(r"Files:\s*\[(.+?)\]", text)
    if match:
        return [f.strip().strip("'\"") for f in match.group(1).split(",")]
    return []


# ═══════════════════════════════════════════════════════════════════════════════
# BASELINE AGENT (rule-based)
# ═══════════════════════════════════════════════════════════════════════════════

def run_baseline_agent(env: CodeReviewEnv, task_id: Optional[str] = None,
                       difficulty: Optional[str] = None,
                       max_steps: int = 25) -> float:
    """
    Simple rule-based agent that reads all files, identifies obvious bugs
    via pattern matching, and submits a review.
    """
    # Create session
    try:
        env.create_session()
    except Exception as e:
        print(f"Failed to create session: {e}", file=sys.stderr)
        return 0.0

    try:
        # Reset to task
        kwargs = {}
        if task_id:
            kwargs["task_id"] = task_id
        elif difficulty:
            kwargs["difficulty"] = difficulty
        reset_result = env.reset_task(**kwargs)
        file_list = _parse_file_list(reset_result)

        # Extract task ID from reset output
        tid_match = re.search(r"Task loaded:\s*(\S+)", reset_result)
        tid = tid_match.group(1) if tid_match else "unknown"
        diff_match = re.search(r"\((\w+)\)", reset_result)
        diff = diff_match.group(1) if diff_match else "unknown"

        log_start(tid, diff)
        print(f"  Files: {file_list}")

        step_count = 0

        # Phase 1: Read all files
        file_contents = {}
        for filename in file_list:
            step_count += 1
            result = env.read_file(filename)
            file_contents[filename] = result
            log_step(step_count, "read_file", detail=filename)

        # Phase 2: Simple pattern analysis & report bugs
        bug_patterns = [
            (r"range\(len\(\w+\)\s*\+\s*1\)", "off_by_one", "Range includes +1, likely off-by-one"),
            (r"= 0\n", "logic_error", "Initialization to 0 may be incorrect"),
            (r"\[\w+\]", "missing_check", "Direct dict/list access without bounds check"),
            (r"except\s*:", "missing_check", "Bare except clause catches all exceptions"),
        ]

        reported_bugs = []
        for filename, content in file_contents.items():
            lines = content.split("\n")
            for i, line in enumerate(lines, 1):
                if step_count >= max_steps - 2:
                    break
                for pattern, bug_type, desc in bug_patterns:
                    if re.search(pattern, line):
                        # Check if we already reported a bug near this line
                        already_reported = any(
                            b["file"] == filename and abs(b["line"] - i) <= 3
                            for b in reported_bugs
                        )
                        if not already_reported and step_count < max_steps - 2:
                            step_count += 1
                            result = env.report_bug(
                                file=filename, line=i,
                                bug_type=bug_type,
                                description=desc,
                                severity="medium"
                            )
                            reported_bugs.append({"file": filename, "line": i})
                            log_step(step_count, "report_bug",
                                     detail=f"{filename}:{i} type={bug_type}")
                            break

        # Phase 3: Submit review
        step_count += 1
        summary = (
            f"Reviewed {len(file_list)} file(s). "
            f"Reported {len(reported_bugs)} potential issue(s)."
        )
        result = env.submit_review(summary)
        score = _parse_score(result)
        log_step(step_count, "submit_review")
        log_end(tid, score, step_count)
        print(f"\n  {result}")

        return score

    except Exception as e:
        print(f"Error during baseline run: {e}", file=sys.stderr)
        return 0.0
    finally:
        try:
            env.close_session()
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════════════════════
# LLM-POWERED AGENT
# ═══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are an expert Python code reviewer. Your task is to find bugs and propose fixes.

Available tools:
- read_file(file, start_line=0, end_line=0): Read source code
- search_code(query, file=""): Search for patterns
- report_bug(file, line, bug_type, description, severity): Report a bug
- propose_fix(file, original_code, fixed_code, explanation): Fix a bug
- run_tests(): Run test suite
- submit_review(summary): Submit final review

Bug types: off_by_one, null_reference, type_error, logic_error, missing_check,
    wrong_operator, race_condition, incorrect_api_usage, security_vulnerability, other

Severity: low, medium, high, critical

Strategy:
1. Read ALL files first to understand the codebase
2. Identify bugs and report each one
3. Propose a fix for each bug
4. Submit your final review

Respond with a JSON action:
{"tool": "tool_name", "arguments": {...}}
"""


def _get_llm_response(messages: List[Dict[str, str]], api_key: str,
                      model: str, api_base: str) -> str:
    """Call an OpenAI-compatible API."""
    import httpx
    client = httpx.Client(timeout=60.0)
    try:
        resp = client.post(
            f"{api_base}/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": model,
                "messages": messages,
                "temperature": 0.2,
                "max_tokens": 2000,
            },
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    finally:
        client.close()


def _parse_action(response: str) -> Dict[str, Any]:
    """Parse an LLM response into a tool action."""
    response = response.strip()

    # Handle markdown code blocks
    if "```json" in response:
        start = response.index("```json") + 7
        end = response.index("```", start)
        response = response[start:end].strip()
    elif "```" in response:
        start = response.index("```") + 3
        end = response.index("```", start)
        response = response[start:end].strip()

    try:
        action = json.loads(response)
        if "tool" in action:
            return action
    except json.JSONDecodeError:
        pass

    # Find JSON in response
    json_match = re.search(r'\{[^{}]*"tool"[^{}]*\}', response, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group())
        except json.JSONDecodeError:
            pass

    return {"tool": "submit_review",
            "arguments": {"summary": "Unable to parse. Auto-submitting."}}


def run_llm_agent(env: CodeReviewEnv, api_key: str,
                  task_id: Optional[str] = None,
                  difficulty: Optional[str] = None,
                  model: str = "gpt-4o-mini",
                  max_steps: int = 25,
                  api_base: str = "https://api.openai.com/v1") -> float:
    """LLM-powered agent that uses GPT to drive code review decisions."""
    try:
        env.create_session()
    except Exception as e:
        print(f"Failed to create session: {e}", file=sys.stderr)
        return 0.0

    try:
        kwargs = {}
        if task_id:
            kwargs["task_id"] = task_id
        elif difficulty:
            kwargs["difficulty"] = difficulty
        reset_result = env.reset_task(**kwargs)
        file_list = _parse_file_list(reset_result)

        tid_match = re.search(r"Task loaded:\s*(\S+)", reset_result)
        tid = tid_match.group(1) if tid_match else "unknown"
        diff_match = re.search(r"\((\w+)\)", reset_result)
        diff = diff_match.group(1) if diff_match else "unknown"

        log_start(tid, diff)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": (
                f"Review task loaded. Files: {file_list}\n"
                f"Instructions from task: see reset output.\n"
                f"You have {max_steps} steps. Start by reading all files."
            )},
        ]

        step_count = 0
        done = False

        while step_count < max_steps and not done:
            step_count += 1

            try:
                response = _get_llm_response(messages, api_key, model, api_base)
                action = _parse_action(response)
            except Exception as e:
                print(f"  LLM error at step {step_count}: {e}")
                action = {"tool": "submit_review",
                          "arguments": {"summary": f"Error: {e}"}}

            tool_name = action["tool"]
            arguments = action.get("arguments", {})

            result = env.call_tool(tool_name, arguments)
            log_step(step_count, tool_name)

            if tool_name == "submit_review":
                done = True
                score = _parse_score(result)
                log_end(tid, score, step_count)
                print(f"\n  {result}")
                return score

            messages.append({"role": "assistant", "content": json.dumps(action)})
            messages.append({"role": "user", "content": (
                f"Result:\n{result[:1500]}\n\n"
                f"Steps remaining: {max_steps - step_count}. Next action? (JSON)"
            )})

        # Force submit
        if not done:
            step_count += 1
            result = env.submit_review("Auto-submitted: max steps reached.")
            score = _parse_score(result)
            log_end(tid, score, step_count)
            return score

        return 0.0

    except Exception as e:
        print(f"Error during LLM run: {e}", file=sys.stderr)
        return 0.0
    finally:
        try:
            env.close_session()
        except Exception:
            pass


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="AI Code Review Environment — Baseline Inference"
    )
    parser.add_argument("--server-url", default="http://localhost:8000")
    parser.add_argument("--mode", choices=["baseline", "llm"], default="baseline")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--api-base", default="https://api.openai.com/v1")
    parser.add_argument("--max-steps", type=int, default=25)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--task-id", default=None)
    parser.add_argument("--difficulty", default=None)
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run smoke tests to validate environment health, then exit.")
    args = parser.parse_args()

    # ── Smoke test mode ───────────────────────────────────────────
    if args.smoke_test:
        from smoke_test import SmokeTestSuite, run_offline_tests, run_online_tests
        suite = SmokeTestSuite(verbose=True)
        print(f"\n{'=' * 60}")
        print("  🔍 Smoke Test Mode")
        print(f"{'=' * 60}\n")
        run_offline_tests(suite)
        try:
            import httpx
            httpx.get(f"{args.server_url}/health", timeout=5)
            run_online_tests(suite, args.server_url)
        except Exception:
            print(f"\n  ⏭️  Server not reachable at {args.server_url}, online tests skipped.\n")
        passed, failed = suite.summary()
        sys.exit(1 if failed > 0 else 0)

    api_key = os.environ.get("OPENAI_API_KEY", "")

    env = CodeReviewEnv(args.server_url)

    try:
        scores = []
        for ep in range(args.episodes):
            print(f"\n{'='*60}")
            print(f"Episode {ep + 1}/{args.episodes}")
            print(f"{'='*60}\n")

            if args.mode == "llm" and api_key:
                score = run_llm_agent(
                    env, api_key,
                    task_id=args.task_id,
                    difficulty=args.difficulty,
                    model=args.model,
                    max_steps=args.max_steps,
                    api_base=args.api_base,
                )
            else:
                if args.mode == "llm" and not api_key:
                    print("⚠️  OPENAI_API_KEY not set. Falling back to baseline.")
                score = run_baseline_agent(
                    env,
                    task_id=args.task_id,
                    difficulty=args.difficulty,
                    max_steps=args.max_steps,
                )

            scores.append(score)
            print(f"\n  Episode score: {score:.4f}")

        if len(scores) > 1:
            avg = sum(scores) / len(scores)
            print(f"\n{'='*60}")
            print(f"SUMMARY: {len(scores)} episodes, avg: {avg:.4f}")
            print(f"  Min: {min(scores):.4f}, Max: {max(scores):.4f}")
            print(f"{'='*60}")

    finally:
        env.close()


if __name__ == "__main__":
    main()
