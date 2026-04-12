"""
AI Code Review Environment — MCPEnvironment Implementation.

This is the core environment that exposes code review tools via MCP:
  - read_file: Read source files under review
  - search_code: Search for patterns across files
  - report_bug: Report a suspected bug
  - propose_fix: Propose a code fix
  - run_tests: Execute test suite
  - submit_review: Finalize review (ends episode)
"""

import re
import subprocess
import sys
import tempfile
import textwrap
from typing import Any, Dict, List, Optional
from uuid import uuid4

from fastmcp import FastMCP

try:
    from openenv.core.env_server.mcp_environment import MCPEnvironment
    from openenv.core.env_server.types import Action, Observation, State
except ImportError:
    from openenv.core.env_server.mcp_environment import MCPEnvironment
    from openenv.core.env_server.types import Action, Observation, State

from models import (
    AgentFinding, AgentPatch, BugEntry, EnvState, ReviewPhase,
    BugType, Severity,
)
from pydantic import Field

class CodeReviewObservation(Observation):
    task_id: str = ""
    difficulty: str = ""
    file_list: List[str] = Field(default_factory=list)
    instructions: str = ""
    max_steps: int = 0
    status: str = ""

from server.task_loader import get_task
from server.reward import compute_step_reward
from graders.grader import grade
from server.logger import logger
import traceback


class CodeReviewEnvironment(MCPEnvironment):
    """
    An RL environment for AI code review.

    The agent interacts with buggy codebases through MCP tools,
    identifying bugs, proposing fixes, and submitting reviews.
    """

    def __init__(self):
        # Create MCP server with all review tools
        mcp = FastMCP("code_review_env")

        # ═══════════════════════════════════════════════════════════════
        # MCP TOOL DEFINITIONS
        # ═══════════════════════════════════════════════════════════════

        @mcp.tool
        def read_file(file: str, start_line: int = 0, end_line: int = 0) -> str:
            """
            Read contents of a source file under review.

            Args:
                file: Filename to read (e.g., "main.py")
                start_line: Start line number (1-indexed, 0 = from beginning)
                end_line: End line number (inclusive, 0 = to end)

            Returns:
                File contents with line numbers, or error message.
            """
            return self._handle_read_file(file, start_line, end_line)

        @mcp.tool
        def search_code(query: str, file: str = "") -> str:
            """
            Search for a pattern across all files under review.

            Args:
                query: Search string or pattern
                file: Optional filename to limit search to

            Returns:
                Matching lines with file and line number context.
            """
            return self._handle_search_code(query, file)

        @mcp.tool
        def report_bug(file: str, line: int, bug_type: str,
                       description: str, severity: str) -> str:
            """
            Report a suspected bug found during review.

            Args:
                file: Filename containing the bug
                line: Line number of the bug (1-indexed)
                bug_type: Type of bug (e.g., "off_by_one", "null_reference",
                          "type_error", "logic_error", "missing_check",
                          "wrong_operator", "race_condition",
                          "incorrect_api_usage", "security_vulnerability", "other")
                description: Human-readable description of the bug
                severity: Bug severity ("low", "medium", "high", "critical")

            Returns:
                Confirmation with finding count.
            """
            return self._handle_report_bug(file, line, bug_type, description, severity)

        @mcp.tool
        def propose_fix(file: str, original_code: str,
                        fixed_code: str, explanation: str) -> str:
            """
            Propose a code fix for a reported bug.

            Args:
                file: Filename to fix
                original_code: The buggy code snippet to replace
                fixed_code: The corrected code snippet
                explanation: Why this fix is correct

            Returns:
                Confirmation with patch count.
            """
            return self._handle_propose_fix(file, original_code, fixed_code, explanation)

        @mcp.tool
        def run_tests() -> str:
            """
            Run the test suite against the current code state (with patches applied).

            Returns:
                Test results summary.
            """
            return self._handle_run_tests()

        @mcp.tool
        def submit_review(summary: str) -> str:
            """
            Submit the final code review. This ends the episode.

            Args:
                summary: Summary of findings and recommendations

            Returns:
                Final score and grading breakdown.
            """
            return self._handle_submit_review(summary)

        @mcp.tool
        def reset_task(task_id: str = "", difficulty: str = "", seed: int = -1) -> str:
            """
            Reset the environment with a new task. Call this to start a
            specific code review challenge or get a random one.

            Args:
                task_id: Specific task ID (e.g. "easy_001"). Leave empty for random.
                difficulty: Filter by difficulty ("easy", "medium", "hard", "expert").
                            Ignored if task_id is specified.
                seed: Random seed for reproducible selection. -1 for no seed.

            Returns:
                Task metadata including file list and instructions.
            """
            return self._handle_reset_task(
                task_id=task_id or None,
                difficulty=difficulty or None,
                seed=seed if seed >= 0 else None,
            )

        # Initialize base class with the MCP server
        super().__init__(mcp)
        self._current_task = None
        self._last_reward = 0.0

        # Auto-initialize with a random easy task so env works immediately
        self._do_reset(seed=0)

    # ═══════════════════════════════════════════════════════════════════
    # OPENENV LIFECYCLE
    # ═══════════════════════════════════════════════════════════════════

    def _do_reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_id: Optional[str] = None,
        difficulty: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Internal reset logic. Returns task metadata dict."""
        task = get_task(task_id=task_id, seed=seed, difficulty=difficulty)
        self._current_task = task
        ep_id = episode_id or str(uuid4())

        from server.config import config
        max_steps = config.max_steps_override if config.max_steps_override > 0 else task.max_steps

        self._env_state = EnvState(
            episode_id=ep_id,
            task_id=task.id,
            task_difficulty=task.difficulty,
            step_count=0,
            max_steps=max_steps,
            code_files=dict(task.buggy_files),
            correct_files=dict(task.correct_files),
            bug_manifest=list(task.bugs),
            test_code=task.test_code,
            red_herrings=task.red_herrings,
            agent_findings=[],
            agent_patches=[],
            submitted=False,
            review_phase=ReviewPhase.INSPECTION.value,
            files_read={},
            review_summary="",
        )

        self._openenv_state = State(
            episode_id=ep_id,
            step_count=0,
        )
        self._last_reward = 0.0

        return {
            "task_id": task.id,
            "difficulty": task.difficulty,
            "file_list": list(task.buggy_files.keys()),
            "instructions": task.review_prompt,
            "max_steps": task.max_steps,
            "status": "ready",
        }

    def _handle_reset_task(
        self,
        task_id: Optional[str] = None,
        difficulty: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> str:
        """Handle reset_task MCP tool call."""
        import json
        metadata = self._do_reset(seed=seed, task_id=task_id, difficulty=difficulty)
        return (
            f"Task loaded: {metadata['task_id']} ({metadata['difficulty']})\n"
            f"  Files: {metadata['file_list']}\n"
            f"  Instructions: {metadata['instructions']}\n"
            f"  Max steps: {metadata['max_steps']}\n"
            f"  Status: {metadata['status']}"
        )

    def reset(
        self,
        seed: Optional[int] = None,
        episode_id: Optional[str] = None,
        task_id: Optional[str] = None,
        difficulty: Optional[str] = None,
        **kwargs: Any,
    ) -> Observation:
        """Reset the environment with a new or specific task."""
        metadata = self._do_reset(
            seed=seed, episode_id=episode_id,
            task_id=task_id, difficulty=difficulty,
        )
        return CodeReviewObservation(
            done=False, 
            reward=0.0, 
            metadata=metadata,
            task_id=metadata["task_id"],
            difficulty=metadata["difficulty"],
            file_list=metadata["file_list"],
            instructions=metadata["instructions"],
            max_steps=metadata["max_steps"],
            status=metadata["status"]
        )

    def _step_impl(
        self,
        action: Action,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> Observation:
        """Handle non-MCP actions (returns error)."""
        return Observation(
            done=False,
            reward=0.0,
            metadata={
                "error": f"Unknown action type: {type(action).__name__}. "
                "Use ListToolsAction or CallToolAction for MCP interactions.",
            },
        )

    def step(
        self,
        action: Action,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> Observation:
        """Execute a step. Increments step count and delegates to MCP handler."""
        self._env_state.step_count += 1
        self._openenv_state.step_count += 1

        # Check if episode already ended
        if self._env_state.submitted:
            return Observation(
                done=True,
                reward=0.0,
                metadata={"error": "Episode already ended. Call reset()."},
            )

        # Check max steps
        if self._env_state.step_count > self._env_state.max_steps:
            return self._truncate_episode()

        return super().step(action, timeout_s=timeout_s, **kwargs)

    async def step_async(
        self,
        action: Action,
        timeout_s: Optional[float] = None,
        **kwargs: Any,
    ) -> Observation:
        """Async step for WebSocket handler."""
        self._env_state.step_count += 1
        self._openenv_state.step_count += 1

        if self._env_state.submitted:
            return Observation(
                done=True,
                reward=0.0,
                metadata={"error": "Episode already ended. Call reset()."},
            )

        if self._env_state.step_count > self._env_state.max_steps:
            return self._truncate_episode()

        return await super().step_async(action, timeout_s=timeout_s, **kwargs)

    @property
    def state(self) -> State:
        """Get current environment state."""
        return self._openenv_state

    # ═══════════════════════════════════════════════════════════════════
    # TOOL HANDLERS
    # ═══════════════════════════════════════════════════════════════════

    def _handle_read_file(self, file: str, start_line: int, end_line: int) -> str:
        """Handle read_file tool call."""
        try:
            if file not in self._env_state.code_files:
                available = list(self._env_state.code_files.keys())
                reward = compute_step_reward("read_file", self._env_state,
                                              action_result={"file": file})
                self._last_reward = reward
                logger.warning(f"Tool read_file failed: File '{file}' not found.")
                return f"Error: File '{file}' not found. Available files: {available}"

            content = self._env_state.code_files[file]
            lines = content.split("\n")

            # Track file reads
            self._env_state.files_read[file] = self._env_state.files_read.get(file, 0) + 1

            # Apply line range
            start = max(1, start_line) if start_line > 0 else 1
            end = min(len(lines), end_line) if end_line > 0 else len(lines)

            # Format with line numbers
            numbered_lines = []
            for i in range(start - 1, end):
                numbered_lines.append(f"{i + 1:4d} | {lines[i]}")
            result = "\n".join(numbered_lines)

            reward = compute_step_reward("read_file", self._env_state,
                                          action_result={"file": file})
            self._last_reward = reward

            logger.info(f"Read file '{file}' (lines {start}-{end})")
            return f"=== {file} (lines {start}-{end} of {len(lines)}) ===\n{result}"
        except Exception as e:
            logger.error(f"Error in read_file: {str(e)}\n{traceback.format_exc()}")
            return f"Error reading file: {str(e)}"

    def _handle_search_code(self, query: str, file: str) -> str:
        """Handle search_code tool call."""
        try:
            results = []
            files_to_search = (
                {file: self._env_state.code_files[file]}
                if file and file in self._env_state.code_files
                else self._env_state.code_files
            )

            for fname, content in files_to_search.items():
                for i, line in enumerate(content.split("\n"), 1):
                    if query.lower() in line.lower():
                        results.append(f"  {fname}:{i} | {line.strip()}")

            reward = compute_step_reward("search_code", self._env_state)
            self._last_reward = reward

            if not results:
                logger.info(f"Search for '{query}' found no matches.")
                return f"No matches found for '{query}'"

            logger.info(f"Search for '{query}' found {len(results)} matches.")
            header = f"Found {len(results)} match(es) for '{query}':\n"
            return header + "\n".join(results[:20])  # Cap at 20 results
        except Exception as e:
            logger.error(f"Error in search_code: {str(e)}\n{traceback.format_exc()}")
            return f"Error executing search: {str(e)}"

    def _handle_report_bug(self, file: str, line: int, bug_type: str,
                           description: str, severity: str) -> str:
        """Handle report_bug tool call."""
        try:
            # 1. Validate File
            if file not in self._env_state.code_files:
                return f"Error: Cannot report bug in '{file}' because it is not part of this task."
            
            # 2. Validate Line Range
            file_lines = len(self._env_state.code_files[file].split("\n"))
            if line < 1 or line > file_lines:
                return f"Error: Line {line} is out of bounds for '{file}' (1-{file_lines})."
            
            # 3. Validate Enum Types
            valid_types = [t.value for t in BugType]
            valid_severities = [s.value for s in Severity]
            
            if bug_type not in valid_types:
                return f"Error: Invalid bug_type '{bug_type}'. Valid options are: {valid_types}"
            if severity not in valid_severities:
                return f"Error: Invalid severity '{severity}'. Valid options are: {valid_severities}"

            finding = AgentFinding(
                file=file,
                line=line,
                bug_type=bug_type,
                description=description,
                severity=severity,
                step_number=self._env_state.step_count,
            )
            self._env_state.agent_findings.append(finding)
            self._env_state.review_phase = ReviewPhase.DIAGNOSIS.value

            reward = compute_step_reward("report_bug", self._env_state, finding=finding)
            self._last_reward = reward

            logger.info(f"Reported bug {bug_type} at {file}:{line} (severity={severity})")
            return (
                f"Bug report #{len(self._env_state.agent_findings)} recorded:\n"
                f"  File: {file}, Line: {line}\n"
                f"  Type: {bug_type}, Severity: {severity}\n"
                f"  Description: {description}\n"
                f"  Total findings: {len(self._env_state.agent_findings)}"
            )
        except Exception as e:
            logger.error(f"Error in report_bug: {str(e)}\n{traceback.format_exc()}")
            return f"Error reporting bug: {str(e)}"

    def _handle_propose_fix(self, file: str, original_code: str,
                             fixed_code: str, explanation: str) -> str:
        """Handle propose_fix tool call."""
        try:
            if file not in self._env_state.code_files:
                return f"Error: Cannot propose fix for '{file}' because it is not part of this task."
            
            if original_code not in self._env_state.code_files[file]:
                return (
                    f"Error: The provided `original_code` was not found exactly as written in '{file}'. "
                    f"Make sure to copy the text exactly, including whitespace."
                )

            patch = AgentPatch(
                file=file,
                original_code=original_code,
                fixed_code=fixed_code,
                explanation=explanation,
                step_number=self._env_state.step_count,
            )
            self._env_state.agent_patches.append(patch)
            self._env_state.review_phase = ReviewPhase.PATCHING.value

            reward = compute_step_reward("propose_fix", self._env_state, patch=patch)
            self._last_reward = reward

            logger.info(f"Proposed fix for {file} (Explanation: {explanation[:50]}...)")
            return (
                f"Fix proposal #{len(self._env_state.agent_patches)} recorded:\n"
                f"  File: {file}\n"
                f"  Explanation: {explanation}\n"
                f"  Total patches: {len(self._env_state.agent_patches)}"
            )
        except Exception as e:
            logger.error(f"Error in propose_fix: {str(e)}\n{traceback.format_exc()}")
            return f"Error proposing fix: {str(e)}"

    def _handle_run_tests(self) -> str:
        """Handle run_tests tool call — runs tests in subprocess."""
        if not self._env_state.test_code:
            reward = compute_step_reward("run_tests", self._env_state)
            self._last_reward = reward
            return "No test suite available for this task."

        # Apply patches to code
        patched_files = dict(self._env_state.code_files)
        for patch in self._env_state.agent_patches:
            if patch.file in patched_files:
                patched_files[patch.file] = patched_files[patch.file].replace(
                    patch.original_code, patch.fixed_code
                )

        # Execute in temporary directory
        try:
            with tempfile.TemporaryDirectory() as tmpdir:
                # Write source files
                for fname, content in patched_files.items():
                    filepath = f"{tmpdir}/{fname}"
                    with open(filepath, "w") as f:
                        f.write(content)

                # Write test file
                test_path = f"{tmpdir}/test_review.py"
                with open(test_path, "w") as f:
                    f.write(self._env_state.test_code)

                # Run tests with timeout
                result = subprocess.run(
                    [sys.executable, "-m", "pytest", test_path, "-v", "--tb=short"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    cwd=tmpdir,
                )

                output = result.stdout[-500:] if len(result.stdout) > 500 else result.stdout
                if result.returncode == 0:
                    test_result = f"✅ All tests passed!\n\n{output}"
                else:
                    stderr_tail = result.stderr[-300:] if result.stderr else ""
                    test_result = f"❌ Some tests failed.\n\n{output}\n{stderr_tail}"

        except subprocess.TimeoutExpired:
            test_result = "⏱️ Tests timed out (10 second limit)."
        except Exception as e:
            test_result = f"Error running tests: {str(e)}"

        reward = compute_step_reward("run_tests", self._env_state)
        self._last_reward = reward
        return test_result

    def _handle_submit_review(self, summary: str) -> str:
        """Handle submit_review tool call — ends episode and grades."""
        self._env_state.submitted = True
        self._env_state.review_phase = ReviewPhase.SUBMITTED.value
        self._env_state.review_summary = summary

        # Compute final grade
        final_score = grade(
            task_id=self._env_state.task_id,
            agent_findings=self._env_state.agent_findings,
            agent_patches=self._env_state.agent_patches,
            bug_manifest=self._env_state.bug_manifest,
            correct_files=self._env_state.correct_files,
            submitted=True,
            red_herrings=self._env_state.red_herrings,
        )

        reward = compute_step_reward("submit_review", self._env_state)
        self._last_reward = reward + final_score  # Add final grade to reward

        return (
            f"Review submitted!\n"
            f"  Final Score: {final_score:.4f}\n"
            f"  Findings: {len(self._env_state.agent_findings)}\n"
            f"  Patches: {len(self._env_state.agent_patches)}\n"
            f"  Known bugs: {len(self._env_state.bug_manifest)}\n"
            f"  Summary: {summary[:200]}"
        )

    # ═══════════════════════════════════════════════════════════════════
    # INTERNAL HELPERS
    # ═══════════════════════════════════════════════════════════════════

    def _truncate_episode(self) -> Observation:
        """Handle episode truncation due to max steps exceeded."""
        self._env_state.submitted = True
        self._env_state.review_phase = ReviewPhase.SUBMITTED.value

        final_score = grade(
            task_id=self._env_state.task_id,
            agent_findings=self._env_state.agent_findings,
            agent_patches=self._env_state.agent_patches,
            bug_manifest=self._env_state.bug_manifest,
            correct_files=self._env_state.correct_files,
            submitted=False,  # Truncated, not submitted
            red_herrings=self._env_state.red_herrings,
        )

        return Observation(
            done=True,
            reward=final_score - 0.1,  # Penalty for not submitting
            metadata={
                "status": "truncated",
                "reason": "Max steps exceeded",
                "final_score": final_score,
                "findings": len(self._env_state.agent_findings),
                "patches": len(self._env_state.agent_patches),
            },
        )
