"""
Reward computation for the AI Code Review Environment.

Provides dense per-step rewards that encourage productive exploration,
accurate bug detection, and quality fix proposals.
"""

from typing import Any, Dict, List, Optional

from models import AgentFinding, AgentPatch, BugEntry, EnvState


def _line_distance(finding_line: int, bug_line: int) -> int:
    """Absolute line distance between a finding and a known bug."""
    return abs(finding_line - bug_line)


def _match_finding_to_bug(finding: AgentFinding, bugs: List[BugEntry]) -> str:
    """
    Match an agent finding to the closest known bug.

    Returns:
        "exact"  — correct file, line within 1, correct bug_type
        "near"   — correct file, line within 5
        "file"   — correct file, wrong location
        "wrong"  — no match at all
    """
    for bug in bugs:
        if finding.file != bug.file:
            continue
        dist = _line_distance(finding.line, bug.line)
        if dist <= 1 and finding.bug_type == bug.bug_type:
            return "exact"
        if dist <= 5:
            return "near"
        return "file"
    return "wrong"


def _is_duplicate_finding(finding: AgentFinding,
                          existing: List[AgentFinding]) -> bool:
    """Check if a finding is a duplicate of an existing one."""
    for f in existing:
        if f.file == finding.file and abs(f.line - finding.line) <= 3:
            return True
    return False


def _was_recently_read(filename: str, state: EnvState) -> bool:
    """Check if file was already read (potential looping)."""
    return state.files_read.get(filename, 0) > 2


def compute_step_reward(action_type: str, state: EnvState,
                        action_result: Optional[Dict[str, Any]] = None,
                        finding: Optional[AgentFinding] = None,
                        patch: Optional[AgentPatch] = None) -> float:
    """
    Compute dense per-step reward.

    Args:
        action_type: One of "read_file", "search_code", "report_bug",
                     "propose_fix", "run_tests", "submit_review"
        state: Current environment state
        action_result: Result metadata from the action
        finding: The AgentFinding if action_type is "report_bug"
        patch: The AgentPatch if action_type is "propose_fix"

    Returns:
        Float reward value (can be negative for bad actions)
    """
    reward = 0.0

    # ─── Exploration rewards ──────────────────────────────────────────
    if action_type == "read_file":
        filename = action_result.get("file", "") if action_result else ""
        # Check if file contains a bug
        has_bug = any(b.file == filename for b in state.bug_manifest)
        if has_bug:
            reward += 0.02  # Reading relevant files
        else:
            reward += 0.005  # Reading any file

        # Anti-looping penalty
        if _was_recently_read(filename, state):
            reward -= 0.02

    elif action_type == "search_code":
        reward += 0.01  # Searching is productive

    # ─── Detection rewards ────────────────────────────────────────────
    elif action_type == "report_bug" and finding:
        match_quality = _match_finding_to_bug(finding, state.bug_manifest)
        if match_quality == "exact":
            reward += 0.15
        elif match_quality == "near":
            reward += 0.08
        elif match_quality == "file":
            reward += 0.03
        elif match_quality == "wrong":
            reward -= 0.05  # False positive penalty

        # Duplicate finding penalty
        if _is_duplicate_finding(finding, state.agent_findings[:-1]):
            reward -= 0.03

    # ─── Fix rewards ──────────────────────────────────────────────────
    elif action_type == "propose_fix" and patch:
        # Check if patch targets a real bug file
        targets_bug = any(b.file == patch.file for b in state.bug_manifest)
        if targets_bug:
            reward += 0.10
        else:
            reward -= 0.03  # Fix for non-buggy file

    # ─── Test execution ──────────────────────────────────────────────
    elif action_type == "run_tests":
        reward += 0.01  # Small reward for testing

    # ─── Submission ───────────────────────────────────────────────────
    elif action_type == "submit_review":
        if len(state.agent_findings) > 0:
            reward += 0.05  # Reward for submitting with findings
        else:
            reward -= 0.1  # Empty review penalty

    # ─── Per-step cost (encourages efficiency) ────────────────────────
    reward -= 0.005

    return round(reward, 4)
