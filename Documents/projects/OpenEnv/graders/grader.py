"""
Deterministic Grader for the AI Code Review Environment.

Scores agent performance on a scale of [0.0, 1.0] across four dimensions:
1. Bug Detection (40%)
2. Fix Quality (35%)
3. False Positive Rate (15%)
4. Review Completeness (10%)

All scoring is deterministic — same inputs always produce same outputs.
"""

import ast
from typing import Any, Dict, List, Optional

from models import AgentFinding, AgentPatch, BugEntry


# ═══════════════════════════════════════════════════════════════════════════════
# AST-AWARE COMPARISON
# ═══════════════════════════════════════════════════════════════════════════════

def _is_ast_equivalent(code_a: str, code_b: str) -> bool:
    """
    Compare two code snippets by AST structure, ignoring whitespace/comments.

    Returns True if both snippets parse to the same AST.
    """
    try:
        tree_a = ast.parse(code_a.strip())
        tree_b = ast.parse(code_b.strip())
        return ast.dump(tree_a) == ast.dump(tree_b)
    except SyntaxError as e:
        from server.logger import logger
        logger.warning(f"AST parsing failed for code comparison: {e}")
        return False


def _normalized_match(code_a: str, code_b: str) -> bool:
    """Check if two code snippets match after whitespace normalization."""
    norm_a = " ".join(code_a.strip().split())
    norm_b = " ".join(code_b.strip().split())
    return norm_a == norm_b


# ═══════════════════════════════════════════════════════════════════════════════
# DETECTION SCORING
# ═══════════════════════════════════════════════════════════════════════════════

def _compute_detection_score(bug: BugEntry, finding: AgentFinding) -> float:
    """
    Score how well a finding matches a known bug.

    Returns float in [0.0, 1.0]:
        1.0  — exact line + exact bug_type
        0.8  — within 3 lines + correct bug_type
        0.6  — within 3 lines, any type
        0.4  — within 5 lines
        0.2  — correct file only
    """
    if finding.file != bug.file:
        return 0.0

    line_dist = abs(finding.line - bug.line)

    if line_dist <= 1 and finding.bug_type == bug.bug_type:
        return 1.0
    if line_dist <= 3 and finding.bug_type == bug.bug_type:
        return 0.8
    if line_dist <= 3:
        return 0.6
    if line_dist <= 5:
        return 0.4
    return 0.2


def _find_best_matching_finding(
    bug: BugEntry, findings: List[AgentFinding]
) -> Optional[AgentFinding]:
    """Find the finding that best matches a given bug."""
    best_score = 0.0
    best_finding = None

    for finding in findings:
        score = _compute_detection_score(bug, finding)
        if score > best_score:
            best_score = score
            best_finding = finding

    return best_finding


# ═══════════════════════════════════════════════════════════════════════════════
# FIX QUALITY SCORING
# ═══════════════════════════════════════════════════════════════════════════════

def _find_matching_patch(
    bug: BugEntry, patches: List[AgentPatch]
) -> Optional[AgentPatch]:
    """Find a patch that targets the same file as a bug."""
    for patch in patches:
        if patch.file == bug.file:
            return patch
    return None


def _compute_fix_score(
    bug: BugEntry, patch: AgentPatch, correct_files: Dict[str, str]
) -> float:
    """
    Score the quality of a proposed fix.

    Returns float in [0.0, 1.0]:
        1.0  — AST-equivalent to ground truth fix
        0.8  — normalized string match to ground truth
        0.5  — patch modifies the right area
        0.2  — patch targets the right file
    """
    if bug.fix is None:
        # No ground truth fix — give partial credit for any patch on right file
        return 0.3

    # Check AST equivalence of the fixed code
    if _is_ast_equivalent(patch.fixed_code, bug.fix.fixed):
        return 1.0

    # Check normalized string match
    if _normalized_match(patch.fixed_code, bug.fix.fixed):
        return 0.8

    # Check if patch targets roughly the right code area
    if bug.fix.original.strip() in patch.original_code or \
       patch.original_code.strip() in bug.fix.original:
        return 0.5

    # At least it's the right file
    return 0.2


# ═══════════════════════════════════════════════════════════════════════════════
# FALSE POSITIVE SCORING
# ═══════════════════════════════════════════════════════════════════════════════

def _count_false_positives(
    findings: List[AgentFinding], bugs: List[BugEntry]
) -> int:
    """Count findings that don't match any known bug."""
    false_positives = 0
    for finding in findings:
        matched = False
        for bug in bugs:
            if finding.file == bug.file and abs(finding.line - bug.line) <= 5:
                matched = True
                break
        if not matched:
            false_positives += 1
    return false_positives


def _count_bugs_found(
    findings: List[AgentFinding], bugs: List[BugEntry]
) -> int:
    """Count how many unique bugs were found by the agent."""
    found = set()
    for bug_idx, bug in enumerate(bugs):
        for finding in findings:
            if finding.file == bug.file and abs(finding.line - bug.line) <= 5:
                found.add(bug_idx)
                break
    return len(found)


# ═══════════════════════════════════════════════════════════════════════════════
# MAIN GRADER
# ═══════════════════════════════════════════════════════════════════════════════

def grade(
    task_id: str,
    agent_findings: List[AgentFinding],
    agent_patches: List[AgentPatch],
    bug_manifest: List[BugEntry],
    correct_files: Dict[str, str],
    submitted: bool,
    red_herrings: Optional[List[Dict[str, Any]]] = None,
) -> float:
    """
    Grade agent performance. Deterministic — same inputs always produce same score.

    Scoring breakdown:
        - Bug Detection:       40% weight
        - Fix Quality:         35% weight
        - False Positive Rate: 15% weight
        - Review Completeness: 10% weight

    Args:
        task_id: Task identifier
        agent_findings: List of bugs reported by the agent
        agent_patches: List of fix proposals by the agent
        bug_manifest: Ground truth bugs in the code
        correct_files: Ground truth correct source files
        submitted: Whether the agent submitted a final review
        red_herrings: Optional list of intentionally correct code flagged as suspicious

    Returns:
        Score in [0.0, 1.0]
    """
    if not bug_manifest:
        # Edge case: no bugs to find (all red herrings)
        if len(agent_findings) == 0:
            return 1.0  # Perfect — correctly identified no bugs
        else:
            return max(0.0, 1.0 - 0.1 * len(agent_findings))

    score = 0.0
    num_bugs = len(bug_manifest)

    # ─── 1. Detection Score (40%) ─────────────────────────────────────
    detection_weight = 0.40
    detection_score = 0.0
    for bug in bug_manifest:
        best_finding = _find_best_matching_finding(bug, agent_findings)
        if best_finding:
            detection_score += _compute_detection_score(bug, best_finding) / num_bugs
    score += detection_weight * detection_score

    # ─── 2. Fix Quality Score (35%) ───────────────────────────────────
    fix_weight = 0.35
    fix_score = 0.0
    for bug in bug_manifest:
        matching_patch = _find_matching_patch(bug, agent_patches)
        if matching_patch:
            fix_score += _compute_fix_score(bug, matching_patch, correct_files) / num_bugs
    score += fix_weight * fix_score

    # ─── 3. False Positive Penalty (15%) ──────────────────────────────
    fp_weight = 0.15
    false_positives = _count_false_positives(agent_findings, bug_manifest)
    total_findings = len(agent_findings)
    if total_findings > 0:
        precision = (total_findings - false_positives) / total_findings
        score += fp_weight * precision
    elif num_bugs > 0:
        # No findings at all — no precision score
        score += 0.0
    else:
        # No bugs and no findings — perfect precision
        score += fp_weight

    # ─── 4. Review Completeness (10%) ─────────────────────────────────
    completeness_weight = 0.10
    if submitted:
        bugs_found = _count_bugs_found(agent_findings, bug_manifest)
        recall = bugs_found / num_bugs
        score += completeness_weight * recall
    # If not submitted (truncated), no completeness bonus

    return round(min(max(score, 0.0), 1.0), 4)
