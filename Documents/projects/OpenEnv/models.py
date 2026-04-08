"""
Pydantic models for the AI Code Review Environment.

Defines the data structures for internal environment state,
including task metadata, bug manifests, agent findings, and patches.
These are NOT the OpenEnv Action/Observation types (those come from openenv-core).
These are the domain-specific structures used internally.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


# ─── Bug Types ────────────────────────────────────────────────────────────────

class BugType(str, Enum):
    OFF_BY_ONE = "off_by_one"
    NULL_REFERENCE = "null_reference"
    TYPE_ERROR = "type_error"
    LOGIC_ERROR = "logic_error"
    MISSING_CHECK = "missing_check"
    WRONG_OPERATOR = "wrong_operator"
    RACE_CONDITION = "race_condition"
    INCORRECT_API_USAGE = "incorrect_api_usage"
    SECURITY_VULNERABILITY = "security_vulnerability"
    WRONG_RETURN = "wrong_return"
    VARIABLE_SHADOWING = "variable_shadowing"
    OTHER = "other"


class Severity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Difficulty(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    EXPERT = "expert"


class ReviewPhase(str, Enum):
    INSPECTION = "inspection"
    DIAGNOSIS = "diagnosis"
    PATCHING = "patching"
    SUBMITTED = "submitted"


# ─── Bug Manifest ─────────────────────────────────────────────────────────────

@dataclass
class BugFix:
    """Ground-truth fix for a bug."""
    original: str
    fixed: str


@dataclass
class BugEntry:
    """A single bug in the task manifest."""
    file: str
    line: int
    bug_type: str
    description: str
    severity: str
    fix: Optional[BugFix] = None

    @classmethod
    def from_dict(cls, d: dict) -> "BugEntry":
        fix_data = d.get("fix")
        fix = BugFix(**fix_data) if fix_data else None
        return cls(
            file=d["file"],
            line=d["line"],
            bug_type=d["bug_type"],
            description=d["description"],
            severity=d["severity"],
            fix=fix,
        )


# ─── Task Definition ─────────────────────────────────────────────────────────

@dataclass
class TaskDefinition:
    """Complete definition of a review task."""
    id: str
    difficulty: str
    max_steps: int
    review_prompt: str
    buggy_files: Dict[str, str]
    correct_files: Dict[str, str]
    bugs: List[BugEntry]
    test_code: Optional[str] = None
    red_herrings: Optional[List[Dict[str, Any]]] = None

    @classmethod
    def from_dict(cls, d: dict) -> "TaskDefinition":
        return cls(
            id=d["id"],
            difficulty=d["difficulty"],
            max_steps=d["max_steps"],
            review_prompt=d["review_prompt"],
            buggy_files=d["buggy_files"],
            correct_files=d["correct_files"],
            bugs=[BugEntry.from_dict(b) for b in d["bugs"]],
            test_code=d.get("test_code"),
            red_herrings=d.get("red_herrings"),
        )


# ─── Agent Actions (internal representation) ─────────────────────────────────

@dataclass
class AgentFinding:
    """A bug report filed by the agent."""
    file: str
    line: int
    bug_type: str
    description: str
    severity: str
    step_number: int = 0


@dataclass
class AgentPatch:
    """A code fix proposed by the agent."""
    file: str
    original_code: str
    fixed_code: str
    explanation: str
    step_number: int = 0


# ─── Environment State (internal) ────────────────────────────────────────────

@dataclass
class EnvState:
    """Full internal state of a code review episode."""
    episode_id: str
    task_id: str
    task_difficulty: str
    step_count: int = 0
    max_steps: int = 25
    code_files: Dict[str, str] = field(default_factory=dict)
    correct_files: Dict[str, str] = field(default_factory=dict)
    bug_manifest: List[BugEntry] = field(default_factory=list)
    test_code: Optional[str] = None
    red_herrings: Optional[List[Dict[str, Any]]] = None
    agent_findings: List[AgentFinding] = field(default_factory=list)
    agent_patches: List[AgentPatch] = field(default_factory=list)
    submitted: bool = False
    review_phase: str = ReviewPhase.INSPECTION.value
    files_read: Dict[str, int] = field(default_factory=dict)  # file -> read count
    review_summary: str = ""
