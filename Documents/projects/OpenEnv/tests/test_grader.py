import pytest
from graders.grader import (
    _is_ast_equivalent,
    _normalized_match,
    _compute_detection_score,
    _compute_fix_score,
    _count_false_positives
)
from models import AgentFinding, AgentPatch, BugEntry, BugFix

def test_ast_equivalence():
    # Identical meaning, different formatting
    code1 = "def foo(x):\n    return x + 1"
    code2 = "def foo(x):\n\n    return x+1\n"
    assert _is_ast_equivalent(code1, code2) is True

    # Different meaning
    code3 = "def foo(x):\n    return x - 1"
    assert _is_ast_equivalent(code1, code3) is False

    # Invalid syntax handles gracefully
    code4 = "def foo(x): return x +" # invalid
    assert _is_ast_equivalent(code1, code4) is False

def test_normalized_match():
    # Just space squishing
    c1 = "foo(  bar,baz ) "
    c2 = "foo( bar,baz )"
    assert _normalized_match(c1, c2) is True

def test_compute_detection_score():
    bug = BugEntry(file="app.py", line=10, bug_type="type_error", description="test", severity="low")
    
    # Exact match
    finding = AgentFinding(file="app.py", line=10, bug_type="type_error", description="foo", severity="low")
    assert _compute_detection_score(bug, finding) == 1.0
    
    # Within 3 lines, right type
    finding.line = 12
    assert _compute_detection_score(bug, finding) == 0.8
    
    # Within 3 lines, wrong type
    finding.bug_type = "logic_error"
    assert _compute_detection_score(bug, finding) == 0.6
    
    # Within 5 lines, wrong type
    finding.line = 14
    assert _compute_detection_score(bug, finding) == 0.4
    
    # Wrong file
    finding.file = "other.py"
    assert _compute_detection_score(bug, finding) == 0.0

def test_compute_fix_score():
    bug = BugEntry(
        file="app.py", line=10, bug_type="logic", description="test", severity="low",
        fix=BugFix(original="x = 1\n", fixed="x = 2\n")
    )
    
    # AST equivalent
    patch = AgentPatch(file="app.py", original_code="x = 1", fixed_code="x = 2", explanation="")
    assert _compute_fix_score(bug, patch, {}) == 1.0
    
    # Area match
    patch = AgentPatch(file="app.py", original_code="x = 1\n", fixed_code="y = 3", explanation="")
    assert _compute_fix_score(bug, patch, {}) == 0.5
    
    # Wrong code entirely
    patch = AgentPatch(file="app.py", original_code="foo", fixed_code="bar", explanation="")
    assert _compute_fix_score(bug, patch, {}) == 0.2
    
def test_false_positives():
    bugs = [BugEntry(file="app.py", line=10, bug_type="logic", description="test", severity="low")]
    findings = [
        AgentFinding(file="app.py", line=11, bug_type="logic", description="foo", severity="low"), # Matches
        AgentFinding(file="app.py", line=50, bug_type="logic", description="foo", severity="low"), # False positive
        AgentFinding(file="other.py", line=10, bug_type="logic", description="foo", severity="low"), # False positive
    ]
    
    fp_count = _count_false_positives(findings, bugs)
    assert fp_count == 2
