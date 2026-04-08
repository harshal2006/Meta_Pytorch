"""
Task Loader for the AI Code Review Environment.

Loads task definitions from JSON files and provides random/specific task selection.
"""

import json
import os
import random
from typing import Dict, List, Optional

from models import TaskDefinition


# Resolve task directory relative to this file
_TASKS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tasks")


def _load_task_file(filepath: str) -> TaskDefinition:
    """Load a single task from a JSON file."""
    with open(filepath, "r") as f:
        data = json.load(f)
    return TaskDefinition.from_dict(data)


def load_all_tasks() -> Dict[str, TaskDefinition]:
    """Load all tasks from the tasks directory."""
    tasks = {}
    for difficulty in ["easy", "medium", "hard", "expert"]:
        difficulty_dir = os.path.join(_TASKS_DIR, difficulty)
        if not os.path.isdir(difficulty_dir):
            continue
        for filename in sorted(os.listdir(difficulty_dir)):
            if filename.endswith(".json"):
                filepath = os.path.join(difficulty_dir, filename)
                task = _load_task_file(filepath)
                tasks[task.id] = task
    return tasks


def get_task(task_id: Optional[str] = None, seed: Optional[int] = None,
             difficulty: Optional[str] = None) -> TaskDefinition:
    """
    Get a specific task by ID, or a random task.

    Args:
        task_id: Specific task ID to load. If provided, returns that task.
        seed: Random seed for reproducible task selection.
        difficulty: Filter by difficulty level.

    Returns:
        TaskDefinition for the selected task.
    """
    all_tasks = load_all_tasks()

    if task_id:
        if task_id not in all_tasks:
            raise ValueError(f"Task '{task_id}' not found. Available: {list(all_tasks.keys())}")
        return all_tasks[task_id]

    # Filter by difficulty if specified
    candidates = list(all_tasks.values())
    if difficulty:
        candidates = [t for t in candidates if t.difficulty == difficulty]

    if not candidates:
        raise ValueError(f"No tasks found for difficulty '{difficulty}'")

    # Select randomly with optional seed
    rng = random.Random(seed)
    return rng.choice(candidates)


def get_task_ids_by_difficulty() -> Dict[str, List[str]]:
    """Get all task IDs grouped by difficulty."""
    all_tasks = load_all_tasks()
    result: Dict[str, List[str]] = {}
    for task in all_tasks.values():
        result.setdefault(task.difficulty, []).append(task.id)
    for key in result:
        result[key].sort()
    return result
