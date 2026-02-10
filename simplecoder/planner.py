"""Task planning for the SimpleCoder agent."""

import json
from dataclasses import dataclass
from typing import Any, List, Optional
import litellm


@dataclass
class Task:
    """Represents a subtask in the plan."""
    id: int
    description: str
    dependencies: List[int]  # IDs of tasks this depends on
    status: str = "pending"  # "pending", "in_progress", "completed", "failed"


class TaskPlanner:
    """Decomposes complex tasks into subtasks using LLM."""

    def __init__(self, model: str = "gpt-4o"):
        self._model = model

    def plan(self, task: str, context: str = "") -> List[Task]:
        """Decompose a task into subtasks."""
        prompt = self._build_planning_prompt(task, context)

        try:
            response = litellm.completion(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=1000
            )
            content = response.choices[0].message.content
            return self._parse_plan(content)
        except Exception as e:
            # Return single task if planning fails
            return [Task(id=1, description=task, dependencies=[])]

    def _build_planning_prompt(self, task: str, context: str) -> str:
        """Build the prompt for task decomposition."""
        context_section = f"\nContext:\n{context}\n" if context else ""

        return f"""You are a task planner for a coding assistant. Break down the following task into smaller, actionable subtasks.

Task: {task}
{context_section}
Return a JSON array of subtasks. Each subtask should have:
- "id": A unique integer ID starting from 1
- "description": A clear description of what to do
- "dependencies": An array of task IDs that must be completed first (empty if none)

Guidelines:
1. Keep subtasks focused and specific
2. Order tasks logically with proper dependencies
3. Include verification/testing steps where appropriate
4. Use 3-7 subtasks for most tasks

Example output:
```json
[
    {{"id": 1, "description": "Read the existing code to understand the structure", "dependencies": []}},
    {{"id": 2, "description": "Create the new function with basic logic", "dependencies": [1]}},
    {{"id": 3, "description": "Add error handling to the function", "dependencies": [2]}},
    {{"id": 4, "description": "Write a test to verify the function works", "dependencies": [3]}}
]
```

Return ONLY the JSON array, no other text:"""

    def _parse_plan(self, content: str) -> List[Task]:
        """Parse the LLM response into Task objects."""
        # Try to extract JSON from the response
        try:
            # Handle markdown code blocks
            if "```json" in content:
                start = content.find("```json") + 7
                end = content.find("```", start)
                content = content[start:end].strip()
            elif "```" in content:
                start = content.find("```") + 3
                end = content.find("```", start)
                content = content[start:end].strip()

            tasks_data = json.loads(content)

            tasks = []
            for item in tasks_data:
                task = Task(
                    id=item.get("id", len(tasks) + 1),
                    description=item.get("description", ""),
                    dependencies=item.get("dependencies", [])
                )
                tasks.append(task)

            return tasks if tasks else [Task(id=1, description="Complete the requested task", dependencies=[])]

        except (json.JSONDecodeError, KeyError, TypeError):
            # Return a single task if parsing fails
            return [Task(id=1, description="Complete the requested task", dependencies=[])]

    def format_plan(self, tasks: List[Task]) -> str:
        """Format the plan for display or inclusion in prompts."""
        if not tasks:
            return "No plan generated."

        lines = ["Task Plan:"]
        for task in tasks:
            status_emoji = {
                "pending": "[ ]",
                "in_progress": "[>]",
                "completed": "[x]",
                "failed": "[!]"
            }.get(task.status, "[ ]")

            deps = f" (depends on: {', '.join(map(str, task.dependencies))})" if task.dependencies else ""
            lines.append(f"{status_emoji} {task.id}. {task.description}{deps}")

        return "\n".join(lines)

    def get_next_task(self, tasks: List[Task]) -> Optional[Task]:
        """Get the next task that can be executed."""
        completed_ids = {t.id for t in tasks if t.status == "completed"}

        for task in tasks:
            if task.status == "pending":
                # Check if all dependencies are completed
                if all(dep_id in completed_ids for dep_id in task.dependencies):
                    return task

        return None

    def update_task_status(self, tasks: List[Task], task_id: int, status: str) -> None:
        """Update the status of a task."""
        for task in tasks:
            if task.id == task_id:
                task.status = status
                break

    def is_plan_complete(self, tasks: List[Task]) -> bool:
        """Check if all tasks in the plan are completed."""
        return all(t.status == "completed" for t in tasks)
