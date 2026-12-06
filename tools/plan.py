from __future__ import annotations

import threading
from typing import Any

from tools.base import Tool
from tools.result import ToolResult

_ACTIONS = ('create', 'add', 'update', 'advance', 'read')
_STATUSES = ('todo', 'in_progress', 'done', 'cancelled')
_MAX_TASKS = 10

_LOCK = threading.Lock()
_PLAN: list[dict[str, str]] | None = None


def _err(message: str) -> ToolResult:
    return ToolResult.err(message, code='bad-arguments')


def _word(count: int) -> str:
    return 'task' if count == 1 else 'tasks'


def _parse_tasks(raw: Any) -> tuple[list[dict[str, str]], ToolResult | None]:
    if raw is None:
        return [], _err(
            'plan needs tasks: an array of 1 to 10 objects, each with a short "task" '
            'string and an optional "status".'
        )
    if not isinstance(raw, list) or not raw:
        return [], _err('"tasks" must be a non-empty array of task objects.')
    if len(raw) > _MAX_TASKS:
        return [], _err(f'"tasks" has {len(raw)} entries; a plan may hold at most {_MAX_TASKS} tasks.')
    tasks: list[dict[str, str]] = []
    for idx, item in enumerate(raw, 1):
        if not isinstance(item, dict):
            return [], _err(
                f'Task {idx} must be an object with "task" and optional "status", '
                f'got {type(item).__name__}.'
            )
        text = item.get('task')
        if not isinstance(text, str) or not text.strip():
            return [], _err(f'Task {idx} is missing a non-empty string "task".')
        status = item.get('status')
        if status is None:
            status = 'todo'
        if not isinstance(status, str) or status not in _STATUSES:
            return [], _err(f'Task {idx} has unknown status {status!r}; use one of {", ".join(_STATUSES)}.')
        tasks.append({'task': text.strip(), 'status': status})
    return tasks, None


def _parse_number(raw: Any, plan: list[dict[str, str]]) -> tuple[int, ToolResult | None]:
    if raw is None:
        return 0, _err('plan needs task: the 1-based number of the task to change.')
    if isinstance(raw, bool) or not isinstance(raw, int):
        return 0, _err(f'"task" must be a 1-based integer, got {type(raw).__name__}.')
    if raw < 1 or raw > len(plan):
        return 0, _err(f'Task {raw} is out of range; the plan has {len(plan)} {_word(len(plan))}.')
    return raw, None


def _render(plan: list[dict[str, str]]) -> str:
    return '\n'.join(f'{idx}. [{item["status"]}] {item["task"]}' for idx, item in enumerate(plan, 1))


class Plan(Tool):

    name = 'plan'
    description = (
        'Your to-do list for the task you are working on. Create it before starting multi-step '
        'work, then send the update in the same response as the work it tracks: create replaces '
        'the whole plan, add appends tasks, update sets one task\'s status, advance marks a task '
        'done and starts the next task still in todo, and read returns the plan.'
    )
    parameters: dict[str, Any] = {
        'type': 'object',
        'properties': {
            'action': {
                'type': 'string',
                'enum': list(_ACTIONS),
                'description': 'What to do with the plan.',
            },
            'tasks': {
                'type': 'array',
                'description': f'The tasks for create or add: 1 to {_MAX_TASKS} objects, and a plan never holds more than {_MAX_TASKS} in total.',
                'minItems': 1,
                'maxItems': _MAX_TASKS,
                'items': {
                    'type': 'object',
                    'properties': {
                        'task': {
                            'type': 'string',
                            'description': 'A short description of this step.',
                        },
                        'status': {
                            'type': 'string',
                            'enum': list(_STATUSES),
                            'description': 'Defaults to todo.',
                        },
                    },
                    'required': ['task'],
                },
            },
            'task': {
                'type': 'integer',
                'description': 'The 1-based number of the task to update or advance.',
            },
            'status': {
                'type': 'string',
                'enum': list(_STATUSES),
                'description': 'The new status for update.',
            },
        },
        'required': ['action'],
    }

    def run(self, **kwargs: Any) -> ToolResult:
        global _PLAN
        action = kwargs.get('action')
        if not isinstance(action, str) or action not in _ACTIONS:
            return _err(f'Unknown action {action!r}; use one of {", ".join(_ACTIONS)}.')

        if action == 'create':
            tasks, error = _parse_tasks(kwargs.get('tasks'))
            if error is not None:
                return error
            with _LOCK:
                _PLAN = tasks
                count = len(_PLAN)
            return ToolResult.ok(f'Plan created: {count} {_word(count)}.', tasks=count)

        if action == 'add':
            tasks, error = _parse_tasks(kwargs.get('tasks'))
            if error is not None:
                return error
            with _LOCK:
                if _PLAN is None:
                    return _err('There is no plan yet; call create before add.')
                if len(_PLAN) + len(tasks) > _MAX_TASKS:
                    return _err(
                        f'The plan already has {len(_PLAN)} tasks and cannot take {len(tasks)} more; '
                        f'a plan may hold at most {_MAX_TASKS} tasks.'
                    )
                _PLAN.extend(tasks)
                total = len(_PLAN)
            return ToolResult.ok(
                f'Added {len(tasks)} {_word(len(tasks))}; the plan has {total} {_word(total)}.',
                tasks=total,
            )

        if action == 'update':
            status = kwargs.get('status')
            if status is None:
                return _err(f'update needs status: one of {", ".join(_STATUSES)}.')
            if not isinstance(status, str) or status not in _STATUSES:
                return _err(f'Unknown status {status!r}; use one of {", ".join(_STATUSES)}.')
            with _LOCK:
                if _PLAN is None:
                    return _err('There is no plan yet; call create before update.')
                number, error = _parse_number(kwargs.get('task'), _PLAN)
                if error is not None:
                    return error
                _PLAN[number - 1]['status'] = status
            return ToolResult.ok(f'Task {number} is {status}.', task=number, status=status)

        if action == 'advance':
            with _LOCK:
                if _PLAN is None:
                    return _err('There is no plan yet; call create before advance.')
                number, error = _parse_number(kwargs.get('task'), _PLAN)
                if error is not None:
                    return error
                _PLAN[number - 1]['status'] = 'done'
                started = 0
                for idx, item in enumerate(_PLAN, 1):
                    if item['status'] == 'todo':
                        item['status'] = 'in_progress'
                        started = idx
                        break
            if started:
                return ToolResult.ok(
                    f'Task {number} is done; task {started} is in progress.',
                    task=number,
                    started=started,
                )
            return ToolResult.ok(f'Task {number} is done; no task is left in todo.', task=number, started=0)

        with _LOCK:
            if _PLAN is None:
                return _err('There is no plan yet; call create before read.')
            body = _render(_PLAN)
            count = len(_PLAN)
        return ToolResult.ok(body, tasks=count)
