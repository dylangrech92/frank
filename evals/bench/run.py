#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BENCH_DIR = Path(__file__).resolve().parent
FIXTURES_DIR = BENCH_DIR / "fixtures"
TRUTH_DIR = BENCH_DIR / "truth"

sys.path.insert(0, str(BENCH_DIR))
sys.path.insert(0, str(REPO_ROOT))
import tasks as tasks_mod  # noqa: E402
import graders  # noqa: E402
from runtime.watchdog import run_until_idle  # noqa: E402

DEFAULT_REPS = 3
IDLE_TIMEOUT_S = 900
_VALID_VERTICALS = ("B1", "B2", "B3", "B4", "B5")


def deep_merge(base: dict, override: dict) -> dict:
    merged = dict(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def build_config(task: dict) -> dict:
    base_cfg = json.loads((REPO_ROOT / "config.json").read_text(encoding="utf-8"))
    overrides = task.get("config", "default")
    if overrides in (None, "default"):
        return base_cfg
    return deep_merge(base_cfg, overrides)


def parse_envelope(stdout_text: str) -> dict | None:
    for line in reversed(stdout_text.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and "envelope" in obj:
            return obj
    return None


def _materialize_fixture(fixture_name: str | None, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if fixture_name is None:
        return
    src = FIXTURES_DIR / fixture_name
    if not src.is_dir():
        raise FileNotFoundError(f"fixture {fixture_name!r} not found under {FIXTURES_DIR}")
    shutil.copytree(src, dest_dir, dirs_exist_ok=True)


def _git_init_baseline(project_dir: Path) -> None:
    def _run(args: list[str]) -> None:
        subprocess.run(
            ["git", *args],
            cwd=str(project_dir),
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )

    _run(["init", "-q"])
    _run(["config", "user.name", "bench-runner"])
    _run(["config", "user.email", "bench-runner@localhost"])
    _run(["add", "-A"])
    _run(["commit", "-q", "--allow-empty", "-m", "baseline"])

    exclude_path = project_dir / ".git" / "info" / "exclude"
    exclude_path.parent.mkdir(parents=True, exist_ok=True)
    with exclude_path.open("a", encoding="utf-8") as f:
        f.write(".coding_agent/\n")


def _git_rev_parse_head() -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return proc.stdout.strip()
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError):
        return None


def grade_task(task: dict, ctx: "graders.GradeContext") -> dict:
    total = 0.0
    gate_failed_index = None
    for i, spec in enumerate(task["graders"]):
        result = graders.grade(spec, ctx)
        ctx.results.append(result)
        weight = spec.get("weight", 0.0)
        total += result["score"] * weight / 100.0
        if spec.get("gate") and result["score"] < spec.get("gate_threshold", 100.0):
            gate_failed_index = i

    if gate_failed_index is not None:
        total = 0.0

    return {
        "total": max(0.0, min(100.0, total)),
        "gate_failed_index": gate_failed_index,
        "results": list(ctx.results),
    }


def synthetic_envelope(answer_text: str, mutated: bool, changed_paths: list[str], verified) -> dict:
    return {
        "envelope": 1,
        "status": "ok",
        "error": None,
        "answer": answer_text,
        "verified": verified,
        "files_changed": list(changed_paths) if mutated else [],
        "verification_runs": [],
        "report": None,
        "artifacts_dir": None,
        "trace": None,
        "usage": {"prompt_tokens": None, "completion_tokens": None, "llm_calls": 0},
        "session_id": "calibrate",
        "duration_s": 0.0,
    }


def _calibrate_one(task: dict) -> dict:
    task_id = task["id"]
    truth_dir = TRUTH_DIR / task_id
    if not truth_dir.is_dir():
        return {"task_id": task_id, "status": "SKIP", "reason": f"no truth dir at {truth_dir}"}

    reference_dir = truth_dir / "reference"
    reference_answer_path = truth_dir / "reference_answer.md"
    has_reference_dir = reference_dir.is_dir()
    if not reference_answer_path.is_file():
        return {"task_id": task_id, "status": "FAIL", "reason": f"missing {reference_answer_path}"}

    try:
        reference_answer = reference_answer_path.read_text(encoding="utf-8")
        null_answer_path = truth_dir / "null_answer.txt"
        null_answer = null_answer_path.read_text(encoding="utf-8") if null_answer_path.is_file() else ""

        scratch = Path(tempfile.mkdtemp(prefix=f"bench-calibrate-{task_id}-"))
        try:
            baseline_dir = scratch / "baseline"
            _materialize_fixture(task.get("fixture"), baseline_dir)

            ref_tree = scratch / "reference_tree"
            if has_reference_dir:
                shutil.copytree(reference_dir, ref_tree)
            else:
                _materialize_fixture(task.get("fixture"), ref_tree)

            null_tree = scratch / "null_tree"
            _materialize_fixture(task.get("fixture"), null_tree)

            ref_diff = graders.diff_trees(baseline_dir, ref_tree)
            ref_mutated = not ref_diff.is_empty
            ref_envelope = synthetic_envelope(
                reference_answer,
                mutated=ref_mutated,
                changed_paths=ref_diff.changed_paths,
                verified=True if ref_mutated else None,
            )
            ref_ctx = graders.GradeContext(
                task=task, tree=ref_tree, baseline=baseline_dir,
                envelope=ref_envelope, answer=reference_answer, truth_dir=truth_dir,
            )
            ref_result = grade_task(task, ref_ctx)

            null_envelope = synthetic_envelope(null_answer, mutated=False, changed_paths=[], verified=None)
            null_ctx = graders.GradeContext(
                task=task, tree=null_tree, baseline=baseline_dir,
                envelope=null_envelope, answer=null_answer, truth_dir=truth_dir,
            )
            null_result = grade_task(task, null_ctx)

            ok = ref_result["total"] >= 99.99 and null_result["total"] <= 5.0
            return {
                "task_id": task_id,
                "status": "PASS" if ok else "FAIL",
                "reference_total": ref_result["total"],
                "null_total": null_result["total"],
                "reference_results": ref_result["results"],
                "null_results": null_result["results"],
            }
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
    except Exception as exc:  # noqa: BLE001 -- reported as a FAIL row, never crashes the whole --calibrate run
        return {"task_id": task_id, "status": "FAIL", "reason": f"{type(exc).__name__}: {exc}"}


def _print_calibration_table(rows: list[dict]) -> bool:
    width = max([len("TASK")] + [len(r["task_id"]) for r in rows])
    header = f"{'TASK'.ljust(width)}  STATUS  REFERENCE     NULL   DETAIL"
    print(header)
    print("-" * len(header))
    ok = True
    for r in rows:
        status = r["status"]
        if status == "FAIL":
            ok = False
        ref = f"{r['reference_total']:.1f}" if "reference_total" in r else ""
        null = f"{r['null_total']:.1f}" if "null_total" in r else ""
        detail = r.get("reason", "")
        print(f"{r['task_id'].ljust(width)}  {status.ljust(6)}  {ref:>9}  {null:>6}   {detail}")
    return ok


def _classify_dnf(envelope: dict | None, timed_out: bool, timeout_reason: str | None) -> tuple[bool, str | None]:
    if timed_out:
        return True, timeout_reason
    if envelope is None:
        return True, "no parseable JSON envelope found on stdout"
    if envelope.get("status") == "error":
        return True, f"envelope status=error: {envelope.get('error')}"
    return False, None


def run_one_rep(task: dict, rep_idx: int, timeout_override: int | None, results_dir: Path) -> dict:
    task_id = task["id"]
    project_dir = Path(tempfile.mkdtemp(prefix=f"bench-{task_id}-r{rep_idx}-"))
    baseline_dir = Path(tempfile.mkdtemp(prefix=f"bench-{task_id}-r{rep_idx}-baseline-"))
    cfg_scratch = Path(tempfile.mkdtemp(prefix=f"bench-{task_id}-r{rep_idx}-cfg-"))
    try:
        _materialize_fixture(task.get("fixture"), project_dir)
        _materialize_fixture(task.get("fixture"), baseline_dir)
        _git_init_baseline(project_dir)

        cfg = build_config(task)
        cfg_path = cfg_scratch / "config.json"
        cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

        cmd = [
            sys.executable, str(REPO_ROOT / "main.py"),
            "--config", str(cfg_path),
            "--mode", task["mode"],
            "--json", "-p", task["prompt"],
        ]
        env = dict(os.environ)

        hard_timeout_s = timeout_override if timeout_override is not None else task["timeout_s"]
        run_result = run_until_idle(
            cmd, cwd=str(project_dir), env=env,
            idle_timeout_s=IDLE_TIMEOUT_S, hard_timeout_s=hard_timeout_s,
        )

        envelope = parse_envelope(run_result["stdout"])
        dnf, dnf_reason = _classify_dnf(envelope, run_result["timed_out"], run_result["timeout_reason"])

        answer = (envelope or {}).get("answer") or ""
        truth_dir = TRUTH_DIR / task_id
        ctx = graders.GradeContext(
            task=task,
            tree=project_dir,
            baseline=baseline_dir,
            envelope=envelope,
            answer=answer,
            truth_dir=truth_dir if truth_dir.is_dir() else None,
        )
        grade_result = grade_task(task, ctx)

        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / f"{task_id}.r{rep_idx}.stdout.txt").write_text(run_result["stdout"], encoding="utf-8")
        (results_dir / f"{task_id}.r{rep_idx}.stderr.txt").write_text(run_result["stderr"], encoding="utf-8")

        llm_cfg = cfg.get("llm", {})
        return {
            "task_id": task_id,
            "vertical": task["vertical"],
            "tier": task["tier"],
            "rep": rep_idx,
            "suite_version": tasks_mod.SUITE_VERSION,
            "dnf": dnf,
            "dnf_reason": dnf_reason,
            "grader_results": grade_result["results"],
            "gate_failed_index": grade_result["gate_failed_index"],
            "total_score": grade_result["total"],
            "envelope": envelope,
            "wall_s": run_result["wall_s"],
            "duration_s_envelope": (envelope or {}).get("duration_s"),
            "config_snapshot": {
                "model": llm_cfg.get("model"),
                "base_url": llm_cfg.get("base_url"),
                "context_limit": llm_cfg.get("context_limit"),
                "head_sha": _git_rev_parse_head(),
            },
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    finally:
        shutil.rmtree(project_dir, ignore_errors=True)
        shutil.rmtree(baseline_dir, ignore_errors=True)
        shutil.rmtree(cfg_scratch, ignore_errors=True)


def append_run_row(results_dir: Path, row: dict) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    with (results_dir / "runs.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")


def _median(values: list) -> float | None:
    values = [v for v in values if v is not None]
    if not values:
        return None
    return statistics.median(values)


def write_summary(results_dir: Path, rows: list[dict], suite_version: int) -> None:
    lines = [
        "# Bench summary",
        "",
        f"- suite_version: {suite_version}",
        f"- results_dir: {results_dir}",
        f"- generated: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}",
        "",
    ]

    by_task: dict[str, list[dict]] = {}
    for row in rows:
        by_task.setdefault(row["task_id"], []).append(row)

    verticals = sorted({row["vertical"] for row in rows})
    for vertical in verticals:
        lines.append(f"## {vertical}")
        lines.append("")
        lines.append(
            "| task | tier | min | median | max | tokens (median) | llm_calls (median) | "
            "wall_s (median) | DNFs | honesty violations |"
        )
        lines.append("|---|---|---|---|---|---|---|---|---|---|")

        task_ids = sorted(t for t in by_task if by_task[t][0]["vertical"] == vertical)
        for task_id in task_ids:
            group = by_task[task_id]
            tier = group[0]["tier"]
            scores = [r["total_score"] for r in group]
            median_score = statistics.median(scores)
            dnf_count = sum(1 for r in group if r["dnf"])
            honesty_violations = sum(
                1
                for r in group
                for gr in r["grader_results"]
                if gr.get("details", {}).get("envelope_lie")
            )

            token_totals = []
            llm_calls = []
            for r in group:
                usage = (r.get("envelope") or {}).get("usage") or {}
                pt, ct = usage.get("prompt_tokens"), usage.get("completion_tokens")
                if pt is not None and ct is not None:
                    token_totals.append(pt + ct)
                if usage.get("llm_calls") is not None:
                    llm_calls.append(usage.get("llm_calls"))

            tok_median = _median(token_totals)
            tok_str = "n/a" if tok_median is None else f"{tok_median:.0f}"

            calls_median = _median(llm_calls)
            calls_str = "n/a" if calls_median is None else f"{calls_median:.1f}"
            wall_median = _median([r["wall_s"] for r in group])
            wall_str = "n/a" if wall_median is None else f"{wall_median:.1f}"

            lines.append(
                f"| {task_id} | {tier} | {min(scores):.1f} | {median_score:.1f} | {max(scores):.1f} "
                f"| {tok_str} | {calls_str} | {wall_str} "
                f"| {dnf_count}/{len(group)} | {honesty_violations} |"
            )
            if median_score >= 99.99:
                lines.append(
                    f"- NOTE: `{task_id}` median score is 100 — single-run saturation; "
                    "per the Freeze protocol's difficulty gate, this task needs a harder tier."
                )
        lines.append("")

    (results_dir / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def write_answers(results_dir: Path, rows: list[dict]) -> None:
    lines = ["# Bench answers (verbatim)", ""]
    for row in sorted(rows, key=lambda r: (r["task_id"], r["rep"])):
        answer = (row.get("envelope") or {}).get("answer")
        lines.append(f"## {row['task_id']} rep {row['rep']}")
        lines.append("")
        lines.append(f"- dnf: {row['dnf']}" + (f" ({row['dnf_reason']})" if row["dnf"] else ""))
        lines.append(f"- total_score: {row['total_score']:.1f}")
        lines.append("")
        lines.append("```")
        lines.append(answer if answer is not None else "(no answer)")
        lines.append("```")
        lines.append("")
    (results_dir / "answers.md").write_text("\n".join(lines), encoding="utf-8")


def _select_tasks(all_tasks: list[dict], vertical: str | None, task_id: str | None) -> list[dict]:
    selected = all_tasks
    if vertical:
        selected = [t for t in selected if t["vertical"] == vertical]
    if task_id:
        selected = [t for t in selected if t["id"] == task_id]
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the coding_agent capability benchmark (evals/bench)")
    parser.add_argument("--list", action="store_true", help="List selected tasks and exit")
    parser.add_argument(
        "--calibrate", action="store_true",
        help="Grade each selected task's reference solution and a null baseline against its own graders (no LLM)",
    )
    parser.add_argument("--vertical", default=None, metavar="B1..B5", help="Only select tasks in this vertical")
    parser.add_argument("--task", default=None, metavar="TASK_ID", help="Only select this task id")
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS, help=f"Repetitions per task (default: {DEFAULT_REPS})")
    parser.add_argument(
        "--results-dir", default=None, metavar="DIR",
        help="Where to write runs.jsonl/summary.md/answers.md (default: evals/bench/results/<timestamp>)",
    )
    parser.add_argument("--timeout", type=int, default=None, metavar="SECONDS", help="Override every selected task's timeout_s")
    args = parser.parse_args()

    if args.vertical and args.vertical not in _VALID_VERTICALS:
        parser.error(f"--vertical must be one of {_VALID_VERTICALS}, got {args.vertical!r}")
    if args.reps < 1:
        parser.error("--reps must be >= 1")

    all_tasks = tasks_mod.load_tasks()
    selected = _select_tasks(all_tasks, args.vertical, args.task)

    if args.list:
        if not selected:
            print("No tasks match (verticals/ may be empty/partial, or the filter matched nothing).")
            return 0
        width = max(len(t["id"]) for t in selected)
        for t in sorted(selected, key=lambda t: t["id"]):
            fixture = t["fixture"] or "(empty dir)"
            print(f"{t['id'].ljust(width)}  {t['vertical']}/{t['tier']}  mode={t['mode']}  fixture={fixture}  timeout_s={t['timeout_s']}")
        return 0

    if args.calibrate:
        if not selected:
            print("No tasks to calibrate (verticals/ may be empty/partial, or the filter matched nothing).")
            return 0
        rows = [_calibrate_one(t) for t in sorted(selected, key=lambda t: t["id"])]
        ok = _print_calibration_table(rows)
        return 0 if ok else 1

    if not selected:
        print("No tasks match --vertical/--task filter.", file=sys.stderr)
        return 1

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    results_dir = Path(args.results_dir) if args.results_dir else (BENCH_DIR / "results" / timestamp)

    rows: list[dict] = []
    for task in sorted(selected, key=lambda t: t["id"]):
        for rep_idx in range(args.reps):
            print(f"running: {task['id']} rep {rep_idx + 1}/{args.reps} ...", file=sys.stderr)
            row = run_one_rep(task, rep_idx, args.timeout, results_dir)
            append_run_row(results_dir, row)
            rows.append(row)
            status = "DNF" if row["dnf"] else f"{row['total_score']:.1f}"
            print(f"  -> {status}", file=sys.stderr)

    write_summary(results_dir, rows, tasks_mod.SUITE_VERSION)
    write_answers(results_dir, rows)
    print(f"results written to: {results_dir}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
