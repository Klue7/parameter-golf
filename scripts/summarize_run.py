#!/usr/bin/env python3
import argparse
import json
import re
import socket
import subprocess
from pathlib import Path


SERIALIZED_RE = re.compile(
    r"Serialized model int8\+zlib: (?P<artifact_bytes>\d+) bytes "
    r"\(payload:(?P<payload_bytes>\d+) raw_torch:(?P<raw_torch_bytes>\d+) "
    r"payload_ratio:(?P<payload_ratio>[0-9.]+)x\)"
)
ROUNDTRIP_RE = re.compile(
    r"final_int8_zlib_roundtrip_exact val_loss:(?P<val_loss>[0-9.]+) "
    r"val_bpb:(?P<val_bpb>[0-9.]+)"
)
FINAL_TTT_RE = re.compile(
    r"final_int8_ttt_lora val_loss:(?P<val_loss>[0-9.]+) "
    r"val_bpb:(?P<val_bpb>[0-9.]+)"
)
ROUNDTRIP_TIME_RE = re.compile(
    r"final_int8_zlib_roundtrip val_loss:[0-9.]+ val_bpb:[0-9.]+ eval_time:(?P<eval_time_ms>\d+)ms"
)
FINAL_TTT_TIME_RE = re.compile(
    r"final_int8_ttt_lora val_loss:[0-9.]+ val_bpb:[0-9.]+ eval_time:(?P<eval_time_ms>\d+)ms"
)
WALL_CLOCK_RE = re.compile(r"wall_clock_s:(?P<wall_clock_s>\d+)")
STAGE_RE = re.compile(r"\[stage\] (?P<stage>[a-z_]+(?::[a-z_]+)+)")
LAUNCHER_DONE_RE = re.compile(r"\[stage\] launcher:python:done rc=(?P<rc>\d+)")
LAUNCHER_ERR_RE = re.compile(r"\[stage\] launcher:err line=(?P<line>\d+) rc=(?P<rc>\d+)")


def infer_status(summary: dict[str, object]) -> tuple[str, str]:
    launcher_rc = summary.get("launcher_rc")
    last_stage = summary.get("last_stage")
    if summary.get("final_ttt_bpb") is not None and launcher_rc == 0:
        return "completed", ""
    if last_stage == "final_ttt:start":
        return "stalled_final_ttt", "stalled in final_ttt after roundtrip"
    if last_stage == "roundtrip:start":
        return "stalled_roundtrip", "stalled in roundtrip after export"
    if last_stage == "export:start":
        return "stalled_export", "stalled in export before roundtrip"
    if launcher_rc == 0:
        return "partial", "launcher exited cleanly before final metric completion"
    if launcher_rc is not None:
        return "failed", "launcher exited non-zero"
    return "incomplete", "run ended without launcher completion marker"


def git_value(workdir: str, args: list[str]) -> str:
    try:
        return subprocess.check_output(["git", "-C", workdir, *args], text=True).strip()
    except Exception:
        return ""


def parse_log(text: str) -> dict[str, object]:
    summary: dict[str, object] = {
        "artifact_bytes": None,
        "payload_bytes": None,
        "raw_torch_bytes": None,
        "payload_ratio": None,
        "roundtrip_exact_loss": None,
        "roundtrip_exact_bpb": None,
        "final_ttt_loss": None,
        "final_ttt_bpb": None,
        "wall_clock_s": None,
        "last_stage": None,
        "launcher_rc": None,
        "launcher_err_line": None,
        "roundtrip_eval_time_ms": None,
        "final_ttt_eval_time_ms": None,
    }

    for line in text.splitlines():
        if match := SERIALIZED_RE.search(line):
            summary["artifact_bytes"] = int(match.group("artifact_bytes"))
            summary["payload_bytes"] = int(match.group("payload_bytes"))
            summary["raw_torch_bytes"] = int(match.group("raw_torch_bytes"))
            summary["payload_ratio"] = float(match.group("payload_ratio"))
        if match := ROUNDTRIP_RE.search(line):
            summary["roundtrip_exact_loss"] = float(match.group("val_loss"))
            summary["roundtrip_exact_bpb"] = float(match.group("val_bpb"))
        if match := FINAL_TTT_RE.search(line):
            summary["final_ttt_loss"] = float(match.group("val_loss"))
            summary["final_ttt_bpb"] = float(match.group("val_bpb"))
        if match := ROUNDTRIP_TIME_RE.search(line):
            summary["roundtrip_eval_time_ms"] = int(match.group("eval_time_ms"))
        if match := FINAL_TTT_TIME_RE.search(line):
            summary["final_ttt_eval_time_ms"] = int(match.group("eval_time_ms"))
        if match := WALL_CLOCK_RE.search(line):
            summary["wall_clock_s"] = int(match.group("wall_clock_s"))
        if match := STAGE_RE.search(line):
            summary["last_stage"] = match.group("stage")
        if match := LAUNCHER_DONE_RE.search(line):
            summary["launcher_rc"] = int(match.group("rc"))
        if match := LAUNCHER_ERR_RE.search(line):
            summary["launcher_rc"] = int(match.group("rc"))
            summary["launcher_err_line"] = int(match.group("line"))

    status, stalled_reason = infer_status(summary)
    summary["status"] = status
    summary["stalled_reason"] = stalled_reason
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--summary", required=True)
    parser.add_argument("--candidate", default="")
    parser.add_argument("--harness", default="")
    parser.add_argument("--run-id", default="")
    parser.add_argument("--wall-clock-s", type=int, default=0)
    parser.add_argument("--workdir", default="")
    args = parser.parse_args()

    log_path = Path(args.log)
    summary_path = Path(args.summary)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    summary = parse_log(text)
    summary["run_id"] = args.run_id or log_path.stem
    summary["candidate"] = args.candidate
    summary["harness"] = args.harness
    summary["log_path"] = str(log_path)
    summary["hostname"] = socket.gethostname()
    if args.workdir:
        summary["workdir"] = args.workdir
        summary["branch"] = git_value(args.workdir, ["rev-parse", "--abbrev-ref", "HEAD"])
        summary["commit_sha"] = git_value(args.workdir, ["rev-parse", "HEAD"])
    if args.wall_clock_s > 0:
        summary["wall_clock_s"] = args.wall_clock_s

    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
