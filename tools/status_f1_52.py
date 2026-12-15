"""无 GPU 依赖的 F1 5.2 高腾空直跑远端队列进度查询脚本。"""

from __future__ import annotations

import json
import re
import statistics
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "runs52"
TZ = timezone(timedelta(hours=8))


def stamp(seconds: float) -> str:
  return datetime.fromtimestamp(seconds, TZ).strftime("%m-%d %H:%M:%S")


def progress(log: str | Path) -> list[tuple[int, float]]:
  with Path(log).open(encoding="utf-8", errors="replace") as f:
    return [
      (int(m[1]), float(m[2]))
      for line in f
      if (m := re.match(r"\[(?:4\.[56]|5\.[012])\] progress (\d+) ([\d.]+)", line))
    ]


def main() -> None:
  status_path = ROOT / "status.json"
  if not status_path.exists():
    print("runs52/status.json 不存在，尚未启动 5.2 队列")
    return
  state = json.loads(status_path.read_text(encoding="utf-8"))
  planned = state.get("planned") or []
  print("Beijing time", state["time"], state["state"], state.get("error", ""))
  done = {}
  for tag in planned:
    marker = ROOT / f"{tag}.done.json"
    if marker.exists():
      done[tag] = json.loads(marker.read_text(encoding="utf-8"))
      print(tag, "saved", done[tag]["time"], done[tag]["directory"])
  if state["state"] == "complete" and planned and len(done) == len(planned):
    print(f"ALL {len(planned)} CHECKPOINTS VERIFIED")
    return
  if state["state"] != "running":
    return
  tag = state["group"]
  rows = progress(state["log"])
  print(tag, "last progress", rows[-1][0] if rows else 0, "/", state["steps"], "PID", state["pid"], state["log"])
  warm = [(s, t) for s, t in rows if s >= 2800]
  if len(warm) < 3:
    print("Waiting for at least 3 post-warmup samples (step >= 2800)")
    return
  s, t = warm[-1]
  a, b = warm[-51] if len(warm) > 50 else warm[0]
  rate = (s - a) / (t - b)
  start = datetime.fromisoformat(state["time"]).timestamp()
  spans = [p[1] - q[1] for q, p in zip(warm, warm[1:])]
  print("rate %.2f rounds/s, median %.2fs per 200" % (rate, statistics.median(spans)))
  end = t + (state["steps"] - s) / rate + 15
  rest = planned[planned.index(tag) :] if tag in planned else [tag]
  for item in rest:
    print(item, "estimated", stamp(end))
    end += warm[0][1] - start + (state["steps"] - warm[0][0]) / rate + 15
  print("Estimates only. Wait for complete before shutdown.")


if __name__ == "__main__":
  main()
