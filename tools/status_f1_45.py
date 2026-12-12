"""Read the remote F1 4.5 queue without importing the simulation or using GPU."""
from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import re
import statistics

ROOT = Path(__file__).resolve().parents[1] / "runs45"
TZ = timezone(timedelta(hours=8))
GROUPS = ("W0", "WS", "WL", "WSL")


def stamp(seconds):
  return datetime.fromtimestamp(seconds, TZ).strftime("%m-%d %H:%M:%S")


def progress(log):
  with Path(log).open(errors="replace") as f:
    return [(int(m[1]), float(m[2])) for line in f
            if (m := re.match(r"\[4.5\] progress (\d+) ([\d.]+)", line))]


def main():
  state = json.loads((ROOT / "status.json").read_text())
  print("Beijing time", state["time"], state["state"], state.get("error", ""))
  done = {}
  for name in GROUPS:
    marker = ROOT / (name + ".done.json")
    if marker.exists():
      done[name] = json.loads(marker.read_text())
      print(name, "saved", done[name]["time"], done[name]["directory"])
  if state["state"] == "complete" and len(done) == len(GROUPS):
    print("ALL FOUR CHECKPOINTS VERIFIED")
    return
  if state["state"] != "running":
    return
  name = state["group"]
  rows = progress(state["log"])
  print(name, "last progress", rows[-1][0] if rows else 0, "/", state["steps"],
        "PID", state["pid"], state["log"])
  if name not in GROUPS:
    return
  warm = [(s, t) for s, t in rows if s >= 1400]
  if len(warm) < 3:
    print("Waiting for at least 3 post-warmup samples")
    return
  s, t = warm[-1]
  a, b = warm[-51] if len(warm) > 50 else warm[0]
  rate = (s - a) / (t - b)
  start = datetime.fromisoformat(state["time"]).timestamp()
  spans = [p[1] - q[1] for q, p in zip(warm, warm[1:])]
  print("rate %.2f rounds/s, median %.2fs per 200" % (rate, statistics.median(spans)))
  end = t + (state["steps"] - s) / rate + 15
  for group in GROUPS[GROUPS.index(name):]:
    print(group, "estimated", stamp(end))
    end += warm[0][1] - start + (state["steps"] - warm[0][0]) / rate + 15
  print("Estimates only. Wait for complete before shutdown.")


if __name__ == "__main__":
  main()
