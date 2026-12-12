"""Summarize JSON Lines reports using one vote per clip/subset."""

import json
import sys
from pathlib import Path
from statistics import mean


def summarize(files):
    rows = [
        json.loads(line) for file in files for line in Path(file).read_text().splitlines() if line
    ]

    def pct(x):
        return f"{100 * x:.1f}%"

    print("| 声部数 | 样本 | 轨数相符 | 音高集合 F1 | 固定分轨 F1 | 逐帧音数相符 | SI-SDR 增益 |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for n in range(1, 5):
        group = [r for r in rows if len(r["channels"]) == n]
        if not group:
            continue
        matches = sum(r["emitted"] == n for r in group)
        metrics = [
            pct(mean(r[key] for r in group)) for key in ["set_f1", "line_f1", "count_accuracy"]
        ]
        imp = [r["si_sdri_db"] for r in group if "si_sdri_db" in r]
        gain = f"{mean(imp):+.2f} dB" if imp else "—"
        print("| " + " | ".join([str(n), str(len(group)), str(matches), *metrics, gain]) + " |")
    print("Total", len(rows), "matches", sum(r["emitted"] == len(r["channels"]) for r in rows))
    print("Macro F1", *[round(mean(r[key] for r in rows), 4) for key in ("set_f1", "line_f1")])
    print(
        "Mismatches",
        [
            (r["song"], r["channels"], r["emitted"])
            for r in rows
            if r["emitted"] != len(r["channels"])
        ],
    )


if __name__ == "__main__":
    summarize(sys.argv[1:])
