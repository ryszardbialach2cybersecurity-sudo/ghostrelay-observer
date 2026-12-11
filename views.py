"""View recorded probe outcomes, response times and model scores."""

import argparse
import csv
from collections import Counter
from pathlib import Path


def read_points(path):
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    if text and not text.endswith("\n"):
        lines = lines[:-1]
    return list(csv.DictReader(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--live", action="store_true", help="Refresh every half second")
    args = parser.parse_args()
    if not args.session.is_file():
        parser.error(f"Session file not found: {args.session}")

    import matplotlib.pyplot as plt

    if (args.session.parent / "fingerprint.json").is_file():
        show_inbound(args.session, args.live, plt)
        return

    figure, (outcomes, timings) = plt.subplots(2, 1, sharex=True, layout="constrained")
    actual, = outcomes.plot([], [], ".", label="Observed reply")
    prediction, = outcomes.plot([], [], label="Predicted success")
    rtt, = timings.plot([], [], ".", label="RTT")
    outcomes.set(ylabel="Reply / probability", ylim=(-0.05, 1.05))
    timings.set(xlabel="Probe", ylabel="Round-trip time (ms)")
    for axes in (outcomes, timings):
        axes.legend()
        axes.grid(alpha=0.3)

    def refresh():
        records = read_points(args.session)
        probes = [int(row["probe"]) for row in records]
        actual.set_data(probes, [int(row["success"]) for row in records])
        prediction.set_data(probes, [float(row["predicted_success"] or "nan") for row in records])
        rtt.set_data(probes, [float(row["rtt_ms"] or "nan") for row in records])
        if records:
            last = records[-1]
            successes = sum(int(row["success"]) for row in records)
            figure.suptitle(f'{last["source"]} · {last["target"]} · {successes}/{len(records)} replies')
        else:
            figure.suptitle("Waiting for probe data")
        for axes in (outcomes, timings):
            axes.relim()
        outcomes.autoscale_view(scaley=False)
        timings.autoscale_view()
        figure.canvas.draw_idle()

    show_plot(plt, figure, refresh, args.live)


def show_plot(plt, figure, refresh, live):
    refresh()
    if live:
        timer = figure.canvas.new_timer(interval=500)
        timer.add_callback(refresh)
        timer.start()
    plt.show()


def show_inbound(path, live, plt):
    figure, (activity, ports) = plt.subplots(2, 1, layout="constrained")
    attempts, = activity.plot([], [], marker="o", label="SYN attempts")
    has_baseline = (path.parent / "baseline.json").is_file()
    if has_baseline:
        unexpected_line, = activity.plot([], [], linestyle="--", label="Unexpected attempts")
    sources, = activity.plot([], [], marker=".", label="Distinct sources")
    port_counts, = ports.plot([], [], linestyle="none", marker="o")
    activity.set(xlabel="Minute since session start", ylabel="Count")
    ports.set(xlabel="Destination port", ylabel="SYN attempts")
    activity.legend()
    for axes in (activity, ports):
        axes.grid(alpha=0.3)

    def refresh():
        records = read_points(path)
        per_minute = Counter()
        unexpected = Counter()
        source_ids = {}
        by_port = Counter()
        for row in records:
            minute = int(float(row["elapsed_seconds"]) // 60)
            per_minute[minute] += 1
            if row.get("status") == "unexpected":
                unexpected[minute] += 1
            source_ids.setdefault(minute, set()).add(row["source_id"])
            by_port[int(row["destination_port"])] += 1

        minutes = range(max(per_minute, default=0) + 1)
        attempts.set_data(minutes, [per_minute[minute] for minute in minutes])
        if has_baseline:
            unexpected_line.set_data(minutes, [unexpected[minute] for minute in minutes])
        sources.set_data(minutes, [len(source_ids.get(minute, ())) for minute in minutes])
        port_counts.set_data(list(by_port), list(by_port.values()))
        for axes in (activity, ports):
            axes.relim()
            axes.autoscale_view()
        title = f"Inbound session · {len(records)} recorded attempts"
        if has_baseline:
            title += f" · {sum(unexpected.values())} unexpected"
        figure.suptitle(title)
        figure.canvas.draw_idle()

    show_plot(plt, figure, refresh, live)


if __name__ == "__main__":
    main()
