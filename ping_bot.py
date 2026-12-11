"""Monitor one IPv4 host and learn from recorded ping sessions."""

import argparse
import csv
import ipaddress
import json
import math
from pathlib import Path
import random
import re
import shutil
import subprocess
import time
from uuid import uuid4

WINDOW = 5
NETWORKS = tuple(map(ipaddress.ip_network, (
    "127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
)))
FIELDS = (
    "probe", "utc", "source", "target", "success", "rtt_ms", "elapsed_ms",
    "predicted_success",
)
RTT = re.compile(r"time[=<]([0-9.]+)\s*ms")


def target_address(value):
    try:
        address = ipaddress.IPv4Address(value)
    except ipaddress.AddressValueError as error:
        raise argparse.ArgumentTypeError("Use a literal IPv4 address") from error
    if not any(address in network for network in NETWORKS):
        raise argparse.ArgumentTypeError("Use a loopback or RFC 1918 private address")
    return str(address)


def probe_once(executable, target, timeout):
    started = time.perf_counter()
    try:
        result = subprocess.run(
            [executable, "-n", "-c", "1", "-W", str(timeout), target],
            capture_output=True, text=True, timeout=timeout + 1,
            env={"LC_ALL": "C"},
        )
    except subprocess.TimeoutExpired:
        return 0, None, (time.perf_counter() - started) * 1000
    if result.returncode not in (0, 1):
        raise RuntimeError(result.stderr.strip() or f"ping exited with {result.returncode}")

    match = RTT.search(result.stdout)
    return (
        int(result.returncode == 0),
        float(match.group(1)) if match else None,
        (time.perf_counter() - started) * 1000,
    )


def features(history):
    recent = history[-WINDOW:]
    return [sum(recent) / WINDOW, recent[-1]]


def record(args):
    from datetime import datetime, timezone

    executable = None
    if args.command == "probe":
        executable = shutil.which("ping")
        if executable is None:
            raise RuntimeError("Linux iputils ping is required for probe mode")

    model = None
    if args.model:
        from neural_network import BinaryClassifier

        model = BinaryClassifier.load(args.model)

    rng = random.Random(args.seed)
    degraded = False
    history = []
    durations = []
    output_dir = Path("sessions")
    output_dir.mkdir(exist_ok=True)
    session = output_dir / f"{args.command}-{uuid4().hex}.csv"
    print(f"Session {session}", flush=True)

    with session.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        stream.flush()
        for index in range(1, args.count + 1):
            prediction = ""
            if model is not None and len(history) >= WINDOW:
                prediction = float(model.predict_proba([features(history)])[0])

            if executable:
                success, rtt, elapsed = probe_once(executable, args.target, args.timeout)
            else:
                if rng.random() < 0.08:
                    degraded = not degraded
                success = int(rng.random() < (0.30 if degraded else 0.96))
                rtt = rng.uniform(4, 20) if success else None
                elapsed = rtt if rtt is not None else args.timeout * 1000

            history.append(success)
            durations.append(elapsed)
            writer.writerow([
                index, datetime.now(timezone.utc).isoformat(), args.command,
                args.target, success, rtt, elapsed, prediction,
            ])
            stream.flush()
            if index < args.count and args.interval:
                time.sleep(args.interval)

    report = {
        "mode": args.command, "target": args.target, "probes": len(history),
        "successful": sum(history), "success_rate": sum(history) / len(history),
        "mean_probe_elapsed_ms": round(sum(durations) / len(durations), 3),
        "session": str(session),
    }
    print(json.dumps(report, indent=2))


def load_examples(paths):
    rows, outcomes = [], []
    identity = None
    for path in paths:
        with path.open(encoding="utf-8", newline="") as stream:
            records = list(csv.DictReader(stream))
        labels = []
        for index, row in enumerate(records, 1):
            current = row["source"], row["target"]
            if identity is None:
                identity = current
            if current != identity:
                raise ValueError("Use sessions from the same target and data source")
            if int(row["probe"]) != index or row["success"] not in {"0", "1"}:
                raise ValueError(f"Invalid probe telemetry in {path}")
            labels.append(int(row["success"]))
        if len(labels) <= WINDOW:
            raise ValueError(f"Need more than {WINDOW} probes in {path}")
        for index in range(WINDOW, len(labels)):
            rows.append(features(labels[index - WINDOW:index]))
            outcomes.append(labels[index])
    return rows, outcomes, identity


def train_model(args):
    import numpy as np

    from neural_network import BinaryClassifier, train

    paths = [path.resolve() for path in (args.training, args.validation, args.test)]
    if len(set(paths)) != 3 or len({path.read_bytes() for path in paths}) != 3:
        raise ValueError("Use three distinct capture files")
    train_set, validation, test = [load_examples([path]) for path in paths]
    if len({train_set[2], validation[2], test[2]}) != 1:
        raise ValueError("Training, validation and test must use the same source and target")

    started = time.perf_counter()
    metrics = train(*train_set[:2], *validation[:2], args.checkpoint,
                    epochs=args.epochs, hidden=8, learning_rate=0.05, patience=20)
    metrics["train_wall_seconds"] = round(time.perf_counter() - started, 3)
    model = BinaryClassifier.load(args.checkpoint)
    started = time.perf_counter()
    probabilities = model.predict_proba(test[0])
    metrics["test_inference_seconds"] = round(time.perf_counter() - started, 6)
    expected = np.array(test[1])
    constant = float(np.mean(train_set[1]))
    recent = np.array(test[0])[:, 0]
    metrics.update(
        data_source=test[2][0],
        test_examples=len(expected),
        neural_brier=float(np.mean((probabilities - expected) ** 2)),
        constant_brier=float(np.mean((constant - expected) ** 2)),
        recent_success_brier=float(np.mean((recent - expected) ** 2)),
        checkpoint_bytes=args.checkpoint.stat().st_size,
    )
    print(json.dumps(metrics, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in (
        ("probe", "Send bounded Linux ICMP health checks"),
        ("simulate", "Generate labeled probe telemetry without network traffic"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--count", type=int, default=10 if name == "probe" else 300)
        command.add_argument("--interval", type=float, default=1 if name == "probe" else 0)
        command.add_argument("--timeout", type=int, default=1, help="Timeout per probe in seconds")
        command.add_argument("--model", type=Path, help="Optional checkpoint for probability logging")
        command.set_defaults(target="simulation", seed=42)
        if name == "probe":
            command.add_argument("--target", type=target_address, default="127.0.0.1")
        else:
            command.add_argument("--seed", type=int, default=42)
    inbound = commands.add_parser("inbound", help="Passively record local inbound TCP attempts")
    inbound.add_argument("--interface", required=True, help="Local Linux network interface")
    inbound.add_argument("--seconds", type=int, default=120, help="Capture time limit")
    inbound.add_argument(
        "--baseline", type=Path, default=Path(__file__).with_name("inbound_baseline.json"),
        help="Static inbound policy JSON (default: inbound_baseline.json beside the script)",
    )

    training = commands.add_parser("train", help="Fit and evaluate the small neural model")
    for name in ("training", "validation", "test"):
        training.add_argument(name, type=Path)
    training.add_argument("--checkpoint", type=Path, default=Path("ping-model.npz"))
    training.add_argument("--epochs", type=int, default=80)

    args = parser.parse_args()
    try:
        if args.command == "train":
            train_model(args)
        elif args.command == "inbound":
            from inbound import capture

            capture(args)
        else:
            minimum_interval = 1 if args.command == "probe" else 0
            if not 1 <= args.count <= 3600 or not 1 <= args.timeout <= 10:
                parser.error("count must be 1–3600 and timeout must be 1–10 seconds")
            if not math.isfinite(args.interval) or args.interval < minimum_interval:
                parser.error(f"interval must be finite and at least {minimum_interval} seconds")
            record(args)
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        parser.exit(1, f"Error: {error}\n")


if __name__ == "__main__":
    main()
