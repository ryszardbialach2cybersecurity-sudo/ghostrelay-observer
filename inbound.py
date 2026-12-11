"""Passively record IPv4 TCP connection attempts to a local interface."""

import csv
import hashlib
import ipaddress
import json
import platform
import re
import secrets
import shutil
import socket
import subprocess
import time
from pathlib import Path
from uuid import uuid4


PACKET = re.compile(
    r"^(?P<timestamp>\d+\.\d+) IP "
    r"(?P<source>[\d.]+)\.\d+ > "
    r"(?P<destination>[\d.]+)\.(?P<port>\d+):"
)


def fingerprint(interface):
    result = subprocess.run(
        ["ip", "-j", "-4", "address", "show", "dev", interface],
        capture_output=True, text=True, check=False,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or "Could not inspect interface")
    devices = json.loads(result.stdout)
    addresses = sorted({
        str(ipaddress.IPv4Address(address["local"]))
        for device in devices for address in device["addr_info"]
        if address["family"] == "inet"
    })
    if not addresses:
        raise ValueError(f"No IPv4 addresses on {interface}")

    return {
        "hostname": socket.gethostname(),
        "os": platform.system(),
        "architecture": platform.machine(),
        "interface": interface,
        "ipv4_addresses": addresses,
    }


def load_baseline(path):
    baseline = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(baseline, dict) or baseline.get("schema_version") != 1:
        raise ValueError("Inbound baseline must use schema_version 1")
    entries = baseline.get("expected_inbound")
    if not isinstance(entries, list):
        raise ValueError("expected_inbound must be a list")
    rules = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Each inbound rule must be a JSON object")
        name, port, source = (entry.get(key) for key in ("name", "tcp_port", "source_cidr"))
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Each inbound rule needs a nonempty name")
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Each inbound rule needs a tcp_port between 1 and 65535")
        if not isinstance(source, str) or "/" not in source:
            raise ValueError("Each inbound rule needs an IPv4 source_cidr")
        rules.append((name, port, ipaddress.IPv4Network(source)))
    return baseline, rules


def expected_service(source, port, rules):
    address = ipaddress.IPv4Address(source)
    for name, expected_port, network in rules:
        if port == expected_port and address in network:
            return name
    return ""


def capture(args):
    if not 1 <= args.seconds <= 3600:
        raise ValueError("--seconds must be between 1 and 3600")
    baseline, rules = load_baseline(args.baseline)
    tcpdump = shutil.which("tcpdump")
    if tcpdump is None:
        raise RuntimeError("tcpdump is required for inbound mode")
    profile = fingerprint(args.interface)
    destinations = " or ".join(f"dst host {address}" for address in profile["ipv4_addresses"])
    packet_filter = f"ip and ({destinations}) and tcp[tcpflags] & (tcp-syn|tcp-ack) == tcp-syn"

    session = Path("sessions") / f"inbound-{uuid4().hex}"
    session.mkdir(parents=True)
    policy_json = json.dumps(baseline, sort_keys=True, separators=(",", ":"))
    profile["baseline_sha256"] = hashlib.sha256(policy_json.encode("utf-8")).hexdigest()
    (session / "baseline.json").write_text(json.dumps(baseline, indent=2) + "\n", encoding="utf-8")
    profile["started_unix"] = time.time()
    profile["duration_limit_seconds"] = args.seconds
    profile["attempt_limit"] = 10000
    (session / "fingerprint.json").write_text(json.dumps(profile, indent=2) + "\n")
    destination = session / "attempts.csv"
    salt = secrets.token_bytes(16)
    command = [
        "timeout", "--signal=INT", "--kill-after=2", str(args.seconds), tcpdump, "-p",
        "-nn", "-tt", "-l", "-q", "-Q", "in", "-i", args.interface,
        "-c", str(profile["attempt_limit"]), packet_filter,
    ]

    with destination.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "timestamp", "elapsed_seconds", "source_id", "destination_port", "status",
            "expected_service",
        ])
        stream.flush()
        print(f"Viewer: python3 views.py {destination} --live", flush=True)
        count = 0
        unexpected = 0
        with subprocess.Popen(command, stdout=subprocess.PIPE, text=True) as process:
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    match = PACKET.match(line)
                    if match is None or match["destination"] not in profile["ipv4_addresses"]:
                        continue
                    timestamp = float(match["timestamp"])
                    source_id = hashlib.blake2s(
                        match["source"].encode("ascii"), key=salt, digest_size=8
                    ).hexdigest()
                    elapsed = max(0, timestamp - profile["started_unix"])
                    port = int(match["port"])
                    service = expected_service(match["source"], port, rules)
                    status = "expected" if service else "unexpected"
                    writer.writerow([
                        match["timestamp"], f"{elapsed:.6f}", source_id, port, status, service
                    ])
                    unexpected += int(not service)
                    stream.flush()
                    count += 1
            except KeyboardInterrupt:
                process.terminate()
            if process.wait() not in (0, 124, 130, -2, -15):
                raise RuntimeError(f"Capture failed with status {process.returncode}; see tcpdump output")
    print(f"Recorded {count} inbound TCP SYNs ({unexpected} unexpected) in {destination}")
