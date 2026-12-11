# GhostRelay Observer

**A Jumpstart Engineering project.**

GhostRelay Observer is a Linux network-observation MVP. It runs ICMP health checks
against one selected IPv4 host and passively records inbound TCP attempts
against an operator-defined baseline. Session CSVs can be viewed live or
reopened locally.

The outbound probe monitors one explicitly selected IPv4 host per run.
The probe reports whether the host returned an ICMP echo reply. The neural
model estimates the next reply probability from the previous five outcomes.
It uses a small float32 NumPy network and runs on CPU. The probe sends one
echo at a time at a fixed interval. Prediction is telemetry and does not
change the target, schedule, or observed result.

## Local setup

Use Linux and Python 3.10 or newer. The probe requires iputils ping for real
ICMP. Inbound observation requires tcpdump, iproute2, and capture permissions. Run commands from
the extracted directory.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python ping_bot.py probe --count 10
```

The default target is 127.0.0.1. Run it twice. You should get two separate CSV
sessions with ten attempts each. Review each run's measured success rate and
mean wall time per attempt. ICMP replies indicate reachability via ICMP.
Your firewall and host settings determine whether they are available.

Start the viewer with the exact session path printed by the runner. Add
`--live` while that session is running. The plot shows individual reply
outcomes, optional predicted probabilities, and measured round-trip times.

```bash
python views.py sessions/probe-YOUR-ID.csv --live
```

## Train and compare

A healthy loopback run usually supplies only successes, so use synthetic
sessions to test learning on both classes. Generate three sessions with
different seeds. Keep the test session out of training and validation.

```bash
python ping_bot.py simulate --count 600 --seed 10
python ping_bot.py simulate --count 600 --seed 11
python ping_bot.py simulate --count 600 --seed 12
python ping_bot.py train TRAIN.csv VALIDATION.csv TEST.csv --checkpoint ping-model.npz
python ping_bot.py simulate --seed 13 --count 30 --interval 0.5 --model ping-model.npz
```

Replace the three uppercase filenames with the three printed paths, in order.
Open the fourth session in the viewer to see observed outcomes and scores
together. The first five probes build up the history window.

Lower held-out Brier score is better. The trainer reports scores for the
neural model, the training success rate as a constant prediction, and the
recent five-probe success rate. It also reports training time, batched
inference time, and checkpoint size. Keep the dataset and CPU settings fixed
when comparing runs. Use a new checkpoint filename for a new experiment.
Repeating the same command with a higher epoch limit resumes an existing
compatible checkpoint.

Simulated results verify the pipeline. Measure prediction quality separately
with real sessions from the same host and collection mode before relying on
the scores. Keep entire sessions separate when splitting real measurements
and collect cases with both successes and misses. Treat the model as an
estimator of the current conditions, and evaluate again after a network change.

## Maproom rollout

After verifying loopback on the Linux host, select one known private Maproom
address and run a bounded test from the monitoring host.

```bash
python ping_bot.py probe --target 10.10.30.20 --count 10 --interval 2
```

Replace the example address with the actual inventory address. Capture a
baseline before changing the interval or timeout. Compare the measured reply
rate, RTT, elapsed time, and number of attempts across repeated runs.

## Passive inbound sessions

On Linux, install tcpdump and iproute2 and use an account that can capture
on the selected interface. Find your local interface with `ip -br -4 addr`.
This command fingerprints that interface's host and IPv4 addresses, opens
a new session, and begins a two-minute capture.

```bash
mkdir -p sessions
sudo .venv/bin/python ping_bot.py inbound --interface YOUR_INTERFACE --seconds 120
```

Run the viewer command it prints in a second terminal without sudo. If you
are using a virtual environment, activate it in that terminal too.

Each session contains `fingerprint.json`, `baseline.json`, and `attempts.csv`. The CSV stores
timestamps, destination TCP ports, and session-specific hashed source
identifiers. The capture filters incoming IPv4 TCP SYNs addressed to that
interface. A retransmitted SYN counts as another attempt. The viewer shows
attempts and distinct sources per minute and total attempts by destination
port. Zero observed attempts is a valid outcome. The capture has a 10,000
packet limit in addition to its time limit. It writes metadata and leaves
system network configuration alone.

### Static inbound baseline

`inbound_baseline.json` starts with an empty `expected_inbound` list. Every
observed inbound IPv4 TCP SYN is classified as unexpected under this policy.
Edit the file explicitly when you decide to expect a service and its source
network. For example, to expect SSH on TCP 22 from one known workstation:

```json
{
  "schema_version": 1,
  "expected_inbound": [
    {"name": "Management SSH", "tcp_port": 22, "source_cidr": "10.0.0.50/32"}
  ]
}
```

For a local policy, copy the default to `inbound_baseline.local.json`, edit
the copy, and run inbound mode with `--baseline inbound_baseline.local.json`.
Replace the example source address with the actual workstation address.
The bot copies the policy into each session and records its hash with the
fingerprint. Policy changes apply to new sessions. Use `--baseline` to select
a different policy file. The viewer charts unexpected attempts alongside
total attempts. A classification applies to an observed TCP SYN and does
not say whether a connection was accepted. Capture is passive; the policy
controls report classification, not firewall behavior.

Keep this inbound dataset separate from outbound ping telemetry. If you add a
model later, evaluate its scores against the operator-defined policy and keep
policy changes explicit.

## Verification and scope

Local smoke tests recorded 10 of 10 ICMP replies in each of two loopback
sessions. A LAN test delivered the HTTP page from a temporary server. The
inbound capture logged TCP attempts on the service port as unexpected under
the empty baseline. SYN records count observed attempts, including possible
retransmissions.

The neural predictor has been evaluated on simulated ping outcomes. Inbound
classification uses the static policy documented above.

## License

[MIT](LICENSE).
