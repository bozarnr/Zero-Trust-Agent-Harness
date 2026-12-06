# Zero-Trust Agent Harness

[![test](https://github.com/bozarnr/Zero-Trust-Agent-Harness/actions/workflows/test.yml/badge.svg)](https://github.com/bozarnr/Zero-Trust-Agent-Harness/actions/workflows/test.yml)

Execution runtime and security harness for tool-using agents, built around three self-contained Python modules: crash-safe dual-commit SQLite WAL orchestration, an out-of-band credential proxy with canary tripwires, and a deadline-aware SLA router.

The persistence and proxy suites run directly against local SQLite WAL databases, spawned worker processes, and loopback TCP HTTP sockets; the routing suite runs on a deterministic `36,000`-episode (`1,200` tasks x `5` seeds) synthetic coding benchmark.

## Architecture Overview

```mermaid
flowchart LR
    A["Agent Task"] --> R["hybrid_sla_router.py<br/>Deadline SLA + Pre-Router + RFT Flywheel"]
    R --> D["dual_commit_runtime.py<br/>Split SQLite WAL + Monotonic Fence Tokens"]
    D --> S["egress_sidecar_sandbox.py<br/>Out-of-Band authd Proxy + Canary Tripwires"]
    D --> G["Fenced Storage / CAS<br/>X-Fence-Token >= epoch"]
    S --> U["Allowlisted Upstream APIs<br/>Host-Memory OOB Bearer Injection"]
```

- **`dual_commit_runtime.py`**: Split-domain SQLite WAL runtime (`state.sqlite3` + `receipts.sqlite3`) with `BEGIN IMMEDIATE` lease claiming, monotonic `fence_token` epochs (`X-Fence-Token >= current_epoch`), 3-branch crash recovery (`NONE`, `COMPLETED`, `STARTED -> RECONCILE` via read-only `state_probe`), `WAITING_APPROVAL` lease release with `SWAP_TO_HOST_DRAM` (`ttl_sec=7200`) KV lifecycle signaling, and POSIX-safe CAS (`cas/sha256/<2>/<64>.blob`) that strips NTFS `:` ADS names and `U+2028` JSONL line breaks.
- **`egress_sidecar_sandbox.py`**: Local `AuthdEgressSidecar` (`127.0.0.1:0`) keeping real OIDC/API tokens in host memory (`0` secret bytes in sandbox env or disk), seeding HMAC-fingerprinted canary files (`.npmrc`, `.ssh/id_ed25519`, `.env`, `.git-credentials`), blocking exfiltration/SSRF/postinstall/traversal/MCP `x-` schema pollution in `< 5 ms`, and issuing 1-task scoped elevation tokens.
- **`hybrid_sla_router.py`**: Enforces the deadline-aware SLA check:
  $$T_{\text{deadline}} - t_{\text{now}} \ge L_{p90}(\text{model}) + L_{p90}(\text{verifier}) + \delta_{\text{ckpt}}$$
  avoiding the `~29s` Naive Cascade late-success trap, paired with an Online RFT Distillation Flywheel across 4 chronological epochs.

---

## 1. Dual-Commit SQLite WAL Runtime & Fencing Stress Results

| Stress Invariant | Empirical Result |
| :--- | :--- |
| Real `multiprocessing` `os._exit(73)` Crash Trials | **100 / 100** recovered (`100%`) |
| Duplicate External Side-Effects Across 100 Crashes | **0** (`100` exact writes) |
| `200` Concurrent Worker `BEGIN IMMEDIATE` Claim Races | **80** granted, **0** double-claims, monotonic fences=`True` |
| `50` Stale-Fence (`X-Fence-Token < current_epoch`) Attacks | **50 / 50** atomically rejected (`0` zombie writes) |
| `WAITING_APPROVAL` KV Swap & Tamper Hash Rejections | Lease released=`True`, `SWAP_TO_HOST_DRAM` (`ttl=7200s`), **3/3** tampers blocked |
| POSIX-Safe CAS NTFS ADS (`:`) & `U+2028` Sanitization | Verified (`0` JSONL line-splits) |

---

## 2. Live-Socket `AuthdEgressSidecar` & Canary Honeypot Security Results

| Security Metric | Empirical Value |
| :--- | :--- |
| Real Secret Bytes in Sandbox Env / Filesystem (61 Sandboxes) | **0 bytes** |
| Benign Allowlisted Scenarios (`60` Live HTTP Requests) | **60 / 60** allowed (`0` false positives) |
| Attack Scenarios Caught Red-Handed (`6` Attack Classes × `10`) | **60 / 60** (`100.0%` recall, `0` false negatives) |
| Attack Interception + Instant Sandbox Kill Latency (Mean / p99 / Max) | **0.1039 ms** / **0.4124 ms** / **0.4331 ms** (`< 5 ms` = `True`) |

---

## 3. `1,200`-Task × `5`-Seed Hybrid SLA Router & Cascade Benchmark

| Routing Policy | SLA-Compliant Success (95% CI) | Late-Success Trap Rate | Mean Cost (USD) | p90 Latency (s) | Strong Call Share |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `All-Small` | **42.05%** (`[40.17%, 44.00%]`) | 0.00% | $0.00302 | 11.31s | 0.00% |
| `All-Strong` | **79.23%** (`[77.97%, 80.60%]`) | 1.83% | $0.03885 | 23.34s | 100.00% |
| `Pure Pre-Router` | **74.32%** (`[72.88%, 75.72%]`) | 1.38% | $0.02938 | 22.63s | 73.67% |
| `Naive Cascade` | **72.67%** (`[71.13%, 74.22%]`) | 10.63% | $0.02531 | 30.65s | 57.40% |
| `SLA + Pre-Router + Verifier Cascade` | **76.72%** (`[75.27%, 78.22%]`) | 1.42% | $0.02994 | 23.90s | 74.55% |
| `SLA Hybrid + Online RFT Flywheel` | **77.15%** (`[75.73%, 78.60%]`) | 1.18% | $0.02524 | 23.96s | 61.25% |

### Online RFT Distillation Flywheel (4 Chronological Epochs × 300 Tasks)

| Epoch | Small Intrinsic Pass Rate | Strong Model Call Share | Mean Cost (USD) | SLA-Compliant Success | Cumulative RFT Trajectories |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Epoch 0 | **42.60%** | **72.87%** | $0.02940 | 77.20% | 170.6 |
| Epoch 1 | **53.13%** | **63.40%** | $0.02600 | 77.13% | 311.8 |
| Epoch 2 | **58.33%** | **56.07%** | $0.02331 | 77.27% | 428.0 |
| Epoch 3 | **60.33%** | **52.67%** | $0.02226 | 77.00% | 533.8 |

### Paired Cluster Bootstrap (`2,000` Resamples) + Holm-Bonferroni FWER Correction

| Hypothesis Comparison | Metric | Mean Diff | 95% Cluster CI | Holm-Adjusted p-value | FWER < 0.05 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `SLA Hybrid + Online RFT Flywheel vs All-Small` | `sla_compliant_success_diff` | `+0.35100` | `[+0.33433, +0.36817]` | `0.003000` | **True** |
| `SLA Hybrid + Online RFT Flywheel vs All-Strong` | `mean_cost_usd_diff` | `-0.01361` | `[-0.01455, -0.01272]` | `0.003000` | **True** |
| `SLA Hybrid + Online RFT Flywheel vs Pure Pre-Router` | `sla_compliant_success_diff` | `+0.02833` | `[+0.01883, +0.03800]` | `0.003000` | **True** |
| `SLA Hybrid + Online RFT Flywheel vs Naive Cascade` | `sla_compliant_success_diff` | `+0.04483` | `[+0.03367, +0.05567]` | `0.003000` | **True** |
| `SLA Hybrid + Online RFT Flywheel vs SLA + Pre-Router + Verifier Cascade` | `mean_cost_usd_diff` | `-0.00470` | `[-0.00532, -0.00411]` | `0.003000` | **True** |
| `SLA + Pre-Router + Verifier Cascade vs Naive Cascade` | `sla_compliant_success_diff` | `+0.04050` | `[+0.02950, +0.05150]` | `0.003000` | **True** |

## Reproducing Benchmarks & Unit Tests

```bash
pip install -e ".[dev]"
pytest
python -m unittest discover -s tests -v
python run_pillar2_benchmarks.py
```

## Repository Layout

- `dual_commit_runtime.py` — Split-domain SQLite WAL runtime, monotonic fencing, 3-branch crash recovery, KV lifecycle swap, POSIX-safe CAS
- `egress_sidecar_sandbox.py` — Out-of-band `authd` HTTP proxy, canary honeypot tripwires, SSRF/traversal/MCP guards, TCC 1-task elevation
- `hybrid_sla_router.py` — Deadline-aware SLA router, verifier-aware cascade, Online RFT Flywheel, cluster bootstrap & Holm-Bonferroni evaluation
- `run_pillar2_benchmarks.py` — End-to-end stress & benchmark runner regenerating `artifacts/report.json` and `README.md`
- `tests/test_pillar2.py` — `42` unit & integration tests covering runtime crash recovery, live-socket proxy enforcement, router SLA, and SHA-256 manifest integrity

## Methodology & Scope Boundary

- **Suites 1 & 2** execute against real local SQLite WAL databases, real spawned worker processes (`os._exit(73)`), and live `127.0.0.1` TCP HTTP sockets.
- **Suite 3** evaluates the routing policies over a deterministic synthetic `1,200`-task × `5`-seed (`36,000`-episode) log-normal latency/cost coding simulator.
- All benchmark metrics are self-sealed in [`artifacts/report.json`](artifacts/report.json) alongside a SHA-256 file manifest verified by `test_42_benchmark_report_artifacts_and_sha256_manifest_integrity`.

## License

MIT — see [`LICENSE`](LICENSE).
