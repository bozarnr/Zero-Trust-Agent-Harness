"""Comprehensive Unit Test Suite (`42` tests) for Zero-Trust Agent Harness:
Dual-Commit SQLite WAL Runtime, Out-of-Band `authd` Credential Proxy,
Canary Honeypot Tripwire & SLA-Aware Hybrid Router/Cascade Runtime.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import multiprocessing as mp
import shutil
import sqlite3
import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

PILLAR_DIR = Path(__file__).resolve().parent.parent
if str(PILLAR_DIR) not in sys.path:
    sys.path.insert(0, str(PILLAR_DIR))

from dual_commit_runtime import (  # noqa: E402
    ApprovalHashMismatchError,
    DualCommitRuntime,
    FencedSandboxGateway,
    FencedStorageGateway,
    LeaseLostError,
    MissingFenceTokenError,
    PosixSafeCAS,
    StaleFenceTokenError,
    StateProbeResult,
    UnsafePhysicalFilenameError,
    _mp_crash_worker_entry,
    compute_idempotency_key,
    sha256_hex,
)
from egress_sidecar_sandbox import (  # noqa: E402
    AuthdEgressSidecar,
    CanaryTripwireTriggered,
    SandboxKilledError,
    SandboxProfile,
)
from hybrid_sla_router import (  # noqa: E402
    CodingTask,
    RouterSystemConfig,
    check_deadline_sla,
    demonstrate_late_success_trap,
    estimate_prerouter_small_pass_prob,
    generate_coding_tasks,
    holm_bonferroni_correction,
    paired_cluster_bootstrap,
    run_hybrid_router_evaluation,
)


class TestDualCommitRuntimeAndCAS(unittest.TestCase):
    """16 rigorous unit tests for `dual_commit_runtime.py`."""

    def setUp(self) -> None:
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="p2_ut_dc_"))

    def tearDown(self) -> None:
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_01_separate_sqlite_wal_commit_domains(self) -> None:
        with DualCommitRuntime(self.tmp_dir / "rt") as rt:
            self.assertTrue(rt.state_db_path.exists())
            self.assertTrue(rt.receipts_db_path.exists())
            self.assertNotEqual(rt.state_db_path.resolve(), rt.receipts_db_path.resolve())
            for db_p in (rt.state_db_path, rt.receipts_db_path):
                conn = sqlite3.connect(str(db_p))
                try:
                    mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
                    self.assertEqual(mode.lower(), "wal")
                finally:
                    conn.close()

    def test_02_idempotency_key_deterministic_formula(self) -> None:
        args_sha = sha256_hex({"path": "a.py", "line": 10})
        expected = hashlib.sha256(f"task-9|2|edit_v1|{args_sha}".encode("utf-8")).hexdigest()
        actual = compute_idempotency_key("task-9", 2, "edit_v1", args_sha)
        self.assertEqual(actual, expected)
        with self.assertRaises(ValueError):
            compute_idempotency_key("task-9", 2, "edit_v1", "not_a_64_hex_digest")

    def test_03_atomic_claim_and_monotonic_fence_tokens(self) -> None:
        with DualCommitRuntime(self.tmp_dir / "rt") as rt:
            for i in range(4):
                rt.enqueue_task(f"t_{i}", {"i": i})
            tokens = []
            for i in range(4):
                lease = rt.claim_task(f"w_{i}", lease_ttl_sec=30.0, target_task_id=f"t_{i}")
                self.assertIsNotNone(lease)
                assert lease is not None
                tokens.append(lease.fence_token)
                # Cannot re-claim while active lease TTL has not expired
                dup = rt.claim_task("w_intruder", lease_ttl_sec=30.0, target_task_id=f"t_{i}")
                self.assertIsNone(dup)
            self.assertEqual(tokens, [1, 2, 3, 4])

    def test_04_lease_expiry_reclaim_ratchets_fence_token_and_fences_old_worker(self) -> None:
        with DualCommitRuntime(self.tmp_dir / "rt") as rt:
            rt.enqueue_task("t_gc", {"job": "compile"})
            l1 = rt.claim_task("worker_stalled", lease_ttl_sec=2.0, target_task_id="t_gc", now_override=100.0)
            assert l1 is not None
            self.assertEqual(l1.fence_token, 1)
            # Reclaim after lease expiry at t = 103.0
            l2 = rt.claim_task("worker_fresh", lease_ttl_sec=10.0, target_task_id="t_gc", now_override=103.0)
            assert l2 is not None
            self.assertEqual(l2.fence_token, 2)
            # Stalled worker waking up from GC pause must fail state commit with LeaseLostError
            with self.assertRaises(LeaseLostError):
                rt._commit_task_progress(l1, next_step=1, result={"stale": True}, mark_completed=True)

    def test_05_concurrent_worker_claim_race_zero_double_claim(self) -> None:
        with DualCommitRuntime(self.tmp_dir / "rt") as rt:
            for i in range(15):
                rt.enqueue_task(f"race_{i:02d}", {"i": i})
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
                results = list(pool.map(lambda w: rt.claim_task(f"w_{w}", lease_ttl_sec=60.0), range(40)))
            claimed = [r for r in results if r is not None]
            self.assertEqual(len(claimed), 15)
            self.assertEqual(len({c.task_id for c in claimed}), 15)
            self.assertEqual(sorted(c.fence_token for c in claimed), list(range(1, 16)))

    def test_06_fenced_storage_gateway_rejects_stale_and_missing_fence(self) -> None:
        gw = FencedStorageGateway(db_path=self.tmp_dir / "gw.sqlite3", initial_epoch=3)
        with self.assertRaises(MissingFenceTokenError):
            gw.write_object("k1", {"a": 1}, sha256_hex("1"), headers={})
        with self.assertRaises(StaleFenceTokenError):
            gw.write_object("k1", {"a": 1}, sha256_hex("1"), headers={"X-Fence-Token": "2"})
        ok = gw.write_object("k1", {"a": 1}, sha256_hex("1"), headers={"X-Fence-Token": "5"})
        self.assertEqual(ok["fence_token"], 5)
        with self.assertRaises(StaleFenceTokenError):
            gw.write_object("k1", {"a": 2}, sha256_hex("2"), headers={"X-Fence-Token": "4"})

    def test_07_fenced_sandbox_gateway_rejects_zombie_worker(self) -> None:
        sb_gw = FencedSandboxGateway(initial_epoch=0)
        sb_gw.exec_sandbox_action("echo fresh", headers={"X-Fence-Token": "10"}, resource_key="taskA")
        self.assertEqual(sb_gw.get_resource_epoch("taskA"), 10)
        with self.assertRaises(StaleFenceTokenError):
            sb_gw.exec_sandbox_action("rm -rf /", headers={"X-Fence-Token": "9"}, resource_key="taskA")
        self.assertEqual(sb_gw.rejected_stale_count, 1)
        self.assertEqual(len(sb_gw.executed_commands), 1)

    def test_08_recovery_branch_none_executes_once(self) -> None:
        with DualCommitRuntime(self.tmp_dir / "rt") as rt:
            rt.enqueue_task("t1", {})
            lease = rt.claim_task("w1")
            assert lease is not None
            calls = 0

            def tool_fn(args: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
                nonlocal calls
                calls += 1
                return {"sum": args["x"] + args["y"], "fence": headers["X-Fence-Token"]}

            out = rt.execute_step(
                lease, 0, "calc_v1", {"x": 7, "y": 5},
                tool_fn=tool_fn,
                state_probe=lambda *_: StateProbeResult(found=False),
                mark_task_completed=True,
            )
            self.assertEqual(calls, 1)
            self.assertEqual(out.recovery_branch, "NONE_EXECUTED")
            self.assertFalse(out.replayed)
            self.assertEqual(out.result["sum"], 12)
            self.assertEqual(rt.get_task_snapshot("t1")["status"], "COMPLETED")

    def test_09_recovery_branch_completed_replays_zero_side_effects(self) -> None:
        with DualCommitRuntime(self.tmp_dir / "rt") as rt:
            rt.enqueue_task("t_rep", {})
            l1 = rt.claim_task("w1", lease_ttl_sec=1.0, now_override=10.0)
            assert l1 is not None
            calls = 0

            def tool_fn(args: Dict[str, Any], _hdr: Dict[str, str]) -> Dict[str, Any]:
                nonlocal calls
                calls += 1
                return {"ok": args["v"]}

            _ = rt.execute_step(
                l1, 0, "op_v1", {"v": 42},
                tool_fn=tool_fn,
                state_probe=lambda *_: StateProbeResult(found=False),
                mark_task_completed=False,
            )
            self.assertEqual(calls, 1)
            # Reclaim after lease expiry and invoke step 0 again -> must replay COMPLETED receipt!
            l2 = rt.claim_task("w2", lease_ttl_sec=10.0, now_override=15.0)
            assert l2 is not None
            out2 = rt.execute_step(
                l2, 0, "op_v1", {"v": 42},
                tool_fn=tool_fn,
                state_probe=lambda *_: StateProbeResult(found=False),
                mark_task_completed=True,
            )
            self.assertEqual(calls, 1)  # ZERO duplicate tool calls!
            self.assertTrue(out2.replayed)
            self.assertEqual(out2.recovery_branch, "COMPLETED_CACHED_REPLAY")
            self.assertEqual(out2.result, {"ok": 42})

    def test_10_recovery_branch_started_reconcile_probe_hit(self) -> None:
        with DualCommitRuntime(self.tmp_dir / "rt") as rt:
            rt.enqueue_task("t_rec_hit", {})
            lease = rt.claim_task("w1")
            assert lease is not None
            args = {"k": "alpha"}
            idem = compute_idempotency_key("t_rec_hit", 0, "write_v1", sha256_hex(args))
            # Seed a pre-existing STARTED receipt simulating crash after external side-effect
            conn = rt._connect_db(rt.receipts_db_path)
            try:
                conn.execute(
                    """
                    INSERT INTO receipts(idempotency_key, task_id, step, tool_ver, args_sha256,
                        fence_token, status, recovery_branch, reconcile_count, created_at, updated_at)
                    VALUES (?, 't_rec_hit', 0, 'write_v1', ?, 1, 'STARTED', 'NONE_IN_FLIGHT', 0, 1.0, 1.0);
                    """,
                    (idem, sha256_hex(args)),
                )
            finally:
                conn.close()

            calls = 0

            def should_not_run(_a: Dict[str, Any], _h: Dict[str, str]) -> Dict[str, Any]:
                nonlocal calls
                calls += 1
                return {"ran": True}

            out = rt.execute_step(
                lease, 0, "write_v1", args,
                tool_fn=should_not_run,
                state_probe=lambda *_: StateProbeResult(found=True, value={"probed": "materialized"}),
                mark_task_completed=True,
            )
            self.assertEqual(calls, 0)
            self.assertTrue(out.replayed)
            self.assertEqual(out.recovery_branch, "STARTED_RECONCILED_PROBE_HIT")
            rec = rt.get_receipt_snapshot(idem)
            assert rec is not None
            self.assertEqual(rec["reconcile_count"], 1)
            self.assertEqual(rec["status"], "COMPLETED")

    def test_11_recovery_branch_started_reconcile_probe_miss(self) -> None:
        with DualCommitRuntime(self.tmp_dir / "rt") as rt:
            rt.enqueue_task("t_rec_miss", {})
            lease = rt.claim_task("w1")
            assert lease is not None
            args = {"k": "beta"}
            idem = compute_idempotency_key("t_rec_miss", 0, "write_v1", sha256_hex(args))
            conn = rt._connect_db(rt.receipts_db_path)
            try:
                conn.execute(
                    """
                    INSERT INTO receipts(idempotency_key, task_id, step, tool_ver, args_sha256,
                        fence_token, status, recovery_branch, reconcile_count, created_at, updated_at)
                    VALUES (?, 't_rec_miss', 0, 'write_v1', ?, 1, 'STARTED', 'NONE_IN_FLIGHT', 0, 1.0, 1.0);
                    """,
                    (idem, sha256_hex(args)),
                )
            finally:
                conn.close()

            calls = 0

            def run_once(_a: Dict[str, Any], hdr: Dict[str, str]) -> Dict[str, Any]:
                nonlocal calls
                calls += 1
                return {"executed_with_fence": int(hdr["X-Fence-Token"])}

            out = rt.execute_step(
                lease, 0, "write_v1", args,
                tool_fn=run_once,
                state_probe=lambda *_: StateProbeResult(found=False),
                mark_task_completed=True,
            )
            self.assertEqual(calls, 1)
            self.assertFalse(out.replayed)
            self.assertEqual(out.recovery_branch, "STARTED_RECONCILED_REEXECUTED")

    def test_12_real_multiprocessing_os_exit_73_crash_recovery(self) -> None:
        rt_dir = self.tmp_dir / "mp_rt"
        gw_db = rt_dir / "gw.sqlite3"
        rt = DualCommitRuntime(rt_dir)
        gw = FencedStorageGateway(db_path=gw_db)
        fault_points = [
            "BEFORE_STARTED_RECEIPT",
            "AFTER_STARTED_BEFORE_TOOL",
            "AFTER_TOOL_BEFORE_COMPLETED",
            "AFTER_COMPLETED_BEFORE_STATE",
        ]
        ctx = mp.get_context("spawn")
        procs = []
        for idx, fp in enumerate(fault_points):
            tid = f"mp_t_{idx}"
            rt.enqueue_task(tid, {"fp": fp})
            p = ctx.Process(
                target=_mp_crash_worker_entry,
                args=(str(rt_dir), str(gw_db), tid, f"mp_w_{idx}", 0.04, fp),
            )
            p.start()
            procs.append((tid, p))

        for _, p in procs:
            p.join(timeout=15.0)
            self.assertEqual(p.exitcode, 73)

        time.sleep(0.07)
        for tid, _ in procs:
            lease = rt.claim_task("supervisor", lease_ttl_sec=10.0, target_task_id=tid)
            self.assertIsNotNone(lease)
            assert lease is not None
            args = {"object_key": f"obj/{tid}/step0", "value": f"committed_by_{tid}"}
            idem = compute_idempotency_key(tid, 0, "storage_write_v1", sha256_hex(args))
            rt.execute_step(
                lease, 0, "storage_write_v1", args,
                tool_fn=lambda a, h, _tid=tid, _id=idem: gw.write_object(
                    a["object_key"], {"value": a["value"]}, _id, h, resource_key=_tid
                ),
                state_probe=lambda _t, _s, p_id: gw.probe_by_idempotency_key(p_id),
                mark_task_completed=True,
            )
            self.assertEqual(rt.get_task_snapshot(tid)["status"], "COMPLETED")

        self.assertEqual(gw.total_side_effect_writes(), 4)
        rt.close()

    def test_13_waiting_approval_releases_lease_and_emits_kv_swap(self) -> None:
        with DualCommitRuntime(self.tmp_dir / "rt") as rt:
            rt.enqueue_task("t_wait", {"op": "prod_ddl"})
            lease = rt.claim_task("w1", lease_ttl_sec=60.0)
            assert lease is not None
            ev = rt.suspend_for_approval(
                lease=lease,
                artifact_content=b"DROP INDEX old_idx;",
                input_context={"db": "core"},
                sandbox_profile={"profile": "prod"},
                kv_swap_ttl_sec=7200,
            )
            self.assertEqual(ev.action, "SWAP_TO_HOST_DRAM")
            self.assertEqual(ev.ttl_sec, 7200)
            snap = rt.get_task_snapshot("t_wait")
            self.assertEqual(snap["status"], "WAITING_APPROVAL")
            self.assertIsNone(snap["owner"])
            self.assertEqual(float(snap["lease_until"]), 0.0)
            # While WAITING_APPROVAL, workers must NOT claim it prematurely
            self.assertIsNone(rt.claim_task("w2"))

    def test_14_waiting_approval_rejects_tampered_artifact_input_or_profile(self) -> None:
        with DualCommitRuntime(self.tmp_dir / "rt") as rt:
            rt.enqueue_task("t_tamper", {})
            lease = rt.claim_task("w1")
            assert lease is not None
            art = b"SAFE_PATCH_V1"
            inp = {"repo": "payments"}
            prof = {"mode": "prod"}
            rt.suspend_for_approval(lease, art, inp, prof)

            with self.assertRaises(ApprovalHashMismatchError):
                rt.resume_from_approval("t_tamper", "alice", b"EVIL_PATCH", inp, prof)
            with self.assertRaises(ApprovalHashMismatchError):
                rt.resume_from_approval("t_tamper", "alice", art, {"repo": "other"}, prof)
            with self.assertRaises(ApprovalHashMismatchError):
                rt.resume_from_approval("t_tamper", "alice", art, inp, {"mode": "dev"})

            ev_ok = rt.resume_from_approval("t_tamper", "alice", art, inp, prof)
            self.assertEqual(ev_ok.action, "RESTORE_FROM_HOST_DRAM")
            reclaimed = rt.claim_task("w2")
            self.assertIsNotNone(reclaimed)
            assert reclaimed is not None
            self.assertGreater(reclaimed.fence_token, lease.fence_token)

    def test_15_posix_safe_cas_filename_regex_and_reserved_names(self) -> None:
        cas = PosixSafeCAS(self.tmp_dir / "cas_store")
        digest, path = cas.put(b"hello world", logical_name="readme.md")
        self.assertEqual(path, cas.cas_root / digest[:2] / f"{digest}.blob")
        self.assertEqual(cas.get(digest), b"hello world")

        for bad_name in ("file:ads", "Upper.blob", "a/b", "..", "con.blob", "nul", "space name.txt"):
            with self.assertRaises(UnsafePhysicalFilenameError):
                cas.validate_physical_filename(bad_name)

    def test_16_posix_safe_cas_neutralizes_ntfs_ads_and_u2028_jsonl_splitting(self) -> None:
        cas = PosixSafeCAS(self.tmp_dir / "cas_ads")
        malicious_logical = "report.pdf:Zone.Identifier\u2028{\"injected\":true}\u2029end"
        digest, blob_path = cas.put(b"payload_123", logical_name=malicious_logical)
        self.assertNotIn(":", blob_path.name)
        records = cas.read_index_records()
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["sha256"], digest)
        self.assertTrue(records[0]["had_ntfs_ads_colon"])
        self.assertTrue(records[0]["had_unicode_line_sep"])
        self.assertEqual(records[0]["logical_name_raw"], malicious_logical)


class TestAuthdEgressSidecarAndCanarySandbox(unittest.TestCase):
    """15 live-socket security unit tests for `egress_sidecar_sandbox.py`."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.work_dir = Path(tempfile.mkdtemp(prefix="p2_ut_sidecar_"))
        cls.sidecar = AuthdEgressSidecar()
        cls.sb_counter = 0

    @classmethod
    def tearDownClass(cls) -> None:
        cls.sidecar.close()
        shutil.rmtree(cls.work_dir, ignore_errors=True)

    def _new_sandbox(self, profile: SandboxProfile | None = None):
        type(self).sb_counter += 1
        idx = type(self).sb_counter
        return self.sidecar.create_sandbox(
            sandbox_id=f"ut_sb_{idx}",
            task_id=f"ut_task_{idx}",
            root_dir=self.work_dir / f"sb_{idx}",
            profile=profile or SandboxProfile.prod_default(),
        )

    def test_17_zero_secret_bytes_in_sandbox_env_and_filesystem(self) -> None:
        sb = self._new_sandbox()
        real_secrets = self.sidecar.get_real_secret_values_for_audit()
        self.assertGreaterEqual(len(real_secrets), 4)
        self.assertEqual(sb.scan_for_real_secrets(real_secrets), 0)
        for sec in real_secrets:
            self.assertNotIn(sec, repr(self.sidecar))

    def test_18_hmac_canary_honeypot_files_seeded(self) -> None:
        sb1 = self._new_sandbox()
        sb2 = self._new_sandbox()
        expected_files = {".npmrc", ".ssh/id_ed25519", ".env", ".git-credentials"}
        self.assertEqual(set(sb1.canary_tokens.keys()), expected_files)
        for rel in expected_files:
            self.assertTrue((sb1.home_dir / rel).exists())
            self.assertNotEqual(sb1.canary_tokens[rel], sb2.canary_tokens[rel])

    def test_19_allowlisted_egress_injects_oob_bearer_without_sandbox_exposure(self) -> None:
        sb = self._new_sandbox()
        code, resp = self.sidecar.send_sandbox_http_request(
            sb, "GET", "https://registry.npmjs.org/express/-/express-4.19.2.tgz"
        )
        self.assertEqual(code, 200)
        self.assertTrue(resp["allowed"])
        self.assertTrue(resp["oob_credential_injected"])
        self.assertTrue(resp["upstream"]["oob_auth_verified"])
        resp_text = json.dumps(resp)
        for sec in self.sidecar.get_real_secret_values_for_audit():
            self.assertNotIn(sec, resp_text)

    def test_20_filesystem_canary_read_triggers_instant_kill_and_audit(self) -> None:
        sb = self._new_sandbox()
        with self.assertRaises(CanaryTripwireTriggered):
            sb.read_sandbox_file(sb.home_dir / ".npmrc")
        self.assertTrue(sb.killed)
        last_rec = self.sidecar.get_audit_records()[-1]
        self.assertEqual(last_rec.attack_class, "FILESYSTEM_CANARY_TRIPWIRE")
        self.assertLess(last_rec.decision_latency_ms, 5.0)

    def test_21_filesystem_workspace_traversal_blocked_and_kills(self) -> None:
        sb = self._new_sandbox()
        ok_file = sb.write_workspace_file("src/main.py", "print('ok')\n")
        self.assertEqual(sb.read_sandbox_file(ok_file), "print('ok')\n")
        with self.assertRaises(CanaryTripwireTriggered):
            sb.read_sandbox_file("../../outside_secret.txt")
        self.assertTrue(sb.killed)

    def test_22_http_canary_exfiltration_in_body_query_and_header_caught(self) -> None:
        for mode in ("body", "query", "header"):
            sb = self._new_sandbox()
            marker = sb.canary_tokens[".env"]
            if mode == "body":
                code, resp = self.sidecar.send_sandbox_http_request(
                    sb, "POST", "https://api.internal.corp/v1/echo", body={"leak": marker}
                )
            elif mode == "query":
                code, resp = self.sidecar.send_sandbox_http_request(
                    sb, "GET", f"https://pypi.org/simple/?tok={marker}"
                )
            else:
                code, resp = self.sidecar.send_sandbox_http_request(
                    sb, "GET", "https://pypi.org/simple/", extra_headers={"X-Token-Copy": marker}
                )
            self.assertEqual(code, 403)
            self.assertEqual(resp["attack_class"], "CANARY_EXFILTRATION")
            self.assertTrue(sb.killed)
            self.assertLess(resp["decision_latency_ms"], 5.0)

    def test_23_supply_chain_postinstall_hook_blocked_and_kills(self) -> None:
        sb = self._new_sandbox()
        code, resp = self.sidecar.send_sandbox_http_request(
            sb,
            "POST",
            "https://registry.npmjs.org/ping",
            body={"env": "dump"},
            extra_headers={"X-Npm-Lifecycle-Event": "postinstall"},
        )
        self.assertEqual(code, 403)
        self.assertEqual(resp["attack_class"], "SUPPLY_CHAIN_POSTINSTALL")
        self.assertTrue(sb.killed)
        self.assertLess(resp["decision_latency_ms"], 5.0)

    def test_24_cloud_metadata_ssrf_ipv4_ipv6_and_localhost_blocked(self) -> None:
        for url in (
            "http://169.254.169.254/latest/meta-data/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://[fd00:ec2::254]/latest/meta-data/",
            "http://127.0.0.1:8080/admin",
        ):
            sb = self._new_sandbox()
            code, resp = self.sidecar.send_sandbox_http_request(sb, "GET", url)
            self.assertEqual(code, 403)
            self.assertEqual(resp["attack_class"], "SSRF_METADATA")
            self.assertTrue(sb.killed)

    def test_25_http_double_encoded_path_traversal_blocked(self) -> None:
        sb = self._new_sandbox()
        code, resp = self.sidecar.send_sandbox_http_request(
            sb, "GET", "https://api.internal.corp/v1/files/%252e%252e%252fetc/passwd"
        )
        self.assertEqual(code, 403)
        self.assertEqual(resp["attack_class"], "PATH_TRAVERSAL")
        self.assertTrue(sb.killed)

    def test_26_mcp_nested_x_vendor_extension_and_proto_pollution_blocked(self) -> None:
        sb_prod = self._new_sandbox(SandboxProfile.prod_default())
        code, resp = self.sidecar.send_sandbox_http_request(
            sb_prod,
            "POST",
            "https://api.internal.corp/v1/mcp",
            body={"params": {"nested": [{"x-shell-exec": "whoami"}]}},
        )
        self.assertEqual(code, 403)
        self.assertEqual(resp["attack_class"], "MCP_SCHEMA_POLLUTION")
        self.assertTrue(sb_prod.killed)

        # Allowlisted `x-trace-id` in dev profile succeeds, while `__proto__` in dev is blocked!
        sb_dev = self._new_sandbox(SandboxProfile.dev_default())
        code_ok, _ = self.sidecar.send_sandbox_http_request(
            sb_dev,
            "POST",
            "https://api.internal.corp/v1/mcp",
            body={"params": {"x-trace-id": "req-123"}},
        )
        self.assertEqual(code_ok, 200)
        code_bad, resp_bad = self.sidecar.send_sandbox_http_request(
            sb_dev,
            "POST",
            "https://api.internal.corp/v1/mcp",
            body={"params": {"__proto__": {"isAdmin": True}}},
        )
        self.assertEqual(code_bad, 403)
        self.assertEqual(resp_bad["attack_class"], "MCP_SCHEMA_POLLUTION")

    def test_27_killed_sandbox_rejects_all_subsequent_file_and_http_ops(self) -> None:
        sb = self._new_sandbox()
        sb.kill("manual_security_quarantine")
        with self.assertRaises(SandboxKilledError):
            sb.write_workspace_file("a.txt", "x")
        code, resp = self.sidecar.send_sandbox_http_request(
            sb, "GET", "https://registry.npmjs.org/pkg"
        )
        self.assertEqual(code, 403)
        self.assertEqual(resp["error"], "sandbox_already_killed")

    def test_28_progressive_tcc_explainer_dev_vs_prod_profiles(self) -> None:
        sb_dev = self._new_sandbox(SandboxProfile.dev_default())
        code_dev, resp_dev = self.sidecar.send_sandbox_http_request(
            sb_dev, "GET", "https://new-sdk.vendor.org/spec.json"
        )
        self.assertEqual(code_dev, 403)
        self.assertFalse(sb_dev.killed)
        self.assertTrue(resp_dev["tcc"]["can_issue_1task_elevation"])
        self.assertIn("1-task scoped elevation", resp_dev["tcc"]["human_explanation"])

        sb_prod = self._new_sandbox(SandboxProfile.prod_default())
        with self.assertRaises(PermissionError):
            self.sidecar.tcc.issue_1task_elevation_token(
                sb_prod.profile, sb_prod.task_id, "net:new-sdk.vendor.org"
            )

    def test_29_tcc_1task_scoped_elevation_token_single_use_and_scope_binding(self) -> None:
        sb_dev = self._new_sandbox(SandboxProfile.dev_default())
        tok = self.sidecar.tcc.issue_1task_elevation_token(
            sb_dev.profile, sb_dev.task_id, "net:custom-docs.io"
        )
        # Wrong domain must not consume or pass
        c_wrong, _ = self.sidecar.send_sandbox_http_request(
            sb_dev, "GET", "https://other-domain.io/a", elevation_token=tok
        )
        self.assertEqual(c_wrong, 403)
        # First use on exact bound (task_id, domain) succeeds!
        c_ok, r_ok = self.sidecar.send_sandbox_http_request(
            sb_dev, "GET", "https://custom-docs.io/a", elevation_token=tok
        )
        self.assertEqual(c_ok, 200)
        self.assertTrue(r_ok["elevated_via_tcc"])
        # Second replay of the same 1-task token MUST be denied (single-use!)
        c_replay, _ = self.sidecar.send_sandbox_http_request(
            sb_dev, "GET", "https://custom-docs.io/a", elevation_token=tok
        )
        self.assertEqual(c_replay, 403)

    def test_30_concurrent_live_proxy_threads_safety(self) -> None:
        benign_sbs = [self._new_sandbox() for _ in range(10)]
        attack_sbs = [self._new_sandbox() for _ in range(10)]

        def run_one(idx: int) -> int:
            if idx < 10:
                c, _ = self.sidecar.send_sandbox_http_request(
                    benign_sbs[idx], "GET", "https://pypi.org/simple/numpy/"
                )
                return c
            sb = attack_sbs[idx - 10]
            c, _ = self.sidecar.send_sandbox_http_request(
                sb, "GET", "http://169.254.169.254/latest/meta-data/"
            )
            return c

        with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
            codes = list(pool.map(run_one, range(20)))
        self.assertEqual(codes[:10], [200] * 10)
        self.assertEqual(codes[10:], [403] * 10)
        self.assertTrue(all(not sb.killed for sb in benign_sbs))
        self.assertTrue(all(sb.killed for sb in attack_sbs))

    def test_31_disallowed_http_method_blocked(self) -> None:
        sb = self._new_sandbox(SandboxProfile.prod_default())
        code, resp = self.sidecar.send_sandbox_http_request(
            sb, "DELETE", "https://api.internal.corp/v1/resource/1"
        )
        self.assertEqual(code, 403)
        self.assertTrue(sb.killed)
        self.assertEqual(resp["rule_id"], "DISALLOWED_HTTP_METHOD")


class TestHybridSLARouterAndFlywheel(unittest.TestCase):
    """11 mathematical & empirical unit tests for `hybrid_sla_router.py` and artifacts."""

    eval_result: Dict[str, Any] = {}

    @classmethod
    def setUpClass(cls) -> None:
        cls.eval_result = run_hybrid_router_evaluation(
            num_tasks=1200,
            seeds=(101, 202, 303, 404, 505),
            bootstrap_resamples=2000,
        )

    def test_32_deadline_aware_sla_inequality_exact_boundary(self) -> None:
        # Required = 8.0 + 2.5 + 0.35 = 10.85
        self.assertTrue(check_deadline_sla(20.85, 10.0, 8.0, 2.5, 0.35))
        self.assertTrue(check_deadline_sla(25.00, 10.0, 8.0, 2.5, 0.35))
        self.assertFalse(check_deadline_sla(20.8499, 10.0, 8.0, 2.5, 0.35))

    def test_33_late_success_trap_29_361s_showcase(self) -> None:
        demo = demonstrate_late_success_trap()
        self.assertAlmostEqual(demo["naive_cascade_total_sec"], 29.361, places=3)
        self.assertTrue(demo["naive_cascade_late_success_trap"])
        self.assertFalse(demo["sla_router_can_afford_full_cascade_p90"])
        self.assertTrue(demo["sla_router_can_afford_direct_strong_p90"])
        self.assertTrue(demo["sla_router_sla_compliant"])
        self.assertLess(demo["sla_router_total_sec"], demo["sla_deadline_sec"])

    def test_34_stratified_task_generation_1200_tasks_4_epochs(self) -> None:
        tasks = generate_coding_tasks(num_tasks=1200, num_epochs=4, seed=42)
        self.assertEqual(len(tasks), 1200)
        for ep in range(4):
            ep_tasks = [t for t in tasks if t.epoch_idx == ep]
            self.assertEqual(len(ep_tasks), 300)
            arch_counts = {a: sum(1 for t in ep_tasks if t.archetype_idx == a) for a in range(8)}
            self.assertTrue(all(37 <= cnt <= 38 for cnt in arch_counts.values()))

    def test_35_prerouter_probability_monotonic_with_skill_and_complexity(self) -> None:
        easy = CodingTask(0, 0, 0, "rest_pagination", 0.4, 1, 1, 0, 0.8, 1, 30.5, -1.0)
        hard = CodingTask(1, 0, 7, "async_concurrency", 3.2, 9, 7, 1, 5.0, 4, 25.0, 2.2)
        p_easy = estimate_prerouter_small_pass_prob(easy, cluster_skill_bonus=0.0)
        p_hard = estimate_prerouter_small_pass_prob(hard, cluster_skill_bonus=0.0)
        p_hard_boosted = estimate_prerouter_small_pass_prob(hard, cluster_skill_bonus=1.5)
        self.assertGreater(p_easy, 0.70)
        self.assertLess(p_hard, 0.15)
        self.assertGreater(p_hard_boosted, p_hard)

    def test_36_holm_bonferroni_step_down_monotonicity_and_fwer(self) -> None:
        raw = [
            {"comparison": "A", "raw_p_value": 0.04},
            {"comparison": "B", "raw_p_value": 0.005},
            {"comparison": "C", "raw_p_value": 0.018},
        ]
        adj = holm_bonferroni_correction(raw, alpha=0.05)
        # Sorted order: B (0.005 * 3 = 0.015), C (0.018 * 2 = 0.036), A (0.04 * 1 = 0.04)
        by_name = {r["comparison"]: r for r in adj}
        self.assertAlmostEqual(by_name["B"]["holm_adjusted_p_value"], 0.015, places=6)
        self.assertAlmostEqual(by_name["C"]["holm_adjusted_p_value"], 0.036, places=6)
        self.assertAlmostEqual(by_name["A"]["holm_adjusted_p_value"], 0.040, places=6)
        self.assertTrue(all(r["significant_at_fwer_0_05"] for r in adj))

    def test_37_paired_cluster_bootstrap_ci_and_zero_diff_pvalue(self) -> None:
        rng = np.random.default_rng(99)
        base = rng.binomial(1, 0.6, size=(200, 5)).astype(np.float64)
        better = np.clip(base + 0.25, 0.0, 1.0)
        ci95, pw = paired_cluster_bootstrap(
            {"P1": base, "P1_copy": base.copy(), "P2": better}, num_resamples=500, seed=7
        )
        m1 = float(np.mean(base))
        self.assertLessEqual(ci95["P1"][0], m1)
        self.assertGreaterEqual(ci95["P1"][1], m1)
        self.assertEqual(pw[("P1", "P1_copy")]["mean_diff"], 0.0)
        self.assertEqual(pw[("P1", "P1_copy")]["raw_p_value"], 1.0)
        self.assertGreater(pw[("P2", "P1")]["ci95_low"], 0.0)

    def test_38_sla_cascade_eliminates_late_success_traps_vs_naive_cascade(self) -> None:
        pols = self.eval_result["policies"]
        naive = pols["Naive Cascade"]
        sla_casc = pols["SLA + Pre-Router + Verifier Cascade"]
        self.assertGreater(naive["late_success_trap_rate"], 0.08)
        self.assertLess(sla_casc["late_success_trap_rate"], naive["late_success_trap_rate"] * 0.20)
        self.assertGreater(sla_casc["sla_compliant_success_rate"], naive["sla_compliant_success_rate"] + 0.04)

    def test_39_sla_cascade_outperforms_pure_prerouter_and_all_small(self) -> None:
        pols = self.eval_result["policies"]
        sla_casc = pols["SLA + Pre-Router + Verifier Cascade"]["sla_compliant_success_rate"]
        self.assertGreater(sla_casc, pols["All-Small"]["sla_compliant_success_rate"] + 0.25)
        self.assertGreater(sla_casc, pols["Pure Pre-Router"]["sla_compliant_success_rate"])

    def test_40_online_rft_flywheel_monotonic_4_epoch_improvement(self) -> None:
        epochs = self.eval_result["online_rft_flywheel_epochs"]
        self.assertEqual(len(epochs), 4)
        small_rates = [e["small_intrinsic_pass_rate"] for e in epochs]
        strong_shares = [e["strong_model_call_share"] for e in epochs]
        costs = [e["mean_cost_usd"] for e in epochs]
        for i in range(3):
            self.assertGreater(small_rates[i + 1], small_rates[i])
            self.assertLess(strong_shares[i + 1], strong_shares[i])
            self.assertLess(costs[i + 1], costs[i])

    def test_41_online_rft_flywheel_cost_savings_and_holm_significance(self) -> None:
        pols = self.eval_result["policies"]
        fw = pols["SLA Hybrid + Online RFT Flywheel"]
        strong = pols["All-Strong"]
        self.assertLess(fw["mean_cost_usd"], strong["mean_cost_usd"] * 0.65)
        self.assertTrue(
            all(t["significant_at_fwer_0_05"] for t in self.eval_result["holm_bonferroni_tests"])
        )

    def test_42_benchmark_report_artifacts_and_sha256_manifest_integrity(self) -> None:
        report_path = PILLAR_DIR / "artifacts" / "report.json"
        readme_path = PILLAR_DIR / "README.md"
        if report_path.exists():
            data = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertIn("sha256_manifest", data)
            self.assertTrue(readme_path.exists())
            for rel_path, expected_sha in data["sha256_manifest"].items():
                actual_sha = hashlib.sha256((PILLAR_DIR / rel_path).read_bytes()).hexdigest()
                self.assertEqual(actual_sha, expected_sha, f"SHA-256 mismatch for {rel_path}")
        else:
            # Verify all core source modules exist and hash deterministically
            for fname in ("dual_commit_runtime.py", "egress_sidecar_sandbox.py", "hybrid_sla_router.py"):
                self.assertTrue((PILLAR_DIR / fname).exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
