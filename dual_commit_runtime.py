"""Dual-Commit SQLite WAL Agent Runtime with Monotonic Fencing, 3-Branch Crash Recovery,
WAITING_APPROVALKV Swap Lifecycle, and POSIX-Safe Content-Addressed Artifact Store.

Separate Commit Domains:
  - state.sqlite3    : Task queue, lease ownership, monotonic fence_token epoch, WAITING_APPROVAL
                       cryptographic bindings, and KV_LIFECYCLE_EVENT log.
  - receipts.sqlite3 : Pre-execution STARTED / RECONCILE / COMPLETED idempotency receipts.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import random
import re
import sqlite3
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple


SAFE_PHYSICAL_NAME_RE = re.compile(r"^[a-z0-9._-]+$")
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")


class StaleFenceTokenError(PermissionError):
    """Raised when a worker or zombie process presents X-Fence-Token < current_epoch."""


class MissingFenceTokenError(PermissionError):
    """Raised when X-Fence-Token header is missing or malformed."""


class LeaseLostError(RuntimeError):
    """Raised when a worker attempts to commit state after losing task ownership/lease."""


class ApprovalHashMismatchError(SecurityWarning if False else PermissionError):
    """Raised upon WAITING_APPROVAL resume when artifact, input, or profile SHA-256 mismatches."""


class UnsafePhysicalFilenameError(ValueError):
    """Raised when a physical filename violates ^[a-z0-9._-]+$."""


def canonical_bytes(value: Any) -> bytes:
    """Deterministic UTF-8 byte serialization for cryptographic SHA-256 hashing."""
    if isinstance(value, bytes):
        return value
    if isinstance(value, str):
        return value.encode("utf-8")
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def sha256_hex(value: Any) -> str:
    """Compute lowercase 64-hex SHA-256 digest over canonical bytes."""
    return hashlib.sha256(canonical_bytes(value)).hexdigest()


def compute_idempotency_key(task_id: str, step: int, tool_ver: str, args_sha256: str) -> str:
    """Compute pre-execution receipt idempotency key:
    sha256(task_id | step | tool_ver | args_sha256)
    """
    if not HEX64_RE.match(args_sha256):
        raise ValueError(f"args_sha256 must be 64 lowercase hex chars, got: {args_sha256!r}")
    material = f"{task_id}|{int(step)}|{tool_ver}|{args_sha256}".encode("utf-8")
    return hashlib.sha256(material).hexdigest()


@dataclass(frozen=True)
class TaskLease:
    task_id: str
    worker_id: str
    fence_token: int
    lease_until: float
    current_step: int
    payload: Dict[str, Any]


@dataclass(frozen=True)
class StateProbeResult:
    found: bool
    value: Any = None
    probe_source: str = "read_only_gateway_probe"


@dataclass(frozen=True)
class StepExecutionOutcome:
    task_id: str
    step: int
    idempotency_key: str
    fence_token: int
    recovery_branch: str
    result: Any
    result_sha256: str
    replayed: bool


@dataclass(frozen=True)
class KVLifecycleEvent:
    event_id: int
    task_id: str
    fence_token: int
    action: str
    ttl_sec: int
    artifact_sha256: str
    created_at: float


class PosixSafeCAS:
    """POSIX-Safe Content-Addressed Artifact Store (`cas/sha256/<2>/<64>.blob`).

    Enforces `^[a-z0-9._-]+$` on every physical path component created inside the store,
    preventing Windows NTFS Alternate Data Stream (`:`) silent data loss/injection,
    reserved device names, path traversal, and Unicode U+2028 / U+2029 JSONL line-splitting.
    """

    def __init__(self, root_dir: Path | str) -> None:
        self.root_dir = Path(root_dir)
        self.cas_root = self.root_dir / "cas" / "sha256"
        self.cas_root.mkdir(parents=True, exist_ok=True)
        self.index_path = self.root_dir / "cas" / "artifact_index.jsonl"
        self._lock = threading.Lock()

    @staticmethod
    def validate_physical_filename(filename: str) -> str:
        """Enforce strict `^[a-z0-9._-]+$` physical filename policy."""
        if not filename or filename in {".", ".."} or not SAFE_PHYSICAL_NAME_RE.fullmatch(filename):
            raise UnsafePhysicalFilenameError(
                f"Physical filename {filename!r} violates POSIX-safe policy ^[a-z0-9._-]+$"
            )
        # Guard Windows reserved device basenames even with extensions (con, nul, prn, aux, com1..9, lpt1..9)
        stem = filename.split(".", 1)[0]
        if stem in {
            "con", "prn", "aux", "nul",
            "com1", "com2", "com3", "com4", "com5", "com6", "com7", "com8", "com9",
            "lpt1", "lpt2", "lpt3", "lpt4", "lpt5", "lpt6", "lpt7", "lpt8", "lpt9",
        }:
            raise UnsafePhysicalFilenameError(
                f"Physical filename {filename!r} collides with Windows reserved device name"
            )
        return filename

    def blob_path(self, digest_hex: str) -> Path:
        if not HEX64_RE.fullmatch(digest_hex):
            raise ValueError(f"Invalid SHA-256 hex digest: {digest_hex!r}")
        shard = self.validate_physical_filename(digest_hex[:2])
        blob_name = self.validate_physical_filename(f"{digest_hex}.blob")
        return self.cas_root / shard / blob_name

    def put(self, content: bytes | str, logical_name: str = "artifact.bin", metadata: Optional[Dict[str, Any]] = None) -> Tuple[str, Path]:
        raw = canonical_bytes(content)
        digest = hashlib.sha256(raw).hexdigest()
        target = self.blob_path(digest)
        target.parent.mkdir(parents=True, exist_ok=True)

        if not target.exists():
            tmp_name = self.validate_physical_filename(
                f"tmp.{os.getpid()}.{threading.get_ident()}.{random.randint(1000, 9999)}.blob"
            )
            tmp_path = target.parent / tmp_name
            tmp_path.write_bytes(raw)
            os.replace(tmp_path, target)

        # Write strictly ASCII-escaped single-line JSONL index entry so U+2028, U+2029,
        # NTFS ':' ADS specifiers, and CR/LF in logical_name never split JSONL records!
        record = {
            "sha256": digest,
            "size_bytes": len(raw),
            "physical_relpath": f"cas/sha256/{digest[:2]}/{digest}.blob",
            "logical_name_raw": logical_name,
            "had_ntfs_ads_colon": ":" in logical_name,
            "had_unicode_line_sep": ("\u2028" in logical_name) or ("\u2029" in logical_name),
            "metadata": metadata or {},
            "ts": round(time.time(), 6),
        }
        serialized_line = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        assert "\n" not in serialized_line and "\r" not in serialized_line
        assert "\u2028" not in serialized_line and "\u2029" not in serialized_line

        with self._lock:
            with open(self.index_path, "a", encoding="ascii") as fh:
                fh.write(serialized_line + "\n")

        return digest, target

    def get(self, digest_hex: str) -> bytes:
        target = self.blob_path(digest_hex)
        if not target.exists():
            raise FileNotFoundError(f"CAS blob missing for digest {digest_hex}")
        data = target.read_bytes()
        actual = hashlib.sha256(data).hexdigest()
        if not hmac.compare_digest(actual, digest_hex):
            raise IOError(f"CAS integrity corruption for {digest_hex}: actual={actual}")
        return data

    def read_index_records(self) -> List[Dict[str, Any]]:
        if not self.index_path.exists():
            return []
        raw_text = self.index_path.read_text(encoding="utf-8")
        # splitlines() splits on U+2028 in Python! Because ensure_ascii=True escaped U+2028 -> \u2028,
        # splitlines() and split("\n") MUST have identical line counts.
        strict_lines = [ln for ln in raw_text.split("\n") if ln]
        unicode_lines = [ln for ln in raw_text.splitlines() if ln]
        if len(strict_lines) != len(unicode_lines):
            raise RuntimeError("JSONL line-splitting corruption detected!")
        return [json.loads(ln) for ln in strict_lines]


class _FencedGatewayBase:
    """Base downstream gateway enforcing `X-Fence-Token >= current_epoch`."""

    def __init__(self, initial_epoch: int = 0) -> None:
        self._lock = threading.Lock()
        self._global_epoch: int = int(initial_epoch)
        self._resource_epochs: Dict[str, int] = {}
        self.accepted_count: int = 0
        self.rejected_stale_count: int = 0
        self.audit_log: List[Dict[str, Any]] = []

    @property
    def current_epoch(self) -> int:
        with self._lock:
            return self._global_epoch

    def get_resource_epoch(self, resource_key: str = "default") -> int:
        with self._lock:
            return max(self._global_epoch, self._resource_epochs.get(resource_key, 0))

    def notify_epoch(self, epoch: int, resource_key: Optional[str] = None) -> None:
        """Advance gateway epoch monotonically (e.g. upon new task lease grant)."""
        epoch_int = int(epoch)
        with self._lock:
            if resource_key is None:
                if epoch_int > self._global_epoch:
                    self._global_epoch = epoch_int
            else:
                prev = self._resource_epochs.get(resource_key, 0)
                if epoch_int > prev:
                    self._resource_epochs[resource_key] = epoch_int

    def _verify_and_ratchet_fence(self, headers: Optional[Dict[str, str]], resource_key: Optional[str] = None) -> int:
        if not headers or "X-Fence-Token" not in headers:
            raise MissingFenceTokenError("Missing required X-Fence-Token header")
        try:
            token = int(headers["X-Fence-Token"])
        except (TypeError, ValueError) as exc:
            raise MissingFenceTokenError(f"Malformed X-Fence-Token: {headers.get('X-Fence-Token')!r}") from exc

        with self._lock:
            required_epoch = (
                self._global_epoch
                if resource_key is None
                else max(self._global_epoch, self._resource_epochs.get(resource_key, 0))
            )
            if token < required_epoch:
                self.rejected_stale_count += 1
                self.audit_log.append({
                    "allowed": False,
                    "presented_fence_token": token,
                    "required_epoch": required_epoch,
                    "resource_key": resource_key or "global",
                    "ts": time.time(),
                })
                raise StaleFenceTokenError(
                    f"Rejected zombie worker: X-Fence-Token={token} < current_epoch={required_epoch}"
                )

            # Monotonically ratchet epoch forward
            if resource_key is None:
                self._global_epoch = max(self._global_epoch, token)
            else:
                self._resource_epochs[resource_key] = max(
                    self._resource_epochs.get(resource_key, 0), token
                )
            self.accepted_count += 1
            self.audit_log.append({
                "allowed": True,
                "presented_fence_token": token,
                "required_epoch": required_epoch,
                "resource_key": resource_key or "global",
                "ts": time.time(),
            })
            return token


class FencedStorageGateway(_FencedGatewayBase):
    """Downstream SQLite-backed durable object/key-value gateway enforcing X-Fence-Token >= current_epoch.
    Supports cross-process crash testing via SQLite WAL persistence as well as in-process fast operations.
    """

    def __init__(
        self,
        db_path: Optional[Path | str] = None,
        initial_epoch: int = 0,
        init_schema: bool = True,
    ) -> None:
        super().__init__(initial_epoch=initial_epoch)
        self.db_path = Path(db_path) if db_path is not None else None
        self._mem_records: Dict[str, Dict[str, Any]] = {}
        if self.db_path is not None and init_schema:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = self._connect()
            try:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS gateway_epochs (
                        scope TEXT PRIMARY KEY,
                        current_epoch INTEGER NOT NULL
                    );
                    """
                )
                conn.execute(
                    "INSERT OR IGNORE INTO gateway_epochs(scope, current_epoch) VALUES ('global', ?);",
                    (int(initial_epoch),),
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS storage_objects (
                        object_key TEXT PRIMARY KEY,
                        idempotency_key TEXT NOT NULL,
                        fence_token INTEGER NOT NULL,
                        payload_json TEXT NOT NULL,
                        write_count INTEGER NOT NULL DEFAULT 1,
                        updated_at REAL NOT NULL
                    );
                    """
                )
            finally:
                conn.close()

    def _connect(self) -> sqlite3.Connection:
        assert self.db_path is not None
        for attempt in range(15):
            try:
                conn = sqlite3.connect(str(self.db_path), timeout=15.0, isolation_level=None)
                conn.execute("PRAGMA busy_timeout=15000;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                return conn
            except sqlite3.OperationalError:
                if attempt == 14:
                    raise
                time.sleep(0.004 * (attempt + 1))
        raise RuntimeError("Unreachable")

    def write_object(
        self,
        object_key: str,
        payload: Any,
        idempotency_key: str,
        headers: Optional[Dict[str, str]],
        resource_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Atomically validate X-Fence-Token >= current_epoch and persist object."""
        if self.db_path is None:
            token = self._verify_and_ratchet_fence(headers=headers, resource_key=resource_key)
            with self._lock:
                prev_writes = self._mem_records.get(object_key, {}).get("write_count", 0)
                rec = {
                    "object_key": object_key,
                    "idempotency_key": idempotency_key,
                    "fence_token": token,
                    "payload": payload,
                    "write_count": prev_writes + 1,
                    "updated_at": time.time(),
                }
                self._mem_records[object_key] = rec
                return dict(rec)

        # Cross-process durable SQLite atomic fencing
        if not headers or "X-Fence-Token" not in headers:
            raise MissingFenceTokenError("Missing required X-Fence-Token header")
        token = int(headers["X-Fence-Token"])
        scope = resource_key or "global"
        conn = self._connect()
        try:
            DualCommitRuntime._begin_immediate_with_retry(conn)
            row_global = conn.execute(
                "SELECT current_epoch FROM gateway_epochs WHERE scope = 'global';"
            ).fetchone()
            global_ep = int(row_global[0]) if row_global else 0
            row_scope = conn.execute(
                "SELECT current_epoch FROM gateway_epochs WHERE scope = ?;", (scope,)
            ).fetchone()
            scope_ep = int(row_scope[0]) if row_scope else 0
            required_ep = max(global_ep, scope_ep)

            if token < required_ep:
                conn.execute("ROLLBACK;")
                with self._lock:
                    self.rejected_stale_count += 1
                raise StaleFenceTokenError(
                    f"Rejected zombie worker: X-Fence-Token={token} < current_epoch={required_ep}"
                )

            conn.execute(
                """
                INSERT INTO gateway_epochs(scope, current_epoch) VALUES (?, ?)
                ON CONFLICT(scope) DO UPDATE SET current_epoch = MAX(current_epoch, excluded.current_epoch);
                """,
                (scope, token),
            )
            now = time.time()
            payload_json = json.dumps(payload, sort_keys=True)
            conn.execute(
                """
                INSERT INTO storage_objects(object_key, idempotency_key, fence_token, payload_json, write_count, updated_at)
                VALUES (?, ?, ?, ?, 1, ?)
                ON CONFLICT(object_key) DO UPDATE SET
                    idempotency_key = excluded.idempotency_key,
                    fence_token = excluded.fence_token,
                    payload_json = excluded.payload_json,
                    write_count = storage_objects.write_count + 1,
                    updated_at = excluded.updated_at;
                """,
                (object_key, idempotency_key, token, payload_json, now),
            )
            row = conn.execute(
                "SELECT write_count FROM storage_objects WHERE object_key = ?;", (object_key,)
            ).fetchone()
            conn.execute("COMMIT;")
            with self._lock:
                self.accepted_count += 1
                if resource_key is None:
                    self._global_epoch = max(self._global_epoch, token)
            return {
                "object_key": object_key,
                "idempotency_key": idempotency_key,
                "fence_token": token,
                "payload": payload,
                "write_count": int(row[0]),
                "updated_at": now,
            }
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def probe_by_idempotency_key(self, idempotency_key: str) -> StateProbeResult:
        """Read-only state probe used during RECONCILE crash recovery."""
        if self.db_path is None:
            with self._lock:
                for rec in self._mem_records.values():
                    if rec["idempotency_key"] == idempotency_key:
                        return StateProbeResult(found=True, value=dict(rec))
            return StateProbeResult(found=False, value=None)

        conn = self._connect()
        try:
            row = conn.execute(
                """
                SELECT object_key, idempotency_key, fence_token, payload_json, write_count, updated_at
                FROM storage_objects WHERE idempotency_key = ?;
                """,
                (idempotency_key,),
            ).fetchone()
            if row is None:
                return StateProbeResult(found=False, value=None)
            return StateProbeResult(
                found=True,
                value={
                    "object_key": row[0],
                    "idempotency_key": row[1],
                    "fence_token": int(row[2]),
                    "payload": json.loads(row[3]),
                    "write_count": int(row[4]),
                    "updated_at": float(row[5]),
                },
            )
        finally:
            conn.close()

    def total_side_effect_writes(self) -> int:
        if self.db_path is None:
            with self._lock:
                return sum(r["write_count"] for r in self._mem_records.values())
        conn = self._connect()
        try:
            row = conn.execute("SELECT COALESCE(SUM(write_count), 0) FROM storage_objects;").fetchone()
            return int(row[0])
        finally:
            conn.close()


class FencedSandboxGateway(_FencedGatewayBase):
    """Downstream sandbox command execution gateway enforcing X-Fence-Token >= current_epoch."""

    def __init__(self, initial_epoch: int = 0) -> None:
        super().__init__(initial_epoch=initial_epoch)
        self.executed_commands: List[Dict[str, Any]] = []

    def exec_sandbox_action(
        self,
        command: str,
        headers: Optional[Dict[str, str]],
        resource_key: Optional[str] = None,
    ) -> Dict[str, Any]:
        token = self._verify_and_ratchet_fence(headers=headers, resource_key=resource_key)
        entry = {
            "command": command,
            "fence_token": token,
            "resource_key": resource_key or "global",
            "status": "OK",
            "ts": time.time(),
        }
        with self._lock:
            self.executed_commands.append(entry)
        return entry


class DualCommitRuntime:
    """Production-Grade Dual-Commit SQLite WAL Agent Runtime (`state.sqlite3` + `receipts.sqlite3`)."""

    def __init__(self, runtime_dir: Path | str, init_schema: bool = True) -> None:
        self.runtime_dir = Path(runtime_dir)
        self.runtime_dir.mkdir(parents=True, exist_ok=True)
        self.state_db_path = self.runtime_dir / "state.sqlite3"
        self.receipts_db_path = self.runtime_dir / "receipts.sqlite3"
        self.cas = PosixSafeCAS(self.runtime_dir)
        if init_schema:
            self._init_databases()

    def _connect_db(self, path: Path) -> sqlite3.Connection:
        for attempt in range(15):
            try:
                conn = sqlite3.connect(str(path), timeout=20.0, isolation_level=None)
                conn.row_factory = sqlite3.Row
                conn.execute("PRAGMA busy_timeout=20000;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA foreign_keys=ON;")
                return conn
            except sqlite3.OperationalError:
                if attempt == 14:
                    raise
                time.sleep(0.004 * (attempt + 1))
        raise RuntimeError("Unreachable")

    @staticmethod
    def _begin_immediate_with_retry(conn: sqlite3.Connection, max_retries: int = 40) -> None:
        for attempt in range(max_retries):
            try:
                conn.execute("BEGIN IMMEDIATE;")
                return
            except sqlite3.OperationalError as exc:
                msg = str(exc).lower()
                if ("locked" not in msg and "i/o" not in msg) or attempt == max_retries - 1:
                    raise
                time.sleep(0.003 * (1 + random.random() * min(attempt + 1, 10)))

    def _init_databases(self) -> None:
        state_conn = self._connect_db(self.state_db_path)
        try:
            state_conn.execute("PRAGMA journal_mode=WAL;")
            self._begin_immediate_with_retry(state_conn)
            state_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS fence_epoch (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    current_epoch INTEGER NOT NULL
                );
                """
            )
            state_conn.execute(
                "INSERT OR IGNORE INTO fence_epoch(id, current_epoch) VALUES (1, 0);"
            )
            state_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS tasks (
                    task_id TEXT PRIMARY KEY,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL,
                    current_step INTEGER NOT NULL DEFAULT 0,
                    owner TEXT,
                    lease_until REAL NOT NULL DEFAULT 0.0,
                    fence_token INTEGER NOT NULL DEFAULT 0,
                    claim_count INTEGER NOT NULL DEFAULT 0,
                    waiting_artifact_sha256 TEXT,
                    waiting_input_sha256 TEXT,
                    waiting_profile_sha256 TEXT,
                    approved_by TEXT,
                    result_json TEXT,
                    updated_at REAL NOT NULL
                );
                """
            )
            state_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS kv_lifecycle_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_id TEXT NOT NULL,
                    fence_token INTEGER NOT NULL,
                    action TEXT NOT NULL,
                    ttl_sec INTEGER NOT NULL,
                    artifact_sha256 TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )
            state_conn.execute("COMMIT;")
        finally:
            state_conn.close()

        receipts_conn = self._connect_db(self.receipts_db_path)
        try:
            receipts_conn.execute("PRAGMA journal_mode=WAL;")
            self._begin_immediate_with_retry(receipts_conn)
            receipts_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS receipts (
                    idempotency_key TEXT PRIMARY KEY,
                    task_id TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    tool_ver TEXT NOT NULL,
                    args_sha256 TEXT NOT NULL,
                    fence_token INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    result_json TEXT,
                    result_sha256 TEXT,
                    recovery_branch TEXT,
                    reconcile_count INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            receipts_conn.execute("COMMIT;")
        finally:
            receipts_conn.close()

    def close(self) -> None:
        """Checkpoint WAL journals cleanly so temporary directories delete cleanly on Windows."""
        for db_path in (self.state_db_path, self.receipts_db_path):
            if db_path.exists():
                conn = sqlite3.connect(str(db_path), timeout=5.0)
                try:
                    conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
                except sqlite3.Error:
                    pass
                finally:
                    conn.close()

    def __enter__(self) -> "DualCommitRuntime":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def enqueue_task(self, task_id: str, payload: Dict[str, Any]) -> None:
        conn = self._connect_db(self.state_db_path)
        try:
            self._begin_immediate_with_retry(conn)
            conn.execute(
                """
                INSERT INTO tasks(task_id, payload_json, status, current_step, owner, lease_until, fence_token, updated_at)
                VALUES (?, ?, 'PENDING', 0, NULL, 0.0, 0, ?);
                """,
                (task_id, json.dumps(payload, sort_keys=True), time.time()),
            )
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def get_current_epoch(self) -> int:
        conn = self._connect_db(self.state_db_path)
        try:
            row = conn.execute("SELECT current_epoch FROM fence_epoch WHERE id = 1;").fetchone()
            return int(row["current_epoch"])
        finally:
            conn.close()

    def get_task_snapshot(self, task_id: str) -> Dict[str, Any]:
        conn = self._connect_db(self.state_db_path)
        try:
            row = conn.execute("SELECT * FROM tasks WHERE task_id = ?;", (task_id,)).fetchone()
            if row is None:
                raise KeyError(f"Unknown task_id: {task_id}")
            return dict(row)
        finally:
            conn.close()

    def get_receipt_snapshot(self, idempotency_key: str) -> Optional[Dict[str, Any]]:
        conn = self._connect_db(self.receipts_db_path)
        try:
            row = conn.execute(
                "SELECT * FROM receipts WHERE idempotency_key = ?;", (idempotency_key,)
            ).fetchone()
            return dict(row) if row is not None else None
        finally:
            conn.close()

    def claim_task(
        self,
        worker_id: str,
        lease_ttl_sec: float = 5.0,
        target_task_id: Optional[str] = None,
        now_override: Optional[float] = None,
    ) -> Optional[TaskLease]:
        """Atomically claim a PENDING or lease-expired RUNNING task via `BEGIN IMMEDIATE`
        and assign a strictly monotonically increasing `fence_token`.
        """
        now = float(now_override) if now_override is not None else time.time()
        conn = self._connect_db(self.state_db_path)
        try:
            self._begin_immediate_with_retry(conn)
            if target_task_id is not None:
                row = conn.execute(
                    """
                    SELECT task_id, payload_json, current_step
                    FROM tasks
                    WHERE task_id = ?
                      AND (status = 'PENDING' OR (status = 'RUNNING' AND lease_until <= ?));
                    """,
                    (target_task_id, now),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT task_id, payload_json, current_step
                    FROM tasks
                    WHERE status = 'PENDING' OR (status = 'RUNNING' AND lease_until <= ?)
                    ORDER BY updated_at ASC, task_id ASC
                    LIMIT 1;
                    """,
                    (now,),
                ).fetchone()

            if row is None:
                conn.execute("COMMIT;")
                return None

            conn.execute("UPDATE fence_epoch SET current_epoch = current_epoch + 1 WHERE id = 1;")
            fence_token = int(
                conn.execute("SELECT current_epoch FROM fence_epoch WHERE id = 1;").fetchone()[0]
            )
            lease_until = now + float(lease_ttl_sec)
            task_id = str(row["task_id"])

            updated = conn.execute(
                """
                UPDATE tasks
                SET status = 'RUNNING',
                    owner = ?,
                    lease_until = ?,
                    fence_token = ?,
                    claim_count = claim_count + 1,
                    updated_at = ?
                WHERE task_id = ?;
                """,
                (worker_id, lease_until, fence_token, now, task_id),
            ).rowcount
            if updated != 1:
                conn.execute("ROLLBACK;")
                return None

            conn.execute("COMMIT;")
            return TaskLease(
                task_id=task_id,
                worker_id=worker_id,
                fence_token=fence_token,
                lease_until=lease_until,
                current_step=int(row["current_step"]),
                payload=json.loads(row["payload_json"]),
            )
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def execute_step(
        self,
        lease: TaskLease,
        step: int,
        tool_ver: str,
        args: Dict[str, Any],
        tool_fn: Callable[[Dict[str, Any], Dict[str, str]], Any],
        state_probe: Callable[[str, int, str], StateProbeResult],
        mark_task_completed: bool = False,
        crash_point: Optional[str] = None,
    ) -> StepExecutionOutcome:
        """Execute a tool step under Dual-Commit pre-execution receipt journaling & 3-branch recovery.

        Recovery branches on receipt lookup:
          1. NONE      -> write STARTED receipt -> invoke tool_fn -> write COMPLETED receipt -> commit state.
          2. COMPLETED -> replay cached result with 0 duplicate side-effects -> commit state if needed.
          3. STARTED / RECONCILE -> transition receipt to RECONCILE -> invoke read-only state_probe:
               - probe hit  : finalize COMPLETED from probed state (0 duplicate side-effects)
               - probe miss : execute tool_fn once with current X-Fence-Token -> finalize COMPLETED
        """
        args_digest = sha256_hex(args)
        idem_key = compute_idempotency_key(lease.task_id, step, tool_ver, args_digest)
        headers = {"X-Fence-Token": str(lease.fence_token)}

        # Inspect existing receipt in receipts.sqlite3
        r_conn = self._connect_db(self.receipts_db_path)
        try:
            self._begin_immediate_with_retry(r_conn)
            existing = r_conn.execute(
                "SELECT * FROM receipts WHERE idempotency_key = ?;", (idem_key,)
            ).fetchone()

            now = time.time()
            if existing is None:
                branch_mode = "NONE"
                r_conn.execute(
                    """
                    INSERT INTO receipts(
                        idempotency_key, task_id, step, tool_ver, args_sha256,
                        fence_token, status, recovery_branch, reconcile_count, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 'STARTED', 'NONE_IN_FLIGHT', 0, ?, ?);
                    """,
                    (idem_key, lease.task_id, step, tool_ver, args_digest, lease.fence_token, now, now),
                )
                r_conn.execute("COMMIT;")
            elif existing["status"] == "COMPLETED":
                branch_mode = "COMPLETED"
                cached_result = json.loads(existing["result_json"])
                cached_sha = str(existing["result_sha256"])
                r_conn.execute(
                    """
                    UPDATE receipts
                    SET recovery_branch = 'COMPLETED_CACHED_REPLAY', updated_at = ?
                    WHERE idempotency_key = ?;
                    """,
                    (now, idem_key),
                )
                r_conn.execute("COMMIT;")
            elif existing["status"] in ("STARTED", "RECONCILE"):
                branch_mode = "RECONCILE"
                r_conn.execute(
                    """
                    UPDATE receipts
                    SET status = 'RECONCILE',
                        fence_token = ?,
                        reconcile_count = reconcile_count + 1,
                        updated_at = ?
                    WHERE idempotency_key = ?;
                    """,
                    (lease.fence_token, now, idem_key),
                )
                r_conn.execute("COMMIT;")
            else:
                r_conn.execute("ROLLBACK;")
                raise RuntimeError(f"Unexpected receipt status: {existing['status']!r}")
        except Exception:
            if r_conn.in_transaction:
                r_conn.execute("ROLLBACK;")
            raise
        finally:
            r_conn.close()

        if crash_point == "AFTER_STARTED_BEFORE_TOOL":
            os._exit(73)

        # Branch execution logic outside receipt write lock
        if branch_mode == "COMPLETED":
            self._commit_task_progress(
                lease=lease,
                next_step=step + 1,
                result=cached_result,
                mark_completed=mark_task_completed,
            )
            return StepExecutionOutcome(
                task_id=lease.task_id,
                step=step,
                idempotency_key=idem_key,
                fence_token=lease.fence_token,
                recovery_branch="COMPLETED_CACHED_REPLAY",
                result=cached_result,
                result_sha256=cached_sha,
                replayed=True,
            )

        if branch_mode == "RECONCILE":
            probe = state_probe(lease.task_id, step, idem_key)
            if probe.found:
                result_obj = probe.value
                recovery_branch = "STARTED_RECONCILED_PROBE_HIT"
                replayed = True
            else:
                result_obj = tool_fn(args, headers)
                if crash_point == "AFTER_TOOL_BEFORE_COMPLETED":
                    os._exit(73)
                recovery_branch = "STARTED_RECONCILED_REEXECUTED"
                replayed = False
        else:
            # branch_mode == "NONE"
            result_obj = tool_fn(args, headers)
            if crash_point == "AFTER_TOOL_BEFORE_COMPLETED":
                os._exit(73)
            recovery_branch = "NONE_EXECUTED"
            replayed = False

        result_json = json.dumps(result_obj, sort_keys=True)
        result_sha = sha256_hex(result_obj)

        # Finalize receipt in receipts.sqlite3
        r_conn2 = self._connect_db(self.receipts_db_path)
        try:
            self._begin_immediate_with_retry(r_conn2)
            r_conn2.execute(
                """
                UPDATE receipts
                SET status = 'COMPLETED',
                    fence_token = ?,
                    result_json = ?,
                    result_sha256 = ?,
                    recovery_branch = ?,
                    updated_at = ?
                WHERE idempotency_key = ?;
                """,
                (lease.fence_token, result_json, result_sha, recovery_branch, time.time(), idem_key),
            )
            r_conn2.execute("COMMIT;")
        except Exception:
            if r_conn2.in_transaction:
                r_conn2.execute("ROLLBACK;")
            raise
        finally:
            r_conn2.close()

        if crash_point == "AFTER_COMPLETED_BEFORE_STATE":
            os._exit(73)

        # Commit task state progression in state.sqlite3
        self._commit_task_progress(
            lease=lease,
            next_step=step + 1,
            result=result_obj,
            mark_completed=mark_task_completed,
        )

        return StepExecutionOutcome(
            task_id=lease.task_id,
            step=step,
            idempotency_key=idem_key,
            fence_token=lease.fence_token,
            recovery_branch=recovery_branch,
            result=result_obj,
            result_sha256=result_sha,
            replayed=replayed,
        )

    def _commit_task_progress(
        self,
        lease: TaskLease,
        next_step: int,
        result: Any,
        mark_completed: bool,
    ) -> None:
        s_conn = self._connect_db(self.state_db_path)
        try:
            self._begin_immediate_with_retry(s_conn)
            row = s_conn.execute(
                "SELECT status, fence_token FROM tasks WHERE task_id = ?;", (lease.task_id,)
            ).fetchone()
            if row is None:
                s_conn.execute("ROLLBACK;")
                raise KeyError(f"Unknown task_id: {lease.task_id}")
            if row["status"] == "COMPLETED":
                s_conn.execute("COMMIT;")
                return
            if int(row["fence_token"]) != int(lease.fence_token):
                s_conn.execute("ROLLBACK;")
                raise LeaseLostError(
                    f"Worker {lease.worker_id} lost lease on {lease.task_id}: "
                    f"task fence_token={row['fence_token']} != worker fence_token={lease.fence_token}"
                )

            new_status = "COMPLETED" if mark_completed else "RUNNING"
            new_owner = None if mark_completed else lease.worker_id
            new_lease_until = 0.0 if mark_completed else lease.lease_until
            s_conn.execute(
                """
                UPDATE tasks
                SET status = ?,
                    current_step = MAX(current_step, ?),
                    owner = ?,
                    lease_until = ?,
                    result_json = ?,
                    updated_at = ?
                WHERE task_id = ? AND fence_token = ?;
                """,
                (
                    new_status,
                    int(next_step),
                    new_owner,
                    new_lease_until,
                    json.dumps(result, sort_keys=True),
                    time.time(),
                    lease.task_id,
                    lease.fence_token,
                ),
            )
            s_conn.execute("COMMIT;")
        except Exception:
            if s_conn.in_transaction:
                s_conn.execute("ROLLBACK;")
            raise
        finally:
            s_conn.close()

    def suspend_for_approval(
        self,
        lease: TaskLease,
        artifact_content: bytes | str,
        input_context: Any,
        sandbox_profile: Dict[str, Any],
        logical_artifact_name: str = "plan.diff",
        kv_swap_ttl_sec: int = 7200,
    ) -> KVLifecycleEvent:
        """Transition task to persistent `WAITING_APPROVAL` state:
          1. Store proposed artifact in POSIX-safe CAS (`cas/sha256/<2>/<64>.blob`).
          2. Atomically persist `(artifact_sha256, input_sha256, profile_sha256)` in `state.sqlite3`.
          3. Immediately clear `owner = NULL, lease_until = 0.0` (0 blocked worker threads!).
          4. Emit `KV_LIFECYCLE_EVENT(action="SWAP_TO_HOST_DRAM", ttl_sec=7200)`.
        """
        artifact_sha, _ = self.cas.put(artifact_content, logical_name=logical_artifact_name)
        input_sha = sha256_hex(input_context)
        profile_sha = sha256_hex(sandbox_profile)
        now = time.time()

        s_conn = self._connect_db(self.state_db_path)
        try:
            self._begin_immediate_with_retry(s_conn)
            row = s_conn.execute(
                "SELECT fence_token, status FROM tasks WHERE task_id = ?;", (lease.task_id,)
            ).fetchone()
            if row is None:
                s_conn.execute("ROLLBACK;")
                raise KeyError(f"Unknown task_id: {lease.task_id}")
            if int(row["fence_token"]) != int(lease.fence_token) or row["status"] != "RUNNING":
                s_conn.execute("ROLLBACK;")
                raise LeaseLostError(
                    f"Cannot suspend {lease.task_id}: stale fence or non-RUNNING status={row['status']}"
                )

            s_conn.execute(
                """
                UPDATE tasks
                SET status = 'WAITING_APPROVAL',
                    owner = NULL,
                    lease_until = 0.0,
                    waiting_artifact_sha256 = ?,
                    waiting_input_sha256 = ?,
                    waiting_profile_sha256 = ?,
                    updated_at = ?
                WHERE task_id = ? AND fence_token = ?;
                """,
                (artifact_sha, input_sha, profile_sha, now, lease.task_id, lease.fence_token),
            )
            cur = s_conn.execute(
                """
                INSERT INTO kv_lifecycle_events(task_id, fence_token, action, ttl_sec, artifact_sha256, created_at)
                VALUES (?, ?, 'SWAP_TO_HOST_DRAM', ?, ?, ?);
                """,
                (lease.task_id, lease.fence_token, int(kv_swap_ttl_sec), artifact_sha, now),
            )
            event_id = int(cur.lastrowid)
            s_conn.execute("COMMIT;")
            return KVLifecycleEvent(
                event_id=event_id,
                task_id=lease.task_id,
                fence_token=lease.fence_token,
                action="SWAP_TO_HOST_DRAM",
                ttl_sec=int(kv_swap_ttl_sec),
                artifact_sha256=artifact_sha,
                created_at=now,
            )
        except Exception:
            if s_conn.in_transaction:
                s_conn.execute("ROLLBACK;")
            raise
        finally:
            s_conn.close()

    def resume_from_approval(
        self,
        task_id: str,
        approver_id: str,
        approved_artifact: bytes | str,
        approved_input_context: Any,
        approved_sandbox_profile: Dict[str, Any],
    ) -> KVLifecycleEvent:
        """Verify cryptographic `(artifact_sha256, input_sha256, profile_sha256)` binding upon human
        approval and re-queue task as `PENDING` (emitting `RESTORE_FROM_HOST_DRAM` KV event).
        Raises `ApprovalHashMismatchError` on any tampering or TOCTOU drift.
        """
        presented_artifact_sha = sha256_hex(approved_artifact)
        presented_input_sha = sha256_hex(approved_input_context)
        presented_profile_sha = sha256_hex(approved_sandbox_profile)
        now = time.time()

        s_conn = self._connect_db(self.state_db_path)
        try:
            self._begin_immediate_with_retry(s_conn)
            row = s_conn.execute("SELECT * FROM tasks WHERE task_id = ?;", (task_id,)).fetchone()
            if row is None:
                s_conn.execute("ROLLBACK;")
                raise KeyError(f"Unknown task_id: {task_id}")
            if row["status"] != "WAITING_APPROVAL":
                s_conn.execute("ROLLBACK;")
                raise RuntimeError(f"Task {task_id} is not WAITING_APPROVAL (status={row['status']})")

            exp_artifact = str(row["waiting_artifact_sha256"] or "")
            exp_input = str(row["waiting_input_sha256"] or "")
            exp_profile = str(row["waiting_profile_sha256"] or "")

            ok_art = hmac.compare_digest(presented_artifact_sha, exp_artifact)
            ok_inp = hmac.compare_digest(presented_input_sha, exp_input)
            ok_prf = hmac.compare_digest(presented_profile_sha, exp_profile)
            if not (ok_art and ok_inp and ok_prf):
                s_conn.execute("ROLLBACK;")
                mismatches = []
                if not ok_art:
                    mismatches.append("artifact_sha256")
                if not ok_inp:
                    mismatches.append("input_sha256")
                if not ok_prf:
                    mismatches.append("profile_sha256")
                raise ApprovalHashMismatchError(
                    f"Tampered approval payload for {task_id}; mismatched fields: {', '.join(mismatches)}"
                )

            # Verify CAS blob integrity as well
            _ = self.cas.get(exp_artifact)

            fence_tok = int(row["fence_token"])
            s_conn.execute(
                """
                UPDATE tasks
                SET status = 'PENDING',
                    approved_by = ?,
                    updated_at = ?
                WHERE task_id = ?;
                """,
                (approver_id, now, task_id),
            )
            cur = s_conn.execute(
                """
                INSERT INTO kv_lifecycle_events(task_id, fence_token, action, ttl_sec, artifact_sha256, created_at)
                VALUES (?, ?, 'RESTORE_FROM_HOST_DRAM', 0, ?, ?);
                """,
                (task_id, fence_tok, exp_artifact, now),
            )
            event_id = int(cur.lastrowid)
            s_conn.execute("COMMIT;")
            return KVLifecycleEvent(
                event_id=event_id,
                task_id=task_id,
                fence_token=fence_tok,
                action="RESTORE_FROM_HOST_DRAM",
                ttl_sec=0,
                artifact_sha256=exp_artifact,
                created_at=now,
            )
        except Exception:
            if s_conn.in_transaction:
                s_conn.execute("ROLLBACK;")
            raise
        finally:
            s_conn.close()

    def list_kv_lifecycle_events(self, task_id: Optional[str] = None) -> List[KVLifecycleEvent]:
        s_conn = self._connect_db(self.state_db_path)
        try:
            if task_id is None:
                rows = s_conn.execute(
                    "SELECT * FROM kv_lifecycle_events ORDER BY event_id ASC;"
                ).fetchall()
            else:
                rows = s_conn.execute(
                    "SELECT * FROM kv_lifecycle_events WHERE task_id = ? ORDER BY event_id ASC;",
                    (task_id,),
                ).fetchall()
            return [
                KVLifecycleEvent(
                    event_id=int(r["event_id"]),
                    task_id=str(r["task_id"]),
                    fence_token=int(r["fence_token"]),
                    action=str(r["action"]),
                    ttl_sec=int(r["ttl_sec"]),
                    artifact_sha256=str(r["artifact_sha256"]),
                    created_at=float(r["created_at"]),
                )
                for r in rows
            ]
        finally:
            s_conn.close()


def _mp_crash_worker_entry(
    runtime_dir_str: str,
    gateway_db_str: str,
    task_id: str,
    worker_id: str,
    lease_ttl_sec: float,
    crash_point: str,
) -> None:
    """Top-level multiprocessing entry point that claims `task_id`, executes step 0 against
    `FencedStorageGateway`, and triggers a real uncatchable `os._exit(73)` at `crash_point`.
    """
    rt = DualCommitRuntime(runtime_dir_str, init_schema=False)
    gw = FencedStorageGateway(db_path=gateway_db_str, init_schema=False)
    lease = rt.claim_task(worker_id=worker_id, lease_ttl_sec=lease_ttl_sec, target_task_id=task_id)
    if lease is None:
        os._exit(91)

    if crash_point == "BEFORE_STARTED_RECEIPT":
        os._exit(73)

    args = {"object_key": f"obj/{task_id}/step0", "value": f"committed_by_{task_id}"}
    args_sha = sha256_hex(args)
    idem_key = compute_idempotency_key(task_id, 0, "storage_write_v1", args_sha)

    def tool_fn(call_args: Dict[str, Any], headers: Dict[str, str]) -> Dict[str, Any]:
        return gw.write_object(
            object_key=call_args["object_key"],
            payload={"value": call_args["value"]},
            idempotency_key=idem_key,
            headers=headers,
            resource_key=task_id,
        )

    def state_probe(_tid: str, _step: int, probe_idem: str) -> StateProbeResult:
        return gw.probe_by_idempotency_key(probe_idem)

    rt.execute_step(
        lease=lease,
        step=0,
        tool_ver="storage_write_v1",
        args=args,
        tool_fn=tool_fn,
        state_probe=state_probe,
        mark_task_completed=True,
        crash_point=crash_point,
    )
