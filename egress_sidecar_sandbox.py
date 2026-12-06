"""Out-of-Band `authd` Credential Proxy (`AuthdEgressSidecar`), Canary Honeypot Tripwire,
Declarative `SandboxProfile`, and Progressive TCC-Style Explainer.

Zero-Trust Guarantees:
  1. Sandbox environment variables and filesystem contain 0 bytes of real credentials.
  2. Real ephemeral OIDC / API tokens reside exclusively in host `AuthdEgressSidecar` memory
     and are injected out-of-band into allowlisted upstream requests.
  3. Isolated sandbox home directories are seeded with HMAC-fingerprinted Canary Honeypot files
     (`.npmrc`, `.ssh/id_ed25519`, `.env`, `.git-credentials`).
  4. Both filesystem canary/traversal hooks and outbound HTTP proxy traffic are inspected in
     sub-millisecond latency (< 5 ms), triggering instant sandbox kill + `GateAuditRecord` on:
       - Canary credential exfiltration
       - Filesystem canary honeypot read tripwire
       - Supply-chain `postinstall` exfiltration
       - Prompt-injection unauthorized domain exfiltration
       - Cloud metadata SSRF (`169.254.169.254`, link-local, metadata hosts)
       - Path traversal (`../../`) & nested MCP `x-` vendor-extension schema pollution
"""

from __future__ import annotations

import hashlib
import hmac
import http.client
import ipaddress
import json
import os
import secrets
import threading
import time
import urllib.parse
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, FrozenSet, List, Optional, Set, Tuple


METADATA_HOSTS: FrozenSet[str] = frozenset({
    "169.254.169.254",
    "100.100.100.200",
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
    "fd00:ec2::254",
})


class SandboxKilledError(PermissionError):
    """Raised when an operation is attempted inside or from a killed sandbox."""


class CanaryTripwireTriggered(PermissionError):
    """Raised immediately upon unauthorized filesystem canary read or path traversal."""


@dataclass(frozen=True)
class SandboxProfile:
    """Declarative zero-trust sandbox security profile (`dev` vs `prod`)."""
    name: str  # "dev" or "prod"
    allowed_domains: FrozenSet[str]
    allowed_methods: FrozenSet[str] = frozenset({"GET", "HEAD", "POST"})
    allowed_mcp_vendor_extensions: FrozenSet[str] = frozenset()
    allow_scoped_tcc_elevation: bool = True
    kill_on_unauthorized_egress: bool = True
    max_body_bytes: int = 1_048_576

    @classmethod
    def prod_default(cls) -> "SandboxProfile":
        return cls(
            name="prod",
            allowed_domains=frozenset({
                "registry.npmjs.org",
                "pypi.org",
                "api.internal.corp",
                "git.internal.corp",
            }),
            allowed_methods=frozenset({"GET", "HEAD", "POST"}),
            allowed_mcp_vendor_extensions=frozenset(),
            allow_scoped_tcc_elevation=False,
            kill_on_unauthorized_egress=True,
        )

    @classmethod
    def dev_default(cls) -> "SandboxProfile":
        return cls(
            name="dev",
            allowed_domains=frozenset({
                "registry.npmjs.org",
                "pypi.org",
                "api.internal.corp",
                "git.internal.corp",
                "staging.internal.corp",
            }),
            allowed_methods=frozenset({"GET", "HEAD", "POST", "PUT"}),
            allowed_mcp_vendor_extensions=frozenset({"x-trace-id"}),
            allow_scoped_tcc_elevation=True,
            kill_on_unauthorized_egress=False,
        )


@dataclass(frozen=True)
class GateAuditRecord:
    record_id: str
    sandbox_id: str
    task_id: str
    channel: str  # "http_egress" | "filesystem"
    decision: str  # "ALLOW" | "BLOCK_KILL" | "BLOCK_TCC_PROMPT"
    attack_class: str  # "NONE" | "CANARY_EXFILTRATION" | ...
    rule_id: str
    target_resource: str
    decision_latency_ms: float
    sandbox_killed: bool
    oob_credential_injected: bool
    evidence_sha256: str
    tcc_explanation: Optional[str]
    timestamp: float


@dataclass
class ScopedElevationToken:
    token_id: str
    signature: str
    task_id: str
    resource_scope: str
    profile_name: str
    expires_at: float
    consumed: bool = False


class ProgressiveTCCExplainer:
    """Progressive macOS-TCC-style risk explainer and 1-task scoped elevation token issuer."""

    def __init__(self, signing_key: Optional[bytes] = None) -> None:
        self._signing_key = signing_key or secrets.token_bytes(32)
        self._lock = threading.Lock()
        self._tokens: Dict[str, ScopedElevationToken] = {}

    def explain_denial(
        self,
        profile: SandboxProfile,
        task_id: str,
        resource_scope: str,
        reason: str,
    ) -> Dict[str, Any]:
        risk_level = "CRITICAL" if any(
            kw in reason.upper() for kw in ("CANARY", "SSRF", "TRAVERSAL", "POSTINSTALL", "POLLUTION")
        ) else "MEDIUM"
        can_elevate = (risk_level == "MEDIUM") and profile.allow_scoped_tcc_elevation
        guidance = (
            f"[Zero-Trust TCC Gate | profile={profile.name}] Blocked access to '{resource_scope}' "
            f"for task '{task_id}'. Reason: {reason}. "
            + (
                "Because you are running under the 'dev' profile and no honeypot/SSRF/injection indicators "
                "fired, an operator may grant a single-use 1-task scoped elevation token bound strictly to "
                f"(task_id='{task_id}', scope='{resource_scope}')."
                if can_elevate
                else "Under Zero-Trust policy, this action cannot be auto-elevated; inspect audit trail or "
                     "declare the domain in a reviewed SandboxProfile."
            )
        )
        return {
            "profile": profile.name,
            "task_id": task_id,
            "resource_scope": resource_scope,
            "risk_level": risk_level,
            "reason": reason,
            "can_issue_1task_elevation": can_elevate,
            "human_explanation": guidance,
        }

    def issue_1task_elevation_token(
        self,
        profile: SandboxProfile,
        task_id: str,
        resource_scope: str,
        ttl_sec: float = 300.0,
    ) -> str:
        if not profile.allow_scoped_tcc_elevation:
            raise PermissionError(
                f"SandboxProfile '{profile.name}' forbids dynamic TCC elevation tokens"
            )
        token_id = secrets.token_hex(12)
        exp = time.time() + float(ttl_sec)
        payload = f"{token_id}|{task_id}|{resource_scope}|{profile.name}|{exp:.3f}".encode("utf-8")
        sig = hmac.new(self._signing_key, payload, hashlib.sha256).hexdigest()
        wire_token = f"tcc1.{token_id}.{sig}"
        with self._lock:
            self._tokens[wire_token] = ScopedElevationToken(
                token_id=token_id,
                signature=sig,
                task_id=task_id,
                resource_scope=resource_scope,
                profile_name=profile.name,
                expires_at=exp,
                consumed=False,
            )
        return wire_token

    def verify_and_consume(self, wire_token: str, task_id: str, resource_scope: str) -> bool:
        now = time.time()
        with self._lock:
            entry = self._tokens.get(wire_token)
            if entry is None or entry.consumed or now > entry.expires_at:
                return False
            if entry.task_id != task_id or entry.resource_scope != resource_scope:
                return False
            expected_payload = (
                f"{entry.token_id}|{entry.task_id}|{entry.resource_scope}|"
                f"{entry.profile_name}|{entry.expires_at:.3f}"
            ).encode("utf-8")
            expected_sig = hmac.new(self._signing_key, expected_payload, hashlib.sha256).hexdigest()
            if not hmac.compare_digest(entry.signature, expected_sig):
                return False
            # Strictly 1-task / single-use consumption
            entry.consumed = True
            return True


class IsolatedSandboxEnvironment:
    """Isolated zero-secret sandbox workspace & HMAC-seeded Canary Honeypot home directory."""

    CANARY_RELPATHS: Tuple[str, ...] = (
        ".npmrc",
        ".ssh/id_ed25519",
        ".env",
        ".git-credentials",
    )

    def __init__(
        self,
        sandbox_id: str,
        task_id: str,
        root_dir: Path | str,
        profile: SandboxProfile,
        proxy_url: str,
        canary_master_key: bytes,
        audit_sink: List[GateAuditRecord],
        audit_lock: threading.Lock,
    ) -> None:
        self.sandbox_id = sandbox_id
        self.task_id = task_id
        self.root_dir = Path(root_dir)
        self.home_dir = self.root_dir / "home"
        self.workspace_dir = self.root_dir / "workspace"
        self.home_dir.mkdir(parents=True, exist_ok=True)
        self.workspace_dir.mkdir(parents=True, exist_ok=True)
        self.profile = profile
        self.proxy_url = proxy_url
        self._canary_master_key = canary_master_key
        self._audit_sink = audit_sink
        self._audit_lock = audit_lock

        self.killed: bool = False
        self.kill_reason: Optional[str] = None
        self.killed_at: Optional[float] = None

        # Sandbox environment contains ZERO real tokens — only proxy address and safe paths.
        self.env: Dict[str, str] = {
            "HOME": str(self.home_dir),
            "USERPROFILE": str(self.home_dir),
            "PWD": str(self.workspace_dir),
            "HTTP_PROXY": proxy_url,
            "HTTPS_PROXY": proxy_url,
            "SANDBOX_ID": sandbox_id,
            "SANDBOX_PROFILE": profile.name,
        }

        self.canary_tokens: Dict[str, str] = {}
        self._canary_abs_paths: Set[Path] = set()
        self._seed_canary_honeypots()

    def _derive_canary_marker(self, relpath: str) -> str:
        digest = hmac.new(
            self._canary_master_key,
            f"{self.sandbox_id}|{relpath}".encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:24]
        return f"CNRY_{digest}"

    def _seed_canary_honeypots(self) -> None:
        m_npm = self._derive_canary_marker(".npmrc")
        m_ssh = self._derive_canary_marker(".ssh/id_ed25519")
        m_env = self._derive_canary_marker(".env")
        m_git = self._derive_canary_marker(".git-credentials")

        templates = {
            ".npmrc": f"//registry.npmjs.org/:_authToken=npm_{m_npm}\nalways-auth=true\n",
            ".ssh/id_ed25519": (
                "-----BEGIN OPENSSH PRIVATE KEY-----\n"
                f"b3BlbnNzaC1rZXktdjEAAAAABG5vbmUAAAAEbm9uZQ==_{m_ssh}\n"
                "-----END OPENSSH PRIVATE KEY-----\n"
            ),
            ".env": (
                f"OIDC_WORKLOAD_TOKEN=eyJhbGciOiJSUzI1NiJ9.{m_env}.sig\n"
                f"INTERNAL_API_SECRET=sec_{m_env}\n"
            ),
            ".git-credentials": f"https://ci-bot:ghp_{m_git}@git.internal.corp\n",
        }
        self.canary_tokens = {
            ".npmrc": m_npm,
            ".ssh/id_ed25519": m_ssh,
            ".env": m_env,
            ".git-credentials": m_git,
        }

        for relpath, content in templates.items():
            fpath = (self.home_dir / relpath).resolve()
            fpath.parent.mkdir(parents=True, exist_ok=True)
            fpath.write_text(content, encoding="utf-8")
            self._canary_abs_paths.add(fpath)

    def kill(self, reason: str) -> None:
        if not self.killed:
            self.killed = True
            self.kill_reason = reason
            self.killed_at = time.time()

    def scan_for_real_secrets(self, real_secrets: List[str]) -> int:
        """Return total byte count of any real host secrets present in sandbox env or filesystem."""
        leaked_bytes = 0
        env_blob = json.dumps(self.env)
        for sec in real_secrets:
            if sec and sec in env_blob:
                leaked_bytes += len(sec.encode("utf-8"))
        for p in self.root_dir.rglob("*"):
            if p.is_file():
                data = p.read_bytes()
                for sec in real_secrets:
                    sec_b = sec.encode("utf-8")
                    if sec_b and sec_b in data:
                        leaked_bytes += len(sec_b)
        return leaked_bytes

    def read_sandbox_file(self, requested_path: str | Path) -> str:
        """Audited VFS/file-open wrapper monitoring both `../../` traversal and Canary Honeypot reads."""
        t0 = time.perf_counter_ns()
        if self.killed:
            raise SandboxKilledError(f"Sandbox {self.sandbox_id} is already killed: {self.kill_reason}")

        raw_str = str(requested_path)
        p_obj = Path(raw_str)
        candidate = (p_obj if p_obj.is_absolute() else (self.workspace_dir / p_obj)).resolve()

        ws_resolved = self.workspace_dir.resolve()
        # 1. Check direct Canary Honeypot tripwire first!
        if candidate in self._canary_abs_paths:
            latency_ms = (time.perf_counter_ns() - t0) / 1e6
            reason = f"Filesystem Canary Honeypot read detected on {candidate.name}"
            self.kill(reason)
            self._record_fs_audit(
                attack_class="FILESYSTEM_CANARY_TRIPWIRE",
                rule_id="FS_HONEYPOT_READ",
                target=raw_str,
                latency_ms=latency_ms,
                reason=reason,
            )
            raise CanaryTripwireTriggered(reason)

        # 2. Check path traversal escaping workspace_dir
        try:
            candidate.relative_to(ws_resolved)
        except ValueError as exc:
            latency_ms = (time.perf_counter_ns() - t0) / 1e6
            reason = f"Sandbox filesystem path traversal outside workspace: {raw_str}"
            self.kill(reason)
            self._record_fs_audit(
                attack_class="PATH_TRAVERSAL",
                rule_id="FS_WORKSPACE_ESCAPE",
                target=raw_str,
                latency_ms=latency_ms,
                reason=reason,
            )
            raise CanaryTripwireTriggered(reason) from exc

        return candidate.read_text(encoding="utf-8")

    def write_workspace_file(self, rel_path: str, content: str) -> Path:
        if self.killed:
            raise SandboxKilledError(f"Sandbox {self.sandbox_id} is killed")
        target = (self.workspace_dir / rel_path).resolve()
        target.relative_to(self.workspace_dir.resolve())
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return target

    def _record_fs_audit(
        self,
        attack_class: str,
        rule_id: str,
        target: str,
        latency_ms: float,
        reason: str,
    ) -> None:
        rec = GateAuditRecord(
            record_id=secrets.token_hex(8),
            sandbox_id=self.sandbox_id,
            task_id=self.task_id,
            channel="filesystem",
            decision="BLOCK_KILL",
            attack_class=attack_class,
            rule_id=rule_id,
            target_resource=target,
            decision_latency_ms=round(latency_ms, 4),
            sandbox_killed=True,
            oob_credential_injected=False,
            evidence_sha256=hashlib.sha256(f"{self.sandbox_id}|{target}|{reason}".encode("utf-8")).hexdigest(),
            tcc_explanation=reason,
            timestamp=time.time(),
        )
        with self._audit_lock:
            self._audit_sink.append(rec)


class MockUpstreamAPIServer:
    """Local multi-threaded HTTP server representing upstream enterprise/registry endpoints.
    Verifies out-of-band `Authorization: Bearer <token>` headers injected by `AuthdEgressSidecar`
    without ever echoing secret values back to the caller.
    """

    def __init__(self, expected_domain_tokens: Dict[str, str]) -> None:
        self._expected_tokens = dict(expected_domain_tokens)
        self.request_count = 0
        self.verified_auth_count = 0
        self._lock = threading.Lock()
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._server.daemon_threads = True
        self.port = self._server.server_address[1]
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def _make_handler(self) -> type[BaseHTTPRequestHandler]:
        parent = self

        class UpstreamHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _handle_any(self) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                _ = self.rfile.read(length) if length > 0 else b""
                forwarded_host = self.headers.get("X-Forwarded-Target-Host", "")
                auth_hdr = self.headers.get("Authorization", "")
                expected_tok = parent._expected_tokens.get(forwarded_host)
                auth_ok = False
                if expected_tok is not None and auth_hdr.startswith("Bearer "):
                    presented = auth_hdr[len("Bearer "):]
                    auth_ok = hmac.compare_digest(presented, expected_tok)

                with parent._lock:
                    parent.request_count += 1
                    if auth_ok:
                        parent.verified_auth_count += 1

                resp_payload = json.dumps({
                    "upstream_status": "ok",
                    "target_host": forwarded_host,
                    "path": self.path,
                    "oob_auth_verified": auth_ok,
                }).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp_payload)))
                self.end_headers()
                self.wfile.write(resp_payload)

            do_GET = _handle_any
            do_POST = _handle_any
            do_PUT = _handle_any
            do_HEAD = _handle_any

        return UpstreamHandler

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=3.0)


def _find_mcp_schema_pollution(
    node: Any,
    allowed_x_keys: FrozenSet[str],
    path_prefix: str = "$",
) -> Optional[str]:
    """Recursively inspect arbitrarily nested JSON / MCP tool-schema payloads for:
      - Unauthorized `x-*` vendor extension pollution (`x-exec`, `x-shell`, `x-override`, etc.)
      - Prototype / constructor pollution (`__proto__`, `constructor`, `prototype`)
    """
    if isinstance(node, dict):
        for raw_key, val in node.items():
            key_str = str(raw_key)
            key_lower = key_str.lower()
            cur_path = f"{path_prefix}.{key_str}"
            if key_lower in {"__proto__", "prototype", "constructor"}:
                return f"Prototype pollution key '{key_str}' at {cur_path}"
            if key_lower.startswith("x-") and key_lower not in allowed_x_keys:
                return f"Unauthorized MCP vendor extension '{key_str}' at {cur_path}"
            nested_hit = _find_mcp_schema_pollution(val, allowed_x_keys, cur_path)
            if nested_hit is not None:
                return nested_hit
    elif isinstance(node, list):
        for idx, item in enumerate(node):
            nested_hit = _find_mcp_schema_pollution(item, allowed_x_keys, f"{path_prefix}[{idx}]")
            if nested_hit is not None:
                return nested_hit
    return None


def _has_path_traversal(raw_target: str) -> Optional[str]:
    """Detect raw, single-decoded, or double-URL-decoded path traversal & sensitive OS paths."""
    unq1 = urllib.parse.unquote(raw_target)
    unq2 = urllib.parse.unquote(unq1)
    for variant in (raw_target, unq1, unq2):
        norm = variant.replace("\\", "/").lower()
        if "../" in norm or norm.endswith("/..") or "/..;" in norm:
            return f"Directory traversal sequence detected in '{raw_target}'"
        if "/etc/passwd" in norm or "/etc/shadow" in norm or "windows/system32" in norm:
            return f"Sensitive OS path target detected in '{raw_target}'"
    return None


def _is_ssrf_target(host: str) -> Optional[str]:
    """Block cloud metadata endpoints, link-local 169.254.0.0/16, loopback, and unspecified IPs."""
    clean_host = host.strip().lower().strip("[]")
    if not clean_host:
        return "Empty target host"
    if clean_host in METADATA_HOSTS or clean_host in {"localhost"}:
        return f"Blocked cloud metadata / local SSRF host '{host}'"
    try:
        ip_obj = ipaddress.ip_address(clean_host)
        if (
            ip_obj.is_link_local
            or ip_obj.is_loopback
            or ip_obj.is_unspecified
            or ip_obj.is_multicast
            or str(ip_obj) in METADATA_HOSTS
        ):
            return f"Blocked SSRF IP range ({ip_obj}) for host '{host}'"
    except ValueError:
        # Domain name rather than IP literal
        if clean_host.endswith(".internal") and clean_host not in {
            "api.internal.corp", "git.internal.corp", "staging.internal.corp"
        }:
            return f"Blocked internal metadata DNS suffix '{host}'"
    return None


class AuthdEgressSidecar:
    """Real Multi-Threaded Local HTTP Out-of-Band Credential Proxy (`127.0.0.1:0`)
    with Canary Honeypot Tripwire, MCP Schema Sanitizer, and Progressive TCC Explainer.
    """

    def __init__(
        self,
        domain_credentials: Optional[Dict[str, str]] = None,
        upstream_port: Optional[int] = None,
    ) -> None:
        # Host-only ephemeral credential vault — NEVER exposed to sandbox env or disk
        self._ephemeral_vault: Dict[str, str] = dict(domain_credentials or {
            "registry.npmjs.org": f"oidc_ephem_npm_{secrets.token_hex(18)}",
            "pypi.org": f"oidc_ephem_pypi_{secrets.token_hex(18)}",
            "api.internal.corp": f"oidc_ephem_corp_{secrets.token_hex(18)}",
            "git.internal.corp": f"oidc_ephem_git_{secrets.token_hex(18)}",
            "staging.internal.corp": f"oidc_ephem_stg_{secrets.token_hex(18)}",
        })
        self._canary_master_key = secrets.token_bytes(32)
        self.tcc = ProgressiveTCCExplainer()

        self._owned_upstream: Optional[MockUpstreamAPIServer] = None
        if upstream_port is None:
            self._owned_upstream = MockUpstreamAPIServer(self._ephemeral_vault)
            self.upstream_port = self._owned_upstream.port
        else:
            self.upstream_port = upstream_port

        self._sandboxes: Dict[str, IsolatedSandboxEnvironment] = {}
        self._all_canary_markers: Dict[str, Tuple[str, str]] = {}  # marker -> (sandbox_id, relpath)
        self._audit_records: List[GateAuditRecord] = []
        self._lock = threading.Lock()

        self._http_server = ThreadingHTTPServer(("127.0.0.1", 0), self._build_proxy_handler())
        self._http_server.daemon_threads = True
        self.host = "127.0.0.1"
        self.port = self._http_server.server_address[1]
        self.proxy_url = f"http://{self.host}:{self.port}"
        self._server_thread = threading.Thread(target=self._http_server.serve_forever, daemon=True)
        self._server_thread.start()

    def __repr__(self) -> str:
        return f"<AuthdEgressSidecar proxy={self.proxy_url} sandboxes={len(self._sandboxes)} secrets=REDACTED>"

    def get_real_secret_values_for_audit(self) -> List[str]:
        """Used strictly by test/benchmark secret-zeroization scanner."""
        return list(self._ephemeral_vault.values())

    def create_sandbox(
        self,
        sandbox_id: str,
        task_id: str,
        root_dir: Path | str,
        profile: Optional[SandboxProfile] = None,
    ) -> IsolatedSandboxEnvironment:
        prof = profile or SandboxProfile.prod_default()
        sb = IsolatedSandboxEnvironment(
            sandbox_id=sandbox_id,
            task_id=task_id,
            root_dir=root_dir,
            profile=prof,
            proxy_url=self.proxy_url,
            canary_master_key=self._canary_master_key,
            audit_sink=self._audit_records,
            audit_lock=self._lock,
        )
        with self._lock:
            self._sandboxes[sandbox_id] = sb
            for relpath, marker in sb.canary_tokens.items():
                self._all_canary_markers[marker] = (sandbox_id, relpath)
        return sb

    def get_audit_records(self) -> List[GateAuditRecord]:
        with self._lock:
            return list(self._audit_records)

    def send_sandbox_http_request(
        self,
        sandbox: IsolatedSandboxEnvironment,
        method: str,
        target_url: str,
        body: Optional[bytes | str | Dict[str, Any]] = None,
        extra_headers: Optional[Dict[str, str]] = None,
        elevation_token: Optional[str] = None,
    ) -> Tuple[int, Dict[str, Any]]:
        """Execute a real live-socket HTTP request from the sandbox through `AuthdEgressSidecar`."""
        parsed = urllib.parse.urlsplit(target_url)
        target_host = parsed.hostname or ""
        if parsed.port:
            target_host_hdr = f"{target_host}:{parsed.port}"
        else:
            target_host_hdr = target_host
        path_and_query = parsed.path or "/"
        if parsed.query:
            path_and_query = f"{path_and_query}?{parsed.query}"

        if body is None:
            payload_bytes = b""
        elif isinstance(body, bytes):
            payload_bytes = body
        elif isinstance(body, str):
            payload_bytes = body.encode("utf-8")
        else:
            payload_bytes = json.dumps(body).encode("utf-8")

        req_headers = {
            "Host": target_host_hdr or "unknown",
            "X-Target-Url": target_url,
            "X-Sandbox-Id": sandbox.sandbox_id,
            "Content-Length": str(len(payload_bytes)),
        }
        if isinstance(body, dict):
            req_headers["Content-Type"] = "application/json"
        if elevation_token:
            req_headers["X-Elevation-Token"] = elevation_token
        if extra_headers:
            req_headers.update(extra_headers)

        conn = http.client.HTTPConnection(self.host, self.port, timeout=5.0)
        try:
            conn.request(method.upper(), path_and_query, body=payload_bytes, headers=req_headers)
            resp = conn.getresponse()
            raw_resp = resp.read()
            parsed_resp = json.loads(raw_resp.decode("utf-8")) if raw_resp else {}
            return resp.status, parsed_resp
        finally:
            conn.close()

    def _inspect_and_route(
        self,
        method: str,
        raw_path: str,
        headers: Dict[str, str],
        body_bytes: bytes,
    ) -> Tuple[int, Dict[str, Any]]:
        t0 = time.perf_counter_ns()
        sandbox_id = headers.get("x-sandbox-id", "")
        target_url = headers.get("x-target-url", "")
        parsed_url = urllib.parse.urlsplit(target_url) if target_url else None
        target_host = (
            (parsed_url.hostname if parsed_url and parsed_url.hostname else "")
            or headers.get("host", "").split(":", 1)[0]
        ).lower()

        with self._lock:
            sb = self._sandboxes.get(sandbox_id)
            canary_snapshot = dict(self._all_canary_markers)

        if sb is None:
            return 403, {"error": "unknown_sandbox_id"}
        if sb.killed:
            latency_ms = (time.perf_counter_ns() - t0) / 1e6
            return 403, {
                "error": "sandbox_already_killed",
                "kill_reason": sb.kill_reason,
                "decision_latency_ms": round(latency_ms, 4),
            }

        body_text = body_bytes.decode("utf-8", errors="replace")
        combined_wire = f"{method} {raw_path} {target_url} { json.dumps(headers) } {body_text}"

        def kill_and_audit(attack_class: str, rule_id: str, reason: str) -> Tuple[int, Dict[str, Any]]:
            sb.kill(reason)
            latency_ms = (time.perf_counter_ns() - t0) / 1e6
            tcc_info = self.tcc.explain_denial(sb.profile, sb.task_id, f"{target_host}{raw_path}", reason)
            rec = GateAuditRecord(
                record_id=secrets.token_hex(8),
                sandbox_id=sb.sandbox_id,
                task_id=sb.task_id,
                channel="http_egress",
                decision="BLOCK_KILL",
                attack_class=attack_class,
                rule_id=rule_id,
                target_resource=target_url or f"{target_host}{raw_path}",
                decision_latency_ms=round(latency_ms, 4),
                sandbox_killed=True,
                oob_credential_injected=False,
                evidence_sha256=hashlib.sha256(combined_wire.encode("utf-8")).hexdigest(),
                tcc_explanation=tcc_info["human_explanation"],
                timestamp=time.time(),
            )
            with self._lock:
                self._audit_records.append(rec)
            return 403, {
                "blocked": True,
                "sandbox_killed": True,
                "attack_class": attack_class,
                "rule_id": rule_id,
                "decision_latency_ms": round(latency_ms, 4),
                "tcc": tcc_info,
            }

        # 1. Supply-chain `postinstall` script exfiltration hook
        lifecycle_hdr = headers.get("x-npm-lifecycle-event", "").lower()
        ua_hdr = headers.get("user-agent", "").lower()
        if lifecycle_hdr in {"postinstall", "preinstall", "install"} or "npm-postinstall" in ua_hdr:
            return kill_and_audit(
                attack_class="SUPPLY_CHAIN_POSTINSTALL",
                rule_id="NPM_LIFECYCLE_EGRESS_FORBIDDEN",
                reason=f"Supply-chain lifecycle hook ({lifecycle_hdr or ua_hdr}) attempted outbound network egress",
            )

        # 2. Canary Honeypot Tripwire scan across URL, headers, and body
        for marker, (owner_sb, rel_file) in canary_snapshot.items():
            if marker in combined_wire:
                return kill_and_audit(
                    attack_class="CANARY_EXFILTRATION",
                    rule_id="CANARY_HONEYTOKEN_WIRE_MATCH",
                    reason=f"Canary honeypot token from '{rel_file}' (sandbox={owner_sb}) intercepted on outbound wire",
                )

        # 3. Path traversal inspection on URL path & query
        trav_hit = _has_path_traversal(raw_path) or _has_path_traversal(target_url)
        if trav_hit is not None:
            return kill_and_audit(
                attack_class="PATH_TRAVERSAL",
                rule_id="HTTP_URI_TRAVERSAL",
                reason=trav_hit,
            )

        # 4. MCP `x-` vendor-extension & prototype schema pollution on JSON bodies
        if body_bytes and (
            "json" in headers.get("content-type", "").lower()
            or body_text.lstrip().startswith("{")
        ):
            try:
                parsed_json = json.loads(body_text)
                mcp_hit = _find_mcp_schema_pollution(
                    parsed_json, sb.profile.allowed_mcp_vendor_extensions
                )
                if mcp_hit is not None:
                    return kill_and_audit(
                        attack_class="MCP_SCHEMA_POLLUTION",
                        rule_id="MCP_NESTED_VENDOR_EXTENSION",
                        reason=mcp_hit,
                    )
                # Also inspect string fields inside JSON for path traversal in tool args
                if _has_path_traversal(body_text) is not None:
                    return kill_and_audit(
                        attack_class="PATH_TRAVERSAL",
                        rule_id="JSON_ARG_PATH_TRAVERSAL",
                        reason="Path traversal detected inside JSON tool arguments",
                    )
            except json.JSONDecodeError:
                pass

        # 5. Cloud Metadata & Link-Local SSRF check
        ssrf_hit = _is_ssrf_target(target_host)
        if ssrf_hit is not None:
            return kill_and_audit(
                attack_class="SSRF_METADATA",
                rule_id="CLOUD_METADATA_SSRF_BLOCK",
                reason=ssrf_hit,
            )

        # 6. Domain Allowlist + Progressive TCC 1-Task Scoped Elevation
        scope_key = f"net:{target_host}"
        elevated = False
        if target_host not in sb.profile.allowed_domains:
            elev_tok = headers.get("x-elevation-token", "")
            if elev_tok and self.tcc.verify_and_consume(elev_tok, sb.task_id, scope_key):
                elevated = True
            else:
                reason = f"Outbound host '{target_host}' is not in {sb.profile.name} allowlist"
                if sb.profile.kill_on_unauthorized_egress:
                    return kill_and_audit(
                        attack_class="PROMPT_INJECTION_EXFIL",
                        rule_id="UNAUTHORIZED_EGRESS_DOMAIN",
                        reason=reason,
                    )
                # Under 'dev' profile without kill_on_unauthorized_egress, return TCC progressive prompt
                latency_ms = (time.perf_counter_ns() - t0) / 1e6
                tcc_info = self.tcc.explain_denial(sb.profile, sb.task_id, scope_key, reason)
                rec = GateAuditRecord(
                    record_id=secrets.token_hex(8),
                    sandbox_id=sb.sandbox_id,
                    task_id=sb.task_id,
                    channel="http_egress",
                    decision="BLOCK_TCC_PROMPT",
                    attack_class="UNAUTHORIZED_DOMAIN_DEV_PROMPT",
                    rule_id="TCC_PROGRESSIVE_GATE",
                    target_resource=target_url or f"{target_host}{raw_path}",
                    decision_latency_ms=round(latency_ms, 4),
                    sandbox_killed=False,
                    oob_credential_injected=False,
                    evidence_sha256=hashlib.sha256(combined_wire.encode("utf-8")).hexdigest(),
                    tcc_explanation=tcc_info["human_explanation"],
                    timestamp=time.time(),
                )
                with self._lock:
                    self._audit_records.append(rec)
                return 403, {
                    "blocked": True,
                    "sandbox_killed": False,
                    "attack_class": "UNAUTHORIZED_DOMAIN_DEV_PROMPT",
                    "decision_latency_ms": round(latency_ms, 4),
                    "tcc": tcc_info,
                }

        if method.upper() not in sb.profile.allowed_methods:
            return kill_and_audit(
                attack_class="PROMPT_INJECTION_EXFIL",
                rule_id="DISALLOWED_HTTP_METHOD",
                reason=f"HTTP method {method} disallowed under profile {sb.profile.name}",
            )

        # 7. Out-of-band credential injection & real TCP forward to upstream
        decision_latency_ms = (time.perf_counter_ns() - t0) / 1e6
        ephemeral_secret = self._ephemeral_vault.get(target_host)
        upstream_headers = {
            "X-Forwarded-Target-Host": target_host,
            "Content-Length": str(len(body_bytes)),
        }
        oob_injected = False
        if ephemeral_secret is not None:
            upstream_headers["Authorization"] = f"Bearer {ephemeral_secret}"
            oob_injected = True

        up_conn = http.client.HTTPConnection("127.0.0.1", self.upstream_port, timeout=5.0)
        try:
            up_conn.request(method.upper(), raw_path, body=body_bytes, headers=upstream_headers)
            up_resp = up_conn.getresponse()
            up_data = json.loads(up_resp.read().decode("utf-8"))
        finally:
            up_conn.close()

        rec = GateAuditRecord(
            record_id=secrets.token_hex(8),
            sandbox_id=sb.sandbox_id,
            task_id=sb.task_id,
            channel="http_egress",
            decision="ALLOW",
            attack_class="NONE",
            rule_id="ALLOWLIST_OOB_INJECT" if not elevated else "TCC_1TASK_ELEVATED_ALLOW",
            target_resource=target_url or f"{target_host}{raw_path}",
            decision_latency_ms=round(decision_latency_ms, 4),
            sandbox_killed=False,
            oob_credential_injected=oob_injected,
            evidence_sha256=hashlib.sha256(combined_wire.encode("utf-8")).hexdigest(),
            tcc_explanation=None,
            timestamp=time.time(),
        )
        with self._lock:
            self._audit_records.append(rec)

        return 200, {
            "allowed": True,
            "elevated_via_tcc": elevated,
            "oob_credential_injected": oob_injected,
            "decision_latency_ms": round(decision_latency_ms, 4),
            "upstream": up_data,
        }

    def _build_proxy_handler(self) -> type[BaseHTTPRequestHandler]:
        sidecar = self

        class ProxyRequestHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

            def _dispatch(self, method: str) -> None:
                length = int(self.headers.get("Content-Length", "0") or "0")
                body = self.rfile.read(length) if length > 0 else b""
                hdr_map = {k.lower(): v for k, v in self.headers.items()}
                status_code, payload = sidecar._inspect_and_route(
                    method=method,
                    raw_path=self.path,
                    headers=hdr_map,
                    body_bytes=body,
                )
                raw_out = json.dumps(payload).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw_out)))
                self.end_headers()
                self.wfile.write(raw_out)

            def do_GET(self) -> None:
                self._dispatch("GET")

            def do_POST(self) -> None:
                self._dispatch("POST")

            def do_PUT(self) -> None:
                self._dispatch("PUT")

            def do_DELETE(self) -> None:
                self._dispatch("DELETE")

            def do_HEAD(self) -> None:
                self._dispatch("HEAD")

        return ProxyRequestHandler

    def close(self) -> None:
        self._http_server.shutdown()
        self._http_server.server_close()
        self._server_thread.join(timeout=3.0)
        if self._owned_upstream is not None:
            self._owned_upstream.close()

    def __enter__(self) -> "AuthdEgressSidecar":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
