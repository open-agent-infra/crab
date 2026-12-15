"""SQLite-backed gateway registry: tenants, API keys, sandbox ownership.

The registry is the gateway's only durable state — the same "cheap
mirror" role the daemon's in-memory sandbox set plays, made persistent
and tenant-aware. It runs in WAL mode so the threaded HTTP server can
read while a write is in flight, and every multi-statement invariant
(the quota gate + intent insert) runs under `BEGIN IMMEDIATE` so two
concurrent creates cannot both pass the quota check.

Two-phase create (crash-safety, see the track design doc §4 S1): the
daemon assigns sandbox ids at launch, so the gateway cannot know the
final id before calling the daemon. `begin_create` therefore inserts a
`pending` row keyed by a gateway-generated *intent id*
(`pending:<uuid>`), which the gateway also injects into the create
request's metadata. `complete_create` rekeys the row to the daemon's
sandbox id and flips it `active`. A crash between the two steps leaves
a pending row that the startup reconciliation pass resolves by matching
intent ids against daemon-side sandbox metadata.

API keys are stored as SHA-256 digests only; the plaintext
(`crab_sk_...`) is returned exactly once, at creation.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterable

API_KEY_PREFIX = "crab_sk_"
"""Plaintext API keys look like `crab_sk_<48 hex chars>`."""

PREVIEW_API_TOKEN_PREFIX = "crab_pt_"
"""Scoped per-endpoint API preview tokens (`X-Crab-Preview-Token`)."""

PREVIEW_SHARE_TOKEN_PREFIX = "crab_ps_"
"""Scoped per-endpoint browser share tokens (redeemed via fragment auth)."""

PREVIEW_SESSION_PREFIX = "crab_pws_"
"""Server-side browser preview session cookie secret."""

PENDING_ID_PREFIX = "pending:"
"""Placeholder `sandbox_id` used for rows inserted by `begin_create`
before the daemon has assigned the real id."""

LIVE_STATUSES = ("pending", "active")
"""Statuses that count against the tenant's quotas (`max_sandboxes` and
the S3 aggregate resource caps)."""

_SCHEMA = """
CREATE TABLE IF NOT EXISTS tenants (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    quota_json TEXT NOT NULL DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS api_keys (
    key_sha256 TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL REFERENCES tenants(id),
    created_at TEXT NOT NULL,
    revoked INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS sandboxes (
    sandbox_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL REFERENCES tenants(id),
    name TEXT,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL,
    resources_json TEXT NOT NULL DEFAULT '{}',
    idle_timeout REAL,
    idle_action TEXT,
    last_activity TEXT,
    last_idle_action TEXT,
    last_idle_status TEXT,
    last_idle_checkpoint_id TEXT,
    last_idle_reclaim_at TEXT,
    last_idle_error TEXT
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _utc_after(seconds: int) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=int(seconds))).isoformat(
        timespec="seconds"
    )


def _new_route_id() -> str:
    """128-bit CSPRNG route label (26 lowercase base32 chars, DNS-safe)."""
    return base64.b32encode(secrets.token_bytes(16)).decode("ascii").lower().rstrip("=")


def hash_api_key(plaintext: str) -> str:
    return hashlib.sha256(plaintext.encode("utf-8")).hexdigest()


class QuotaExceeded(Exception):
    """A create/fork would push the tenant past `max_sandboxes` or one of
    the S3 aggregate resource caps (`max_memory_bytes`, `max_cpu`).

    Carries the quota arithmetic so the HTTP layer can put it in the
    409 error body, per the design doc."""

    def __init__(self, message: str, quota: dict[str, Any]) -> None:
        super().__init__(message)
        self.quota = dict(quota)


class EndpointConfigConflict(Exception):
    """An active preview endpoint already exists on the port with different settings."""

    def __init__(self, message: str, existing: dict[str, Any]) -> None:
        super().__init__(message)
        self.existing = dict(existing)


class PolicyRevisionConflict(Exception):
    """Optimistic concurrency check failed on preview endpoint PATCH."""

    def __init__(self, message: str, *, expected: int, actual: int) -> None:
        super().__init__(message)
        self.expected = int(expected)
        self.actual = int(actual)


class GatewayRegistry:
    """Thread-safe wrapper over the gateway's SQLite file.

    One connection, shared across request threads: `sqlite3` objects are
    only safe from the creating thread by default, so the connection is
    opened with `check_same_thread=False` and every access is serialized
    under an `RLock`. That is enough at sandbox-control request rates —
    the daemon call, not the registry, dominates request latency."""

    def __init__(self, db_path: Path | str) -> None:
        self._path = Path(db_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        # Autocommit mode (isolation_level=None): single statements commit
        # immediately; multi-statement invariants use explicit
        # BEGIN IMMEDIATE so the quota check and the insert are atomic.
        self._conn = sqlite3.connect(
            str(self._path), check_same_thread=False, isolation_level=None
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(_SCHEMA)
        self._migrate()
        self._migrate_ports()
        self._migrate_preview()

    def _migrate(self) -> None:
        """Additive migrations for registries created by older gateways.
        S3 added `sandboxes.resources_json` (per-sandbox claim, feeds the
        aggregate quota gate); pre-S3 rows read as `{}` — no limits."""
        columns = {
            str(row["name"])
            for row in self._conn.execute("PRAGMA table_info(sandboxes)").fetchall()
        }
        if "resources_json" not in columns:
            self._conn.execute(
                "ALTER TABLE sandboxes ADD COLUMN resources_json TEXT NOT NULL DEFAULT '{}'"
            )
        # Idle auto-reclaim columns. NULL idle_timeout means idle reclaim is
        # disabled for that sandbox.
        if "idle_timeout" not in columns:
            self._conn.execute("ALTER TABLE sandboxes ADD COLUMN idle_timeout REAL")
        if "idle_action" not in columns:
            self._conn.execute("ALTER TABLE sandboxes ADD COLUMN idle_action TEXT")
        if "last_activity" not in columns:
            self._conn.execute("ALTER TABLE sandboxes ADD COLUMN last_activity TEXT")
        if "last_idle_action" not in columns:
            self._conn.execute("ALTER TABLE sandboxes ADD COLUMN last_idle_action TEXT")
        if "last_idle_status" not in columns:
            self._conn.execute("ALTER TABLE sandboxes ADD COLUMN last_idle_status TEXT")
        if "last_idle_checkpoint_id" not in columns:
            self._conn.execute(
                "ALTER TABLE sandboxes ADD COLUMN last_idle_checkpoint_id TEXT"
            )
        if "last_idle_reclaim_at" not in columns:
            self._conn.execute(
                "ALTER TABLE sandboxes ADD COLUMN last_idle_reclaim_at TEXT"
            )
        if "last_idle_error" not in columns:
            self._conn.execute("ALTER TABLE sandboxes ADD COLUMN last_idle_error TEXT")
        if "incarnation_id" not in columns:
            self._conn.execute("ALTER TABLE sandboxes ADD COLUMN incarnation_id TEXT")
        # Backfill any rows created before incarnation_id existed.
        missing_inc = self._conn.execute(
            "SELECT sandbox_id FROM sandboxes WHERE incarnation_id IS NULL OR incarnation_id = ''"
        ).fetchall()
        for row in missing_inc:
            self._conn.execute(
                "UPDATE sandboxes SET incarnation_id = ? WHERE sandbox_id = ?",
                (uuid.uuid4().hex, row["sandbox_id"]),
            )

    @property
    def path(self) -> Path:
        return self._path

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode").fetchone()
        return str(row[0])

    # ----- tenants ------------------------------------------------------

    def create_tenant(self, name: str, quotas: dict[str, Any] | None = None) -> dict[str, Any]:
        tenant_id = "tn_" + uuid.uuid4().hex[:12]
        quota_json = json.dumps(quotas or {})
        with self._lock:
            self._conn.execute(
                "INSERT INTO tenants (id, name, quota_json) VALUES (?, ?, ?)",
                (tenant_id, name, quota_json),
            )
        return {"id": tenant_id, "name": name, "quotas": json.loads(quota_json)}

    def get_tenant(self, tenant_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT id, name, quota_json FROM tenants WHERE id = ?", (tenant_id,)
            ).fetchone()
        if row is None:
            return None
        return {"id": row["id"], "name": row["name"], "quotas": json.loads(row["quota_json"])}

    def get_tenant_by_name(self, name: str) -> dict[str, Any] | None:
        """Look up a tenant by its human-readable name."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, name, quota_json FROM tenants WHERE name = ?", (name,)
            ).fetchone()
        if row is None:
            return None
        return {"id": row["id"], "name": row["name"], "quotas": json.loads(row["quota_json"])}

    def resolve_tenant(self, tenant_ref: str) -> dict[str, Any] | None:
        """Resolve a tenant by id or name (tries id first)."""
        tenant = self.get_tenant(tenant_ref)
        if tenant is None:
            tenant = self.get_tenant_by_name(tenant_ref)
        return tenant

    def list_tenants(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, name, quota_json FROM tenants ORDER BY name"
            ).fetchall()
        return [
            {"id": row["id"], "name": row["name"], "quotas": json.loads(row["quota_json"])}
            for row in rows
        ]

    def set_quotas(self, tenant_id: str, quotas: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE tenants SET quota_json = ? WHERE id = ?",
                (json.dumps(dict(quotas)), tenant_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"unknown tenant: {tenant_id}")
        tenant = self.get_tenant(tenant_id)
        assert tenant is not None
        return tenant

    # ----- API keys -----------------------------------------------------

    def create_api_key(self, tenant_id: str) -> dict[str, Any]:
        """Mint a key for `tenant_id`. The plaintext appears only in the
        returned dict — the row stores the SHA-256 digest."""
        plaintext = API_KEY_PREFIX + secrets.token_hex(24)
        digest = hash_api_key(plaintext)
        with self._lock:
            if self.get_tenant(tenant_id) is None:
                raise KeyError(f"unknown tenant: {tenant_id}")
            self._conn.execute(
                "INSERT INTO api_keys (key_sha256, tenant_id, created_at, revoked)"
                " VALUES (?, ?, ?, 0)",
                (digest, tenant_id, _utc_now()),
            )
        return {"api_key": plaintext, "key_sha256": digest, "tenant_id": tenant_id}

    def revoke_api_key(self, key_or_sha256: str) -> bool:
        """Revoke by plaintext key or by its SHA-256 digest (the digest is
        what `keys create` printed alongside the plaintext)."""
        digest = (
            hash_api_key(key_or_sha256)
            if key_or_sha256.startswith(API_KEY_PREFIX)
            else key_or_sha256
        )
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE api_keys SET revoked = 1 WHERE key_sha256 = ?", (digest,)
            )
            return cursor.rowcount > 0

    def resolve_api_key(self, plaintext: str) -> str | None:
        """Plaintext bearer key -> tenant id, or None when unknown/revoked."""
        digest = hash_api_key(plaintext)
        with self._lock:
            row = self._conn.execute(
                "SELECT tenant_id FROM api_keys WHERE key_sha256 = ? AND revoked = 0",
                (digest,),
            ).fetchone()
        return None if row is None else str(row["tenant_id"])

    # ----- sandboxes: two-phase create ----------------------------------

    def begin_create(
        self,
        tenant_id: str,
        name: str | None = None,
        resources: dict[str, Any] | None = None,
    ) -> str:
        """Phase one: durably record the create intent, gated by quota.

        Runs quota check + insert under BEGIN IMMEDIATE so concurrent
        creates serialize on the write lock and cannot both pass the
        check. `resources` is the sandbox's normalized claim; it is
        stored on the pending row so the aggregate gate already counts
        in-flight creates. Returns the intent id the caller must inject
        into the daemon create request's metadata."""
        intent_id = PENDING_ID_PREFIX + uuid.uuid4().hex
        incarnation_id = uuid.uuid4().hex
        claim = dict(resources or {})
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._check_capacity_locked(tenant_id, additional=1, resources=claim)
                self._conn.execute(
                    "INSERT INTO sandboxes"
                    " (sandbox_id, tenant_id, name, created_at, status, resources_json, incarnation_id)"
                    " VALUES (?, ?, ?, ?, 'pending', ?, ?)",
                    (intent_id, tenant_id, name, _utc_now(), json.dumps(claim), incarnation_id),
                )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        return intent_id

    def complete_create(self, intent_id: str, sandbox_id: str) -> None:
        """Phase two: rekey the pending row to the daemon-assigned id."""
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE sandboxes SET sandbox_id = ?, status = 'active'"
                " WHERE sandbox_id = ? AND status = 'pending'",
                (sandbox_id, intent_id),
            )
            if cursor.rowcount == 0:
                raise KeyError(f"unknown pending create: {intent_id}")

    def abort_create(self, intent_id: str) -> None:
        """Reap a pending row whose daemon create definitively failed."""
        with self._lock:
            self._conn.execute(
                "DELETE FROM sandboxes WHERE sandbox_id = ? AND status = 'pending'",
                (intent_id,),
            )

    def ensure_capacity(
        self,
        tenant_id: str,
        additional: int,
        resources: dict[str, Any] | None = None,
    ) -> None:
        """Quota pre-check without an insert — used by fork, which learns
        the children's ids only after the daemon call (they are then
        registered via `register_sandbox`; the fork children are not
        two-phase, see the design doc). `resources` is the *per-child*
        claim (forks inherit the source's limits), counted `additional`
        times by the aggregate gate."""
        with self._lock:
            self._check_capacity_locked(
                tenant_id, additional=additional, resources=dict(resources or {})
            )

    def _check_capacity_locked(
        self,
        tenant_id: str,
        *,
        additional: int,
        resources: dict[str, Any] | None = None,
    ) -> None:
        tenant_row = self._conn.execute(
            "SELECT quota_json FROM tenants WHERE id = ?", (tenant_id,)
        ).fetchone()
        if tenant_row is None:
            raise KeyError(f"unknown tenant: {tenant_id}")
        quotas = json.loads(tenant_row["quota_json"])
        max_sandboxes = quotas.get("max_sandboxes")
        live = self._live_count_locked(tenant_id)
        if max_sandboxes is not None and live + additional > int(max_sandboxes):
            raise QuotaExceeded(
                f"sandbox quota exceeded for tenant {tenant_id}",
                {
                    "max_sandboxes": int(max_sandboxes),
                    "live_sandboxes": live,
                    "requested": additional,
                },
            )
        claim = resources or {}
        self._check_aggregate_locked(
            tenant_id,
            quotas,
            additional=additional,
            claim_key="memory_bytes",
            cap_key="max_memory_bytes",
            claim_value=claim.get("memory_bytes"),
            unit="memory",
        )
        self._check_aggregate_locked(
            tenant_id,
            quotas,
            additional=additional,
            claim_key="cpus",
            cap_key="max_cpu",
            claim_value=claim.get("cpus"),
            unit="cpu",
        )

    def _check_aggregate_locked(
        self,
        tenant_id: str,
        quotas: dict[str, Any],
        *,
        additional: int,
        claim_key: str,
        cap_key: str,
        claim_value: Any,
        unit: str,
    ) -> None:
        """One S3 aggregate gate (§4 S3): with `cap_key` configured, the sum
        of live claims plus the request must stay within the cap. A capped
        tenant's sandboxes must declare the corresponding limit — an
        undeclared (unbounded) sandbox would escape the accounting, so it
        is refused outright. Uncapped tenants skip the gate entirely.

        Payload arithmetic keys are per-dimension: `max_memory_bytes` /
        `live_memory_bytes` / `requested_memory_bytes` (and the `_cpu`
        analogs, with `max_cpu` matching the quota_json spelling).
        """
        cap_raw = quotas.get(cap_key)
        if cap_raw is None:
            return
        cap = int(cap_raw)
        live_key = "live_cpu" if unit == "cpu" else "live_memory_bytes"
        requested_key = "requested_cpu" if unit == "cpu" else "requested_memory_bytes"
        live_sum = self._live_resource_sum_locked(tenant_id, claim_key)
        if claim_value is None:
            raise QuotaExceeded(
                f"tenant {tenant_id} has a {cap_key} quota; sandboxes must declare"
                f" a {unit} limit in resources",
                {cap_key: cap, live_key: live_sum, requested_key: None},
            )
        requested = int(claim_value) * max(int(additional), 0)
        if live_sum + requested > cap:
            raise QuotaExceeded(
                f"{unit} quota exceeded for tenant {tenant_id}",
                {cap_key: cap, live_key: live_sum, requested_key: requested},
            )

    # ----- sandboxes: ownership and status -------------------------------

    def register_sandbox(
        self,
        tenant_id: str,
        sandbox_id: str,
        name: str | None = None,
        status: str = "active",
        resources: dict[str, Any] | None = None,
        idle_timeout: float | None = None,
        idle_action: str | None = None,
    ) -> None:
        last_activity = _utc_now() if idle_timeout is not None else None
        incarnation_id = uuid.uuid4().hex
        with self._lock:
            self._conn.execute(
                "INSERT INTO sandboxes"
                " (sandbox_id, tenant_id, name, created_at, status, resources_json,"
                " idle_timeout, idle_action, last_activity, incarnation_id)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sandbox_id,
                    tenant_id,
                    name,
                    _utc_now(),
                    status,
                    json.dumps(dict(resources or {})),
                    idle_timeout,
                    idle_action,
                    last_activity,
                    incarnation_id,
                ),
            )

    def adopt_sandbox(
        self,
        tenant_id: str,
        sandbox_id: str,
        resources: dict[str, Any] | None = None,
    ) -> bool:
        """Register an existing daemon sandbox into a tenant. Idempotent:
        returns True if newly adopted, False if already registered."""
        incarnation_id = uuid.uuid4().hex
        with self._lock:
            existing = self._conn.execute(
                "SELECT sandbox_id FROM sandboxes WHERE sandbox_id = ?",
                (sandbox_id,),
            ).fetchone()
            if existing is not None:
                return False
            self._conn.execute(
                "INSERT INTO sandboxes"
                " (sandbox_id, tenant_id, name, created_at, status, resources_json, incarnation_id)"
                " VALUES (?, ?, ?, ?, 'active', ?, ?)",
                (
                    sandbox_id,
                    tenant_id,
                    None,
                    _utc_now(),
                    json.dumps(dict(resources or {})),
                    incarnation_id,
                ),
            )
            return True

    @staticmethod
    def _row_dict(row: sqlite3.Row) -> dict[str, Any]:
        """Row -> dict with `resources_json` parsed into a `resources` claim."""
        out = dict(row)
        out["resources"] = json.loads(out.pop("resources_json", None) or "{}")
        return out

    def get_sandbox(self, sandbox_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT sandbox_id, tenant_id, name, created_at, status, resources_json,"
                " idle_timeout, idle_action, last_activity, last_idle_action,"
                " last_idle_status, last_idle_checkpoint_id, last_idle_reclaim_at,"
                " last_idle_error, incarnation_id"
                " FROM sandboxes WHERE sandbox_id = ?",
                (sandbox_id,),
            ).fetchone()
        return None if row is None else self._row_dict(row)

    def set_status(self, sandbox_id: str, status: str) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE sandboxes SET status = ? WHERE sandbox_id = ?",
                (status, sandbox_id),
            )

    # ----- idle auto-reclaim -------------------------------------------

    def set_idle_policy(
        self,
        sandbox_id: str,
        idle_timeout: float | None,
        idle_action: str | None = None,
    ) -> None:
        """Set/replace a sandbox's idle-reclaim policy and reset its activity
        clock. ``idle_timeout`` is seconds of inactivity before the action
        fires; ``None`` disables idle reclaim for the sandbox. When
        ``idle_action`` is ``None`` the sandbox's existing action is preserved
        (so callers can extend the timer without changing the action)."""
        with self._lock:
            if idle_action is None:
                self._conn.execute(
                    "UPDATE sandboxes SET idle_timeout = ?, last_activity = ?"
                    " WHERE sandbox_id = ?",
                    (idle_timeout, _utc_now(), sandbox_id),
                )
            else:
                self._conn.execute(
                    "UPDATE sandboxes SET idle_timeout = ?, idle_action = ?, last_activity = ?"
                    " WHERE sandbox_id = ?",
                    (idle_timeout, idle_action, _utc_now(), sandbox_id),
                )

    def touch(self, sandbox_id: str) -> None:
        """Record activity now, but only for sandboxes with an idle policy
        (avoids writing rows that idle reclaim will never consult)."""
        with self._lock:
            self._conn.execute(
                "UPDATE sandboxes SET last_activity = ?"
                " WHERE sandbox_id = ? AND idle_timeout IS NOT NULL",
                (_utc_now(), sandbox_id),
            )

    def list_active_with_idle(self) -> list[dict[str, Any]]:
        """Active sandboxes that carry an idle policy, for the sweeper."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT sandbox_id, tenant_id, status, created_at, last_activity,"
                " idle_timeout, idle_action, last_idle_action, last_idle_status,"
                " last_idle_checkpoint_id, last_idle_reclaim_at FROM sandboxes"
                " WHERE status = 'active' AND idle_timeout IS NOT NULL"
            ).fetchall()
        return [dict(row) for row in rows]

    def record_idle_reclaim(
        self,
        sandbox_id: str,
        *,
        action: str,
        status: str,
        checkpoint_id: str | None = None,
        error: str | None = None,
    ) -> None:
        """Persist the latest automatic reclaim outcome for API reads."""
        with self._lock:
            self._conn.execute(
                "UPDATE sandboxes SET last_idle_action = ?, last_idle_status = ?,"
                " last_idle_checkpoint_id = ?, last_idle_reclaim_at = ?,"
                " last_idle_error = ? WHERE sandbox_id = ?",
                (
                    action,
                    status,
                    checkpoint_id,
                    _utc_now(),
                    error,
                    sandbox_id,
                ),
            )

    def get_idle_policy(self, sandbox_id: str) -> dict[str, Any] | None:
        """Return policy, activity clock, and latest reclaim result."""
        with self._lock:
            row = self._conn.execute(
                "SELECT idle_timeout, idle_action, last_activity, last_idle_action,"
                " last_idle_status, last_idle_checkpoint_id, last_idle_reclaim_at,"
                " last_idle_error FROM sandboxes WHERE sandbox_id = ?",
                (sandbox_id,),
            ).fetchone()
        return None if row is None else dict(row)

    def list_sandboxes(
        self, tenant_id: str, statuses: Iterable[str] | None = None
    ) -> list[dict[str, Any]]:
        wanted = tuple(statuses) if statuses is not None else None
        with self._lock:
            if wanted is None:
                rows = self._conn.execute(
                    "SELECT sandbox_id, tenant_id, name, created_at, status, resources_json"
                    " FROM sandboxes WHERE tenant_id = ? ORDER BY created_at",
                    (tenant_id,),
                ).fetchall()
            else:
                placeholders = ",".join("?" for _ in wanted)
                rows = self._conn.execute(
                    "SELECT sandbox_id, tenant_id, name, created_at, status, resources_json"
                    f" FROM sandboxes WHERE tenant_id = ? AND status IN ({placeholders})"
                    " ORDER BY created_at",
                    (tenant_id, *wanted),
                ).fetchall()
        return [self._row_dict(row) for row in rows]

    def live_count(self, tenant_id: str) -> int:
        with self._lock:
            return self._live_count_locked(tenant_id)

    def _live_count_locked(self, tenant_id: str) -> int:
        placeholders = ",".join("?" for _ in LIVE_STATUSES)
        row = self._conn.execute(
            "SELECT COUNT(*) FROM sandboxes"
            f" WHERE tenant_id = ? AND status IN ({placeholders})",
            (tenant_id, *LIVE_STATUSES),
        ).fetchone()
        return int(row[0])

    def _live_resource_sum_locked(self, tenant_id: str, claim_key: str) -> int:
        """Sum of one claim dimension over the tenant's live rows. Python-side
        integer arithmetic over the JSON column; runs under the same lock
        (and, from `begin_create`, the same BEGIN IMMEDIATE transaction) as
        the gate that consumes it, so concurrent creates stay precise."""
        placeholders = ",".join("?" for _ in LIVE_STATUSES)
        rows = self._conn.execute(
            "SELECT resources_json FROM sandboxes"
            f" WHERE tenant_id = ? AND status IN ({placeholders})",
            (tenant_id, *LIVE_STATUSES),
        ).fetchall()
        total = 0
        for row in rows:
            value = (json.loads(row["resources_json"] or "{}")).get(claim_key)
            if value is not None:
                total += int(value)
        return total

    # ----- reconciliation helpers (startup pass) --------------------------

    def pending_rows(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT sandbox_id, tenant_id, name, created_at, status, resources_json"
                " FROM sandboxes WHERE status = 'pending'"
            ).fetchall()
        return [self._row_dict(row) for row in rows]

    def all_tracked_ids(self) -> set[str]:
        """Every non-pending sandbox id the registry knows (any status) —
        used to spot daemon-side orphans, which stay invisible to tenants."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT sandbox_id FROM sandboxes WHERE status != 'pending'"
            ).fetchall()
        return {str(row["sandbox_id"]) for row in rows}

    def active_sandbox_ids(self) -> set[str]:
        """Only sandbox ids with status='active' (for port rehydration)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT sandbox_id FROM sandboxes WHERE status = 'active'"
            ).fetchall()
        return {str(row["sandbox_id"]) for row in rows}

    def mark_all_active_lost(self) -> int:
        """Boot-identity mismatch: the daemon restarted and (pre-S5) lost
        every sandbox — flip all active rows to `lost` so their routes
        answer 410 instead of pretending state survived."""
        with self._lock:
            cursor = self._conn.execute(
                "UPDATE sandboxes SET status = 'lost' WHERE status = 'active'"
            )
            return cursor.rowcount

    def mark_missing_lost(
        self,
        present_ids: set[str],
        *,
        candidate_ids: set[str] | None = None,
    ) -> list[str]:
        """Flip active rows whose sandbox the daemon no longer lists to
        `lost`; returns the affected ids.

        When ``candidate_ids`` is provided, only sandboxes that were already
        tracked before the daemon listing was fetched can be marked lost,
        preventing a concurrent create from racing with a stale listing."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT sandbox_id FROM sandboxes WHERE status = 'active'"
            ).fetchall()
            missing = [
                str(row["sandbox_id"])
                for row in rows
                if row["sandbox_id"] not in present_ids
                and (candidate_ids is None or str(row["sandbox_id"]) in candidate_ids)
            ]
            for sandbox_id in missing:
                self._conn.execute(
                    "UPDATE sandboxes SET status = 'lost' WHERE sandbox_id = ?",
                    (sandbox_id,),
                )
        return missing

    # ----- port allocations -----------------------------------------------

    def _migrate_ports(self) -> None:
        """S4/S5 migration: port_allocations table + guest_ip column."""
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS port_allocations ("
                "  id INTEGER PRIMARY KEY,"
                "  sandbox_id TEXT NOT NULL,"
                "  guest_port INTEGER NOT NULL,"
                "  host_port INTEGER NOT NULL UNIQUE,"
                "  tenant_id TEXT NOT NULL,"
                "  created_at TEXT NOT NULL"
                ")"
            )
            # S5: add guest_ip column for port rehydration
            cols = {
                row[1]
                for row in self._conn.execute(
                    "PRAGMA table_info(port_allocations)"
                ).fetchall()
            }
            if "guest_ip" not in cols:
                self._conn.execute(
                    "ALTER TABLE port_allocations"
                    " ADD COLUMN guest_ip TEXT NOT NULL DEFAULT '127.0.0.1'"
                )
            # Deduplicate any pre-existing duplicate (sandbox_id, guest_port)
            # rows before enforcing the uniqueness invariant.
            self._conn.execute(
                "DELETE FROM port_allocations"
                " WHERE id NOT IN ("
                "   SELECT MAX(id) FROM port_allocations"
                "   GROUP BY sandbox_id, guest_port"
                " )"
            )
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_port_allocations_sandbox_guest"
                " ON port_allocations (sandbox_id, guest_port)"
            )

    def allocate_port(
        self,
        sandbox_id: str,
        tenant_id: str,
        guest_port: int,
        host_port: int,
        *,
        guest_ip: str,
    ) -> int:
        """Record a port allocation; returns the row id."""
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO port_allocations"
                " (sandbox_id, tenant_id, guest_port, host_port, guest_ip, created_at)"
                " VALUES (?, ?, ?, ?, ?, ?)",
                (sandbox_id, tenant_id, int(guest_port), int(host_port), guest_ip, _utc_now()),
            )
            return cursor.lastrowid  # type: ignore[return-value]

    def release_port(self, sandbox_id: str, guest_port: int) -> int | None:
        """Release one allocation; returns the host_port freed (or None)."""
        with self._lock:
            row = self._conn.execute(
                "SELECT host_port FROM port_allocations"
                " WHERE sandbox_id = ? AND guest_port = ?",
                (sandbox_id, int(guest_port)),
            ).fetchone()
            if row is None:
                return None
            host_port = int(row["host_port"])
            self._conn.execute(
                "DELETE FROM port_allocations"
                " WHERE sandbox_id = ? AND guest_port = ?",
                (sandbox_id, int(guest_port)),
            )
            return host_port

    def get_port_allocation(
        self, sandbox_id: str, guest_port: int
    ) -> dict[str, Any] | None:
        """Return an existing port allocation for (sandbox_id, guest_port), or None."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, sandbox_id, tenant_id, guest_port, host_port, guest_ip, created_at"
                " FROM port_allocations WHERE sandbox_id = ? AND guest_port = ?",
                (sandbox_id, int(guest_port)),
            ).fetchone()
        return None if row is None else dict(row)

    def update_port_guest_ip(
        self, sandbox_id: str, guest_port: int, guest_ip: str
    ) -> None:
        """Refresh the daemon-owned forwarding target during rehydration."""
        with self._lock:
            self._conn.execute(
                "UPDATE port_allocations SET guest_ip = ?"
                " WHERE sandbox_id = ? AND guest_port = ?",
                (guest_ip, sandbox_id, int(guest_port)),
            )

    def update_sandbox_ports_guest_ip(
        self, sandbox_id: str, guest_ip: str
    ) -> None:
        """Refresh guest_ip for every port allocation belonging to sandbox_id."""
        with self._lock:
            self._conn.execute(
                "UPDATE port_allocations SET guest_ip = ? WHERE sandbox_id = ?",
                (guest_ip, sandbox_id),
            )

    def has_ports(self, sandbox_id: str) -> bool:
        """Fast check whether sandbox_id has any persisted port allocations."""
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM port_allocations WHERE sandbox_id = ? LIMIT 1",
                (sandbox_id,),
            ).fetchone()
        return row is not None

    def release_all_ports(self, sandbox_id: str) -> list[int]:
        """Release all port allocations for a sandbox; returns freed host_ports."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT host_port FROM port_allocations WHERE sandbox_id = ?",
                (sandbox_id,),
            ).fetchall()
            host_ports = [int(row["host_port"]) for row in rows]
            if host_ports:
                self._conn.execute(
                    "DELETE FROM port_allocations WHERE sandbox_id = ?",
                    (sandbox_id,),
                )
            return host_ports

    def list_ports(self, sandbox_id: str) -> list[dict[str, Any]]:
        """List all port allocations for a sandbox."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, sandbox_id, tenant_id, guest_port, host_port, created_at"
                " FROM port_allocations WHERE sandbox_id = ? ORDER BY guest_port",
                (sandbox_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def count_tenant_ports(self, tenant_id: str) -> int:
        """Count total port allocations across all sandboxes for a tenant."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM port_allocations WHERE tenant_id = ?",
                (tenant_id,),
            ).fetchone()
            return int(row[0])

    def list_all_port_allocations(self) -> list[dict[str, Any]]:
        """All port allocations (for rehydration at startup)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT sandbox_id, guest_port, host_port, guest_ip, tenant_id"
                " FROM port_allocations"
            ).fetchall()
        return [dict(row) for row in rows]

    # ----- authenticated preview endpoints (issue #15) --------------------

    def _migrate_preview(self) -> None:
        """Additive schema migration for authenticated HTTPS preview endpoints."""
        with self._lock:
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS preview_endpoints ("
                "  endpoint_id TEXT PRIMARY KEY,"
                "  tenant_id TEXT NOT NULL,"
                "  sandbox_id TEXT NOT NULL,"
                "  incarnation_id TEXT NOT NULL,"
                "  guest_port INTEGER NOT NULL,"
                "  route_id TEXT NOT NULL UNIQUE,"
                "  access TEXT NOT NULL,"
                "  preserve_host INTEGER NOT NULL DEFAULT 0,"
                "  policy_revision INTEGER NOT NULL DEFAULT 1,"
                "  guest_ip TEXT NOT NULL,"
                "  status TEXT NOT NULL,"
                "  created_at TEXT NOT NULL,"
                "  revoked_at TEXT"
                ")"
            )
            self._conn.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS idx_preview_endpoints_active_port"
                " ON preview_endpoints (sandbox_id, incarnation_id, guest_port)"
                " WHERE status = 'active'"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_preview_endpoints_sandbox_status"
                " ON preview_endpoints (sandbox_id, status)"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS preview_grants ("
                "  grant_id TEXT PRIMARY KEY,"
                "  endpoint_id TEXT NOT NULL REFERENCES preview_endpoints(endpoint_id),"
                "  tenant_id TEXT NOT NULL,"
                "  sandbox_id TEXT NOT NULL,"
                "  incarnation_id TEXT NOT NULL,"
                "  kind TEXT NOT NULL,"
                "  name TEXT,"
                "  token_sha256 TEXT NOT NULL UNIQUE,"
                "  policy_revision INTEGER NOT NULL,"
                "  expires_at TEXT NOT NULL,"
                "  created_at TEXT NOT NULL,"
                "  revoked_at TEXT"
                ")"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_preview_grants_endpoint"
                " ON preview_grants (endpoint_id, revoked_at)"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS preview_sessions ("
                "  session_id TEXT PRIMARY KEY,"
                "  grant_id TEXT NOT NULL REFERENCES preview_grants(grant_id),"
                "  endpoint_id TEXT NOT NULL REFERENCES preview_endpoints(endpoint_id),"
                "  session_sha256 TEXT NOT NULL UNIQUE,"
                "  policy_revision INTEGER NOT NULL,"
                "  expires_at TEXT NOT NULL,"
                "  created_at TEXT NOT NULL,"
                "  revoked_at TEXT"
                ")"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_preview_sessions_grant"
                " ON preview_sessions (grant_id, revoked_at)"
            )

    @staticmethod
    def _preview_endpoint_dict(row: sqlite3.Row) -> dict[str, Any]:
        out = dict(row)
        out["guest_port"] = int(out["guest_port"])
        out["preserve_host"] = bool(out["preserve_host"])
        out["policy_revision"] = int(out["policy_revision"])
        return out

    def create_or_get_preview_endpoint(
        self,
        *,
        tenant_id: str,
        sandbox_id: str,
        incarnation_id: str,
        guest_port: int,
        access: str,
        preserve_host: bool,
        guest_ip: str,
        max_per_tenant: int = 10,
        max_per_sandbox: int = 5,
    ) -> tuple[dict[str, Any], bool]:
        """Atomically create an active preview endpoint or return an identical
        existing one. Raises `EndpointConfigConflict` if an active endpoint on
        the same port has a different `access` or `preserve_host`, or
        `QuotaExceeded` when tenant/sandbox endpoint limits are reached."""
        port_int = int(guest_port)
        preserve_int = 1 if preserve_host else 0
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing_row = self._conn.execute(
                    "SELECT * FROM preview_endpoints"
                    " WHERE sandbox_id = ? AND incarnation_id = ?"
                    " AND guest_port = ? AND status = 'active'",
                    (sandbox_id, incarnation_id, port_int),
                ).fetchone()
                if existing_row is not None:
                    existing = self._preview_endpoint_dict(existing_row)
                    if (
                        existing["access"] != access
                        or existing["preserve_host"] != bool(preserve_host)
                    ):
                        raise EndpointConfigConflict(
                            f"preview endpoint on port {port_int} already exists with "
                            f"access={existing['access']!r}, preserve_host={existing['preserve_host']!r}; "
                            "use PATCH to update settings or DELETE to recreate",
                            existing,
                        )
                    if existing["guest_ip"] != guest_ip:
                        self._conn.execute(
                            "UPDATE preview_endpoints SET guest_ip = ? WHERE endpoint_id = ?",
                            (guest_ip, existing["endpoint_id"]),
                        )
                        existing["guest_ip"] = guest_ip
                    self._conn.execute("COMMIT")
                    return existing, False

                tenant_count = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM preview_endpoints"
                        " WHERE tenant_id = ? AND status = 'active'",
                        (tenant_id,),
                    ).fetchone()[0]
                )
                if tenant_count >= max_per_tenant:
                    raise QuotaExceeded(
                        f"preview endpoint quota exceeded for tenant {tenant_id}",
                        {
                            "max_endpoints_per_tenant": max_per_tenant,
                            "current_endpoints": tenant_count,
                        },
                    )
                sandbox_count = int(
                    self._conn.execute(
                        "SELECT COUNT(*) FROM preview_endpoints"
                        " WHERE sandbox_id = ? AND incarnation_id = ? AND status = 'active'",
                        (sandbox_id, incarnation_id),
                    ).fetchone()[0]
                )
                if sandbox_count >= max_per_sandbox:
                    raise QuotaExceeded(
                        f"preview endpoint quota exceeded for sandbox {sandbox_id}",
                        {
                            "max_endpoints_per_sandbox": max_per_sandbox,
                            "current_endpoints": sandbox_count,
                        },
                    )

                endpoint_id = "ep_" + secrets.token_hex(8)
                route_id = _new_route_id()
                now = _utc_now()
                self._conn.execute(
                    "INSERT INTO preview_endpoints"
                    " (endpoint_id, tenant_id, sandbox_id, incarnation_id, guest_port,"
                    " route_id, access, preserve_host, policy_revision, guest_ip,"
                    " status, created_at, revoked_at)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, 'active', ?, NULL)",
                    (
                        endpoint_id,
                        tenant_id,
                        sandbox_id,
                        incarnation_id,
                        port_int,
                        route_id,
                        access,
                        preserve_int,
                        guest_ip,
                        now,
                    ),
                )
                row = self._conn.execute(
                    "SELECT * FROM preview_endpoints WHERE endpoint_id = ?",
                    (endpoint_id,),
                ).fetchone()
                self._conn.execute("COMMIT")
                assert row is not None
                return self._preview_endpoint_dict(row), True
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def list_preview_endpoints(
        self,
        sandbox_id: str,
        *,
        incarnation_id: str | None = None,
        include_revoked: bool = False,
    ) -> list[dict[str, Any]]:
        with self._lock:
            clauses = ["sandbox_id = ?"]
            params: list[Any] = [sandbox_id]
            if incarnation_id is not None:
                clauses.append("incarnation_id = ?")
                params.append(incarnation_id)
            if not include_revoked:
                clauses.append("status = 'active'")
            where = " AND ".join(clauses)
            rows = self._conn.execute(
                f"SELECT * FROM preview_endpoints WHERE {where} ORDER BY guest_port, created_at",
                tuple(params),
            ).fetchall()
        return [self._preview_endpoint_dict(r) for r in rows]

    def list_all_active_preview_endpoints(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM preview_endpoints WHERE status = 'active'"
            ).fetchall()
        return [self._preview_endpoint_dict(r) for r in rows]

    def resolve_preview_endpoint(
        self,
        sandbox_id: str,
        incarnation_id: str,
        endpoint_ref: str | int,
    ) -> dict[str, Any] | None:
        """Resolve an active preview endpoint by endpoint_id (`ep_...`) or guest port."""
        with self._lock:
            if isinstance(endpoint_ref, str) and endpoint_ref.startswith("ep_"):
                row = self._conn.execute(
                    "SELECT * FROM preview_endpoints"
                    " WHERE endpoint_id = ? AND sandbox_id = ? AND incarnation_id = ?"
                    " AND status = 'active'",
                    (endpoint_ref, sandbox_id, incarnation_id),
                ).fetchone()
            else:
                try:
                    if isinstance(endpoint_ref, bool):
                        return None
                    port_int = int(endpoint_ref)
                except (TypeError, ValueError):
                    return None
                row = self._conn.execute(
                    "SELECT * FROM preview_endpoints"
                    " WHERE sandbox_id = ? AND incarnation_id = ?"
                    " AND guest_port = ? AND status = 'active'",
                    (sandbox_id, incarnation_id, port_int),
                ).fetchone()
        return None if row is None else self._preview_endpoint_dict(row)

    def get_active_preview_endpoint_by_route(
        self, route_id: str
    ) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM preview_endpoints WHERE route_id = ? AND status = 'active'",
                (route_id,),
            ).fetchone()
        return None if row is None else self._preview_endpoint_dict(row)

    def update_preview_endpoint(
        self,
        *,
        sandbox_id: str,
        incarnation_id: str,
        endpoint_ref: str | int,
        access: str | None = None,
        preserve_host: bool | None = None,
        expected_policy_revision: int | None = None,
    ) -> tuple[dict[str, Any] | None, bool]:
        """Update endpoint policy/host settings under BEGIN IMMEDIATE.

        Returns `(updated_endpoint, policy_changed)`. When `access` changes,
        increments `policy_revision` and revokes all prior grants and sessions
        for this endpoint so private credentials never survive an access change.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if isinstance(endpoint_ref, str) and endpoint_ref.startswith("ep_"):
                    row = self._conn.execute(
                        "SELECT * FROM preview_endpoints"
                        " WHERE endpoint_id = ? AND sandbox_id = ? AND incarnation_id = ?"
                        " AND status = 'active'",
                        (endpoint_ref, sandbox_id, incarnation_id),
                    ).fetchone()
                else:
                    if isinstance(endpoint_ref, bool):
                        self._conn.execute("ROLLBACK")
                        return None, False
                    try:
                        port_int = int(endpoint_ref)
                    except (TypeError, ValueError):
                        self._conn.execute("ROLLBACK")
                        return None, False
                    row = self._conn.execute(
                        "SELECT * FROM preview_endpoints"
                        " WHERE sandbox_id = ? AND incarnation_id = ?"
                        " AND guest_port = ? AND status = 'active'",
                        (sandbox_id, incarnation_id, port_int),
                    ).fetchone()
                if row is None:
                    self._conn.execute("COMMIT")
                    return None, False

                current = self._preview_endpoint_dict(row)
                if (
                    expected_policy_revision is not None
                    and current["policy_revision"] != int(expected_policy_revision)
                ):
                    raise PolicyRevisionConflict(
                        f"expected policy_revision={expected_policy_revision}, "
                        f"got {current['policy_revision']}",
                        expected=int(expected_policy_revision),
                        actual=current["policy_revision"],
                    )

                new_access = current["access"] if access is None else access
                new_preserve = (
                    current["preserve_host"] if preserve_host is None else bool(preserve_host)
                )
                access_changed = new_access != current["access"]
                new_rev = current["policy_revision"] + (1 if access_changed else 0)
                now = _utc_now()

                self._conn.execute(
                    "UPDATE preview_endpoints"
                    " SET access = ?, preserve_host = ?, policy_revision = ?"
                    " WHERE endpoint_id = ?",
                    (new_access, 1 if new_preserve else 0, new_rev, current["endpoint_id"]),
                )
                if access_changed:
                    self._conn.execute(
                        "UPDATE preview_grants SET revoked_at = ?"
                        " WHERE endpoint_id = ? AND revoked_at IS NULL",
                        (now, current["endpoint_id"]),
                    )
                    self._conn.execute(
                        "UPDATE preview_sessions SET revoked_at = ?"
                        " WHERE endpoint_id = ? AND revoked_at IS NULL",
                        (now, current["endpoint_id"]),
                    )
                updated = self._conn.execute(
                    "SELECT * FROM preview_endpoints WHERE endpoint_id = ?",
                    (current["endpoint_id"],),
                ).fetchone()
                self._conn.execute("COMMIT")
                assert updated is not None
                return self._preview_endpoint_dict(updated), access_changed
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def update_sandbox_preview_guest_ip(
        self, sandbox_id: str, guest_ip: str
    ) -> None:
        with self._lock:
            self._conn.execute(
                "UPDATE preview_endpoints SET guest_ip = ?"
                " WHERE sandbox_id = ? AND status = 'active'",
                (guest_ip, sandbox_id),
            )

    def revoke_preview_endpoint(
        self,
        sandbox_id: str,
        incarnation_id: str,
        endpoint_ref: str | int,
    ) -> dict[str, Any] | None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                existing = self.resolve_preview_endpoint(
                    sandbox_id, incarnation_id, endpoint_ref
                )
                if existing is None:
                    self._conn.execute("COMMIT")
                    return None
                now = _utc_now()
                eid = existing["endpoint_id"]
                self._conn.execute(
                    "UPDATE preview_endpoints SET status = 'revoked', revoked_at = ?"
                    " WHERE endpoint_id = ?",
                    (now, eid),
                )
                self._conn.execute(
                    "UPDATE preview_grants SET revoked_at = ?"
                    " WHERE endpoint_id = ? AND revoked_at IS NULL",
                    (now, eid),
                )
                self._conn.execute(
                    "UPDATE preview_sessions SET revoked_at = ?"
                    " WHERE endpoint_id = ? AND revoked_at IS NULL",
                    (now, eid),
                )
                self._conn.execute("COMMIT")
                existing["status"] = "revoked"
                existing["revoked_at"] = now
                return existing
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def revoke_sandbox_preview_endpoints(self, sandbox_id: str) -> list[str]:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    "SELECT endpoint_id FROM preview_endpoints"
                    " WHERE sandbox_id = ? AND status = 'active'",
                    (sandbox_id,),
                ).fetchall()
                eids = [str(r["endpoint_id"]) for r in rows]
                if eids:
                    now = _utc_now()
                    placeholders = ",".join("?" for _ in eids)
                    self._conn.execute(
                        f"UPDATE preview_endpoints SET status = 'revoked', revoked_at = ?"
                        f" WHERE endpoint_id IN ({placeholders})",
                        (now, *eids),
                    )
                    self._conn.execute(
                        f"UPDATE preview_grants SET revoked_at = ?"
                        f" WHERE endpoint_id IN ({placeholders}) AND revoked_at IS NULL",
                        (now, *eids),
                    )
                    self._conn.execute(
                        f"UPDATE preview_sessions SET revoked_at = ?"
                        f" WHERE endpoint_id IN ({placeholders}) AND revoked_at IS NULL",
                        (now, *eids),
                    )
                self._conn.execute("COMMIT")
                return eids
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def has_preview_endpoints(self, sandbox_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT 1 FROM preview_endpoints"
                " WHERE sandbox_id = ? AND status = 'active' LIMIT 1",
                (sandbox_id,),
            ).fetchone()
        return row is not None

    def count_tenant_preview_endpoints(self, tenant_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM preview_endpoints"
                " WHERE tenant_id = ? AND status = 'active'",
                (tenant_id,),
            ).fetchone()
        return int(row[0])

    def has_ingress(self, sandbox_id: str) -> bool:
        """Fast check whether sandbox_id has any L4 ports or L7 preview endpoints."""
        return self.has_ports(sandbox_id) or self.has_preview_endpoints(sandbox_id)

    def count_tenant_ingress(self, tenant_id: str) -> int:
        """Total L4 ports + active L7 preview endpoints for tenant_id."""
        return self.count_tenant_ports(tenant_id) + self.count_tenant_preview_endpoints(
            tenant_id
        )

    def create_preview_grant(
        self,
        *,
        endpoint: dict[str, Any],
        kind: str,
        expires_in_seconds: int,
        name: str | None = None,
    ) -> tuple[dict[str, Any], str]:
        if kind not in ("api", "share"):
            raise ValueError(f"invalid grant kind: {kind!r}")
        prefix = PREVIEW_API_TOKEN_PREFIX if kind == "api" else PREVIEW_SHARE_TOKEN_PREFIX
        plaintext = prefix + secrets.token_urlsafe(32)
        digest = hash_api_key(plaintext)
        grant_id = "pgr_" + secrets.token_hex(8)
        now = _utc_now()
        expires_at = _utc_after(int(expires_in_seconds))
        with self._lock:
            self._conn.execute(
                "INSERT INTO preview_grants"
                " (grant_id, endpoint_id, tenant_id, sandbox_id, incarnation_id,"
                " kind, name, token_sha256, policy_revision, expires_at, created_at, revoked_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                (
                    grant_id,
                    endpoint["endpoint_id"],
                    endpoint["tenant_id"],
                    endpoint["sandbox_id"],
                    endpoint["incarnation_id"],
                    kind,
                    name,
                    digest,
                    int(endpoint["policy_revision"]),
                    expires_at,
                    now,
                ),
            )
        grant = {
            "grant_id": grant_id,
            "endpoint_id": endpoint["endpoint_id"],
            "kind": kind,
            "name": name,
            "policy_revision": int(endpoint["policy_revision"]),
            "expires_at": expires_at,
            "created_at": now,
            "revoked_at": None,
        }
        return grant, plaintext

    def list_preview_grants(self, endpoint_id: str) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT grant_id, endpoint_id, kind, name, policy_revision,"
                " expires_at, created_at, revoked_at"
                " FROM preview_grants WHERE endpoint_id = ? ORDER BY created_at DESC",
                (endpoint_id,),
            ).fetchall()
        return [
            {**dict(row), "policy_revision": int(row["policy_revision"])}
            for row in rows
        ]

    def revoke_preview_grant(self, endpoint_id: str, grant_id: str) -> bool:
        now = _utc_now()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cursor = self._conn.execute(
                    "UPDATE preview_grants SET revoked_at = ?"
                    " WHERE grant_id = ? AND endpoint_id = ? AND revoked_at IS NULL",
                    (now, grant_id, endpoint_id),
                )
                existed = cursor.rowcount > 0
                if not existed:
                    # Also check if it already exists & was previously revoked
                    found = self._conn.execute(
                        "SELECT 1 FROM preview_grants WHERE grant_id = ? AND endpoint_id = ?",
                        (grant_id, endpoint_id),
                    ).fetchone()
                    existed = found is not None
                self._conn.execute(
                    "UPDATE preview_sessions SET revoked_at = ?"
                    " WHERE grant_id = ? AND endpoint_id = ? AND revoked_at IS NULL",
                    (now, grant_id, endpoint_id),
                )
                self._conn.execute("COMMIT")
                return existed
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise

    def verify_preview_api_token(
        self,
        *,
        endpoint_id: str,
        incarnation_id: str,
        policy_revision: int,
        plaintext_token: str,
    ) -> dict[str, Any] | None:
        if not plaintext_token or not plaintext_token.startswith(PREVIEW_API_TOKEN_PREFIX):
            return None
        digest = hash_api_key(plaintext_token)
        with self._lock:
            row = self._conn.execute(
                "SELECT grant_id, endpoint_id, incarnation_id, kind, token_sha256,"
                " policy_revision, expires_at, revoked_at"
                " FROM preview_grants WHERE token_sha256 = ? AND endpoint_id = ?",
                (digest, endpoint_id),
            ).fetchone()
        if row is None:
            return None
        if not hmac.compare_digest(str(row["token_sha256"]), digest):
            return None
        if (
            row["kind"] != "api"
            or row["revoked_at"] is not None
            or row["incarnation_id"] != incarnation_id
            or int(row["policy_revision"]) != int(policy_revision)
        ):
            return None
        if datetime.fromisoformat(str(row["expires_at"])) <= datetime.now(timezone.utc):
            return None
        return {
            "grant_id": str(row["grant_id"]),
            "endpoint_id": str(row["endpoint_id"]),
            "policy_revision": int(row["policy_revision"]),
            "expires_at": str(row["expires_at"]),
        }

    def exchange_preview_share_token(
        self,
        *,
        endpoint_id: str,
        incarnation_id: str,
        policy_revision: int,
        plaintext_token: str,
    ) -> tuple[dict[str, Any], str] | None:
        if not plaintext_token or not plaintext_token.startswith(PREVIEW_SHARE_TOKEN_PREFIX):
            return None
        digest = hash_api_key(plaintext_token)
        with self._lock:
            row = self._conn.execute(
                "SELECT grant_id, endpoint_id, incarnation_id, kind, token_sha256,"
                " policy_revision, expires_at, revoked_at"
                " FROM preview_grants WHERE token_sha256 = ? AND endpoint_id = ?",
                (digest, endpoint_id),
            ).fetchone()
            if row is None or not hmac.compare_digest(str(row["token_sha256"]), digest):
                return None
            if (
                row["kind"] != "share"
                or row["revoked_at"] is not None
                or row["incarnation_id"] != incarnation_id
                or int(row["policy_revision"]) != int(policy_revision)
            ):
                return None
            if datetime.fromisoformat(str(row["expires_at"])) <= datetime.now(timezone.utc):
                return None

            session_id = "pses_" + secrets.token_hex(8)
            session_plaintext = PREVIEW_SESSION_PREFIX + secrets.token_urlsafe(32)
            session_digest = hash_api_key(session_plaintext)
            now = _utc_now()
            expires_at = str(row["expires_at"])
            self._conn.execute(
                "INSERT INTO preview_sessions"
                " (session_id, grant_id, endpoint_id, session_sha256,"
                " policy_revision, expires_at, created_at, revoked_at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, NULL)",
                (
                    session_id,
                    row["grant_id"],
                    endpoint_id,
                    session_digest,
                    int(policy_revision),
                    expires_at,
                    now,
                ),
            )
        return (
            {
                "session_id": session_id,
                "grant_id": str(row["grant_id"]),
                "endpoint_id": endpoint_id,
                "policy_revision": int(policy_revision),
                "expires_at": expires_at,
            },
            session_plaintext,
        )

    def verify_preview_session(
        self,
        *,
        endpoint_id: str,
        incarnation_id: str,
        policy_revision: int,
        session_plaintext: str,
    ) -> dict[str, Any] | None:
        if not session_plaintext or not session_plaintext.startswith(PREVIEW_SESSION_PREFIX):
            return None
        digest = hash_api_key(session_plaintext)
        with self._lock:
            row = self._conn.execute(
                "SELECT s.session_id, s.grant_id, s.endpoint_id, s.session_sha256,"
                " s.policy_revision AS session_rev, s.expires_at AS session_exp,"
                " s.revoked_at AS session_revoked,"
                " g.incarnation_id, g.policy_revision AS grant_rev,"
                " g.expires_at AS grant_exp, g.revoked_at AS grant_revoked"
                " FROM preview_sessions s"
                " JOIN preview_grants g ON g.grant_id = s.grant_id"
                " WHERE s.session_sha256 = ? AND s.endpoint_id = ?",
                (digest, endpoint_id),
            ).fetchone()
        if row is None or not hmac.compare_digest(str(row["session_sha256"]), digest):
            return None
        if (
            row["session_revoked"] is not None
            or row["grant_revoked"] is not None
            or row["incarnation_id"] != incarnation_id
            or int(row["session_rev"]) != int(policy_revision)
            or int(row["grant_rev"]) != int(policy_revision)
        ):
            return None
        now = datetime.now(timezone.utc)
        s_exp = datetime.fromisoformat(str(row["session_exp"]))
        g_exp = datetime.fromisoformat(str(row["grant_exp"]))
        effective_exp = min(s_exp, g_exp)
        if effective_exp <= now:
            return None
        return {
            "session_id": str(row["session_id"]),
            "grant_id": str(row["grant_id"]),
            "endpoint_id": str(row["endpoint_id"]),
            "policy_revision": int(policy_revision),
            "expires_at": effective_exp.isoformat(timespec="seconds"),
        }

    def revoke_preview_session_by_token(
        self, endpoint_id: str, session_plaintext: str
    ) -> str | None:
        if not session_plaintext or not session_plaintext.startswith(PREVIEW_SESSION_PREFIX):
            return None
        digest = hash_api_key(session_plaintext)
        now = _utc_now()
        with self._lock:
            row = self._conn.execute(
                "SELECT session_id FROM preview_sessions"
                " WHERE session_sha256 = ? AND endpoint_id = ?",
                (digest, endpoint_id),
            ).fetchone()
            if row is None:
                return None
            self._conn.execute(
                "UPDATE preview_sessions SET revoked_at = ?"
                " WHERE session_id = ? AND revoked_at IS NULL",
                (now, row["session_id"]),
            )
            return str(row["session_id"])

    # ----- meta -----------------------------------------------------------

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT value FROM meta WHERE key = ?", (key,)
            ).fetchone()
        return None if row is None else str(row["value"])

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )
