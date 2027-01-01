"""L4 TCP port forwarding for sandbox port exposure (S4).

Each `PortForwarder` binds a host port and relays connections to the
sandbox guest's IP:port. `PortManager` orchestrates allocation from a
configurable host-port range and provides lifecycle fencing (suspend/drain
on pause/stop/restore/promote, atomic retarget on promote, hard revocation
barrier on release/kill/shutdown).
"""
from __future__ import annotations

import errno
import logging
import os
import random
import select
import socket
import threading
import time
from typing import Any

logger = logging.getLogger(__name__)

_RELAY_BUF_SIZE = 65536


def _close_quietly(sock: socket.socket | None) -> None:
    if sock is None:
        return
    try:
        sock.close()
    except OSError:
        pass


def _make_nonblocking_socketpair() -> tuple[socket.socket, socket.socket]:
    r, w = socket.socketpair()
    try:
        r.setblocking(False)
        w.setblocking(False)
    except Exception:
        _close_quietly(r)
        _close_quietly(w)
        raise
    return r, w


class PortForwarder:
    """Binds a host port and forwards TCP connections to guest_ip:guest_port.

    Supports lifecycle fencing with a hard revocation/drain barrier:
    - `suspend()` retains the host listener bound (preventing port theft) while
      immediately revoking the current generation, aborting in-flight upstream
      connects, closing and joining all active relay connections, and rejecting
      new incoming TCP connections until `activate(guest_ip)` is called.
    - `stop()` drains all in-flight dials and active relays, closes the host
      listener, joins the accept thread, and releases all control sockets.
    """

    def __init__(
        self,
        host_port: int,
        guest_ip: str,
        guest_port: int,
        *,
        bind_host: str = "0.0.0.0",
        suspended: bool = False,
        idle_timeout: float = 300.0,
        connect_timeout: float = 10.0,
    ) -> None:
        self.host_port = int(host_port)
        self.guest_ip = guest_ip
        self.guest_port = int(guest_port)
        self.bind_host = bind_host
        self.idle_timeout = float(idle_timeout)
        self.connect_timeout = float(connect_timeout)
        self._listener: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._connections: list[_Connection] = []
        self._lock = threading.Lock()
        self._dial_cond = threading.Condition(self._lock)
        self._suspended = bool(suspended)
        self._stopped = False
        self._generation = 0
        self._inflight_dials = 0
        self._wake_r: socket.socket | None = None
        self._wake_w: socket.socket | None = None
        self._gen_cancel_r: socket.socket | None = None
        self._gen_cancel_w: socket.socket | None = None

    @property
    def suspended(self) -> bool:
        with self._lock:
            return self._suspended

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def active_connections(self) -> int:
        with self._lock:
            return sum(1 for c in self._connections if c.alive)

    def _notify_wakeup_locked(self) -> None:
        wake_w = self._wake_w
        if wake_w is None:
            return
        try:
            wake_w.send(b"\x01")
        except (BlockingIOError, OSError):
            pass

    def _drain_wakeup(self) -> None:
        wake_r = self._wake_r
        if wake_r is None:
            return
        try:
            while wake_r.recv(1024):
                pass
        except (BlockingIOError, OSError):
            pass

    def _init_control_sockets(self) -> None:
        wake_r, wake_w = _make_nonblocking_socketpair()
        try:
            gen_r, gen_w = _make_nonblocking_socketpair()
        except Exception:
            _close_quietly(wake_r)
            _close_quietly(wake_w)
            raise
        self._wake_r = wake_r
        self._wake_w = wake_w
        self._gen_cancel_r = gen_r
        self._gen_cancel_w = gen_w

    def _close_control_sockets(self) -> None:
        for sock in (self._gen_cancel_w, self._gen_cancel_r, self._wake_w, self._wake_r):
            _close_quietly(sock)
        self._gen_cancel_w = None
        self._gen_cancel_r = None
        self._wake_w = None
        self._wake_r = None

    def start(self) -> None:
        """Bind and begin accepting connections."""
        self._init_control_sockets()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.bind_host, self.host_port))
            sock.listen(16)
            sock.setblocking(False)
        except Exception:
            _close_quietly(sock)
            self._close_control_sockets()
            raise
        self._listener = sock
        self._accept_thread = threading.Thread(
            target=self._accept_loop, daemon=True, name=f"port-fwd-{self.host_port}"
        )
        self._accept_thread.start()

    def suspend(self) -> None:
        """Fence forwarding without releasing host_port.

        Hard drain barrier: revokes the current generation, interrupts any
        in-flight upstream connect immediately, closes and joins all active
        relay connections, and rejects subsequent client connections until
        `activate(guest_ip)` is called.
        """
        old_cancel_r: socket.socket | None = None
        conns: list[_Connection] = []
        with self._lock:
            if self._stopped:
                return
            if (
                self._suspended
                and self._inflight_dials == 0
                and not self._connections
            ):
                return
            self._suspended = True
            self._generation += 1
            old_cancel_r = self._gen_cancel_r
            old_cancel_w = self._gen_cancel_w
            if self._wake_r is not None:
                self._gen_cancel_r, self._gen_cancel_w = _make_nonblocking_socketpair()
            else:
                self._gen_cancel_r = None
                self._gen_cancel_w = None
            # Closing the write end immediately signals EOF to every select()
            # waiting on old_cancel_r (both in-flight dials and active relays).
            _close_quietly(old_cancel_w)
            conns = list(self._connections)
            self._connections.clear()
            self._notify_wakeup_locked()
            deadline = time.monotonic() + 5.0
            while self._inflight_dials > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    logger.warning(
                        "PortForwarder(%d) timed out waiting for %d in-flight dial(s) during suspend",
                        self.host_port,
                        self._inflight_dials,
                    )
                    break
                self._dial_cond.wait(timeout=remaining)
        for conn in conns:
            conn.close()
        for conn in conns:
            conn.join(timeout=5.0)
        _close_quietly(old_cancel_r)

    def activate(self, guest_ip: str) -> None:
        """Resume forwarding (or atomically retarget to a new guest_ip).

        If currently active on a different guest_ip, drains all connections
        to the old target first before enabling the new target.
        """
        need_drain = False
        with self._lock:
            if self._stopped:
                return
            if not self._suspended and self.guest_ip == guest_ip:
                return
            if not self._suspended and self.guest_ip != guest_ip:
                need_drain = True
        if need_drain:
            self.suspend()
        with self._lock:
            if self._stopped:
                return
            self.guest_ip = guest_ip
            self._suspended = False
            self._notify_wakeup_locked()

    def stop(self) -> None:
        """Hard revocation barrier: drain all connections/dials, close listener, join thread."""
        self.suspend()
        with self._lock:
            if self._stopped:
                return
            self._stopped = True
            listener = self._listener
            self._listener = None
            _close_quietly(listener)
            _close_quietly(self._gen_cancel_w)
            self._gen_cancel_w = None
            self._notify_wakeup_locked()
            accept_thread = self._accept_thread
            self._accept_thread = None
        if accept_thread is not None and accept_thread is not threading.current_thread():
            accept_thread.join(timeout=5.0)
        self._close_control_sockets()

    def _connect_upstream(
        self,
        target_ip: str,
        target_port: int,
        cancel_r: socket.socket,
    ) -> socket.socket:
        """Non-blocking upstream TCP dial interruptible in <1ms via cancel_r."""
        guest_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            guest_sock.setblocking(False)
            err = guest_sock.connect_ex((target_ip, target_port))
            if err != 0:
                in_progress = {errno.EINPROGRESS, errno.EALREADY, errno.EWOULDBLOCK}
                wsa_wouldblock = getattr(errno, "WSAEWOULDBLOCK", None)
                if wsa_wouldblock is not None:
                    in_progress.add(wsa_wouldblock)
                if err not in in_progress:
                    raise OSError(err, os.strerror(err))
                deadline = time.monotonic() + self.connect_timeout
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError(
                            f"upstream connect timed out to {target_ip}:{target_port}"
                        )
                    rlist, wlist, xlist = select.select(
                        [cancel_r], [guest_sock], [guest_sock], remaining
                    )
                    if cancel_r in rlist:
                        raise ConnectionAbortedError("port forwarder generation revoked")
                    if guest_sock in wlist or guest_sock in xlist:
                        so_err = guest_sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                        if so_err != 0:
                            raise OSError(so_err, os.strerror(so_err))
                        break
            guest_sock.setblocking(True)
            return guest_sock
        except BaseException:
            _close_quietly(guest_sock)
            raise

    def _accept_loop(self) -> None:
        listener = self._listener
        wake_r = self._wake_r
        assert listener is not None and wake_r is not None
        while True:
            with self._lock:
                if self._stopped:
                    break
            try:
                readable, _, _ = select.select([listener, wake_r], [], [], 1.0)
            except (OSError, ValueError):
                with self._lock:
                    if self._stopped:
                        break
                continue
            if wake_r in readable:
                self._drain_wakeup()
                with self._lock:
                    if self._stopped:
                        break
            if listener not in readable:
                continue
            try:
                client_sock, _ = listener.accept()
            except (BlockingIOError, InterruptedError, socket.timeout):
                continue
            except OSError:
                with self._lock:
                    if self._stopped:
                        break
                continue
            try:
                client_sock.setblocking(True)
            except OSError:
                _close_quietly(client_sock)
                continue

            with self._lock:
                if self._stopped or self._suspended or self._gen_cancel_r is None:
                    _close_quietly(client_sock)
                    continue
                gen = self._generation
                target_ip = self.guest_ip
                target_port = self.guest_port
                cancel_r = self._gen_cancel_r
                self._inflight_dials += 1

            guest_sock: socket.socket | None = None
            try:
                guest_sock = self._connect_upstream(target_ip, target_port, cancel_r)
            except Exception:
                _close_quietly(client_sock)
                _close_quietly(guest_sock)
                with self._lock:
                    self._inflight_dials -= 1
                    self._dial_cond.notify_all()
                continue

            conn: _Connection | None = None
            with self._lock:
                self._inflight_dials -= 1
                self._dial_cond.notify_all()
                if self._stopped or self._suspended or self._generation != gen:
                    _close_quietly(client_sock)
                    _close_quietly(guest_sock)
                    continue
                self._connections = [c for c in self._connections if c.alive]
                conn = _Connection(client_sock, guest_sock, self.idle_timeout, cancel_r)
                self._connections.append(conn)
            conn.start()


class _Connection:
    """Bidirectional relay between client and guest sockets."""

    def __init__(
        self,
        client: socket.socket,
        guest: socket.socket,
        idle_timeout: float,
        cancel_r: socket.socket,
    ) -> None:
        self._client = client
        self._guest = guest
        self._idle_timeout = idle_timeout
        self._cancel_r = cancel_r
        self._alive = True
        self._thread: threading.Thread | None = None

    @property
    def alive(self) -> bool:
        return self._alive

    def start(self) -> None:
        self._thread = threading.Thread(target=self._relay, daemon=True)
        self._thread.start()

    def join(self, timeout: float | None = 5.0) -> None:
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=timeout)

    def close(self) -> None:
        self._alive = False
        for sock in (self._client, self._guest):
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            _close_quietly(sock)

    def _relay(self) -> None:
        last_activity = time.monotonic()
        try:
            while self._alive:
                readable, _, _ = select.select(
                    [self._client, self._guest, self._cancel_r], [], [], 1.0
                )
                if self._cancel_r in readable or not self._alive:
                    return
                if not readable:
                    if time.monotonic() - last_activity >= self._idle_timeout:
                        return
                    continue
                last_activity = time.monotonic()
                for sock in readable:
                    try:
                        data = sock.recv(_RELAY_BUF_SIZE)
                    except OSError:
                        return
                    if not data:
                        return
                    target = self._guest if sock is self._client else self._client
                    try:
                        target.sendall(data)
                    except OSError:
                        return
        except Exception:
            pass
        finally:
            self.close()


class PortManager:
    """Manages active PortForwarder instances for all sandboxes."""

    def __init__(
        self,
        port_range: tuple[int, int] = (30000, 32767),
        *,
        bind_host: str = "0.0.0.0",
    ) -> None:
        self._port_range = port_range
        self._bind_host = bind_host
        self._forwarders: dict[int, PortForwarder] = {}
        self._sandbox_ports: dict[str, set[int]] = {}
        self._port_owner: dict[int, str] = {}
        self._pending_ports: set[int] = set()
        self._lock = threading.Lock()

    def allocate(
        self,
        sandbox_id: str,
        guest_ip: str,
        guest_port: int,
        *,
        port_range: tuple[int, int] | None = None,
        suspended: bool = False,
    ) -> int:
        """Find a free host port, start a forwarder, return the host_port."""
        lo, hi = port_range or self._port_range
        candidates = list(range(lo, hi + 1))
        random.shuffle(candidates)
        for port in candidates:
            with self._lock:
                if port in self._forwarders or port in self._pending_ports:
                    continue
                self._pending_ports.add(port)
            fwd = PortForwarder(
                port,
                guest_ip,
                guest_port,
                bind_host=self._bind_host,
                suspended=suspended,
            )
            try:
                fwd.start()
            except OSError:
                with self._lock:
                    self._pending_ports.discard(port)
                continue
            with self._lock:
                self._pending_ports.discard(port)
                self._forwarders[port] = fwd
                self._sandbox_ports.setdefault(sandbox_id, set()).add(port)
                self._port_owner[port] = sandbox_id
            return port
        raise RuntimeError(
            f"no free port in range {lo}-{hi} for {sandbox_id}:{guest_port}"
        )

    def get_forwarder(self, host_port: int) -> PortForwarder | None:
        with self._lock:
            return self._forwarders.get(int(host_port))

    def get_port_owner(self, host_port: int) -> str | None:
        with self._lock:
            return self._port_owner.get(int(host_port))

    def suspend_sandbox(self, sandbox_id: str) -> None:
        """Fence all forwarders belonging to sandbox_id (retaining host_ports)."""
        with self._lock:
            ports = list(self._sandbox_ports.get(sandbox_id, ()))
            forwarders = [self._forwarders[p] for p in ports if p in self._forwarders]
        for fwd in forwarders:
            fwd.suspend()

    def activate_sandbox(self, sandbox_id: str, guest_ip: str) -> None:
        """Activate/retarget all forwarders belonging to sandbox_id."""
        with self._lock:
            ports = list(self._sandbox_ports.get(sandbox_id, ()))
            forwarders = [self._forwarders[p] for p in ports if p in self._forwarders]
        for fwd in forwarders:
            fwd.activate(guest_ip)

    def release(self, host_port: int) -> None:
        """Stop a forwarder and remove it."""
        with self._lock:
            fwd = self._forwarders.pop(host_port, None)
            owner = self._port_owner.pop(host_port, None)
            if owner is not None:
                ports = self._sandbox_ports.get(owner)
                if ports is not None:
                    ports.discard(host_port)
                    if not ports:
                        self._sandbox_ports.pop(owner, None)
        if fwd is not None:
            fwd.stop()

    def release_all(self, sandbox_id: str, host_ports: list[int]) -> None:
        """Batch release (used by kill cascade and lease teardown)."""
        with self._lock:
            tracked = set(self._sandbox_ports.get(sandbox_id, ()))
        for port in set(host_ports) | tracked:
            self.release(port)

    def rehydrate(
        self,
        host_port: int,
        guest_ip: str,
        guest_port: int,
        *,
        sandbox_id: str | None = None,
        suspended: bool = False,
    ) -> None:
        """Re-create a forwarder for a persisted allocation (S5 startup).

        Binds the exact host_port (no random scan). Raises OSError if the
        port cannot be bound (caller should clean up the DB row)."""
        fwd = PortForwarder(
            host_port,
            guest_ip,
            guest_port,
            bind_host=self._bind_host,
            suspended=suspended,
        )
        fwd.start()  # raises OSError if bind fails
        with self._lock:
            self._forwarders[host_port] = fwd
            if sandbox_id is not None:
                self._sandbox_ports.setdefault(sandbox_id, set()).add(host_port)
                self._port_owner[host_port] = sandbox_id

    def shutdown(self) -> None:
        """Stop all forwarders."""
        with self._lock:
            ports = list(self._forwarders.keys())
        for port in ports:
            self.release(port)
