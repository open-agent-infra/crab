from __future__ import annotations

import subprocess
import unittest
from pathlib import Path
from unittest.mock import patch

from crab.engine import EngineConfig, resolve_sandbox_network_mode
from crab.errors import SandboxCreateCleanupError
from crab.ids import SandboxId
from integrations.sandboxes.runtime.network import BenchmarkNetworkManager


class NetworkSelectionTests(unittest.TestCase):
    def test_explicit_values_win_over_daemon_default(self) -> None:
        config = EngineConfig(
            runtime="runc",
            enable_sandbox_network=True,
            enable_interceptor=True,
        )
        self.assertTrue(
            resolve_sandbox_network_mode(
                config, runtime_name="runc", requested=True
            )
        )
        self.assertFalse(
            resolve_sandbox_network_mode(
                config, runtime_name="runc", requested=False
            )
        )

    def test_omitted_value_defaults_to_isolated_when_networking_is_enabled(self) -> None:
        isolated = EngineConfig(
            runtime="runc",
            enable_sandbox_network=True,
            enable_interceptor=False,
            enable_egress_proxy=False,
        )
        host = EngineConfig(
            runtime="runc",
            enable_sandbox_network=False,
            enable_interceptor=False,
            enable_egress_proxy=False,
        )
        self.assertTrue(
            resolve_sandbox_network_mode(
                isolated, runtime_name="runc", requested=None
            )
        )
        self.assertFalse(
            resolve_sandbox_network_mode(host, runtime_name="runc", requested=None)
        )
        self.assertFalse(
            resolve_sandbox_network_mode(
                isolated, runtime_name="docker", requested=None
            )
        )

    def test_non_boolean_value_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "true, false, or null"):
            resolve_sandbox_network_mode(
                EngineConfig(), runtime_name="runc", requested="true"  # type: ignore[arg-type]
            )

    def test_packaged_config_defaults_runc_sandboxes_to_isolated(self) -> None:
        config_path = Path(__file__).resolve().parents[1] / "config" / "crab.yaml"
        config = EngineConfig.from_file(config_path)

        self.assertTrue(config.enable_sandbox_network)
        self.assertTrue(
            resolve_sandbox_network_mode(
                config, runtime_name="runc", requested=None
            )
        )


class NetworkLeaseRollbackTests(unittest.TestCase):
    def test_partial_setup_failure_removes_owned_plumbing_and_recycles_ip(self) -> None:
        manager = BenchmarkNetworkManager()
        manager._bridge_name = "crab-test-bridge"
        commands: list[tuple[str, ...]] = []

        def run(command, **kwargs):
            _ = kwargs
            commands.append(tuple(command))
            if command[:3] == ["ip", "link", "set"] and "master" in command:
                raise subprocess.CalledProcessError(1, command)
            return subprocess.CompletedProcess(command, 0, "", "")

        with patch(
            "integrations.sandboxes.runtime.network.subprocess.run",
            side_effect=run,
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                manager.allocate_lease(SandboxId("sbx-fail"))

        self.assertEqual(manager._leases, {})
        self.assertEqual(manager._free_ip_indices, [2])
        self.assertTrue(
            any(command[:3] == ("ip", "link", "delete") for command in commands)
        )
        self.assertTrue(
            any(command[:3] == ("ip", "netns", "del") for command in commands)
        )

    def test_veth_name_collision_does_not_delete_someone_elses_link(self) -> None:
        manager = BenchmarkNetworkManager()
        manager._bridge_name = "crab-test-bridge"
        commands: list[tuple[str, ...]] = []

        def run(command, **kwargs):
            _ = kwargs
            commands.append(tuple(command))
            if command[:3] == ["ip", "link", "add"]:
                raise subprocess.CalledProcessError(2, command)
            return subprocess.CompletedProcess(command, 0, "", "")

        with patch(
            "integrations.sandboxes.runtime.network.subprocess.run",
            side_effect=run,
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                manager.allocate_lease(SandboxId("sbx-collision"))

        self.assertFalse(
            any(command[:3] == ("ip", "link", "delete") for command in commands)
        )
        self.assertTrue(
            any(command[:3] == ("ip", "netns", "del") for command in commands)
        )
        self.assertEqual(manager._free_ip_indices, [2])

    def test_partial_setup_reports_resources_when_rollback_also_fails(self) -> None:
        manager = BenchmarkNetworkManager()
        manager._bridge_name = "crab-test-bridge"

        def run(command, **kwargs):
            _ = kwargs
            if command[:3] == ["ip", "link", "set"] and "master" in command:
                raise subprocess.CalledProcessError(1, command)
            if command[:3] in (["ip", "link", "delete"], ["ip", "netns", "del"]):
                return subprocess.CompletedProcess(command, 2, "", "cleanup failed")
            return subprocess.CompletedProcess(command, 0, "", "")

        with patch(
            "integrations.sandboxes.runtime.network.subprocess.run",
            side_effect=run,
        ):
            with self.assertRaises(SandboxCreateCleanupError) as raised:
                manager.allocate_lease(SandboxId("sbx-leak"))

        error = raised.exception
        self.assertIsInstance(error.cause, subprocess.CalledProcessError)
        self.assertTrue(any(item.startswith("host-veth=") for item in error.resources))
        self.assertTrue(any(item.startswith("netns=") for item in error.resources))
        self.assertIn("manually before retrying", str(error))
        self.assertEqual(manager._free_ip_indices, [2])


class NetworkLeaseTeardownAndRecycleTests(unittest.TestCase):
    def test_release_lease_deletes_veth_before_netns_and_holds_ip_until_teardown_finishes(
        self,
    ) -> None:
        manager = BenchmarkNetworkManager()
        manager._bridge_name = "crab-test-bridge"
        teardown_cmds: list[tuple[str, ...]] = []
        free_during_teardown: list[list[int]] = []

        def run(command, **kwargs):
            _ = kwargs
            if command[:3] in (["ip", "link", "delete"], ["ip", "netns", "del"]):
                teardown_cmds.append(tuple(command))
                free_during_teardown.append(list(manager._free_ip_indices))
            return subprocess.CompletedProcess(command, 0, "", "")

        with (
            patch(
                "integrations.sandboxes.runtime.network.subprocess.run",
                side_effect=run,
            ),
            patch(
                "integrations.sandboxes.runtime.network.Path.exists",
                return_value=False,
            ),
            patch(
                "integrations.sandboxes.runtime.network.os.path.lexists",
                return_value=False,
            ),
        ):
            lease = manager.allocate_lease(SandboxId("sbx-release-order"))
            self.assertEqual(lease.guest_ip, "10.250.0.2")
            manager.release_lease(SandboxId("sbx-release-order"))

        self.assertEqual(len(teardown_cmds), 2)
        self.assertEqual(teardown_cmds[0][:3], ("ip", "link", "delete"))
        self.assertEqual(teardown_cmds[1][:3], ("ip", "netns", "del"))
        # IP must NOT be in _free_ip_indices while kernel teardown is still running.
        self.assertEqual(free_during_teardown, [[], []])
        # Once teardown completes cleanly, IP is recycled.
        self.assertEqual(manager._free_ip_indices, [2])
        self.assertEqual(manager.quarantined_ip_count, 0)

    def test_release_lease_quarantines_ip_on_teardown_failure_without_hurting_healthy_leases(
        self,
    ) -> None:
        manager = BenchmarkNetworkManager()
        manager._bridge_name = "crab-test-bridge"
        fail_ns: set[str] = set()

        def run(command, **kwargs):
            _ = kwargs
            if command[:3] == ["ip", "netns", "del"] and command[3] in fail_ns:
                return subprocess.CompletedProcess(
                    command, 1, "", "Device or resource busy"
                )
            return subprocess.CompletedProcess(command, 0, "", "")

        with (
            patch(
                "integrations.sandboxes.runtime.network.subprocess.run",
                side_effect=run,
            ),
            patch(
                "integrations.sandboxes.runtime.network.Path.exists",
                return_value=False,
            ),
            patch(
                "integrations.sandboxes.runtime.network.os.path.lexists",
                return_value=False,
            ),
        ):
            lease1 = manager.allocate_lease(SandboxId("sbx-dirty"))
            lease2 = manager.allocate_lease(SandboxId("sbx-clean"))
            self.assertEqual(lease1.guest_ip, "10.250.0.2")
            self.assertEqual(lease2.guest_ip, "10.250.0.3")

            fail_ns.add(lease1.namespace_name)
            manager.release_lease(SandboxId("sbx-dirty"))

            self.assertEqual(manager.quarantined_ip_count, 1)
            self.assertNotIn(2, manager._free_ip_indices)

            # New allocation must skip quarantined IP 2 and advance to 4.
            lease3 = manager.allocate_lease(SandboxId("sbx-fresh"))
            self.assertEqual(lease3.guest_ip, "10.250.0.4")

            # Healthy release still recycles IP 3 cleanly.
            manager.release_lease(SandboxId("sbx-clean"))
            self.assertEqual(manager._free_ip_indices, [3])
            lease4 = manager.allocate_lease(SandboxId("sbx-reuse"))
            self.assertEqual(lease4.guest_ip, "10.250.0.3")
            self.assertEqual(manager.quarantined_ip_count, 1)

    def test_release_lease_recycles_when_plumbing_already_absent(self) -> None:
        manager = BenchmarkNetworkManager()
        manager._bridge_name = "crab-test-bridge"

        def run(command, **kwargs):
            _ = kwargs
            if command[:3] == ["ip", "link", "delete"]:
                return subprocess.CompletedProcess(
                    command, 1, "", 'Cannot find device "vh123"'
                )
            if command[:3] == ["ip", "netns", "del"]:
                return subprocess.CompletedProcess(
                    command, 1, "", "Cannot remove namespace file: No such file or directory"
                )
            return subprocess.CompletedProcess(command, 0, "", "")

        with (
            patch(
                "integrations.sandboxes.runtime.network.subprocess.run",
                side_effect=run,
            ),
            patch(
                "integrations.sandboxes.runtime.network.Path.exists",
                return_value=False,
            ),
            patch(
                "integrations.sandboxes.runtime.network.os.path.lexists",
                return_value=False,
            ),
        ):
            manager.allocate_lease(SandboxId("sbx-absent"))
            manager.release_lease(SandboxId("sbx-absent"))

        self.assertEqual(manager._free_ip_indices, [2])
        self.assertEqual(manager.quarantined_ip_count, 0)

    def test_transfer_lease_holds_replaced_ip_until_teardown_finishes(self) -> None:
        manager = BenchmarkNetworkManager()
        manager._bridge_name = "crab-test-bridge"
        free_during_teardown: list[list[int]] = []

        def run(command, **kwargs):
            _ = kwargs
            if command[:3] in (["ip", "link", "delete"], ["ip", "netns", "del"]):
                free_during_teardown.append(list(manager._free_ip_indices))
            return subprocess.CompletedProcess(command, 0, "", "")

        with (
            patch(
                "integrations.sandboxes.runtime.network.subprocess.run",
                side_effect=run,
            ),
            patch(
                "integrations.sandboxes.runtime.network.Path.exists",
                return_value=False,
            ),
            patch(
                "integrations.sandboxes.runtime.network.os.path.lexists",
                return_value=False,
            ),
        ):
            src = manager.allocate_lease(SandboxId("sbx-src"))
            fork = manager.allocate_lease(SandboxId("sbx-fork"))
            self.assertEqual(src.guest_ip, "10.250.0.2")
            self.assertEqual(fork.guest_ip, "10.250.0.3")

            transferred = manager.transfer_lease(
                SandboxId("sbx-fork"), SandboxId("sbx-src")
            )
            self.assertEqual(transferred.guest_ip, "10.250.0.3")
            self.assertEqual(transferred.sandbox_id, SandboxId("sbx-src"))
            self.assertIsNone(manager.lease_for(SandboxId("sbx-fork")))
            self.assertEqual(manager.lease_for(SandboxId("sbx-src")), transferred)

        self.assertEqual(free_during_teardown, [[], []])
        self.assertEqual(manager._free_ip_indices, [2])

    def test_allocate_lease_is_idempotent_for_existing_sandbox(self) -> None:
        manager = BenchmarkNetworkManager()
        manager._bridge_name = "crab-test-bridge"
        calls: list[tuple[str, ...]] = []

        def run(command, **kwargs):
            _ = kwargs
            calls.append(tuple(command))
            return subprocess.CompletedProcess(command, 0, "", "")

        with patch(
            "integrations.sandboxes.runtime.network.subprocess.run",
            side_effect=run,
        ):
            first = manager.allocate_lease(SandboxId("sbx-idem"))
            count_after_first = len(calls)
            second = manager.allocate_lease(SandboxId("sbx-idem"))

        self.assertEqual(first, second)
        self.assertEqual(len(calls), count_after_first)

    def test_daemon_release_network_lease_rejects_active_container_and_clears_metadata_when_stopped(
        self,
    ) -> None:
        from types import SimpleNamespace
        from crab.daemon.server import _Routes, _TxnConflict

        released: list[SandboxId] = []
        cleared: list[SandboxId] = []
        status_holder = {"status": "running"}

        fake_runtime = SimpleNamespace(
            inspect_runtime=lambda sid: SimpleNamespace(status=status_holder["status"]),
            clear_network_metadata=lambda sid: cleared.append(sid),
        )
        fake_engine = SimpleNamespace(
            runtime=fake_runtime,
            release_network_lease=lambda sid: released.append(sid),
        )
        fake_daemon = SimpleNamespace(require_engine=lambda: fake_engine)
        routes = _Routes(fake_daemon)

        for active_status in ("running", "paused", "created"):
            status_holder["status"] = active_status
            with self.assertRaises(_TxnConflict) as ctx:
                routes.release_network_lease({}, sandbox_id="sbx-active")
            self.assertEqual(ctx.exception.error_type, "lease_in_use")
        self.assertEqual(released, [])
        self.assertEqual(cleared, [])

        status_holder["status"] = "stopped"
        resp = routes.release_network_lease({}, sandbox_id="sbx-active")
        self.assertEqual(resp, {"ok": True})
        self.assertEqual(released, [SandboxId("sbx-active")])
        self.assertEqual(cleared, [SandboxId("sbx-active")])


if __name__ == "__main__":
    unittest.main()
