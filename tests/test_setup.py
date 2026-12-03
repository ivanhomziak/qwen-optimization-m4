import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import setup
import supply_chain as supply
import workflow


class SourceTests(unittest.TestCase):
    def test_digest_identity_rejects_tag_owner_and_short_ids(self):
        for model, _ in setup.MODELS.values():
            expected = supply.model_digest(model)
            supply.verify_model_identity({"id": expected}, model)
            self.assertTrue(supply.pinned_model_ref(model).endswith("@" + expected))
            for value in (None, [], {}, {"id": model, "owned_by": "docker"},
                          {"id": expected[:20]}, {"id": "sha256:" + "0" * 64}):
                with self.subTest(model=model, value=value), self.assertRaises(RuntimeError):
                    supply.verify_model_identity(value, model)

    def test_inspect_failure_is_not_treated_as_missing(self):
        denied = subprocess.CompletedProcess([], 1, "", "permission denied")
        with patch.object(setup, "docker", return_value=denied), self.assertRaises(RuntimeError):
            setup.inspect_model(setup.MODEL)
        missing = subprocess.CompletedProcess([], 1, "", "model not found")
        with patch.object(setup, "docker", return_value=missing):
            self.assertIsNone(setup.inspect_model(setup.MODEL))

    def test_digest_first_tag_is_recognized_for_runtime_and_unload(self):
        for model, _ in setup.MODELS.values():
            expected = setup.model_alias(model)
            self.assertEqual(setup.model_alias(supply.pinned_model_ref(model)), expected)
            self.assertEqual(setup.model_alias(supply.model_digest(model)), expected)
        self.assertNotEqual(setup.model_alias("sha256:" + "0" * 64), setup.model_alias(setup.MODEL))

    def test_pull_uses_digest_and_verifies_before_tagging(self):
        model = setup.MODEL
        digest = supply.model_digest(model)
        calls = []
        def docker(*args, **kwargs):
            calls.append(args)
            return subprocess.CompletedProcess([], 0, json.dumps({"id": digest}), "")
        with patch.object(setup, "docker", side_effect=docker):
            setup.pull_locked_model(model)
        self.assertEqual(calls, [("pull", supply.pinned_model_ref(model)),
                                 ("inspect", digest), ("tag", digest, "docker.io/" + model),
                                 ("inspect", model)])
        calls.clear()
        def bad_docker(*args, **kwargs):
            calls.append(args)
            return subprocess.CompletedProcess([], 0, '{"id":"wrong"}', "")
        with patch.object(setup, "docker", side_effect=bad_docker), self.assertRaises(RuntimeError):
            setup.pull_locked_model(model)
        self.assertFalse(any(call[0] == "tag" for call in calls))

    def test_archive_checksum_rejects_modified_content_and_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory).resolve() / "archive"
            path.write_bytes(b"valid")
            digest = hashlib.sha256(b"valid").hexdigest()
            supply.verify_archive(path, digest, 5)
            path.write_bytes(b"evil!")
            with self.assertRaisesRegex(RuntimeError, "SHA256"):
                supply.verify_archive(path, digest, 5)
            with self.assertRaisesRegex(RuntimeError, "size"):
                supply.verify_archive(path, digest, 6)

    def make_archive(self, path, extra=None):
        files = {
            "qwen-code/manifest.json": json.dumps({"version": supply.QWEN["version"],
                "target": "darwin-arm64", "runtime": "node"}).encode(),
            "qwen-code/bin/qwen": b"#!/bin/sh\nexit 0\n",
            "qwen-code/node/bin/node": b"fake node",
            "qwen-code/lib/cli-entry.js": b"// fixture",
        }
        with tarfile.open(path, "w:gz") as tar:
            for name, content in files.items():
                entry = tarfile.TarInfo(name)
                entry.mode = 0o755
                entry.size = len(content)
                tar.addfile(entry, io.BytesIO(content))
            if extra is not None:
                tar.addfile(extra, io.BytesIO(b""))

    def test_archive_blocks_escape_links_devices_and_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            for name, kind in (("../outside", tarfile.REGTYPE), ("/outside", tarfile.REGTYPE),
                               ("qwen-code/link", tarfile.SYMTYPE),
                               ("qwen-code/hard", tarfile.LNKTYPE),
                               ("qwen-code/pipe", tarfile.FIFOTYPE),
                               ("qwen-code/bin/qwen", tarfile.REGTYPE)):
                with self.subTest(name=name):
                    entry = tarfile.TarInfo(name)
                    entry.type = kind
                    entry.linkname = "../../outside"
                    archive = root / "bad.tar.gz"
                    self.make_archive(archive, entry)
                    destination = root / "out"
                    destination.mkdir(exist_ok=True)
                    with self.assertRaises(ValueError):
                        supply.extract_archive(archive, destination)
                    self.assertEqual(list(destination.iterdir()), [])

    def test_pinned_install_is_atomic_and_reuses_managed_release(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            archive = root / "good.tar.gz"
            self.make_archive(archive)
            blob = archive.read_bytes()
            def download(args, **kwargs):
                self.assertEqual(args[0], "curl")
                self.assertEqual(args[-1], supply.QWEN["url"])
                Path(args[args.index("--output") + 1]).write_bytes(blob)
            with patch.object(supply, "INSTALL_ROOT", root / "installed"), \
                 patch.dict(supply.QWEN, size=len(blob), sha256=hashlib.sha256(blob).hexdigest()), \
                 patch.object(supply.subprocess, "run", side_effect=download) as curl:
                binary = supply.install_qwen()
                self.assertTrue(Path(binary).is_file())
                self.assertEqual(supply.install_qwen(), binary)
                self.assertEqual(curl.call_count, 1)
                self.assertFalse(list((root / "installed").glob(".install-*")))

    def test_failed_download_verification_never_extracts_or_executes(self):
        with tempfile.TemporaryDirectory() as directory:
            def download(args, **kwargs):
                Path(args[args.index("--output") + 1]).write_bytes(b"tampered")
            with patch.object(supply, "INSTALL_ROOT", Path(directory).resolve()), \
                 patch.dict(supply.QWEN, size=8, sha256="0" * 64), \
                 patch.object(supply.subprocess, "run", side_effect=download) as execute, \
                 patch.object(supply, "extract_archive") as extract, \
                 self.assertRaises(RuntimeError):
                supply.install_qwen()
            self.assertEqual(execute.call_count, 1)  # HTTPS download only.
            extract.assert_not_called()
            self.assertEqual(list(Path(directory).resolve().iterdir()), [])


class ProfileTests(unittest.TestCase):
    def test_migrates_latest_without_losing_other_providers(self):
        cfg = {"modelProviders": {"openai": [
            {"id": "ai/qwen3.8:latest"}, {"id": "docker.io/ai/qwen3.8"},
            {"id": "other", "custom": True}]}}
        for context in (32768, 40960):
            result = setup.harden_qwen_config(setup.combined_profile(cfg, context, list(setup.MODELS)))
            entries = result["modelProviders"]["openai"]
            self.assertEqual(len(entries), 3)
            self.assertEqual(entries[1], {"id": "other", "custom": True})
            self.assertEqual(result, setup.harden_qwen_config(
                setup.combined_profile(result, context, list(setup.MODELS))))
            self.assertEqual(result["model"]["baseUrl"], setup.BASE)

    def test_hardening_removes_bypasses_preserves_denials_and_explicit_policy(self):
        cfg = {"tools": {"approvalMode": "yolo", "allowed": ["run_shell_command"]},
               "permissions": {"allow": ["*"], "deny": ["Read(.env)"]},
               "telemetry": {"enabled": True}}
        result = setup.harden_qwen_config(cfg)
        self.assertEqual(result["tools"]["approvalMode"], "default")
        self.assertEqual(result["tools"]["allowed"], [])
        self.assertEqual(result["permissions"]["allow"], [])
        self.assertEqual(result["permissions"]["deny"], ["Read(.env)"])
        self.assertTrue(result["telemetry"]["enabled"])
        self.assertFalse(result["general"]["enableAutoUpdate"])
        self.assertFalse(result["agents"]["crossSessionMessaging"])
        self.assertEqual(cfg["permissions"]["allow"], ["*"])
        self.assertEqual(setup.harden_qwen_config({"tools": {"approvalMode": "plan"}})
                         ["tools"]["approvalMode"], "plan")

    def test_default_and_40k_cli_preview(self):
        for args, expected in (([], "32768"), (["--context", "40960"], "40960")):
            output = io.StringIO()
            with patch.object(sys, "argv", ["setup.py", *args]), patch("sys.stdout", output):
                setup.main()
            self.assertIn("--context-size " + expected, output.getvalue())
            self.assertNotIn(":latest", output.getvalue())

    def test_identity_failure_stops_main_before_install_or_configuration(self):
        def command(*args, **kwargs):
            value = "desktop-linux" if args[:2] == ("docker", "context") else str(32 * 1024**3)
            return subprocess.CompletedProcess([], 0, value, "")
        def docker(*args, **kwargs):
            return subprocess.CompletedProcess([], 0, "llama.cpp Running" if args[0] == "status"
                                                else '{"id":"wrong"}', "")
        with patch.object(sys, "argv", ["setup.py", "--install"]), \
             patch.object(setup.platform, "system", return_value="Darwin"), \
             patch.object(setup.platform, "machine", return_value="arm64"), \
             patch.object(setup.os, "geteuid", return_value=501), \
             patch.dict(setup.os.environ, {}, clear=True), \
             patch.object(setup.shutil, "which", return_value="/docker"), \
             patch.object(setup, "run", side_effect=command), \
             patch.object(setup, "docker", side_effect=docker), \
             patch.object(setup, "api", return_value={"data": []}), \
             patch.object(setup, "ensure_qwen") as installer, \
             patch.object(setup, "save_settings") as save, \
             patch.object(setup, "smoke_test") as infer, \
             self.assertRaises(RuntimeError):
            setup.main()
        installer.assert_not_called()
        save.assert_not_called()
        infer.assert_not_called()


class WorkflowTests(unittest.TestCase):
    def test_role_routing_permissions_and_literal_task(self):
        task = "implement task; $(echo never-executed)"
        for mode, key in workflow.ROLES.items():
            args = workflow.launch_args("/a path/qwen", mode, task)
            self.assertEqual(args[0], "/a path/qwen")
            self.assertEqual(args[args.index("--model") + 1], "docker.io/" + setup.MODELS[key][0])
            self.assertEqual(args[args.index("--approval-mode") + 1], "default")
            self.assertEqual(args[args.index("--extensions") + 1], "none")
            self.assertEqual(args[-1], task)
        self.assertIn("plan", workflow.launch_args("/qwen", "plan", task, "plan"))

    def test_second_launcher_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(workflow, "INSTALL_ROOT", Path(directory).resolve()):
            with workflow.session_lock():
                with self.assertRaises(RuntimeError):
                    with workflow.session_lock():
                        self.fail("second launcher acquired lock")
            with workflow.session_lock():
                pass

    def test_project_approval_bypass_and_hooks_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            project = root / "project"
            (project / ".qwen").mkdir(parents=True)
            target = project / ".qwen/settings.json"
            with patch.object(setup, "SETTINGS", root / "user.json"):
                for cfg in ({"permissions": {"allow": ["*"]}},
                            {"tools": {"allowed": ["run_shell_command"]}},
                            {"hooks": {"startup": "something"}},
                            {"mcpServers": {"server": {}}},
                            {"model": {"baseUrl": "https://example.com"}}):
                    target.write_text(json.dumps(cfg))
                    with self.subTest(cfg=cfg), self.assertRaises(RuntimeError):
                        workflow.review_project_settings(project)
                target.write_text('{"tools":{"approvalMode":"plan"}}')
                self.assertEqual(workflow.review_project_settings(project), "plan")

    def test_failed_agent_unloads_selected_model_and_releases_lock(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            project = root / "project"
            project.mkdir()
            runs = []
            def execute(args, **kwargs):
                runs.append((args, kwargs))
                return subprocess.CompletedProcess(args, 0 if len(runs) == 1 else 7)
            with patch.object(workflow, "INSTALL_ROOT", root / "managed"), \
                 patch.object(workflow.subprocess, "run", side_effect=execute), \
                 patch.object(workflow, "review_project_settings", return_value="default"), \
                 patch.object(setup, "loaded_models", return_value=[]), \
                 patch.object(setup, "inspect_model", return_value={"id": "verified"}), \
                 patch.object(setup, "find_qwen", return_value="/managed/qwen"), \
                 patch.object(setup, "unload") as unload:
                self.assertEqual(workflow.main(["implement", "--project", str(project),
                                                "--task", "approved T001"]), 7)
                unload.assert_called_once_with(setup.MODEL)
                self.assertEqual(runs[1][1]["cwd"], project)
                self.assertEqual(runs[1][1]["env"]["OPENAI_BASE_URL"], setup.BASE)
                with workflow.session_lock():
                    pass

    def test_unrelated_model_blocks_launch_without_unloading(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(workflow, "INSTALL_ROOT", Path(directory).resolve() / "managed"), \
             patch.object(workflow.subprocess, "run") as execute, \
             patch.object(workflow, "review_project_settings", return_value="default"), \
             patch.object(setup, "loaded_models", return_value=["other/model:latest"]), \
             patch.object(setup, "unload") as unload, self.assertRaises(RuntimeError):
            workflow.main(["review", "--project", directory, "--task", "review"])
        self.assertEqual(execute.call_count, 1)  # Operational check only.
        unload.assert_not_called()


if __name__ == "__main__":
    unittest.main()
