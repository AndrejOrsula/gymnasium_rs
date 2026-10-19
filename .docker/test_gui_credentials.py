#!/usr/bin/env python3
"""Black-box tests for the opt-in Docker GUI credential lifecycle.

The launcher is exercised with small Docker, curl and xauth stand-ins.  No
Docker daemon, X server, display, or host Xauthority database is used.
"""

from __future__ import annotations

import base64
import fcntl
import importlib.util
import json
import os
import pty
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import termios
import time
import tty
import unittest
from pathlib import Path
from unittest import mock

REPOSITORY = Path(__file__).resolve().parents[1]
LAUNCHER = REPOSITORY / ".docker" / "run.bash"
SUPERVISOR = REPOSITORY / ".docker" / "gui_supervisor.py"


DOCKER_STUB = r"""#!/usr/bin/env python3
import base64
import csv
import json
import os
import signal
import select
import stat
import sys
import time
from pathlib import Path


def parse_mount(spec):
    try:
        fields = next(csv.reader([spec], delimiter=",", quotechar='"'))
    except (csv.Error, StopIteration):
        fields = spec.split(",")
    values = {}
    options = []
    for field in fields:
        field = field.strip()
        if "=" in field:
            key, value = field.split("=", 1)
            values[key] = value
        elif field:
            options.append(field)
    return values, options


def option_values(args, name):
    values = []
    index = 0
    while index < len(args):
        value = args[index]
        if value == name and index + 1 < len(args):
            values.append(args[index + 1])
            index += 2
            continue
        prefix = name + "="
        if value.startswith(prefix):
            values.append(value[len(prefix):])
        index += 1
    return values


def write_record(record):
    path = Path(os.environ["DOCKER_STUB_RECORD"])
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def read_record():
    try:
        return json.loads(Path(os.environ["DOCKER_STUB_RECORD"]).read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {
            "argv": sys.argv[1:],
            "docker_pid": os.getpid(),
            "docker_pgid": os.getpgrp(),
        }


signal_seen = False


def signal_handler(signum, _frame):
    global signal_seen
    first_signal = not signal_seen
    signal_seen = True
    record = read_record()
    record["signal"] = signum
    record["signal_name"] = signal.Signals(signum).name
    record["signal_pid"] = os.getpid()
    record.setdefault("signals", []).append(signum)
    record["signal_observed"] = True
    write_record(record)
    if os.environ.get("DOCKER_STUB_MODE") == "delayed-signal":
        if not first_signal:
            return
        release = Path(os.environ["DOCKER_STUB_RELEASE"])
        deadline = time.monotonic() + 30.0
        while not release.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not release.exists():
            os._exit(124)
        os._exit(int(os.environ.get("DOCKER_STUB_SIGNAL_STATUS", "39")))
    os._exit(128 + signum)


for _signal in (
    signal.SIGHUP,
    signal.SIGINT,
    signal.SIGTERM,
    signal.SIGQUIT,
    signal.SIGWINCH,
):
    signal.signal(_signal, signal_handler)


if len(sys.argv) < 2:
    sys.exit(2)

command = sys.argv[1]
command_args = sys.argv[2:]
if command == "info":
    sys.exit(0)
if command == "images":
    # `images -q REPOSITORY[:TAG]` lists matching images: the synthetic image
    # exists locally under its repository name, with no other tag.
    if "-q" in command_args and ":" not in command_args[-1].rsplit("/", 1)[-1]:
        print("synthetic-image-id")
    sys.exit(0)
if command == "container":
    sys.exit(0)
if command != "run":
    sys.exit(2)

env_values = {}
index = 0
while index < len(command_args):
    value = command_args[index]
    if value == "--env" and index + 1 < len(command_args):
        item = command_args[index + 1]
        if "=" in item:
            key, env_value = item.split("=", 1)
            env_values[key] = env_value
        index += 2
        continue
    if value.startswith("--env="):
        item = value[len("--env="):]
        if "=" in item:
            key, env_value = item.split("=", 1)
            env_values[key] = env_value
    index += 1

xauthority_target = env_values.get("XAUTHORITY")
mounts = []
index = 0
while index < len(command_args):
    value = command_args[index]
    if value == "--mount" and index + 1 < len(command_args):
        spec = command_args[index + 1]
        values, options = parse_mount(spec)
        mounts.append({
            "kind": "mount",
            "spec": spec,
            "source": values.get("source", values.get("src")),
            "target": values.get("target", values.get("dst")),
            "readonly": (
                "readonly" in options
                or "ro" in options
                or values.get("readonly") == "true"
                or values.get("read_only") == "true"
            ),
        })
        index += 2
        continue
    if value.startswith("--mount="):
        spec = value[len("--mount="):]
        values, options = parse_mount(spec)
        mounts.append({
            "kind": "mount",
            "spec": spec,
            "source": values.get("source", values.get("src")),
            "target": values.get("target", values.get("dst")),
            "readonly": (
                "readonly" in options
                or "ro" in options
                or values.get("readonly") == "true"
                or values.get("read_only") == "true"
            ),
        })
    index += 1

volumes = []
for value in option_values(command_args, "--volume"):
    parts = value.split(":", 2)
    volumes.append({
        "kind": "volume",
        "spec": value,
        "source": parts[0] if parts else None,
        "target": parts[1] if len(parts) > 1 else None,
        "readonly": len(parts) > 2 and "ro" in parts[2].split(","),
    })
mounts.extend(volumes)

mount = next((item for item in mounts if item.get("target") == xauthority_target), None)
record = {
    "argv": sys.argv[1:],
    "run_args": command_args,
    "env": env_values,
    "xauthority_target": xauthority_target,
    "mount": mount,
    "mounts": mounts,
    "docker_pid": os.getpid(),
    "docker_pgid": os.getpgrp(),
    "stdin_isatty": os.isatty(0),
    "stdout_isatty": os.isatty(1),
    "stderr_isatty": os.isatty(2),
    "sudo_stub_used": os.environ.get("SUDO_STUB_USED") == "1",
    "sudo_tty_opened": os.environ.get("SUDO_STUB_TTY_OPENED") == "1",
}
if os.isatty(0):
    try:
        record["foreground_pgrp"] = os.tcgetpgrp(0)
    except OSError as error:
        record["foreground_pgrp_error"] = repr(error)

if os.environ.get("DOCKER_STUB_READ_STDIN") == "1":
    ready, _, _ = select.select([0], [], [], 5.0)
    if ready:
        record["stdin_data_b64"] = base64.b64encode(os.read(0, 65536)).decode("ascii")
    else:
        record["stdin_data_b64"] = ""
else:
    record["stdin_data_b64"] = ""

if mount and mount.get("source"):
    source = Path(mount["source"])
    record["source"] = str(source)
    try:
        source_lstat = source.lstat()
        source_stat = source.stat()
        parent_stat = source.parent.stat()
        record.update({
            "source_is_symlink": stat.S_ISLNK(source_lstat.st_mode),
            "source_lstat_mode": stat.S_IMODE(source_lstat.st_mode),
            "source_mode": stat.S_IMODE(source_stat.st_mode),
            "source_uid": source_stat.st_uid,
            "parent_mode": stat.S_IMODE(parent_stat.st_mode),
            "parent_uid": parent_stat.st_uid,
            "source_content_b64": base64.b64encode(source.read_bytes()).decode("ascii"),
        })
    except (FileNotFoundError, OSError) as error:
        record["source_stat_error"] = repr(error)

write_record(record)

mode = os.environ.get("DOCKER_STUB_MODE", "success")
if mode == "stop":
    os.kill(os.getpid(), signal.SIGSTOP)
    record = read_record()
    record["resumed"] = True
    if os.isatty(0):
        try:
            record["foreground_pgrp_after_resume"] = os.tcgetpgrp(0)
        except OSError as error:
            record["foreground_pgrp_after_resume_error"] = repr(error)
    write_record(record)
    release = Path(os.environ["DOCKER_STUB_RELEASE"])
    deadline = time.monotonic() + 30.0
    while not release.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    if not release.exists():
        record = read_record()
        record["release_timeout"] = True
        write_record(record)
        sys.exit(124)
if mode in ("block", "delayed-signal"):
    release = Path(os.environ["DOCKER_STUB_RELEASE"])
    deadline = time.monotonic() + 30.0
    while not release.exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    if not release.exists():
        record = read_record()
        record["release_timeout"] = True
        write_record(record)
        sys.exit(124)
if mode == "fail":
    sys.exit(int(os.environ.get("DOCKER_STUB_STATUS", "37")))
sys.exit(0)
"""


XAUTH_STUB = r"""#!/usr/bin/env python3
import json
import os
import sys
import time
from pathlib import Path


def log_call(args):
    log = Path(os.environ["XAUTH_STUB_LOG"])
    with log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(args) + "\n")


args = sys.argv[1:]
log_call(args)
mode = os.environ.get("XAUTH_STUB_MODE", "success")
status = int(os.environ.get("XAUTH_STUB_STATUS", "41"))

if args[:1] == ["nlist"]:
    if mode == "delay":
        Path(os.environ["XAUTH_STUB_READY"]).write_text("ready", encoding="utf-8")
        release = Path(os.environ["XAUTH_STUB_RELEASE"])
        deadline = time.monotonic() + 30.0
        while not release.exists() and time.monotonic() < deadline:
            time.sleep(0.01)
        if not release.exists():
            sys.exit(124)
    if mode == "nlist_fail":
        sys.exit(status)
    if mode == "empty":
        sys.exit(0)
    cookie = os.environ.get("XAUTH_STUB_COOKIE", "default")
    print("0123 0020 00000000 COOKIE-" + cookie)
    sys.exit(0)

if len(args) >= 4 and args[0] == "-f" and args[2] == "nmerge":
    target = Path(args[1])
    target.parent.mkdir(parents=True, exist_ok=True)
    if mode == "nmerge_fail":
        for suffix in ("-c", "-l", "-n"):
            (target.parent / (target.name + suffix)).write_text("synthetic-lock", encoding="utf-8")
        sys.exit(status)
    target.write_bytes(sys.stdin.buffer.read())
    if mode == "unexpected":
        (target.parent / "unexpected-from-xauth").write_text("must survive cleanup", encoding="utf-8")
    sys.exit(0)

sys.exit(2)
"""


CURL_STUB = r"""#!/usr/bin/env python3
import sys

# Docker Hub answers 404 for every repository and tag; the synthetic image is
# local only, so a first positional argument is the container command.
sys.stdout.write("404")
sys.exit(0)
"""


SUDO_STUB = r"""#!/usr/bin/env python3
import os
import sys


try:
    tty_fd = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY)
except OSError:
    sys.exit(125)
os.close(tty_fd)

if len(sys.argv) < 2:
    sys.exit(2)
environment = os.environ.copy()
environment["SUDO_STUB_USED"] = "1"
environment["SUDO_STUB_TTY_OPENED"] = "1"
os.execvpe(sys.argv[1], sys.argv[1:], environment)
"""


class GuiCredentialsTest(unittest.TestCase):
    maxDiff = None

    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="docker-gui-credentials-"))
        self.root.chmod(0o700)
        self.tmpdir = self.root / 'tmp dir,with"quote'
        self.tmpdir.mkdir(mode=0o700)
        self.bin_dir = self.root / "bin"
        self.bin_dir.mkdir(mode=0o700)
        self.state_dir = self.root / "state"
        self.state_dir.mkdir(mode=0o700)
        self.fake_input = self.root / "caller-xauthority"
        self.fake_input.write_bytes(b"REAL_CALLER_CREDENTIAL_MUST_NOT_BE_USED")
        self.fake_input.chmod(0o600)
        self._write_executable("docker", DOCKER_STUB)
        self._write_executable("xauth", XAUTH_STUB)
        self._write_executable("curl", CURL_STUB)
        self._write_executable("sudo", SUDO_STUB)
        self.xauth_log = self.state_dir / "xauth-calls.jsonl"
        self.invocation_number = 0
        self.live_processes = []
        self.pty_control_fds = {}

    def tearDown(self):
        for process in list(self.live_processes):
            if process.poll() is None:
                self._kill_process_group(process)
        self._kill_recorded_child_groups()
        for process in list(self.live_processes):
            try:
                process.communicate(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._kill_process_group(process)
                try:
                    process.communicate(timeout=2.0)
                except subprocess.TimeoutExpired:
                    pass
        self._kill_recorded_child_groups()
        self._close_all_pty_control_fds()
        shutil.rmtree(self.root, ignore_errors=True)

    def _write_executable(self, name, content):
        path = self.bin_dir / name
        path.write_text(content, encoding="utf-8")
        path.chmod(0o700)

    def _base_environment(self):
        return {
            "PATH": str(self.bin_dir) + ":/usr/bin:/bin",
            "USER": os.environ.get("USER", "synthetic-user"),
            "LOGNAME": os.environ.get("USER", "synthetic-user"),
            "LANG": "C",
            "LC_ALL": "C",
            "TMPDIR": str(self.tmpdir),
            "TMP": str(self.tmpdir),
            "TEMP": str(self.tmpdir),
            "DISPLAY": ":synthetic-display",
            "XAUTHORITY": str(self.fake_input),
            "ENABLE_GUI": "true",
            "ENABLE_GPU": "false",
            "ENABLE_HOST_NETWORK": "false",
            "ENABLE_HOST_IPC": "false",
            "DOCKER_USE_SUDO": "false",
            "DOCKER_RUN_OPTS": "--interactive --tty --rm",
            "IMAGE_NAME": "example/gymnasium_rs",
            "CONTAINER_NAME": "synthetic-gui-container",
            "REPOSITORY_NAME": "gymnasium_rs",
            "DOCKER_STUB_STATE": str(self.state_dir),
            "DOCKER_STUB_MODE": "success",
            "DOCKER_STUB_STATUS": "37",
            "DOCKER_STUB_SIGNAL_STATUS": "39",
            "DOCKER_STUB_READ_STDIN": "0",
            "XAUTH_STUB_LOG": str(self.xauth_log),
            "XAUTH_STUB_MODE": "success",
            "XAUTH_STUB_STATUS": "41",
            "XAUTH_STUB_COOKIE": "default-cookie",
            "REAL_PYTHON": sys.executable,
        }

    def _new_invocation(self, **updates):
        self.invocation_number += 1
        number = self.invocation_number
        record = self.state_dir / ("docker-record-%d.json" % number)
        release = self.state_dir / ("docker-release-%d" % number)
        environment = self._base_environment()
        environment.update(
            {
                "DOCKER_STUB_RECORD": str(record),
                "DOCKER_STUB_RELEASE": str(release),
                "XAUTH_STUB_READY": str(self.state_dir / ("xauth-ready-%d" % number)),
                "XAUTH_STUB_RELEASE": str(release),
                "XAUTH_STUB_COOKIE": "cookie-%d" % number,
            }
        )
        environment.update(updates)
        for key, value in list(environment.items()):
            if value is None:
                environment.pop(key)
        return environment, record, release

    def _start(self, launcher_args=(), pty_mode=False, pty_raw=True, **updates):
        environment, record, release = self._new_invocation(**updates)
        command = ["bash", str(LAUNCHER), *launcher_args]

        def setup_child():
            os.setsid()
            os.umask(0o022)

        popen_kwargs = {
            "cwd": str(REPOSITORY),
            "env": environment,
            "close_fds": True,
            "preexec_fn": setup_child,
        }
        master = None
        if pty_mode:
            master, slave = pty.openpty()
            if pty_raw:
                tty.setraw(slave)

            def setup_pty_child():
                os.setsid()
                fcntl.ioctl(slave, termios.TIOCSCTTY, 0)
                os.umask(0o022)

            popen_kwargs["preexec_fn"] = setup_pty_child
            process = subprocess.Popen(
                command,
                stdin=slave,
                stdout=slave,
                stderr=slave,
                **popen_kwargs,
            )
            control_fd = os.open(os.ttyname(slave), os.O_RDWR | os.O_NOCTTY)
            self.pty_control_fds[process.pid] = control_fd
            os.close(slave)
        else:
            process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                **popen_kwargs,
            )
        self.live_processes.append(process)
        return process, record, release, master

    def _read_record(self, path):
        return json.loads(path.read_text(encoding="utf-8"))

    def _wait_for_record(self, process, path, timeout=5.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if path.exists():
                try:
                    return self._read_record(path)
                except json.JSONDecodeError:
                    pass
            if process.poll() is not None:
                break
            time.sleep(0.01)
        if process.poll() is None:
            self._kill_process_group(process)
        self._kill_recorded_child_groups()
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass
        self.fail("Docker stub did not publish its ready record: %s" % path)

    @staticmethod
    def _kill_process_group(process):
        if process.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(process.pid), signal.SIGKILL)
        except ProcessLookupError:
            process.kill()

    def _kill_recorded_child_groups(self):
        """Kill only child groups whose Docker stub recorded their ownership."""
        if not self.state_dir.exists():
            return
        own_group = os.getpgrp()
        for path in self.state_dir.glob("docker-record-*.json"):
            try:
                record = self._read_record(path)
                group = int(record.get("docker_pgid", 0))
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                continue
            if group <= 1 or group == own_group:
                continue
            try:
                # A recorded PID can be reused after a test finishes. Check the
                # live process's unique fixture path before sending any signal.
                command = Path("/proc/%d/cmdline" % group).read_bytes().split(b"\0")
                if os.fsencode(self.bin_dir / "docker") not in command:
                    continue
                os.killpg(group, signal.SIGKILL)
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                pass

    def _close_pty_control_fd(self, process):
        control_fd = self.pty_control_fds.pop(process.pid, None)
        if control_fd is not None:
            try:
                os.close(control_fd)
            except OSError:
                pass

    def _close_all_pty_control_fds(self):
        for process_pid in list(self.pty_control_fds):
            control_fd = self.pty_control_fds.pop(process_pid)
            try:
                os.close(control_fd)
            except OSError:
                pass

    def _wait_until(self, predicate, timeout=5.0, description="condition"):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            value = predicate()
            if value:
                return value
            time.sleep(0.01)
        self.fail("timed out waiting for %s" % description)

    @staticmethod
    def _process_state(process):
        try:
            fields = (
                Path("/proc/%d/stat" % process.pid).read_text(encoding="ascii").split()
            )
        except (FileNotFoundError, OSError):
            return None
        return fields[2] if len(fields) > 2 else None

    def _finish(self, process, input_data=None, master=None, timeout=8.0):
        try:
            if master is None:
                stdout, stderr = process.communicate(input=input_data, timeout=timeout)
            else:
                process.wait(timeout=timeout)
                stdout = b""
                stderr = b""
        except subprocess.TimeoutExpired:
            self._kill_process_group(process)
            self._kill_recorded_child_groups()
            try:
                stdout, stderr = process.communicate(timeout=2.0)
            except subprocess.TimeoutExpired:
                stdout, stderr = b"", b""
            self.fail("launcher did not exit; stdout=%r stderr=%r" % (stdout, stderr))
        finally:
            if master is not None:
                try:
                    os.close(master)
                except OSError:
                    pass
            self._close_pty_control_fd(process)
            if process in self.live_processes:
                self.live_processes.remove(process)
        return process.returncode, stdout, stderr

    def _release_and_finish(self, process, release, master=None):
        release.touch()
        return self._finish(process, master=master)

    def _assert_tmpdir_clean(self, allowed=()):
        allowed = {Path(path) for path in allowed}
        entries = [path for path in self.tmpdir.rglob("*") if path not in allowed]
        self.assertEqual(
            [], entries, "launcher-owned credential artifacts remain: %s" % entries
        )

    def _assert_status(self, actual, expected, stdout=b"", stderr=b""):
        self.assertEqual(
            expected,
            actual,
            "unexpected launcher status; stdout=%r stderr=%r" % (stdout, stderr),
        )

    def _install_predictable_sentinel(self):
        sentinel = self.root / "sentinel"
        sentinel.write_bytes(b"ORIGINAL_SENTINEL")
        sentinel.chmod(0o600)
        old_path = self.tmpdir / "xauth_docker_gymnasium_rs"
        old_path.symlink_to(sentinel)
        return old_path, sentinel

    def test_private_cookie_file_and_read_only_mount(self):
        process, record_path, release, _ = self._start(
            DOCKER_STUB_MODE="block", XAUTH_STUB_COOKIE="private"
        )
        record = self._wait_for_record(process, record_path)
        self.assertTrue(record["mount"]["readonly"])
        self.assertEqual(0o644, record["source_mode"])
        self.assertEqual(0o644, record["source_lstat_mode"])
        self.assertEqual(0o700, record["parent_mode"])
        self.assertEqual(os.getuid(), record["source_uid"])
        self.assertEqual(os.getuid(), record["parent_uid"])
        self.assertNotEqual(str(self.tmpdir), str(Path(record["source"]).parent))
        self.assertNotEqual(str(self.fake_input), record["source"])
        self.assertNotEqual(str(self.fake_input), record["xauthority_target"])
        self.assertFalse(record["source_is_symlink"])
        self.assertIn(
            b"COOKIE-private",
            base64.b64decode(record["source_content_b64"]),
        )
        self.assertNotIn(
            b"REAL_CALLER_CREDENTIAL_MUST_NOT_BE_USED",
            base64.b64decode(record["source_content_b64"]),
        )
        status, stdout, stderr = self._release_and_finish(process, release)
        self._assert_status(status, 0, stdout, stderr)
        self._assert_tmpdir_clean()

    def test_predictable_symlink_and_sentinel_are_untouched(self):
        old_path, sentinel = self._install_predictable_sentinel()
        before_bytes = sentinel.read_bytes()
        before_mode = stat.S_IMODE(sentinel.stat().st_mode)
        process, record_path, _, _ = self._start()
        status, stdout, stderr = self._finish(process)
        self._assert_status(status, 0, stdout, stderr)
        self.assertTrue(old_path.is_symlink())
        self.assertEqual(str(sentinel), os.readlink(old_path))
        self.assertEqual(before_bytes, sentinel.read_bytes())
        self.assertEqual(before_mode, stat.S_IMODE(sentinel.stat().st_mode))
        self.assertTrue(record_path.exists())
        self._assert_tmpdir_clean(allowed=(old_path,))

    def test_success_and_docker_failure_clean_up_and_preserve_status(self):
        process, record_path, _, _ = self._start(DOCKER_STUB_MODE="success")
        status, stdout, stderr = self._finish(process)
        self._assert_status(status, 0, stdout, stderr)
        self.assertTrue(record_path.exists())
        self._assert_tmpdir_clean()

        process, record_path, _, _ = self._start(
            DOCKER_STUB_MODE="fail",
            DOCKER_STUB_STATUS="37",
        )
        status, stdout, stderr = self._finish(process)
        self._assert_status(status, 37, stdout, stderr)
        self.assertTrue(record_path.exists())
        self._assert_tmpdir_clean()

    def test_cleanup_failure_is_reported_without_recursive_delete_or_status_loss(self):
        process, record_path, _, _ = self._start(XAUTH_STUB_MODE="unexpected")
        status, stdout, stderr = self._finish(process)
        self.assertNotEqual(
            0,
            status,
            "cleanup failure was hidden; stdout=%r stderr=%r" % (stdout, stderr),
        )
        record = self._read_record(record_path)
        source = Path(record["source"])
        self.assertFalse(source.exists())
        self.assertTrue(source.parent.joinpath("unexpected-from-xauth").exists())

        process, record_path, _, _ = self._start(
            XAUTH_STUB_MODE="unexpected",
            DOCKER_STUB_MODE="fail",
            DOCKER_STUB_STATUS="37",
        )
        status, stdout, stderr = self._finish(process)
        self._assert_status(status, 37, stdout, stderr)
        record = self._read_record(record_path)
        source = Path(record["source"])
        self.assertFalse(source.exists())
        self.assertTrue(source.parent.joinpath("unexpected-from-xauth").exists())

    def test_missing_display_and_xauth_failures_clean_up(self):
        cases = (
            {"DISPLAY": None},
            {"XAUTH_STUB_MODE": "nlist_fail", "XAUTH_STUB_STATUS": "41"},
            {"XAUTH_STUB_MODE": "nmerge_fail", "XAUTH_STUB_STATUS": "42"},
        )
        for updates in cases:
            with self.subTest(updates=updates):
                process, record_path, _, _ = self._start(**updates)
                status, stdout, stderr = self._finish(process)
                self.assertNotEqual(
                    0,
                    status,
                    "setup failure unexpectedly succeeded; stdout=%r stderr=%r"
                    % (stdout, stderr),
                )
                self.assertFalse(record_path.exists())
                if "DISPLAY" in updates and updates["DISPLAY"] is None:
                    self.assertFalse(self.xauth_log.exists())
                else:
                    self._assert_status(
                        status, int(updates["XAUTH_STUB_STATUS"]), stdout, stderr
                    )
                self._assert_tmpdir_clean()

    def test_setup_signal_during_xauth_cleans_private_directory(self):
        for group_signal in (False, True):
            with self.subTest(group_signal=group_signal):
                process, record_path, _, _ = self._start(XAUTH_STUB_MODE="delay")
                ready = self.state_dir / ("xauth-ready-%d" % self.invocation_number)
                self._wait_until(ready.exists, description="delayed xauth setup")
                if group_signal:
                    launcher_pgid = os.getpgid(process.pid)
                    self.assertNotEqual(launcher_pgid, os.getpgrp())
                    os.killpg(launcher_pgid, signal.SIGTERM)
                else:
                    process.send_signal(signal.SIGTERM)
                status, stdout, stderr = self._finish(process)
                self._assert_status(status, 128 + signal.SIGTERM.value, stdout, stderr)
                self.assertFalse(record_path.exists())
                self.assertTrue(self.xauth_log.exists())
                self._assert_tmpdir_clean()

    def test_empty_nlist_remains_compatible(self):
        process, record_path, _, _ = self._start(XAUTH_STUB_MODE="empty")
        status, stdout, stderr = self._finish(process)
        self._assert_status(status, 0, stdout, stderr)
        record = self._read_record(record_path)
        self.assertEqual(b"", base64.b64decode(record["source_content_b64"]))
        self._assert_tmpdir_clean()

    def test_gui_restart_is_rejected_before_setup_and_gui_off_preserves_flags(self):
        old_path, sentinel = self._install_predictable_sentinel()
        before = (sentinel.read_bytes(), stat.S_IMODE(sentinel.stat().st_mode))
        process, record_path, _, _ = self._start(DOCKER_RUN_OPTS="--restart=always")
        status, stdout, stderr = self._finish(process)
        self.assertNotEqual(
            0,
            status,
            "automatic restart was accepted; stdout=%r stderr=%r" % (stdout, stderr),
        )
        self.assertFalse(record_path.exists())
        self.assertFalse(self.xauth_log.exists())
        self.assertEqual(
            before, (sentinel.read_bytes(), stat.S_IMODE(sentinel.stat().st_mode))
        )
        self._assert_tmpdir_clean(allowed=(old_path,))

        process, record_path, _, _ = self._start(DOCKER_RUN_OPTS="--restart=no")
        status, stdout, stderr = self._finish(process)
        self._assert_status(status, 0, stdout, stderr)
        self.assertTrue(record_path.exists())
        self._assert_tmpdir_clean(allowed=(old_path,))

        process, record_path, _, _ = self._start(
            ENABLE_GUI="false",
            DOCKER_RUN_OPTS="--restart=always --detach --user 4321:4321",
        )
        status, stdout, stderr = self._finish(process)
        self._assert_status(status, 0, stdout, stderr)
        record = self._read_record(record_path)
        args = record["run_args"]
        self.assertIn("--restart=always", args)
        self.assertIn("--detach", args)
        self.assertIn("--user", args)
        self.assertIn("4321:4321", args)
        self.assertNotIn("XAUTHORITY", record["env"])
        self._assert_tmpdir_clean(allowed=(old_path,))

    def test_restart_like_option_values_are_forwarded_as_data(self):
        for options in (
            "--label --restart=always --rm",
            "--env --restart=always --restart no",
            "--annotation --restart=on-failure:2 --restart=no",
            "--entrypoint --restart=always --rm",
            "-itl --restart=always --rm",
            "-e--restart=always -it --rm",
        ):
            with self.subTest(options=options):
                process, record_path, _, _ = self._start(DOCKER_RUN_OPTS=options)
                status, stdout, stderr = self._finish(process)
                self._assert_status(status, 0, stdout, stderr)
                record = self._read_record(record_path)
                arguments = record["run_args"]
                start = arguments.index(options.split()[0])
                self.assertEqual(
                    options.split(), arguments[start : start + len(options.split())]
                )
                self._assert_tmpdir_clean()

    def test_unknown_option_arity_is_rejected_but_attached_future_data_survives(self):
        process, record_path, _, _ = self._start(DOCKER_RUN_OPTS="--future-option")
        status, stdout, stderr = self._finish(process)
        self.assertNotEqual(0, status, (stdout, stderr))
        self.assertFalse(record_path.exists())
        self.assertFalse(self.xauth_log.exists())
        self._assert_tmpdir_clean()

        process, record_path, _, _ = self._start(
            DOCKER_RUN_OPTS="--future-option=--restart=always --rm"
        )
        status, stdout, stderr = self._finish(process)
        self._assert_status(status, 0, stdout, stderr)
        record = self._read_record(record_path)
        arguments = record["run_args"]
        start = arguments.index("--future-option=--restart=always")
        self.assertEqual(
            ["--future-option=--restart=always", "--rm"],
            arguments[start : start + 2],
        )
        self._assert_tmpdir_clean()

    def _run_supervisor_directly(self, command):
        environment = self._base_environment()
        return subprocess.run(
            [sys.executable, str(SUPERVISOR), "1", *command],
            cwd=str(REPOSITORY),
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=5.0,
        )

    def _install_delayed_python_shim(self):
        content = (
            """#!%s
import os
import signal
import sys
import time
from pathlib import Path


def terminate(number, _frame):
    sys.exit(128 + number)


signal.signal(signal.SIGTERM, terminate)
real_python = os.environ["REAL_PYTHON"]
if len(sys.argv) > 1 and sys.argv[1] == "-c":
    os.execv(real_python, [real_python, *sys.argv[1:]])
if len(sys.argv) > 1 and sys.argv[1].endswith("gui_supervisor.py"):
    Path(os.environ["PYTHON_SHIM_READY"]).write_text("ready", encoding="utf-8")
    time.sleep(30.0)
os.execv(real_python, [real_python, *sys.argv[1:]])
"""
            % sys.executable
        )
        self._write_executable("python3", content)

    def test_supervisor_missing_and_denied_commands_clean_credentials(self):
        missing = self.root / "does-not-exist"
        result = self._run_supervisor_directly([str(missing), "run"])
        self.assertEqual(127, result.returncode, result.stderr)
        self._assert_tmpdir_clean()

        denied = self.root / "denied-command-executable"
        denied.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        denied.chmod(0o644)
        result = self._run_supervisor_directly([str(denied), "run"])
        self.assertEqual(126, result.returncode, result.stderr)
        denied.unlink()
        self._assert_tmpdir_clean()

    def test_term_during_python_startup_leaves_no_credentials(self):
        self._install_delayed_python_shim()
        ready = self.state_dir / "python-shim-ready"
        process, record_path, _, _ = self._start(PYTHON_SHIM_READY=str(ready))
        self._wait_until(ready.exists, description="delayed Python startup")
        launcher_pgid = os.getpgid(process.pid)
        self.assertNotEqual(launcher_pgid, os.getpgrp())
        os.killpg(launcher_pgid, signal.SIGTERM)
        status, stdout, stderr = self._finish(process)
        self._assert_status(status, 128 + signal.SIGTERM.value, stdout, stderr)
        self.assertFalse(record_path.exists())
        self.assertFalse(self.xauth_log.exists())
        self._assert_tmpdir_clean()

    def test_supervisor_early_winch_and_cont_do_not_replace_child_status(self):
        for early_signal in (signal.SIGWINCH, signal.SIGCONT):
            with self.subTest(signal=early_signal.name):
                module_spec = importlib.util.spec_from_file_location(
                    "gui_supervisor_test_%s" % early_signal.value,
                    SUPERVISOR,
                )
                supervisor = importlib.util.module_from_spec(module_spec)
                module_spec.loader.exec_module(supervisor)
                original_open = supervisor.os.open
                previous_handlers = {
                    number: signal.getsignal(number)
                    for number in supervisor.FORWARDED_SIGNALS
                }

                def open_after_signal(*args, _signal=early_signal, **kwargs):
                    signal.raise_signal(_signal)
                    return original_open(*args, **kwargs)

                try:
                    with mock.patch.object(supervisor.os, "open", open_after_signal):
                        status = supervisor.supervise(["/bin/sh", "-c", "exit 37"])
                finally:
                    for number, handler in previous_handlers.items():
                        signal.signal(number, handler)
                self.assertEqual(37, status)

    def test_custom_user_and_detach_are_supported_with_gui(self):
        process, record_path, _, _ = self._start(
            DOCKER_RUN_OPTS="--detach --user 4321:4321 --rm",
        )
        status, stdout, stderr = self._finish(process)
        self._assert_status(status, 0, stdout, stderr)
        record = self._read_record(record_path)
        args = record["run_args"]
        self.assertIn("--detach", args)
        self.assertIn("--user", args)
        self.assertIn("4321:4321", args)
        self.assertTrue(record["mount"]["readonly"])
        self._assert_tmpdir_clean()

    def test_background_job_acquires_foreground_when_continued(self):
        module_spec = importlib.util.spec_from_file_location(
            "gui_supervisor_background_test", SUPERVISOR
        )
        supervisor = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(supervisor)
        previous_handlers = {
            number: signal.getsignal(number) for number in supervisor.FORWARDED_SIGNALS
        }
        own_group = os.getpgrp()
        child = mock.Mock(pid=own_group + 2, returncode=None)
        terminal = {"foreground": own_group + 1}
        deliveries = []

        def set_foreground(_fd, group):
            terminal["foreground"] = group

        def foreground_then_finish(_pid, _options):
            # The invoking shell gives this previously background job the
            # terminal, then sends CONT. The child must own it before resuming.
            terminal["foreground"] = own_group
            signal.raise_signal(signal.SIGCONT)
            return child.pid, 37 << 8

        try:
            with (
                mock.patch.object(supervisor.os, "open", return_value=10),
                mock.patch.object(supervisor.os, "close"),
                mock.patch.object(
                    supervisor.os,
                    "tcgetpgrp",
                    side_effect=lambda _fd: terminal["foreground"],
                ),
                mock.patch.object(
                    supervisor.os, "tcsetpgrp", side_effect=set_foreground
                ),
                mock.patch.object(supervisor.subprocess, "Popen", return_value=child),
                mock.patch.object(
                    supervisor.os, "waitpid", side_effect=foreground_then_finish
                ),
                mock.patch.object(
                    supervisor.os,
                    "killpg",
                    side_effect=lambda group, number: deliveries.append(
                        (group, number, terminal["foreground"])
                    ),
                ),
            ):
                status = supervisor.supervise(["unused-docker-command"])
        finally:
            for number, handler in previous_handlers.items():
                signal.signal(number, handler)
        self.assertEqual(37, status)
        self.assertEqual([(child.pid, signal.SIGCONT, child.pid)], deliveries)
        self.assertEqual(own_group, terminal["foreground"])

    def test_stdin_and_existing_options_are_forwarded_when_gui_is_off(self):
        process, record_path, _, _ = self._start(
            launcher_args=(
                "-v",
                "/synthetic-host:/synthetic-container:ro",
                "-e",
                "FOO=bar",
                "echo",
                "hello world",
            ),
            ENABLE_GUI="false",
            DOCKER_STUB_READ_STDIN="1",
        )
        status, stdout, stderr = self._finish(process, input_data=b"stdin-payload\n")
        self._assert_status(status, 0, stdout, stderr)
        record = self._read_record(record_path)
        self.assertFalse(record["stdin_isatty"])
        self.assertEqual(b"stdin-payload\n", base64.b64decode(record["stdin_data_b64"]))
        args = record["run_args"]
        self.assertIn("--interactive", args)
        self.assertIn("--tty", args)
        self.assertIn("--rm", args)
        self.assertIn("/synthetic-host:/synthetic-container:ro", args)
        self.assertIn("bar", record["env"].values())
        image_index = args.index("example/gymnasium_rs")
        self.assertEqual(["echo", "hello world"], args[image_index + 1 :])
        self.assertNotIn("XAUTHORITY", record["env"])
        self._assert_tmpdir_clean()

    def test_pty_stdin_is_a_tty_and_remains_readable(self):
        process, record_path, release, master = self._start(
            pty_mode=True,
            DOCKER_STUB_MODE="block",
            DOCKER_STUB_READ_STDIN="1",
        )
        try:
            os.write(master, b"pty-byte")
            record = self._wait_for_record(process, record_path)
            self.assertTrue(record["stdin_isatty"])
            self.assertEqual(b"pty-byte", base64.b64decode(record["stdin_data_b64"]))
            status, stdout, stderr = self._release_and_finish(
                process, release, master=master
            )
            master = None
            self._assert_status(status, 0, stdout, stderr)
        finally:
            if master is not None:
                os.close(master)
        self._assert_tmpdir_clean()

    def test_pty_ctrl_c_reaches_running_child_and_cleans_up(self):
        process, record_path, _, master = self._start(
            pty_mode=True,
            pty_raw=False,
            DOCKER_STUB_MODE="block",
        )
        try:
            record = self._wait_for_record(process, record_path)
            self.assertTrue(record["stdin_isatty"])
            self.assertEqual(record["docker_pgid"], record["foreground_pgrp"])
            self.assertEqual(record["docker_pgid"], os.tcgetpgrp(master))
            os.write(master, b"\x03")
            status, stdout, stderr = self._finish(process, master=master)
            master = None
            record = self._read_record(record_path)
            self.assertEqual(
                signal.SIGINT.value, record.get("signal"), (stdout, stderr)
            )
            self.assertEqual(128 + signal.SIGINT.value, status, (stdout, stderr))
        finally:
            if master is not None:
                os.close(master)
        self._assert_tmpdir_clean()

    def test_group_signals_forward_once_after_observation_and_preserve_status(self):
        for forwarded_signal in (
            signal.SIGHUP,
            signal.SIGINT,
            signal.SIGTERM,
            signal.SIGQUIT,
        ):
            with self.subTest(signal=forwarded_signal.name):
                process, record_path, release, _ = self._start(
                    DOCKER_STUB_MODE="delayed-signal",
                    DOCKER_STUB_SIGNAL_STATUS="39",
                )
                self._wait_for_record(process, record_path)
                launcher_pgid = os.getpgid(process.pid)
                self.assertNotEqual(launcher_pgid, os.getpgrp())
                os.killpg(launcher_pgid, forwarded_signal)

                def observed():
                    if not record_path.exists():
                        return None
                    record = self._read_record(record_path)
                    return record if record.get("signal_observed") else None

                record = self._wait_until(
                    observed,
                    description="%s observation" % forwarded_signal.name,
                )
                self.assertEqual([forwarded_signal.value], record["signals"])
                self.assertIsNone(process.poll())
                release.touch()
                status, stdout, stderr = self._finish(process)
                self._assert_status(status, 39, stdout, stderr)
                self.assertEqual(
                    [forwarded_signal.value], self._read_record(record_path)["signals"]
                )
                self._assert_tmpdir_clean()

    def test_pty_winch_forwards_once_and_preserves_child_status(self):
        process, record_path, release, master = self._start(
            pty_mode=True,
            DOCKER_STUB_MODE="delayed-signal",
            DOCKER_STUB_SIGNAL_STATUS="39",
        )
        try:
            record = self._wait_for_record(process, record_path)
            self.assertEqual(record["docker_pgid"], record["foreground_pgrp"])
            launcher_pgid = os.getpgid(process.pid)
            self.assertNotEqual(launcher_pgid, os.getpgrp())
            os.killpg(launcher_pgid, signal.SIGWINCH)

            def observed():
                if not record_path.exists():
                    return None
                record = self._read_record(record_path)
                return record if record.get("signal_observed") else None

            record = self._wait_until(observed, description="SIGWINCH observation")
            self.assertEqual([signal.SIGWINCH.value], record["signals"])
            self.assertIsNone(process.poll())
            release.touch()
            status, stdout, stderr = self._finish(process, master=master)
            master = None
            self._assert_status(status, 39, stdout, stderr)
        finally:
            if master is not None:
                os.close(master)
        self._assert_tmpdir_clean()

    def test_pty_master_hangup_reaches_child_once_and_preserves_status(self):
        process, record_path, release, master = self._start(
            pty_mode=True,
            DOCKER_STUB_MODE="delayed-signal",
            DOCKER_STUB_SIGNAL_STATUS="39",
        )
        try:
            record = self._wait_for_record(process, record_path)
            self.assertEqual(record["docker_pgid"], record["foreground_pgrp"])
            os.close(master)
            master = None

            def observed():
                if not record_path.exists():
                    return None
                record = self._read_record(record_path)
                return record if record.get("signal_observed") else None

            record = self._wait_until(observed, description="PTY hangup observation")
            self.assertEqual([signal.SIGHUP.value], record["signals"])
            self.assertIsNone(process.poll())
            release.touch()
            status, stdout, stderr = self._finish(process)
            self._assert_status(status, 39, stdout, stderr)
        finally:
            if master is not None:
                os.close(master)
        self._assert_tmpdir_clean()

    def test_pty_ctrl_c_reaches_child_group_once_without_duplicate_delivery(self):
        process, record_path, release, master = self._start(
            pty_mode=True,
            pty_raw=False,
            DOCKER_STUB_MODE="delayed-signal",
            DOCKER_STUB_SIGNAL_STATUS="39",
        )
        try:
            record = self._wait_for_record(process, record_path)
            self.assertEqual(record["docker_pgid"], record["foreground_pgrp"])
            os.write(master, b"\x03")

            def observed():
                if not record_path.exists():
                    return None
                record = self._read_record(record_path)
                return record if record.get("signal_observed") else None

            record = self._wait_until(observed, description="PTY Ctrl-C observation")
            self.assertEqual([signal.SIGINT.value], record["signals"])
            self.assertIsNone(process.poll())
            release.touch()
            status, stdout, stderr = self._finish(process, master=master)
            master = None
            self._assert_status(status, 39, stdout, stderr)
        finally:
            if master is not None:
                os.close(master)
        self._assert_tmpdir_clean()

    def test_pty_sudo_stand_in_requires_tty_and_preserves_standard_fds(self):
        process, record_path, release, master = self._start(
            pty_mode=True,
            DOCKER_STUB_MODE="block",
            DOCKER_STUB_READ_STDIN="1",
            DOCKER_USE_SUDO="true",
        )
        try:
            os.write(master, b"sudo-stdin")
            record = self._wait_for_record(process, record_path)
            self.assertTrue(record["sudo_stub_used"])
            self.assertTrue(record["sudo_tty_opened"])
            self.assertTrue(record["stdin_isatty"])
            self.assertTrue(record["stdout_isatty"])
            self.assertTrue(record["stderr_isatty"])
            self.assertEqual(b"sudo-stdin", base64.b64decode(record["stdin_data_b64"]))
            self.assertEqual(record["docker_pgid"], record["foreground_pgrp"])
            release.touch()
            status, stdout, stderr = self._finish(process, master=master)
            master = None
            self._assert_status(status, 0, stdout, stderr)
        finally:
            if master is not None:
                os.close(master)
        self._assert_tmpdir_clean()

    def test_stopped_child_stops_supervisor_then_restores_foreground_on_cont(self):
        process, record_path, release, master = self._start(
            pty_mode=True,
            DOCKER_STUB_MODE="stop",
        )
        try:
            record = self._wait_for_record(process, record_path)
            self.assertEqual(record["docker_pgid"], record["foreground_pgrp"])
            self._wait_until(
                lambda: self._process_state(process) in {"T", "t"},
                description="stopped supervisor",
            )
            self.assertEqual(os.getpgid(process.pid), os.tcgetpgrp(master))

            os.kill(process.pid, signal.SIGCONT)

            def resumed():
                if not record_path.exists():
                    return None
                record = self._read_record(record_path)
                return record if record.get("resumed") else None

            record = self._wait_until(resumed, description="resumed Docker child")
            self.assertEqual(
                record["docker_pgid"], record["foreground_pgrp_after_resume"]
            )
            self.assertEqual(record["docker_pgid"], os.tcgetpgrp(master))
            release.touch()
            status, stdout, stderr = self._finish(process, master=master)
            master = None
            self._assert_status(status, 0, stdout, stderr)
        finally:
            if master is not None:
                os.close(master)
        self._assert_tmpdir_clean()

    def test_simultaneous_invocations_use_distinct_credentials_and_cleanup_independently(
        self,
    ):
        first = self._start(DOCKER_STUB_MODE="block", XAUTH_STUB_COOKIE="first")
        second = self._start(DOCKER_STUB_MODE="block", XAUTH_STUB_COOKIE="second")
        first_record = self._wait_for_record(first[0], first[1])
        second_record = self._wait_for_record(second[0], second[1])
        self.assertNotEqual(first_record["source"], second_record["source"])
        self.assertNotEqual(
            str(Path(first_record["source"]).parent),
            str(Path(second_record["source"]).parent),
        )
        self.assertIn(
            b"COOKIE-first", base64.b64decode(first_record["source_content_b64"])
        )
        self.assertIn(
            b"COOKIE-second", base64.b64decode(second_record["source_content_b64"])
        )
        first_status, first_stdout, first_stderr = self._release_and_finish(
            first[0], first[2]
        )
        self._assert_status(first_status, 0, first_stdout, first_stderr)
        self.assertIsNone(
            second[0].poll(), "first cleanup or exit affected second invocation"
        )
        second_status, second_stdout, second_stderr = self._release_and_finish(
            second[0], second[2]
        )
        self._assert_status(second_status, 0, second_stdout, second_stderr)
        self._assert_tmpdir_clean()

    def test_signals_forward_to_child_reap_and_clean_up(self):
        for forwarded_signal in (
            signal.SIGHUP,
            signal.SIGINT,
            signal.SIGTERM,
            signal.SIGQUIT,
        ):
            with self.subTest(signal=forwarded_signal.name):
                process, record_path, _, _ = self._start(DOCKER_STUB_MODE="block")
                self._wait_for_record(process, record_path)
                process.send_signal(forwarded_signal)
                status, stdout, stderr = self._finish(process)
                record = self._read_record(record_path)
                self.assertEqual(forwarded_signal.value, record.get("signal"))
                self.assertEqual(128 + forwarded_signal.value, status, (stdout, stderr))
                self._assert_tmpdir_clean()


if __name__ == "__main__":
    unittest.main(verbosity=2)
