#!/usr/bin/env python3
"""Run one Docker client while owning its temporary GUI credentials and terminal.

Internal launcher helper; arguments are the executable-prefix length followed
by the exact Docker run argv. Docker has its own process group in the caller's
session, so group signals do not also reach the child through this supervisor.
"""

from __future__ import annotations

import errno
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

SETUP_SIGNALS = (
    signal.SIGHUP,
    signal.SIGINT,
    signal.SIGQUIT,
    signal.SIGTERM,
    signal.SIGUSR1,
    signal.SIGUSR2,
)

FORWARDED_SIGNALS = (
    signal.SIGHUP,
    signal.SIGINT,
    signal.SIGQUIT,
    signal.SIGTERM,
    signal.SIGUSR1,
    signal.SIGUSR2,
    signal.SIGWINCH,
    signal.SIGCONT,
    signal.SIGTSTP,
    signal.SIGTTIN,
    signal.SIGTTOU,
)


class SetupInterrupted(Exception):
    def __init__(self, number: int) -> None:
        self.number = number


def interrupt_setup(number: int, _frame=None) -> None:
    raise SetupInterrupted(number)


def prepare_credentials(directory: Path) -> str:
    path = directory / "Xauthority"
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"):
        pass
    listing = subprocess.run(
        ["xauth", "nlist", os.environ["DISPLAY"]], stdout=subprocess.PIPE, check=True
    ).stdout.rstrip(b"\n")
    if listing:
        # Match the launcher's original xauth family-wildcard conversion.
        content = (
            b"\n".join(
                b"ffff" + line[4:] if len(line) >= 4 else line
                for line in listing.split(b"\n")
            )
            + b"\n"
        )
        subprocess.run(
            ["xauth", "-f", str(path), "nmerge", "-"], input=content, check=True
        )
    # Other container UIDs can read the bind; the host parent remains private.
    path.chmod(0o644)
    source = str(path.resolve()).replace('"', '""')
    return f'type=bind,"source={source}",target=/tmp/.gymnasium.xauth,readonly'


def remove_credentials(directory: Path) -> bool:
    errors = []
    for name in ("Xauthority", "Xauthority-c", "Xauthority-l", "Xauthority-n"):
        try:
            (directory / name).unlink()
        except FileNotFoundError:
            pass
        except OSError as error:
            errors.append(str(error))
    try:
        directory.rmdir()
    except FileNotFoundError:
        pass
    except OSError as error:
        errors.append(str(error))
    if errors:
        print(
            f"ERROR: Could not remove GUI credentials in {directory}: "
            + "; ".join(errors),
            file=sys.stderr,
        )
    return not errors


def prepare_child() -> None:
    os.setpgrp()
    for number in FORWARDED_SIGNALS:
        signal.signal(number, signal.SIG_DFL)


def supervise(command: list[str]) -> int:
    child = None
    terminal = None
    original_foreground = None
    pending_signals = []

    def foreground_group() -> int | None:
        if terminal is None:
            return None
        try:
            return os.tcgetpgrp(terminal)
        except OSError as error:
            # Closing a PTY or losing the terminal must not replace the
            # client's result, or prevent its HUP/CONT from being delivered.
            if error.errno not in (errno.EIO, errno.ENOTTY, errno.ENXIO, errno.ENODEV):
                raise
            return None

    def set_foreground(group: int) -> None:
        previous = signal.signal(signal.SIGTTOU, signal.SIG_IGN)
        try:
            try:
                os.tcsetpgrp(terminal, group)
            except OSError as error:
                if error.errno not in (
                    errno.EIO,
                    errno.ENOTTY,
                    errno.ENXIO,
                    errno.ENODEV,
                ):
                    raise
        finally:
            signal.signal(signal.SIGTTOU, previous)

    def restore_foreground() -> None:
        if (
            original_foreground is not None
            and child is not None
            and foreground_group() == child.pid
        ):
            set_foreground(original_foreground)

    def forward(number: int, _frame=None) -> None:
        nonlocal original_foreground
        if child is None:
            pending_signals.append(number)
            return
        if child.returncode is not None:
            return
        try:
            if number == signal.SIGCONT and foreground_group() == os.getpgrp():
                # A job first launched in the background may acquire the
                # terminal only when its invoking shell subsequently runs fg.
                original_foreground = os.getpgrp()
                set_foreground(child.pid)
            os.killpg(child.pid, number)
        except ProcessLookupError:
            pass

    for number in FORWARDED_SIGNALS:
        signal.signal(number, forward)
    try:
        try:
            terminal = os.open("/dev/tty", os.O_RDWR | os.O_NOCTTY | os.O_CLOEXEC)
        except OSError as error:
            if error.errno not in (errno.ENXIO, errno.ENODEV, errno.ENOENT):
                raise
        if foreground_group() == os.getpgrp():
            original_foreground = os.getpgrp()
        for number in pending_signals:
            if number in (signal.SIGWINCH, signal.SIGCONT):
                continue
            if number in (signal.SIGTSTP, signal.SIGTTIN, signal.SIGTTOU):
                os.kill(os.getpid(), signal.SIGSTOP)
            else:
                return 128 + number
        pending_signals.clear()

        # The child retains the session and /dev/tty, including for sudo.
        # Promote after exec; an early terminal read/write can stop the child,
        # which is resumed below once it owns the foreground group.
        child = subprocess.Popen(command, preexec_fn=prepare_child)
        if original_foreground is not None:
            set_foreground(child.pid)
        for number in pending_signals:
            forward(number)
        pending_signals.clear()

        while True:
            _, status = os.waitpid(child.pid, os.WUNTRACED)
            if os.WIFSTOPPED(status):
                if (
                    original_foreground is not None
                    and foreground_group() == child.pid
                    and os.WSTOPSIG(status) in (signal.SIGTTIN, signal.SIGTTOU)
                ):
                    os.killpg(child.pid, signal.SIGCONT)
                else:
                    restore_foreground()
                    # Let the invoking shell observe a stopped job. Its CONT
                    # resumes us; the handler restores the child's foreground
                    # ownership and continues that process group.
                    os.kill(os.getpid(), signal.SIGSTOP)
                continue
            child.returncode = os.waitstatus_to_exitcode(status)
            return child.returncode if child.returncode >= 0 else 128 - child.returncode
    finally:
        try:
            if child is not None and child.returncode is None:
                # Unexpected supervisor failure must not orphan its client.
                # Ordinary signals use the forwarding/wait path above.
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                child.wait()
            restore_foreground()
        finally:
            if terminal is not None:
                os.close(terminal)


def main() -> int:
    if len(sys.argv) < 3:
        print(
            "Usage: gui_supervisor.py PREFIX_LENGTH DOCKER [run ARG...]",
            file=sys.stderr,
        )
        return 2
    command = sys.argv[2:]
    try:
        prefix_length = int(sys.argv[1])
    except ValueError:
        prefix_length = 0
    if not 0 < prefix_length < len(command) or command[prefix_length] != "run":
        print("ERROR: Invalid Docker command prefix", file=sys.stderr)
        return 2
    if not os.environ.get("DISPLAY"):
        print("ERROR: DISPLAY is required when ENABLE_GUI=true", file=sys.stderr)
        return 2
    directory = None
    status = 1
    try:
        for number in SETUP_SIGNALS:
            signal.signal(number, interrupt_setup)
        # A pending signal can be handled only after we know which directory
        # belongs to us. No files exist before this protected assignment.
        previous_mask = signal.pthread_sigmask(signal.SIG_BLOCK, SETUP_SIGNALS)
        try:
            directory = Path(
                tempfile.mkdtemp(
                    prefix="gymnasium-xauth.", dir=os.environ.get("TMPDIR") or "/tmp"
                )
            )
        finally:
            signal.pthread_sigmask(signal.SIG_SETMASK, previous_mask)
        mount = prepare_credentials(directory)
        command[prefix_length + 1 : prefix_length + 1] = ["--mount", mount]
        status = supervise(command)
    except SetupInterrupted as error:
        status = 128 + error.number
    except subprocess.CalledProcessError as error:
        status = error.returncode if error.returncode >= 0 else 128 - error.returncode
    except FileNotFoundError as error:
        print(f"ERROR: Could not start GUI command: {error}", file=sys.stderr)
        status = 127
    except PermissionError as error:
        print(f"ERROR: Could not start GUI command: {error}", file=sys.stderr)
        status = 126
    except (OSError, subprocess.SubprocessError) as error:
        print(f"ERROR: GUI supervisor failed: {error}", file=sys.stderr)
    finally:
        signal.pthread_sigmask(signal.SIG_BLOCK, FORWARDED_SIGNALS)
        for number in FORWARDED_SIGNALS:
            signal.signal(number, signal.SIG_IGN)
        if directory is not None and not remove_credentials(directory) and status == 0:
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
