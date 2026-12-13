"""`hivla setup --install-env`: the plan, the prefix rules, the prompt and the report.

Nothing here clones, creates an environment or installs: ``setup._run`` and
``setup._which`` are replaced, and the fake marks each command as done.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from hivla import cli
from hivla.core import env_install as fi
from hivla.core import setup
from hivla.models import get_adapter
from conftest import example

PINNED = {"xpolicylab": example("xpolicylab/demo_g1.yaml"), "openpi": example("openpi/pi05_libero.yaml"),
          "gr00t": example("gr00t/n1d6_gr1.yaml"), "lerobot": example("lerobot/act_aloha.yaml")}
UNPINNED = {"starvla": example("starvla/qwengr00t_gr1.yaml"), "rlinf": example("rlinf/pi05_libero.yaml")}
CHILD_OK = {"tool": "hivla setup", "schema": 1, "mode": "check", "ready": True,
            "targets": [{"target": "x", "kind": "config", "ready": True, "items": []}]}


def _done(code=0, out="", err=""):
    return subprocess.CompletedProcess([], code, out, err)


class Fake:
    """Answers git / uv / the new env's check; fails the first command matching ``fail``."""

    def __init__(self, monkeypatch, which=("uv", "git"), fail=None, child=CHILD_OK,
                 tty=False, answer=False):
        self.calls, self.fail, self.child, self.prompts = [], fail, child, []
        tools = {"uv": "/bin/uv", "git": "/usr/bin/git"}
        monkeypatch.setattr(setup, "_which", lambda n: tools.get(n) if n in which else None)
        monkeypatch.setattr(fi.os.path, "isfile", lambda p: False)  # no ~/.local/bin/uv
        monkeypatch.setattr(setup, "_run", self.run)
        monkeypatch.setattr(setup, "_isatty", lambda: tty)
        monkeypatch.setattr(setup, "_confirm",
                            lambda cmds, who=setup.TOOL: self.prompts.append(cmds) or answer)
        for var in ("HIVLA_MODELS", "OPENPI_DATA_HOME", "RLINF_CKPT"):
            monkeypatch.setenv(var, "/nonexistent")

    def run(self, cmd, timeout=600.0):
        cmd = list(cmd)
        self.calls.append(cmd)
        if self.fail and self.fail in " ".join(cmd):
            return _done(1, err="boom\nlast line of the error")
        if cmd[1:4] == ["-m", "hivla.cli", "setup"]:
            return _done(0 if self.child.get("ready") else 1, out=json.dumps(self.child))
        if "rev-parse" in cmd:
            return _done(out="0123abc\n")
        if "clone" in cmd:
            Path(cmd[-1], ".git").mkdir(parents=True)
        return _done()


def _run(config, tmp_path, mode="apply", **kw):
    opts = fi.InstallOptions(check=mode == "check", dry_run=mode == "dry_run",
                             prefix=str(tmp_path / "p"), **kw)
    return fi.install_env(config, opts, out=lambda s: None)


def _items(report):
    return {i["name"]: i for i in report["targets"][0]["items"]}


def test_every_model_with_a_checkout_names_python_and_url():
    for model_type in [*PINNED, *UNPINNED]:
        co = get_adapter(model_type).setup.checkout
        assert co and co.url.startswith("https://github.com/") and co.python
        assert bool(co.ref) == (model_type in PINNED), model_type
        assert co.ref or co.no_pin
    assert get_adapter("generic").setup.checkout is None


@pytest.mark.parametrize("model_type", sorted(PINNED))
def test_dry_run_lists_commands_in_order_and_runs_none(monkeypatch, tmp_path, model_type):
    fake = Fake(monkeypatch)
    report = _run(PINNED[model_type], tmp_path, mode="dry_run")
    assert fake.calls == [] and not (tmp_path / "p").exists()
    assert report["schema"] == 1 and report["mode"] == "dry_run" and report["ready"]
    cmds = report["targets"][0]["commands"]
    co = get_adapter(model_type).setup.checkout
    assert cmds[0][1:3] == ["clone", "--filter=blob:none"] and co.url in cmds[0]
    assert cmds[1][-2:] == ["--detach", co.ref]
    env_cmd = cmds[2]
    assert (("sync" in env_cmd) if co.sync else (env_cmd[1] == "venv")) and co.python in env_cmd
    hivla = cmds[-1]
    assert hivla[1:3] == ["pip", "install"] and "pip" in hivla
    assert any(a.endswith("[server,client]") or "[server,client" in a for a in hivla)
    for item in report["targets"][0]["items"]:
        assert item["status"] in setup.READY + ("missing",) and "required" in item


def test_apply_runs_every_step_records_it_and_checks_the_new_env(monkeypatch, tmp_path):
    fake = Fake(monkeypatch)
    report = _run(example("xpolicylab/demo_g1.yaml"), tmp_path, yes=True)
    prefix = tmp_path / "p"
    assert report["mode"] == "apply" and report["ready"]
    statuses = {i["name"]: i["status"] for i in report["targets"][0]["items"]}
    assert statuses["XPolicyLab checkout"] == statuses["hivla"] == "installed"
    record = json.loads((prefix / fi.RECORD).read_text())
    assert record["model_type"] == "xpolicylab" and record["commit"] == "0123abc"
    assert set(record["done"]) == {"checkout", "env", "step:XPolicyLab", "hivla"}
    child = fake.calls[-1]
    assert child[0] == str(prefix / "env" / "bin" / "python") and "--check" in child
    delegated = report["targets"][0]["delegated"][0]
    assert delegated["by"] == "hivla setup" and delegated["ready"]
    assert delegated["schema"] == 1 and delegated["targets"]


def test_rerun_skips_done_steps(monkeypatch, tmp_path):
    Fake(monkeypatch)
    _run(example("xpolicylab/demo_g1.yaml"), tmp_path, yes=True)
    fake = Fake(monkeypatch)
    report = _run(example("xpolicylab/demo_g1.yaml"), tmp_path, yes=True)
    assert [c[1:4] for c in fake.calls] == [["-m", "hivla.cli", "setup"]]
    assert all(i["status"] == "ok" for i in report["targets"][0]["items"])
    assert any("reusing" in n for n in report["targets"][0]["notes"])


def test_failure_stops_later_steps_and_is_retried(monkeypatch, tmp_path):
    Fake(monkeypatch, fail="venv")
    report = _run(example("xpolicylab/demo_g1.yaml"), tmp_path, yes=True)
    items = _items(report)
    assert items["env (Python 3.11)"]["status"] == "failed"
    assert "last line of the error" in items["env (Python 3.11)"]["error"]
    assert items["hivla"]["status"] == "blocked" and not report["ready"]
    assert "delegated" not in report["targets"][0]
    fake = Fake(monkeypatch)
    report = _run(example("xpolicylab/demo_g1.yaml"), tmp_path, yes=True)
    assert report["ready"] and fake.calls[0][1] == "venv"   # checkout was kept


def test_foreign_prefix_is_refused(monkeypatch, tmp_path):
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "mine.txt").write_text("x")
    fake = Fake(monkeypatch)
    report = _run(example("xpolicylab/demo_g1.yaml"), tmp_path, yes=True)
    item = _items(report)["prefix"]
    assert item["status"] == "failed" and "not created by hivla setup" in item["error"]
    assert fake.calls == [] and not report["ready"]
    assert (tmp_path / "p" / "mine.txt").read_text() == "x"


def test_prefix_of_another_model_is_refused(monkeypatch, tmp_path):
    Fake(monkeypatch)
    _run(example("xpolicylab/demo_g1.yaml"), tmp_path, yes=True)
    fake = Fake(monkeypatch)
    report = _run(example("lerobot/act_aloha.yaml"), tmp_path, yes=True)
    assert "another install" in _items(report)["prefix"]["error"]
    assert fake.calls == []


def test_running_env_is_refused(monkeypatch, tmp_path):
    monkeypatch.setattr(fi.sys, "prefix", str(tmp_path / "p" / "env"))
    (tmp_path / "p" / "env").mkdir(parents=True)
    Fake(monkeypatch)
    report = _run(example("xpolicylab/demo_g1.yaml"), tmp_path, yes=True)
    assert "running environment" in _items(report)["prefix"]["error"]


def test_no_terminal_and_no_yes_only_checks(monkeypatch, tmp_path):
    fake = Fake(monkeypatch, tty=False)
    report = _run(example("xpolicylab/demo_g1.yaml"), tmp_path)
    assert report["mode"] == "check" and fake.calls == [] and not report["ready"]
    assert not (tmp_path / "p").exists()
    assert setup._NO_TTY in report["targets"][0]["notes"]


def test_prompt_declined_only_checks_and_accepted_installs(monkeypatch, tmp_path):
    fake = Fake(monkeypatch, tty=True, answer=False)
    assert _run(example("xpolicylab/demo_g1.yaml"), tmp_path)["mode"] == "check"
    assert fake.prompts and fake.calls == []
    fake = Fake(monkeypatch, tty=True, answer=True)
    assert _run(example("xpolicylab/demo_g1.yaml"), tmp_path)["ready"] and fake.calls


def test_missing_uv_blocks_and_says_how(monkeypatch, tmp_path):
    fake = Fake(monkeypatch, which=("git",))
    report = _run(example("openpi/pi05_libero.yaml"), tmp_path, yes=True)
    items = _items(report)
    assert items["uv"]["status"] == "missing" and "astral.sh/uv" in items["uv"]["how"]
    assert items["hivla"]["status"] == "blocked" and items["hivla"]["blocked_by"] == ["uv"]
    assert fake.calls == [] and not report["ready"]


@pytest.mark.parametrize("model_type", sorted(UNPINNED))
def test_unpinned_model_needs_ref(monkeypatch, tmp_path, model_type):
    fake = Fake(monkeypatch)
    report = _run(UNPINNED[model_type], tmp_path, yes=True)
    item = _items(report)[get_adapter(model_type).setup.checkout.dirname]
    assert item["status"] == "missing" and item["auto"] is False and "--ref" in item["how"]
    assert fake.calls == [] and not report["ready"]


def test_ref_installs_an_unpinned_model_and_flags_it(monkeypatch, tmp_path):
    Fake(monkeypatch)
    report = _run(example("starvla/qwengr00t_gr1.yaml"), tmp_path, mode="dry_run", ref="abc123")
    cmds = report["targets"][0]["commands"]
    assert cmds[1][-1] == "abc123"
    assert any("from --ref" in n for n in report["targets"][0]["notes"])
    flash = _items(report)["flash-attn"]
    assert flash["status"] == "missing" and flash["auto"] is False and "flash-attn" in flash["how"]
    assert not report["ready"]        # the manual build is still required


def test_child_not_ready_makes_target_not_ready(monkeypatch, tmp_path):
    Fake(monkeypatch, child={"tool": "hivla setup", "schema": 1, "mode": "check",
                             "ready": False, "targets": [{"ready": False, "items": [
                                 {"kind": "env", "name": "HIVLA_MODELS", "required": True,
                                  "status": "missing"}]}]})
    report = _run(example("xpolicylab/demo_g1.yaml"), tmp_path, yes=True)
    assert not report["ready"] and report["targets"][0]["delegated"][0]["ready"] is False


def test_cli_exit_codes(monkeypatch, tmp_path, capsys):
    Fake(monkeypatch)
    base = ["setup", example("xpolicylab/demo_g1.yaml"), "--install-env", "--prefix", str(tmp_path / "p")]
    assert cli.main(base + ["--dry-run", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "dry_run"
    assert cli.main(base + ["--env", "x"]) == 2
    assert cli.main(["setup", example("echo.yaml"), "--ref", "x"]) == 2
    assert cli.main(["setup", "no_such_config", "--install-env", "--check"]) == 2
    assert cli.main(base + ["--check"]) == 1


def test_model_without_checkout_is_ok(monkeypatch, tmp_path):
    fake = Fake(monkeypatch)
    report = _run(example("echo.yaml"), tmp_path, yes=True)
    assert report["ready"] and fake.calls == []


def test_child_report_found_after_model_output(monkeypatch, tmp_path):
    """XPolicyLab's model prints to stdout while loading; the report follows it."""
    fake = Fake(monkeypatch)
    run = fake.run

    def noisy(cmd, timeout=600.0):
        res = run(cmd, timeout)
        if list(cmd)[1:4] == ["-m", "hivla.cli", "setup"]:
            res.stdout = "[Model] Generated action\n" + res.stdout
        return res

    monkeypatch.setattr(setup, "_run", noisy)
    report = _run(example("xpolicylab/demo_g1.yaml"), tmp_path, yes=True, smoke=True)
    delegated = report["targets"][0]["delegated"][0]
    assert delegated["ready"] and "error" not in delegated and "--smoke" in delegated["command"]


def test_prompt_is_setups_single_question_with_every_command(monkeypatch, tmp_path):
    fake = Fake(monkeypatch, tty=True, answer=True)
    report = _run(example("xpolicylab/demo_g1.yaml"), tmp_path)
    assert len(fake.prompts) == 1
    assert fake.prompts[0] == report["targets"][0]["commands"]


def test_smoke_runs_in_the_new_env_after_a_confirmed_install(monkeypatch, tmp_path):
    fake = Fake(monkeypatch, tty=True, answer=True)
    _run(example("xpolicylab/demo_g1.yaml"), tmp_path, smoke=True)
    child = fake.calls[-1]
    assert "--smoke" in child and "--yes" in child and "--check" not in child


def test_downloads_in_the_new_env_need_yes(monkeypatch, tmp_path):
    fake = Fake(monkeypatch, tty=True, answer=True)
    report = _run(example("xpolicylab/demo_g1.yaml"), tmp_path, download_weights=True)
    assert "--download-weights" not in fake.calls[-1] and "--check" in fake.calls[-1]
    assert any("weights not downloaded" in n for n in report["targets"][0]["notes"])
    fake = Fake(monkeypatch)
    _run(example("xpolicylab/demo_g1.yaml"), tmp_path, yes=True, download_weights=True)
    assert "--download-weights" in fake.calls[-1]


def test_checks_are_system_and_install_steps_are_python(monkeypatch, tmp_path):
    Fake(monkeypatch)
    report = _run(example("lerobot/act_aloha.yaml"), tmp_path, mode="dry_run")
    kinds = {i["name"]: i["kind"] for i in report["targets"][0]["items"]}
    assert kinds["uv"] == kinds["git"] == kinds["prefix"] == "system"
    assert kinds["lerobot checkout"] == kinds["env (Python 3.12)"] == kinds["hivla"] == "python"
    assert set(kinds.values()) <= {"system", "python", "hirobot"}
