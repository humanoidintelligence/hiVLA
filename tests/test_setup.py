"""`hivla setup`: checks, installs and the report, with every subprocess mocked.

Nothing here installs a package, downloads weights or touches the network:
``setup._run`` / ``_exec`` / ``_find_spec`` / ``_version`` / ``_which`` /
``_download_hf`` / ``_isatty`` / ``_confirm`` / ``_hirobot_setup_module`` are
replaced. The echo config's smoke run is real (no deps). The report follows the
shared setup schema 1 (hiRobot's ``hirobot setup --json``).
"""

from __future__ import annotations

import json
import subprocess
import sys
import types
from pathlib import Path

import pytest

from hivla import cli
from hivla.core import setup
from hivla.core.config import config_env_vars, load_config
from hivla.models import available_models, get_adapter
from hivla.models.base import ModelSetup, Requirement
from conftest import EXAMPLE_CONFIGS, example


def _done(code=0, out="", err=""):
    return subprocess.CompletedProcess([], code, out, err)


class FakeEnv:
    """Records commands; answers nvidia-smi, the torch probe, pip and hirobot.

    No terminal by default (so an apply without ``yes`` only checks); ``tty`` and
    ``answer`` make one that answers the confirmation with ``answer``.
    """

    def __init__(self, monkeypatch, modules=(), versions=None, which=None, pip_ok=True,
                 torch=None, smi=True, hirobot=None, tty=False, answer=None, hirobot_mod=None):
        self.calls = []
        self.modules = set(modules)
        self.versions = dict(versions or {})
        self.which = dict(which or {})
        if smi:
            self.which.setdefault("nvidia-smi", "/usr/bin/nvidia-smi")
        self.pip_ok = pip_ok
        self.torch = torch
        self.hirobot = hirobot
        self.asked = []
        self.answer = answer
        monkeypatch.setattr(setup, "_run", self.run)
        monkeypatch.setattr(setup, "_find_spec", lambda m: m in self.modules)
        monkeypatch.setattr(setup, "_version", lambda d: self.versions.get(d))
        monkeypatch.setattr(setup, "_which", lambda n: self.which.get(n))
        self.downloads = []
        monkeypatch.setattr(setup, "_download_hf", lambda r, p: self.downloads.append((r, p)))
        monkeypatch.setattr(setup, "_isatty", lambda: tty)
        monkeypatch.setattr(setup, "_confirm", self.confirm)
        monkeypatch.setattr(setup, "_hirobot_setup_module", lambda: hirobot_mod)

    def confirm(self, commands, who=setup.TOOL):
        self.asked.append((who, [list(c) for c in commands]))
        if self.answer is None:
            raise AssertionError(f"unexpected question from {who}: {commands}")
        return self.answer

    def run(self, cmd, timeout=600.0):
        cmd = list(cmd)
        self.calls.append(cmd)
        if cmd[0].endswith("nvidia-smi"):
            if len(cmd) > 1:
                return _done(out="NVIDIA GeForce RTX 4090, 580.196.07, 24564 MiB\n")
            return _done(out="| NVIDIA-SMI 580.196.07   Driver Version: 580.196.07   "
                             "CUDA Version: 12.8 |\n")
        if cmd[1:3] == ["-m", "pip"]:
            if self.pip_ok:
                for req in cmd[4:]:
                    dist, _ = setup._split_req(req)
                    self.versions[dist] = "99.0"
                    self.modules.add(dist.replace("-", "_"))
                return _done()
            return _done(1, err="ERROR: no matching distribution")
        if cmd[1:2] == ["-c"] and "torch" in cmd[2]:
            if self.torch is None:
                return _done(1, err="ModuleNotFoundError: No module named 'torch'")
            return _done(out=json.dumps(self.torch) + "\n")
        if cmd[1:2] == ["setup"] and self.hirobot is not None:
            return self.hirobot(cmd)
        raise AssertionError(f"unexpected command {cmd}")

    def pip_calls(self):
        return [c for c in self.calls if c[1:3] == ["-m", "pip"]]


SERVER = {"fastapi": "0.115", "uvicorn": "0.30", "websockets": "13.0", "msgpack": "1.1",
          "hivla": "0.0.5"}


def _target(report):
    (t,) = report["targets"]
    return t


def _items(report, kind=None):
    return {(i["kind"], i["name"]): i for i in _target(report)["items"]
            if kind in (None, i["kind"])}


def _text(item):
    return item.get("error") or item.get("note") or ""


def _hirobot_report(ready=True, mode="check", items=None, commands=()):
    """A hirobot setup schema-1 report."""
    items = items if items is not None else [
        {"kind": "python", "name": "mujoco", "required": True, "status": "ok"}]
    return {"tool": "hirobot setup", "schema": 1, "mode": mode, "ready": ready,
            "targets": [{"target": "so101", "kind": "config", "path": "/x/so101.yaml",
                         "scope": "sim", "ready": ready, "items": items,
                         "commands": [list(c) for c in commands], "notes": []}]}


# --- config helpers ---------------------------------------------------------------

def test_load_config_missing_callback_replaces_unset(monkeypatch, tmp_path):
    monkeypatch.delenv("HV_A", raising=False)
    monkeypatch.setenv("HV_B", "/b")
    p = tmp_path / "c.yaml"
    p.write_text("model:\n  checkpoint: ${HV_A}/x\n  other: ${HV_B}\n  d: ${HV_C:-dflt}\n")
    with pytest.raises(KeyError):
        load_config(p)
    seen = []
    cfg = load_config(p, missing=lambda n: seen.append(n) or f"<{n}>")
    assert cfg["model"] == {"checkpoint": "<HV_A>/x", "other": "/b", "d": "dflt"}
    assert seen == ["HV_A"]
    assert config_env_vars(p) == ["HV_A", "HV_B", "HV_C"]


def test_extra_requirements_reads_installed_metadata(monkeypatch):
    reqs = ['numpy>=1.21', 'fastapi>=0.110; extra == "server"', 'uvicorn>=0.27; extra == "server"',
            'hivla[client]; extra == "mcp"', 'Pillow>=9.0; extra == "mcp"',
            'mcp<3,>=2.3; python_version >= "3.10" and extra == "mcp"',
            'old<1; python_version < "3.0" and extra == "mcp"']
    monkeypatch.setattr(setup.importlib.metadata, "requires", lambda d: reqs)
    assert setup.extra_requirements("server") == ["fastapi>=0.110", "uvicorn>=0.27"]
    mcp = setup.extra_requirements("mcp")
    assert "Pillow>=9.0" in mcp and "old<1" not in mcp
    assert not any(r.startswith("hivla") for r in mcp)


def test_every_model_declares_setup():
    from hivla.core.spec import ModelSpec

    for name in available_models():
        fam = get_adapter(name).setup_requirements(ModelSpec(type=name))
        assert isinstance(fam, ModelSetup), name
        assert "server" in fam.extras, name
        assert fam.docs.startswith("docs/models/"), name
        # `hivla setup` prints this link; it must name a guide that exists.
        assert (Path(__file__).resolve().parents[1] / fam.docs).is_file(), (name, fam.docs)
        for req in fam.requires:
            assert isinstance(req, Requirement) and req.install, (name, req)


def test_generic_setup_follows_the_backend():
    from hivla.core.spec import ModelSpec

    fam = get_adapter("generic")
    echo = fam.setup_requirements(ModelSpec(backend="echo"))
    assert echo.extras == ("server",) and not echo.torch and not echo.gpu
    torch = fam.setup_requirements(ModelSpec(backend="torch", checkpoint="m.pt"))
    assert "torch" in torch.extras and torch.torch and torch.gpu
    remote = fam.setup_requirements(ModelSpec(backend="remote"))
    assert "client" in remote.extras and not remote.gpu



# --- report shape -------------------------------------------------------------------

def _check_shape(report):
    """The shared schema 1's required fields and values."""
    assert {"tool", "schema", "mode", "ready", "targets"} <= set(report)
    assert report["tool"] == "hivla setup" and report["schema"] == 1
    assert report["mode"] in setup.MODES
    assert isinstance(report["ready"], bool)
    for t in report["targets"]:
        assert {"target", "kind", "path", "ready", "items", "commands", "notes"} <= set(t)
        assert t["kind"] == "config"
        for c in t["commands"]:
            assert isinstance(c, list) and all(isinstance(a, str) for a in c)
        for i in t["items"]:
            assert {"kind", "name", "required", "status"} <= set(i), i
            assert i["status"] in setup.STATUSES, i
            assert "fix" not in i and "detail" not in i
        for d in t.get("delegated", []):
            assert d["by"] == "hirobot setup"
    assert json.loads(json.dumps(report)) == report


def test_report_shape(monkeypatch):
    FakeEnv(monkeypatch, versions=SERVER, smi=False)
    report = setup.run_setup(example("echo.yaml"), setup.Options(check=True))
    _check_shape(report)
    t = _target(report)
    assert t["target"] == example("echo.yaml") and t["path"].endswith("echo.yaml")
    assert t["model_type"] == "generic" and t["model"] == "echo"
    assert report["ready"] and t["ready"] and report["mode"] == "check"


# --- run_setup ----------------------------------------------------------------------

def test_echo_ready_check_does_nothing(monkeypatch):
    env = FakeEnv(monkeypatch, versions=SERVER, smi=False)
    report = setup.run_setup(example("echo.yaml"), setup.Options(check=True))
    assert report["ready"]
    assert ("python", "hivla[server]") in _items(report)
    assert _items(report)[("system", "python")]["status"] == setup.OK
    assert not _items(report, "gpu")       # echo never uses a GPU
    assert env.calls == []


def test_missing_extra_installed_with_yes(monkeypatch):
    versions = dict(SERVER)
    del versions["fastapi"]
    env = FakeEnv(monkeypatch, versions=versions)
    report = setup.run_setup(example("echo.yaml"), setup.Options(yes=True))
    item = _items(report)[("python", "hivla[server]")]
    assert item["status"] == setup.INSTALLED and item["auto"]
    assert env.pip_calls() == [[sys.executable, "-m", "pip", "install", "fastapi>=0.110"]]
    assert _target(report)["commands"] == env.pip_calls()
    assert report["ready"] and report["mode"] == "apply" and env.asked == []


def test_apply_without_terminal_only_checks(monkeypatch, capsys):
    versions = dict(SERVER)
    del versions["fastapi"]
    env = FakeEnv(monkeypatch, versions=versions)          # no tty, no --yes
    report = setup.run_setup(example("echo.yaml"), setup.Options())
    assert report["mode"] == "check" and not report["ready"]
    assert _items(report)[("python", "hivla[server]")]["status"] == setup.MISSING
    assert env.pip_calls() == [] and env.asked == []
    assert "stdin is not a terminal" in capsys.readouterr().err
    assert any("not a terminal" in n for n in _target(report)["notes"])


def test_apply_asks_first(monkeypatch):
    versions = dict(SERVER)
    del versions["fastapi"]
    env = FakeEnv(monkeypatch, versions=versions, tty=True, answer=False)
    report = setup.run_setup(example("echo.yaml"), setup.Options())
    assert env.asked == [("hivla setup",
                          [[sys.executable, "-m", "pip", "install", "fastapi>=0.110"]])]
    assert report["mode"] == "check" and env.pip_calls() == [] and not report["ready"]
    env = FakeEnv(monkeypatch, versions=versions, tty=True, answer=True)
    report = setup.run_setup(example("echo.yaml"), setup.Options())
    assert report["mode"] == "apply" and report["ready"] and len(env.pip_calls()) == 1


def test_nothing_to_install_never_asks(monkeypatch):
    env = FakeEnv(monkeypatch, versions=SERVER)             # no tty, but nothing to do
    report = setup.run_setup(example("echo.yaml"), setup.Options())
    assert report["mode"] == "apply" and report["ready"] and env.asked == []


def test_check_and_dry_run_never_install(monkeypatch):
    versions = dict(SERVER)
    del versions["uvicorn"]
    for opts in (setup.Options(check=True), setup.Options(dry_run=True)):
        env = FakeEnv(monkeypatch, versions=versions)
        report = setup.run_setup(example("echo.yaml"), opts)
        item = _items(report)[("python", "hivla[server]")]
        assert item["status"] == setup.MISSING and item["auto"]
        assert "pip install" in item["how"] and "uvicorn" in item["how"]
        assert env.pip_calls() == []
        assert _target(report)["commands"][0][-1] == "uvicorn>=0.27"
    # check fails on a missing package; a dry run is ready when the rest is auto
    assert not setup.run_setup(example("echo.yaml"), setup.Options(check=True))["ready"]
    assert setup.run_setup(example("echo.yaml"), setup.Options(dry_run=True))["ready"]


def test_dry_run_not_ready_with_a_manual_item(monkeypatch):
    monkeypatch.setenv("OPENPI_DATA_HOME", "/nonexistent/openpi")
    FakeEnv(monkeypatch, versions=SERVER, modules={"jax"})
    report = setup.run_setup(example("openpi/pi05_libero.yaml"), setup.Options(dry_run=True))
    assert not report["ready"] and report["mode"] == "dry_run"


def test_too_old_version_counts_as_missing(monkeypatch):
    pytest.importorskip("packaging")
    versions = dict(SERVER, fastapi="0.100")
    FakeEnv(monkeypatch, versions=versions)
    report = setup.run_setup(example("echo.yaml"), setup.Options(check=True))
    assert "fastapi>=0.110" in _text(_items(report)[("python", "hivla[server]")])


def test_pip_failure_is_reported(monkeypatch):
    versions = dict(SERVER)
    del versions["msgpack"]
    FakeEnv(monkeypatch, versions=versions, pip_ok=False)
    report = setup.run_setup(example("echo.yaml"), setup.Options(yes=True))
    item = _items(report)[("python", "hivla[server]")]
    assert item["status"] == setup.FAILED and "no matching distribution" in item["error"]
    assert "pip install" in item["how"] and not report["ready"]


def test_model_package_is_checked_not_installed(monkeypatch):
    monkeypatch.setenv("OPENPI_DATA_HOME", "/nonexistent/openpi")
    env = FakeEnv(monkeypatch, versions=SERVER, modules={"jax"})
    report = setup.run_setup(example("openpi/pi05_libero.yaml"), setup.Options(yes=True))
    items = _items(report)
    assert items[("python", "openpi")]["status"] == setup.MISSING
    assert not items[("python", "openpi")]["auto"]
    assert "uv sync" in items[("python", "openpi")]["how"]
    assert items[("python", "jax")]["status"] == setup.OK
    assert env.pip_calls() == []
    w = items[("weights", "pi05_libero")]
    assert w["status"] == setup.MISSING and "gs://openpi-assets" in w["note"]
    assert not report["ready"]


def test_unset_env_var_blocks_the_weights(monkeypatch):
    monkeypatch.delenv("HIVLA_MODELS", raising=False)
    FakeEnv(monkeypatch, versions=SERVER)
    report = setup.run_setup(example("gr00t/n1d6_gr1.yaml"), setup.Options(check=True))
    items = _items(report)
    assert items[("env", "HIVLA_MODELS")]["status"] == setup.MISSING
    assert items[("env", "HIVLA_MODELS")]["how"] == "export HIVLA_MODELS=..."
    w = items[("weights", "GR00T-N1.6-3B")]
    assert w["status"] == setup.BLOCKED and w["blocked_by"] == ["HIVLA_MODELS"]
    assert "unset variable" in w["note"]
    assert "hf auth login" in w["how"] and "nvidia/GR00T-N1.6-3B" in w["how"]


def test_secret_env_value_never_shown(monkeypatch):
    monkeypatch.setenv("POKEBOT_API_KEY", "sk-secret-value")
    FakeEnv(monkeypatch, versions=dict(SERVER, httpx="0.28", Pillow="11.0"))
    report = setup.run_setup(example("pokebot/aurora.yaml"), setup.Options(check=True))
    assert _items(report)[("env", "POKEBOT_API_KEY")]["status"] == setup.OK
    assert "sk-secret-value" not in json.dumps(report)
    assert report["ready"]
    assert not _items(report, "gpu")


def test_secret_env_missing(monkeypatch):
    monkeypatch.delenv("POKEBOT_API_KEY", raising=False)
    FakeEnv(monkeypatch, versions=dict(SERVER, httpx="0.28", Pillow="11.0"))
    report = setup.run_setup(example("pokebot/aurora.yaml"), setup.Options(check=True))
    assert _items(report)[("env", "POKEBOT_API_KEY")]["status"] == setup.MISSING
    assert not report["ready"]


def test_weights_download_only_with_flag(monkeypatch, tmp_path):
    ckpt = tmp_path / "rlinf"
    monkeypatch.setenv("RLINF_CKPT", str(ckpt))
    monkeypatch.setenv("OPENPI_DATA_HOME", str(tmp_path))
    mods = {"rlinf", "omegaconf", "torch"}
    torch = {"version": "2.7.1", "cuda": "12.6", "available": True, "count": 1}
    env = FakeEnv(monkeypatch, versions=SERVER, modules=mods, torch=torch)
    report = setup.run_setup(example("rlinf/pi05_libero.yaml"), setup.Options(yes=True))
    w = _items(report)[("weights", "RLinf-Pi05-LIBERO-SFT")]
    assert w["status"] == setup.MISSING and "--download-weights" in w["note"]
    assert w["data"]["license"] == "apache-2.0" and not w["auto"]
    assert env.downloads == []
    opts = setup.Options(download_weights=True, dry_run=True)
    w = _items(setup.run_setup(example("rlinf/pi05_libero.yaml"), opts))[("weights", "RLinf-Pi05-LIBERO-SFT")]
    assert w["status"] == setup.MISSING and w["auto"] and env.downloads == []
    report = setup.run_setup(example("rlinf/pi05_libero.yaml"), setup.Options(download_weights=True, yes=True))
    w = _items(report)[("weights", "RLinf-Pi05-LIBERO-SFT")]
    assert w["status"] == setup.DOWNLOADED
    assert env.downloads == [("RLinf/RLinf-Pi05-LIBERO-SFT", str(ckpt))]
    assert _target(report)["commands"] == [
        ["hf", "download", "RLinf/RLinf-Pi05-LIBERO-SFT", "--local-dir", str(ckpt)]]
    assert report["ready"]


def test_existing_weights_ok(monkeypatch, tmp_path):
    monkeypatch.setenv("HIVLA_MODELS", str(tmp_path))
    (tmp_path / "Qwen3-VL-GR00T-Robocasa-gr1").mkdir()
    FakeEnv(monkeypatch, versions=SERVER)
    report = setup.run_setup(example("starvla/qwengr00t_gr1.yaml"), setup.Options(check=True))
    items = _items(report, "weights")
    assert items[("weights", "Qwen3-VL-GR00T-Robocasa-gr1")]["status"] == setup.OK
    assert items[("weights", "Qwen3-VL-4B-Instruct-Action")]["status"] == setup.MISSING




# --- GPU and torch ------------------------------------------------------------------

def _gr00t(monkeypatch, tmp_path, **kw):
    monkeypatch.setenv("HIVLA_MODELS", str(tmp_path))
    (tmp_path / "Isaac-GR00T-n1.6/checkpoints/GR00T-N1.6-3B").mkdir(parents=True)
    kw.setdefault("modules", {"gr00t", "flash_attn", "torch"})
    FakeEnv(monkeypatch, versions=SERVER, **kw)
    return setup.run_setup(example("gr00t/n1d6_gr1.yaml"), setup.Options(check=True))


def test_gpu_and_torch_ok(monkeypatch, tmp_path):
    torch = {"version": "2.7.1+cu128", "cuda": "12.8", "available": True, "count": 2}
    report = _gr00t(monkeypatch, tmp_path, torch=torch)
    items = _items(report)
    gpu = items[("gpu", "nvidia-smi")]
    assert gpu["status"] == setup.OK and gpu["data"]["driver_cuda"] == "12.8"
    assert items[("torch", "torch")]["status"] == setup.OK
    assert {i["status"] for i in _target(report)["items"]} == {setup.OK}, report
    assert report["ready"]


def test_torch_newer_cuda_than_driver_is_missing(monkeypatch, tmp_path):
    torch = {"version": "2.9.0+cu130", "cuda": "13.0", "available": False, "count": 0}
    item = _items(_gr00t(monkeypatch, tmp_path, torch=torch))[("torch", "torch")]
    assert item["status"] == setup.MISSING and "12.8 at most" in item["note"]


def test_cpu_torch_on_cuda_config_is_missing(monkeypatch, tmp_path):
    torch = {"version": "2.7.1+cpu", "cuda": None, "available": False, "count": 0}
    item = _items(_gr00t(monkeypatch, tmp_path, torch=torch))[("torch", "torch")]
    assert item["status"] == setup.MISSING and "CPU build" in item["note"]


def test_no_nvidia_smi(monkeypatch, tmp_path):
    report = _gr00t(monkeypatch, tmp_path, smi=False, modules={"gr00t", "flash_attn"})
    items = _items(report)
    assert items[("gpu", "nvidia-smi")]["status"] == setup.MISSING
    assert "root" in items[("gpu", "nvidia-smi")]["how"]
    assert items[("torch", "torch")]["status"] == setup.MISSING
    assert not report["ready"]


def test_python_version_mismatch_is_ok_with_a_note():
    item = setup.check_python(ModelSetup(python=("2.7",), docs="docs/models/x.md"))
    assert item.status == setup.OK and "not verified" in item.note and "2.7" in item.note
    assert setup.check_python(ModelSetup()).status == setup.OK


def test_failed_item_reason_goes_to_error():
    item = setup.Item("python", "x", setup.FAILED, "pip failed: boom", "pip install x")
    d = item.to_dict()
    assert d["error"] == "pip failed: boom" and "note" not in d and d["how"] == "pip install x"
    assert not item.ready("apply")


def test_ready_rule():
    Item = setup.Item
    for status in setup.READY:
        assert Item("python", "x", status).ready("check")
    for status in (setup.MISSING, setup.FAILED, setup.BLOCKED):
        assert not Item("python", "x", status).ready("check")
        assert Item("python", "x", status, required=False).ready("check")
    auto = Item("python", "x", setup.MISSING, auto=True)
    assert auto.ready("dry_run") and not auto.ready("check") and not auto.ready("apply")
    blocked = Item("python", "x", setup.MISSING, auto=True, blocked_by=["V"])
    assert not blocked.ready("dry_run")


# --- robot side ---------------------------------------------------------------------

def test_robot_setup_without_hirobot(monkeypatch):
    FakeEnv(monkeypatch, versions=SERVER)
    report = setup.run_setup(example("echo.yaml"), setup.Options(check=True, robot="unitree_g1"))
    item = _items(report)[("hirobot", "unitree_g1")]
    assert item["status"] == setup.MISSING
    assert "hirobot setup unitree_g1 --check" in item["how"]
    assert not report["ready"] and "delegated" not in _target(report)


def _fake_hirobot_mod(report, seen):
    def run(targets, mode="apply", confirm=None, **kw):
        seen.append((list(targets), mode, confirm))
        out = dict(report)
        if mode == "apply" and confirm is not None:
            commands = [c for t in report["targets"] for c in t["commands"]]
            if commands and not confirm(commands):
                out["mode"] = "check"
        else:
            out["mode"] = mode
        return out
    return types.SimpleNamespace(run=run, SCHEMA=1)


def test_robot_setup_in_process(monkeypatch):
    seen = []
    mod = _fake_hirobot_mod(_hirobot_report(), seen)
    FakeEnv(monkeypatch, versions=SERVER, hirobot_mod=mod)
    report = setup.run_setup(example("echo.yaml"), setup.Options(check=True, robot="so101"))
    _check_shape(report)
    item = _items(report)[("hirobot", "so101")]
    assert item["status"] == setup.OK and "data" not in item
    (d,) = _target(report)["delegated"]
    assert d["by"] == "hirobot setup" and d["tool"] == "hirobot setup" and d["schema"] == 1
    assert seen == [(["so101"], "check", None)]
    assert report["ready"]


def test_robot_setup_in_process_not_ready(monkeypatch):
    items = [{"kind": "python", "name": "mujoco", "required": True, "status": "missing"},
             {"kind": "system", "name": "udev", "required": False, "status": "missing"},
             {"kind": "robot", "name": "power on", "required": True, "status": "external"}]
    mod = _fake_hirobot_mod(_hirobot_report(ready=False, items=items), [])
    FakeEnv(monkeypatch, versions=SERVER, hirobot_mod=mod)
    report = setup.run_setup(example("echo.yaml"), setup.Options(check=True, robot="so101"))
    item = _items(report)[("hirobot", "so101")]
    assert item["status"] == setup.MISSING and "python mujoco (missing)" in item["note"]
    assert "udev" not in item["note"] and "power on" not in item["note"]
    assert not report["ready"]


def test_robot_setup_apply_asks_through_hivla(monkeypatch):
    seen = []
    plan = _hirobot_report(ready=False, mode="apply",
                           commands=[["pip", "install", "mujoco"]])
    mod = _fake_hirobot_mod(plan, seen)
    env = FakeEnv(monkeypatch, versions=SERVER, hirobot_mod=mod, tty=True, answer=False)
    report = setup.run_setup(example("echo.yaml"), setup.Options(robot="so101"))
    assert env.asked == [("hirobot setup", [["pip", "install", "mujoco"]])]
    assert "only checked" in _items(report)[("hirobot", "so101")]["note"]
    # --yes: hiRobot runs without a question
    seen.clear()
    env = FakeEnv(monkeypatch, versions=SERVER, hirobot_mod=mod, tty=False)
    setup.run_setup(example("echo.yaml"), setup.Options(robot="so101", yes=True))
    assert seen == [(["so101"], "apply", None)] and env.asked == []
    # no terminal and no --yes: hiRobot only checks
    seen.clear()
    FakeEnv(monkeypatch, versions=SERVER, hirobot_mod=mod, tty=False)
    report = setup.run_setup(example("echo.yaml"), setup.Options(robot="so101"))
    assert seen == [(["so101"], "check", None)] and report["mode"] == "apply"


def test_robot_setup_cli_fallback(monkeypatch):
    seen = []

    def hirobot(cmd):
        seen.append(cmd)
        return _done(out=json.dumps(_hirobot_report(mode="dry_run",
                                                    commands=[["pip", "install", "x"]])))

    FakeEnv(monkeypatch, versions=SERVER, which={"hirobot": "/bin/hirobot"}, hirobot=hirobot)
    report = setup.run_setup(example("echo.yaml"), setup.Options(dry_run=True, robot="so101"))
    item = _items(report)[("hirobot", "so101")]
    assert item["status"] == setup.MISSING and item["auto"]   # an apply would install
    assert report["ready"]                                     # dry-run rule
    assert seen == [["/bin/hirobot", "setup", "so101", "--dry-run", "--json"]]
    assert _target(report)["delegated"][0]["mode"] == "dry_run"


def test_robot_setup_cli_apply_with_yes(monkeypatch):
    seen = []

    def hirobot(cmd):
        seen.append(cmd)
        return _done(out=json.dumps(_hirobot_report(mode="apply")))

    FakeEnv(monkeypatch, versions=SERVER, which={"hirobot": "/bin/hirobot"}, hirobot=hirobot)
    setup.run_setup(example("echo.yaml"), setup.Options(yes=True, robot="so101"))
    assert seen == [["/bin/hirobot", "setup", "so101", "--yes", "--json"]]


def test_robot_setup_cli_not_ready(monkeypatch):
    items = [{"kind": "python", "name": "mujoco", "required": True, "status": "failed",
              "error": "pip failed"}]

    def hirobot(cmd):
        return _done(1, out=json.dumps(_hirobot_report(ready=False, items=items)))

    FakeEnv(monkeypatch, versions=SERVER, which={"hirobot": "/bin/hirobot"}, hirobot=hirobot)
    report = setup.run_setup(example("echo.yaml"), setup.Options(check=True, robot="so101"))
    item = _items(report)[("hirobot", "so101")]
    assert item["status"] == setup.FAILED and "mujoco" in item["error"]
    assert not report["ready"]


def test_robot_setup_wrong_schema(monkeypatch):
    def hirobot(cmd):
        return _done(out=json.dumps({"ok": True, "items": []}))

    FakeEnv(monkeypatch, versions=SERVER, which={"hirobot": "/bin/hirobot"}, hirobot=hirobot)
    report = setup.run_setup(example("echo.yaml"), setup.Options(check=True, robot="so101"))
    item = _items(report)[("hirobot", "so101")]
    assert item["status"] == setup.FAILED and "schema" in item["error"]


def test_robot_setup_old_hirobot(monkeypatch):
    def hirobot(cmd):
        return _done(2, err="hirobot: error: argument command: invalid choice: 'setup'")

    FakeEnv(monkeypatch, versions=SERVER, which={"hirobot": "/bin/hirobot"}, hirobot=hirobot)
    item = setup.robot_setup("so101", setup.Options(check=True))
    assert item.status == setup.FAILED and "update hiRobot" in item.error


def test_robot_setup_contract_with_real_hirobot(monkeypatch):
    """hiVLA reads a real ``hirobot.setup.run()`` report (check mode, read-only)."""
    real = pytest.importorskip("hirobot.setup")
    if not hasattr(real, "run"):
        pytest.skip("this hiRobot has no setup.run")
    FakeEnv(monkeypatch, versions=SERVER, hirobot_mod=real)
    report = setup.run_setup(example("echo.yaml"),
                             setup.Options(check=True, robot="unitree_g1_mujoco"))
    _check_shape(report)
    item = _items(report)[("hirobot", "unitree_g1_mujoco")]
    assert item["status"] in (setup.OK, setup.MISSING, setup.FAILED), item
    (d,) = _target(report)["delegated"]
    assert d["schema"] == setup.HIROBOT_SCHEMA and d["mode"] == "check"
    assert d["targets"][0]["target"] == "unitree_g1_mujoco"


# --- smoke run ----------------------------------------------------------------------

def test_smoke_echo_runs_one_inference(monkeypatch):
    FakeEnv(monkeypatch, versions=SERVER)
    report = setup.run_setup(example("echo.yaml"), setup.Options(smoke=True))
    item = _items(report)[("smoke", "infer")]
    assert item["status"] == setup.OK and item["required"], item
    assert "joint_targets (16, 7)" in item["note"]


def test_smoke_not_run_when_checking_or_not_ready(monkeypatch):
    FakeEnv(monkeypatch, versions=SERVER)
    report = setup.run_setup(example("echo.yaml"), setup.Options(smoke=True, check=True))
    item = _items(report)[("smoke", "infer")]
    assert item["status"] == setup.UNKNOWN and not item["required"]
    assert "check mode" in item["note"] and report["ready"]
    monkeypatch.delenv("HIVLA_MODELS", raising=False)
    report = setup.run_setup(example("gr00t/n1d6_gr1.yaml"), setup.Options(smoke=True))
    item = _items(report)[("smoke", "infer")]
    assert item["status"] == setup.UNKNOWN and "first" in item["note"]
    assert not report["ready"]


def test_smoke_failure_is_failed(monkeypatch):
    FakeEnv(monkeypatch, versions=SERVER)

    def boom(config, smoke):
        return setup.Item("smoke", "infer", setup.FAILED, "load: RuntimeError: x")

    monkeypatch.setattr(setup, "smoke_run", boom)
    report = setup.run_setup(example("echo.yaml"), setup.Options(smoke=True))
    item = _items(report)[("smoke", "infer")]
    assert item["status"] == setup.FAILED and item["error"].startswith("load:")
    assert not report["ready"]

def test_synthetic_observation_follows_config():
    obs = setup.synthetic_observation({"policy": {"cameras": {"top": [480, 640]},
                                                  "action_dim": 14}}, {})
    assert obs["images"]["top"].shape == (480, 640, 3)
    assert obs["joint_pos"].shape == (14,)
    smoke = {"image_size": [64, 32], "state_dim": 8,
             "observation": {"ee_poses": {"eef": [0, 0, 0, 0, 0, 0, 1]}}}
    obs = setup.synthetic_observation({"policy": {"cameras": ["a", "b"], "action_dim": 7}}, smoke)
    assert obs["images"]["b"].shape == (64, 32, 3)
    assert obs["joint_pos"].shape == (8,)
    assert obs["ee_poses"]["eef"].dtype.name == "float32"


def test_check_chunk():
    import numpy as np

    ok = {"ee_targets": {"eef": np.zeros((5, 6))}, "gripper": {"eef": np.zeros(5)}}
    assert "ee_targets.eef (5, 6)" in setup.check_chunk(ok, 5, 7)
    with pytest.raises(ValueError, match="add up to 7"):
        setup.check_chunk(ok, 5, 8)
    with pytest.raises(ValueError, match="expected 4"):
        setup.check_chunk(ok, 4, 7)
    with pytest.raises(ValueError, match="non-finite"):
        setup.check_chunk({"joint_targets": np.full((2, 3), np.nan)}, 2, 3)
    with pytest.raises(ValueError, match="no actions"):
        setup.check_chunk({}, 2, 3)




# --- every example config ---------------------------------------------------------------

@pytest.mark.parametrize("name", [c for c in EXAMPLE_CONFIGS if c != "router.yaml"])
def test_every_example_config_reports(monkeypatch, name):
    for var in ("OPENPI_DATA_HOME", "RLINF_CKPT", "HIVLA_MODELS", "POKEBOT_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    env = FakeEnv(monkeypatch, versions=SERVER)
    report = setup.run_setup(example(name), setup.Options(check=True))
    _check_shape(report)
    for item in _target(report)["items"]:
        if item["status"] in (setup.MISSING, setup.FAILED, setup.BLOCKED):
            assert item.get("how") or item["kind"] == "smoke", item
    assert env.pip_calls() == []
    assert setup.format_report(report).splitlines()[-1] in ("OK", "NOT READY")


# --- CLI --------------------------------------------------------------------------------

def test_cli_json_and_exit_codes(monkeypatch, capsys):
    FakeEnv(monkeypatch, versions=SERVER)
    assert cli.main(["setup", example("echo.yaml"), "--check", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    _check_shape(report)
    assert report["ready"] and report["mode"] == "check"
    monkeypatch.delenv("HIVLA_MODELS", raising=False)
    assert cli.main(["setup", example("gr00t/n1d6_gr1.yaml"), "--check"]) == 1
    assert "NOT READY" in capsys.readouterr().out
    assert cli.main(["setup", "no_such_config", "--json"]) == 2
    err = json.loads(capsys.readouterr().out)
    assert err["ready"] is False and err["targets"] == [] and "no_such_config" in err["error"]
    assert err["tool"] == "hivla setup" and err["schema"] == 1


def test_cli_dry_run_ready_exit_code(monkeypatch, capsys):
    versions = dict(SERVER)
    del versions["fastapi"]
    FakeEnv(monkeypatch, versions=versions)
    assert cli.main(["setup", example("echo.yaml"), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "would install" in out and out.splitlines()[-1] == "OK"


def test_cli_yes_installs_without_asking(monkeypatch, capsys):
    versions = dict(SERVER)
    del versions["fastapi"]
    env = FakeEnv(monkeypatch, versions=versions)
    assert cli.main(["setup", example("echo.yaml"), "--yes", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "apply"
    assert len(env.pip_calls()) == 1 and env.asked == []


def test_cli_no_terminal_only_checks(monkeypatch, capsys):
    versions = dict(SERVER)
    del versions["fastapi"]
    env = FakeEnv(monkeypatch, versions=versions)
    assert cli.main(["setup", example("echo.yaml"), "--json"]) == 1
    captured = capsys.readouterr()
    assert json.loads(captured.out)["mode"] == "check"
    assert "stdin is not a terminal" in captured.err
    assert env.pip_calls() == []


def test_cli_check_and_dry_run_exclusive():
    with pytest.raises(SystemExit) as exc:
        cli.main(["setup", example("echo.yaml"), "--check", "--dry-run"])
    assert exc.value.code == 2


def test_cli_env_reruns_in_that_python(monkeypatch, tmp_path):
    py = tmp_path / "bin" / "python"
    py.parent.mkdir()
    py.write_text("")
    py.chmod(0o755)
    env = FakeEnv(monkeypatch, versions=SERVER)
    probes = []

    def run(cmd, timeout=600.0):
        cmd = list(cmd)
        if cmd[1:] == ["-c", "import hivla.cli"]:
            probes.append(cmd)
            return _done(0 if env.pip_calls() else 1)
        return env.run(cmd, timeout)

    monkeypatch.setattr(setup, "_run", run)
    execs = []
    monkeypatch.setattr(setup, "_exec", lambda cmd: execs.append(list(cmd)) or 0)
    monkeypatch.setattr(setup, "_hivla_source", lambda: "/src/hiVLA")
    # --check never installs hivla into the other env
    assert cli.main(["setup", example("echo.yaml"), "--check", "--env", str(tmp_path)]) == 1
    # no terminal and no --yes: only reported
    assert cli.main(["setup", example("echo.yaml"), "--env", str(tmp_path)]) == 1
    assert execs == [] and env.pip_calls() == []
    # --yes: install it from the same checkout, then rerun without --env
    assert cli.main(["setup", example("echo.yaml"), "--json", "--yes", f"--env={tmp_path}"]) == 0
    assert env.pip_calls() == [[str(py), "-m", "pip", "install", "-e", "/src/hiVLA"]]
    assert execs == [[str(py), "-m", "hivla.cli", "setup", example("echo.yaml"), "--json", "--yes"]]


def test_cli_env_keeps_the_other_runs_exit_code(monkeypatch, tmp_path):
    py = tmp_path / "bin" / "python"
    py.parent.mkdir()
    py.write_text("")
    py.chmod(0o755)
    env = FakeEnv(monkeypatch, versions=SERVER)
    monkeypatch.setattr(setup, "_run", lambda cmd, timeout=600.0: _done(0)
                        if list(cmd)[1:] == ["-c", "import hivla.cli"] else env.run(cmd, timeout))
    for code in (0, 1, 2):
        monkeypatch.setattr(setup, "_exec", lambda cmd, c=code: c)
        assert cli.main(["setup", example("echo.yaml"), "--env", str(tmp_path)]) == code
    assert cli.main(["setup", example("echo.yaml"), "--env", str(tmp_path / "nope")]) == 2


def test_setup_module_not_imported_by_hivla():
    code = "import hivla, hivla.cli, sys; print('hivla.core.setup' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
