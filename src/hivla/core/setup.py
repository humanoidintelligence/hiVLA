"""``hivla setup <config>``: check, and where it can, install what a config needs.

Covers the model side only: hiVLA's extras, the model type's packages, Python, GPU /
CUDA / torch, the environment variables the config reads, the weights, and an
optional smoke run (load the model, one inference on a synthetic observation).
The robot side is hiRobot's ``hirobot setup``; :func:`robot_setup` calls it.

What a model type needs is declared next to it (``ModelAdapter.setup``); what one
model needs (weights, sources, licenses, smoke-test sizes) is the config's
``setup:`` section. Only pip-installable packages are installed, with this
interpreter's pip. Nothing here runs sudo; system steps are printed.

Every subprocess goes through :func:`_run` (or :func:`_exec`) and every import probe through
:func:`_find_spec`, so the tests replace them and nothing touches the network.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

# The report follows the setup report shared by the hi* repos (hiRobot's ``hirobot
# setup`` JSON, schema 1): ``tool``, ``schema``, ``mode``, ``ready``, ``targets``;
# each item ``kind``, ``name``, ``required``, ``status``. See docs/getting_started.md.
TOOL = "hivla setup"
SCHEMA = 1
MODES = ("apply", "check", "dry_run")

# Item statuses (the shared eight). ``installed`` / ``downloaded``: done by this run;
# ``failed``: this run tried and failed; ``blocked``: not tried, something it needs
# is missing (``blocked_by``); ``external``: someone else's step; ``unknown``: could
# not tell (does not count as missing).
OK = "ok"
MISSING = "missing"
INSTALLED = "installed"
DOWNLOADED = "downloaded"
FAILED = "failed"
BLOCKED = "blocked"
EXTERNAL = "external"
UNKNOWN = "unknown"
STATUSES = (OK, MISSING, INSTALLED, DOWNLOADED, FAILED, BLOCKED, EXTERNAL, UNKNOWN)
#: Statuses that do not keep a target from being ready.
READY = (OK, INSTALLED, DOWNLOADED, EXTERNAL, UNKNOWN)

_NO_TTY = "stdin is not a terminal and --yes is not given: only checking"
_MISSING_VAR = "<unset:{}>"
_DOCS = "https://github.com/humanoidintelligence/hiVLA/blob/main/"


@dataclasses.dataclass
class Item:
    """One check.

    ``note`` says what was found, ``how`` is what the user runs, ``auto`` means
    setup does it itself (``command`` is what it runs, ``action`` does it and
    returns the updated item). For a ``failed`` item the positional ``note`` is
    the failure reason and moves to ``error``.
    """

    kind: str
    name: str
    status: str
    note: str = ""
    how: str = ""
    auto: bool = False
    data: Any = None
    required: bool = True
    error: str = ""
    blocked_by: List[str] = dataclasses.field(default_factory=list)
    command: Optional[List[str]] = None
    action: Optional[Callable[[], "Item"]] = None

    def __post_init__(self):
        if self.status == FAILED and self.note and not self.error:
            self.error, self.note = self.note, ""

    def ready(self, mode: str) -> bool:
        """The shared rule: required items must be in READY; a dry run also accepts
        a missing item this tool would install itself."""
        if not self.required or self.status in READY:
            return True
        return (mode == "dry_run" and self.status == MISSING and self.auto
                and not self.blocked_by)

    def to_dict(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"kind": self.kind, "name": self.name,
                               "required": self.required, "status": self.status}
        for key in ("note", "error", "how"):
            if getattr(self, key):
                out[key] = getattr(self, key)
        out["auto"] = self.auto
        if self.blocked_by:
            out["blocked_by"] = list(self.blocked_by)
        if self.data is not None:
            out["data"] = self.data
        return out


@dataclasses.dataclass
class Options:
    check: bool = False          # check only, install nothing
    dry_run: bool = False        # print what would be done
    yes: bool = False            # install without asking
    smoke: bool = False          # load the model and run one inference
    download_weights: bool = False
    robot: Optional[str] = None  # hiRobot config for `hirobot setup`

    @property
    def mode(self) -> str:
        return "check" if self.check else "dry_run" if self.dry_run else "apply"

    @property
    def act(self) -> bool:
        """Whether setup may change the environment (after confirmation)."""
        return self.mode == "apply"


# --- hooks the tests replace ----------------------------------------------------

def _run(cmd: Sequence[str], timeout: float = 600.0) -> subprocess.CompletedProcess:
    """Run ``cmd`` and capture its output (the only place setup starts processes)."""
    return subprocess.run(list(cmd), capture_output=True, text=True, timeout=timeout)


def _exec(cmd: Sequence[str]) -> int:
    """Run ``cmd`` with this process's stdout / stderr; return its exit code."""
    return subprocess.run(list(cmd)).returncode


def _find_spec(module: str) -> bool:
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _version(dist: str) -> Optional[str]:
    try:
        return importlib.metadata.version(dist)
    except importlib.metadata.PackageNotFoundError:
        return None


def _which(name: str) -> Optional[str]:
    return shutil.which(name)


def _download_hf(repo: str, local_dir: str) -> None:  # pragma: no cover - network
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=repo, local_dir=local_dir)


# --- what to check ----------------------------------------------------------------

def extra_requirements(extra: str) -> List[str]:
    """The pip requirements of ``hivla[extra]``, read from the installed metadata.

    Nested ``hivla[...]`` entries are dropped (their extras are listed separately)
    and environment markers other than ``extra`` are evaluated when ``packaging``
    is importable, otherwise kept.
    """
    try:
        requires = importlib.metadata.requires("hivla") or []
    except importlib.metadata.PackageNotFoundError:
        return []
    out = []
    for req in requires:
        spec, _, marker = req.partition(";")
        if not re.search(r"""extra\s*==\s*["']%s["']""" % re.escape(extra), marker):
            continue
        spec = spec.strip()
        if re.match(r"hivla\b", spec):
            continue
        rest = re.sub(r"""(and\s+)?extra\s*==\s*["'][^"']*["']""", "", marker).strip()
        rest = re.sub(r"\s+and\s*$", "", rest).strip()
        if rest and not _marker_true(rest):
            continue
        out.append(spec)
    return out


def _marker_true(marker: str) -> bool:
    try:
        from packaging.markers import Marker
    except ImportError:
        return True
    return Marker(marker).evaluate()


def _split_req(req: str) -> Tuple[str, str]:
    """``"fastapi>=0.110"`` -> ``("fastapi", ">=0.110")``."""
    m = re.match(r"\s*([A-Za-z0-9_.\-]+)(\[[^\]]*\])?\s*(.*)", req)
    return (m.group(1), m.group(3).strip()) if m else (req, "")


def version_ok(installed: str, specifier: str) -> Optional[bool]:
    """Whether ``installed`` satisfies ``specifier``; ``None`` if it can't tell."""
    if not specifier:
        return True
    try:
        from packaging.specifiers import SpecifierSet
        from packaging.version import Version
    except ImportError:
        return None
    try:
        return Version(installed) in SpecifierSet(specifier)
    except Exception:
        return None


def _pip(reqs: Sequence[str]) -> subprocess.CompletedProcess:
    return _run([sys.executable, "-m", "pip", "install", *reqs], timeout=3600)


def _tail(text: str, n: int = 3) -> str:
    lines = [ln for ln in (text or "").strip().splitlines() if ln.strip()]
    return " | ".join(lines[-n:])


def _quote(arg: str) -> str:
    import shlex

    return shlex.quote(arg)


def _docs_fix(docs: str) -> str:
    return f"see {_DOCS}{docs}" if docs else ""


def _vtuple(v: Optional[str]) -> Tuple[int, ...]:
    return tuple(int(p) for p in re.findall(r"\d+", v or ""))[:2]


# --- checks -----------------------------------------------------------------------

def check_python(fam_setup) -> Item:
    here = "%d.%d" % sys.version_info[:2]
    detail = f"Python {sys.version.split()[0]} ({sys.executable})"
    if sys.version_info < (3, 9):
        return Item("system", "python", MISSING, detail, "hiVLA needs Python 3.9 or newer")
    if fam_setup.python and here not in fam_setup.python:
        # Not verified is not missing: ok, with a note.
        return Item("system", "python", OK,
                    f"{detail}; not verified: the model type was verified with Python "
                    f"{', '.join(fam_setup.python)}", _docs_fix(fam_setup.docs))
    return Item("system", "python", OK, detail)


def _install(name: str, reqs: Sequence[str], why: str, opts: Options) -> Item:
    """A missing package this interpreter's pip installs; the install runs in ``action``
    (after confirmation), the one place setup installs anything."""
    cmd = [sys.executable, "-m", "pip", "install", *reqs]
    fix = " ".join(_quote(c) for c in cmd)

    def action() -> Item:
        done = _pip(reqs)
        if done.returncode == 0:
            return Item("python", name, INSTALLED, "installed " + ", ".join(reqs), auto=True)
        return Item("python", name, FAILED, "pip failed: " + _tail(done.stderr or done.stdout),
                    fix, auto=True)

    return Item("python", name, MISSING, why, fix, auto=True, command=cmd, action=action)


def check_extras(extras: Sequence[str], opts: Options) -> List[Item]:
    """One item per hiVLA extra; pip-installs what is missing unless checking only."""
    items = []
    if _version("hivla") is None:
        return [Item("python", "hivla", MISSING, "hivla's metadata is not installed here",
                     "pip install 'hivla[" + ",".join(extras) + "]'")]
    for extra in extras:
        reqs = extra_requirements(extra)
        missing = []
        for req in reqs:
            dist, spec = _split_req(req)
            have = _version(dist)
            if have is None or version_ok(have, spec) is False:
                missing.append(req)
        name = f"hivla[{extra}]"
        if not missing:
            items.append(Item("python", name, OK, ", ".join(reqs) or "nothing to install"))
        else:
            items.append(_install(name, missing, "missing: " + ", ".join(missing), opts))
    return items


def check_requirement(req, opts: Options) -> Item:
    """A package the model type imports: present (and new enough), installed, or how to get it."""
    dist = req.dist or req.module
    if _find_spec(req.module):
        have = _version(dist)
        if have and req.version and version_ok(have, req.version) is False:
            return Item("python", req.module, MISSING,
                        f"{dist} {have} does not satisfy {req.version}", req.install)
        return Item("python", req.module, OK, f"{dist} {have}" if have else "importable")
    if not req.pip:
        return Item("python", req.module, MISSING, f"cannot import {req.module}", req.install)
    target = req.install.split("pip install", 1)[-1].split()
    return _install(req.module, target, f"cannot import {req.module}", opts)


def check_gpu() -> Item:
    """GPU names, driver and the newest CUDA the driver supports, from ``nvidia-smi``."""
    smi = _which("nvidia-smi")
    if not smi:
        return Item("gpu", "nvidia-smi", MISSING, "no nvidia-smi on PATH: no NVIDIA driver here",
                    "install the NVIDIA driver (a system step, needs root), or set "
                    "runtime.device: cpu")
    try:
        query = _run([smi, "--query-gpu=name,driver_version,memory.total",
                      "--format=csv,noheader"], timeout=30)
        banner = _run([smi], timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Item("gpu", "nvidia-smi", MISSING, f"nvidia-smi did not answer: {exc}",
                    "check the NVIDIA driver (nvidia-smi)")
    if query.returncode != 0:
        return Item("gpu", "nvidia-smi", MISSING, "nvidia-smi failed: " + _tail(query.stderr),
                    "check the NVIDIA driver (nvidia-smi)")
    gpus = [ln.strip() for ln in query.stdout.strip().splitlines() if ln.strip()]
    if not gpus:
        return Item("gpu", "nvidia-smi", MISSING, "nvidia-smi lists no GPU")
    m = re.search(r"CUDA Version:\s*([0-9.]+)", banner.stdout or "")
    cuda = m.group(1) if m else None
    return Item("gpu", "nvidia-smi", OK,
                f"{len(gpus)} GPU(s): {'; '.join(gpus)}; driver supports CUDA {cuda or '?'}",
                data={"gpus": gpus, "driver_cuda": cuda})


_TORCH_PROBE = (
    "import json, torch; print(json.dumps({'version': torch.__version__, "
    "'cuda': torch.version.cuda, 'available': torch.cuda.is_available(), "
    "'count': torch.cuda.device_count()}))"
)


def check_torch(cuda: bool, driver_cuda: Optional[str], fam_setup) -> Item:
    """torch's version and CUDA, probed in a subprocess so this process stays light."""
    tested = f" (verified: {fam_setup.tested})" if fam_setup.tested else ""
    if not _find_spec("torch"):
        fix = _docs_fix(fam_setup.docs) or "pip install 'hivla[torch]'"
        return Item("torch", "torch", MISSING, "torch is not installed" + tested, fix)
    try:
        probe = _run([sys.executable, "-c", _TORCH_PROBE], timeout=180)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Item("torch", "torch", MISSING, f"importing torch did not finish: {exc}",
                    _docs_fix(fam_setup.docs))
    if probe.returncode != 0:
        return Item("torch", "torch", MISSING, "import torch failed: " + _tail(probe.stderr),
                    _docs_fix(fam_setup.docs))
    try:
        info = json.loads(probe.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        return Item("torch", "torch", UNKNOWN, "could not read torch's version: "
                    + _tail(probe.stdout))
    detail = f"torch {info['version']}, built for CUDA {info['cuda'] or 'none (CPU build)'}"
    if not cuda:
        return Item("torch", "torch", OK, detail + tested, data=info)
    if not info.get("cuda"):
        return Item("torch", "torch", MISSING, detail + "; the config wants a GPU",
                    _docs_fix(fam_setup.docs), data=info)
    if driver_cuda and _vtuple(info["cuda"]) > _vtuple(driver_cuda):
        return Item("torch", "torch", MISSING,
                    f"{detail}, but the driver supports CUDA {driver_cuda} at most",
                    "update the NVIDIA driver (system step) or install a torch built for "
                    "an older CUDA", data=info)
    if not info.get("available"):
        return Item("torch", "torch", MISSING, detail + "; torch.cuda.is_available() is False",
                    "check the driver and CUDA_VISIBLE_DEVICES", data=info)
    return Item("torch", "torch", OK, f"{detail}; {info['count']} GPU(s) visible{tested}",
                data=info)


def check_env_vars(names: Sequence[str], unset: Sequence[str], notes: Dict[str, str]) -> List[Item]:
    """The variables the config reads. Values are never shown (one may be an API key)."""
    items = []
    for name in names:
        note = notes.get(name, "")
        if name in unset:
            items.append(Item("env", name, MISSING, ("unset; " + note).rstrip("; "),
                              f"export {name}=..."))
        elif name in os.environ:
            items.append(Item("env", name, OK, ("set; " + note).rstrip("; ")))
        else:
            items.append(Item("env", name, OK, ("unset, the config's default applies; "
                                                + note).rstrip("; ")))
    return items


def _secret_env(config: Dict[str, Any]) -> List[str]:
    """Variables holding secrets, named in native_kwargs (``api_key_env``)."""
    kw = config.get("native_kwargs") or {}
    name = kw.get("api_key_env")
    return [name] if name else []


def check_weights(entries: Sequence[Dict[str, Any]], opts: Options) -> List[Item]:
    """Each ``setup.weights`` entry: present, downloaded (``hf://`` with the flag), or how to get it."""
    items = []
    for entry in entries:
        path = str(entry.get("path") or "")
        name = entry.get("name") or os.path.basename(path.rstrip("/")) or "weights"
        source = str(entry.get("source") or "")
        facts = {k: entry[k] for k in ("source", "license", "login", "size", "note") if k in entry}
        facts["path"] = path
        about = "; ".join(f"{k}: {v}" for k, v in facts.items() if k not in ("path", "note"))
        if not path or "<unset:" in path:
            needs = re.findall(r"<unset:([^>]+)>", path)
            items.append(Item("weights", name, BLOCKED if needs else MISSING,
                              "path depends on an unset variable (see the env items)",
                              _weights_fix(source, "<path>", entry), data=facts,
                              blocked_by=needs))
            continue
        if os.path.exists(path):
            items.append(Item("weights", name, OK, f"{path}; {about}".rstrip("; "), data=facts))
            continue
        fix = _weights_fix(source, path, entry)
        auto = source.startswith("hf://")
        if not auto or not opts.download_weights:
            why = f"not found: {path}; {about}".rstrip("; ")
            if auto and not opts.download_weights:
                why += " (pass --download-weights to fetch it)"
            items.append(Item("weights", name, MISSING, why, fix, data=facts))
            continue
        items.append(Item("weights", name, MISSING, f"not found: {path}; will download {source}",
                          fix, auto=True, data=facts, command=["hf", "download", source[5:],
                                                               "--local-dir", path],
                          action=_downloader(name, source, path, fix, facts)))
    return items


def _downloader(name: str, source: str, path: str, fix: str,
                facts: Dict[str, Any]) -> Callable[[], Item]:
    def action() -> Item:
        try:
            _download_hf(source[len("hf://"):], path)
        except Exception as exc:  # network, auth, disk
            return Item("weights", name, FAILED, f"download failed: {exc}", fix,
                        auto=True, data=facts)
        return Item("weights", name, DOWNLOADED, f"downloaded {source} to {path}",
                    auto=True, data=facts)
    return action


def _weights_fix(source: str, path: str, entry: Dict[str, Any]) -> str:
    if entry.get("fetch"):
        return str(entry["fetch"])
    login = "hf auth login, then " if entry.get("login") else ""
    if source.startswith("hf://"):
        return f"{login}hf download {source[5:]} --local-dir {path}"
    if source.startswith("gs://"):
        return f"gsutil -m cp -r {source} {path} (or let the model type download it on first load)"
    return f"download {source} to {path}" if source else ""


#: ``hirobot setup`` report layout this code reads (hiRobot's ``hirobot.setup.SCHEMA``).
HIROBOT_SCHEMA = 1
#: hiRobot item statuses that do not keep a target from being ready.
_HIROBOT_READY = ("ok", "installed", "downloaded", "external", "unknown")


def _hirobot_setup_module():
    """``hirobot.setup`` if hiRobot (with ``setup``) imports here, else ``None``."""
    try:
        import hirobot.setup as mod
    except ImportError:
        return None
    return mod if hasattr(mod, "run") else None


def _isatty() -> bool:
    return sys.stdin.isatty()


def _confirm(commands: Sequence[Sequence[str]], who: str = TOOL) -> bool:
    """Show ``commands`` and ask before ``who`` runs them; no answer is no."""
    print(f"{who} will run:", file=sys.stderr)
    for c in commands:
        print("  " + " ".join(_quote(a) for a in c), file=sys.stderr)
    print("Run these? [y/N] ", end="", file=sys.stderr, flush=True)  # stdout may be --json
    try:
        answer = sys.stdin.readline()
    except (EOFError, OSError):
        return False
    return answer.strip().lower() in ("y", "yes")


def _hirobot_cli(exe: str, config: str, mode: str) -> Tuple[Optional[Dict[str, Any]], str]:
    """Run ``hirobot setup`` in a subprocess; return (report, error)."""
    flag = {"check": ["--check"], "dry_run": ["--dry-run"], "apply": ["--yes"]}[mode]
    try:
        done = _run([exe, "setup", config, *flag, "--json"], timeout=3600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return None, f"hirobot setup did not finish: {exc}"
    err = done.stderr or ""
    if done.returncode == 2 and ("invalid choice" in err or "unrecognized arguments" in err):
        return None, "this hirobot has no `setup` command; update hiRobot"
    try:
        report = json.loads(done.stdout)
    except ValueError:
        return None, f"hirobot setup exited {done.returncode}: " + _tail(err or done.stdout)
    return report, ""


def _hirobot_report(config: str, mode: str, yes: bool) -> Tuple[Optional[Dict[str, Any]], str]:
    """hiRobot's setup report for ``config`` in ``mode``; ``(None, why)`` if there is none.

    In-process ``hirobot.setup.run()`` when hiRobot is importable here, else the
    ``hirobot`` on PATH. An apply without ``yes`` asks before hiRobot runs anything,
    as ``hirobot setup`` does; with no terminal to ask on it only checks (the
    report's ``mode`` says so).
    """
    mod = _hirobot_setup_module()
    exe = None if mod else _which("hirobot")
    if mod is None and exe is None:
        return None, ""
    if mode == "apply" and not yes and not _isatty():
        mode = "check"
    if mod is not None:
        ask = None
        if mode == "apply" and not yes:
            def ask(commands):
                return _confirm(commands, "hirobot setup")
        try:
            return mod.run([config], mode=mode, confirm=ask), ""
        except (ValueError, FileNotFoundError) as exc:
            return None, f"hirobot setup: {exc}"
    if mode == "apply" and not yes:
        plan, err = _hirobot_cli(exe, config, "dry_run")
        if plan is None:
            return None, err
        commands = [c for t in plan.get("targets", []) for c in t.get("commands", [])]
        if not commands or not _confirm(commands, "hirobot setup"):
            # Nothing to install (a check gives the same answer) or declined.
            report, err = _hirobot_cli(exe, config, "check")
            if report is not None and not commands:
                report = {**report, "mode": "apply"}
            return report, err
    return _hirobot_cli(exe, config, mode)


def robot_setup(config: str, opts: Options) -> Item:
    """The robot side: ``hirobot setup <config>`` (schema 1), which hiVLA does not redo.

    Everything hiVLA assumes about ``hirobot setup`` is in this function and the
    helpers above it. The item's ``data`` is hiRobot's whole report; the report
    puts it in the target's ``delegated`` list.
    """
    mode = opts.mode
    flag = {"check": " --check", "dry_run": " --dry-run", "apply": ""}[mode]
    shown = f"hirobot setup {_quote(config)}{flag}"
    report, err = _hirobot_report(config, mode, opts.yes)
    if report is None and not err:
        return Item("hirobot", config, MISSING, "hiRobot is not installed in this environment",
                    "pip install 'hirobot @ git+https://github.com/humanoidintelligence/hiRobot'"
                    f", then {shown}")
    if report is None:
        return Item("hirobot", config, FAILED, err, shown)
    if report.get("schema") != HIROBOT_SCHEMA or "targets" not in report:
        return Item("hirobot", config, FAILED,
                    f"hirobot setup report schema {report.get('schema')!r}, expected "
                    f"{HIROBOT_SCHEMA}; update hiVLA or hiRobot", shown, data=report)
    items = [i for t in report["targets"] for i in t.get("items", [])]
    todo = [i for i in items if i.get("required", True)
            and i.get("status") not in _HIROBOT_READY]
    ran = report.get("mode", mode)
    note = f" (only checked: {mode} was not run)" if ran != mode else ""
    if report.get("ready"):
        commands = [c for t in report["targets"] for c in t.get("commands", [])]
        if ran == "dry_run" and commands:
            return Item("hirobot", config, MISSING,
                        f"hirobot setup would run {len(commands)} command(s)", shown,
                        auto=True, data=report)
        return Item("hirobot", config, OK, "hirobot setup: ready" + note, data=report)
    names = ", ".join(f"{i.get('kind')} {i.get('name')} ({i.get('status')})" for i in todo[:5])
    more = f" and {len(todo) - 5} more" if len(todo) > 5 else ""
    status = FAILED if any(i.get("status") == "failed" for i in todo) else MISSING
    item = Item("hirobot", config, status, "", shown, data=report)
    if status == FAILED:
        item.error = f"hirobot setup: not ready{note}: {names}{more}"
    else:
        item.note = f"hirobot setup: not ready{note}: {names}{more}"
    return item


# --- smoke run --------------------------------------------------------------------

def synthetic_observation(config: Dict[str, Any], smoke: Dict[str, Any]) -> Dict[str, Any]:
    """An observation with the shapes the config asks for, filled with noise.

    One ``(h, w, 3)`` uint8 image per ``policy.cameras`` entry (size from the
    camera dict, else ``setup.smoke.image_size``, else 256x256), ``joint_pos`` of
    ``setup.smoke.state_dim`` (default ``policy.action_dim``) and an instruction.
    ``setup.smoke.observation`` is merged on top (lists become float32 arrays),
    for model types that read other fields (``ee_poses``, ``gripper``, ``extra``).
    """
    import numpy as np

    rng = np.random.default_rng(0)
    policy = config.get("policy") or {}
    cameras = policy.get("cameras") or []
    default = tuple(int(v) for v in smoke.get("image_size", (256, 256)))
    sizes = ({c: tuple(int(v) for v in hw) for c, hw in cameras.items()}
             if isinstance(cameras, dict) else {c: default for c in cameras})
    state_dim = int(smoke.get("state_dim") or policy.get("action_dim") or 7)
    obs: Dict[str, Any] = {
        "images": {c: rng.integers(0, 256, (h, w, 3), dtype=np.uint8) for c, (h, w) in sizes.items()},
        "joint_pos": (rng.standard_normal(state_dim) * 0.1).astype(np.float32),
        "instruction": str(smoke.get("instruction", "pick up the object")),
    }

    def arrays(value):
        if isinstance(value, dict):
            return {k: arrays(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return np.asarray(value, dtype=np.float32)
        return value

    for key, value in (smoke.get("observation") or {}).items():
        obs[key] = arrays(value)
    return obs


def check_chunk(chunk: Dict[str, Any], horizon: int, dof: int) -> str:
    """Every action array has ``horizon`` rows and finite values; widths add up to ``dof``."""
    import numpy as np

    parts = []
    if chunk.get("joint_targets") is not None:
        parts.append(("joint_targets", np.asarray(chunk["joint_targets"])))
    for key in ("ee_targets", "gripper"):
        for name, val in (chunk.get(key) or {}).items():
            parts.append((f"{key}.{name}", np.asarray(val)))
    if not parts:
        raise ValueError(f"chunk has no actions (keys: {sorted(chunk)})")
    width = 0
    for label, arr in parts:
        if arr.shape[0] != horizon:
            raise ValueError(f"{label} has {arr.shape[0]} steps, expected {horizon}")
        if not np.isfinite(arr).all():
            raise ValueError(f"{label} has non-finite values")
        width += arr.shape[1] if arr.ndim == 2 else 1
    if width != dof:
        raise ValueError(f"action widths add up to {width}, policy.action_dim is {dof}")
    return ", ".join(f"{label} {tuple(arr.shape)}" for label, arr in parts)


def smoke_run(config: Dict[str, Any], smoke: Dict[str, Any]) -> Item:
    """Load the model as ``hivla serve`` would and run one inference."""
    import time

    from hivla.core.build import build_engine

    try:
        engine = build_engine(config)
        t0 = time.perf_counter()
        engine.start()
        load_s = time.perf_counter() - t0
    except Exception as exc:
        return Item("smoke", "infer", FAILED, f"load: {type(exc).__name__}: {exc}")
    try:
        if engine.stateful:
            engine.reset()
        t0 = time.perf_counter()
        chunk = engine.infer(synthetic_observation(config, smoke))
        infer_s = time.perf_counter() - t0
        meta = engine.metadata
        shapes = check_chunk(chunk, int(meta["action_horizon"]), int(meta["action_dim"]))
    except Exception as exc:
        return Item("smoke", "infer", FAILED, f"{type(exc).__name__}: {exc}")
    finally:
        try:
            engine.stop()
        except Exception:
            pass
    return Item("smoke", "infer", OK,
                f"loaded in {load_s:.1f} s, one inference in {infer_s * 1e3:.0f} ms: {shapes}",
                data={"load_s": round(load_s, 3), "infer_s": round(infer_s, 4)})


# --- orchestration ----------------------------------------------------------------

def run_setup(ref: str, opts: Options) -> Dict[str, Any]:
    """Check (and install) everything ``ref`` needs in this interpreter; return the report."""
    from hivla.core.config import config_env_vars, load_config, resolve_config
    from hivla.core.spec import ModelSpec
    from hivla.models import get_adapter

    path = resolve_config(ref)
    unset: List[str] = []

    def missing(name: str) -> str:
        if name not in unset:
            unset.append(name)
        return _MISSING_VAR.format(name)

    config = load_config(path, missing=missing)
    spec = ModelSpec.from_config(config)
    fam = get_adapter(spec.type).setup_requirements(spec)
    setup_cfg = config.get("setup") or {}

    items: List[Item] = [check_python(fam)]
    items += check_extras(fam.extras, opts)
    items += [check_requirement(r, opts) for r in fam.requires]
    gpu = fam.gpu and spec.device.startswith("cuda")
    driver_cuda = None
    if gpu:
        g = check_gpu()
        items.append(g)
        driver_cuda = (g.data or {}).get("driver_cuda")
    if fam.torch:
        items.append(check_torch(gpu, driver_cuda, fam))
    names = config_env_vars(path)
    for secret in _secret_env(config):
        if secret not in names:
            names.append(secret)
            if secret not in os.environ:
                unset.append(secret)
    items += check_env_vars(names, unset, setup_cfg.get("env") or {})
    items += check_weights(setup_cfg.get("weights") or [], opts)

    # Apply: show what pip / the download would run and ask, unless --yes; with no
    # terminal to ask on, only check (as hirobot setup does).
    mode = opts.mode
    notes: List[str] = []
    todo = [i for i in items if i.status == MISSING and i.action is not None]
    commands = [list(i.command) for i in todo if i.command]
    if mode == "apply" and todo and not opts.yes:
        if not _isatty():
            mode = "check"
            notes.append(_NO_TTY)
            print(_NO_TTY, file=sys.stderr)
        elif not _confirm(commands):
            mode = "check"
            notes.append("not confirmed: only checking")
    if mode == "apply":
        items = [i.action() if i in todo else i for i in items]

    delegated = None
    if opts.robot:
        run_opts = dataclasses.replace(opts, check=mode == "check", dry_run=mode == "dry_run")
        robot = robot_setup(opts.robot, run_opts)
        if robot.data is not None:
            delegated = [{"by": "hirobot setup", **robot.data}]
            robot.data = None
        items.append(robot)

    if opts.smoke:
        if mode == "apply" and all(i.ready(mode) for i in items):
            items.append(smoke_run(config, setup_cfg.get("smoke") or {}))
        else:
            why = ("not run: fix the items above first" if mode == "apply"
                   else f"not run in {mode} mode")
            items.append(Item("smoke", "infer", UNKNOWN, why, required=False))
    if spec.type == "pokebot" and opts.smoke:
        notes.append("the smoke run of a pokebot config makes one paid request")

    ready = all(i.ready(mode) for i in items)
    target: Dict[str, Any] = {
        "target": str(ref),
        "kind": "config",
        "path": str(path),
        "ready": ready,
        "items": [i.to_dict() for i in items],
        "commands": commands,
        "notes": notes,
        "model": spec.name,
        "model_type": spec.type,
        "python": sys.executable,
        "docs": _DOCS + fam.docs if fam.docs else None,
    }
    if delegated:
        target["delegated"] = delegated
    return {"tool": TOOL, "schema": SCHEMA, "mode": mode, "ready": ready, "targets": [target]}


def error_report(ref: str, mode: str, error: str) -> Dict[str, Any]:
    """The report when the config itself does not load (exit code 2)."""
    return {"tool": TOOL, "schema": SCHEMA, "mode": mode, "ready": False, "targets": [],
            "error": f"{ref}: {error}"}


_MARK = {OK: "ok", MISSING: "MISSING", INSTALLED: "installed", DOWNLOADED: "downloaded",
         FAILED: "FAILED", BLOCKED: "BLOCKED", EXTERNAL: "->", UNKNOWN: "?"}


def format_report(report: Dict[str, Any]) -> str:
    """The report as text: one line per item, then what to run for the ones that are not ok."""
    lines: List[str] = []
    for t in report["targets"]:
        lines += [f"hivla setup {t['path']}  (model {t['model']}, type {t['model_type']}, "
                  f"{report['mode']})", f"python: {t['python']}"]
        width = max((len(f"{i['kind']} {i['name']}") for i in t["items"]), default=10)
        for i in t["items"]:
            label = f"{i['kind']} {i['name']}".ljust(width)
            mark = _MARK.get(i["status"], i["status"])
            if i["status"] == MISSING and i.get("auto"):
                mark = "would install" if report["mode"] == "dry_run" else "missing (auto)"
            text = i.get("error") or i.get("note") or ""
            lines.append(f"  [{mark:>14}] {label}  {text}".rstrip())
        todo = [i for i in t["items"] if i["status"] not in READY and i.get("how")]
        if todo:
            lines.append("")
            lines.append("to do (hivla setup installs the ones marked auto; run the rest yourself):")
            for i in todo:
                auto = " (auto)" if i.get("auto") else ""
                lines.append(f"  - {i['kind']} {i['name']}{auto}: {i['how']}")
        for note in t.get("notes") or []:
            lines.append(f"note: {note}")
        if t.get("docs"):
            lines.append(f"guide: {t['docs']}")
    if report.get("error"):
        lines.append(f"error: {report['error']}")
    lines.append("OK" if report["ready"] else "NOT READY")
    return "\n".join(lines)


def _hivla_source() -> Optional[str]:
    """How the running hivla was installed: an editable checkout path, else None."""
    try:
        raw = importlib.metadata.distribution("hivla").read_text("direct_url.json")
    except importlib.metadata.PackageNotFoundError:
        return None
    if not raw:
        return None
    info = json.loads(raw)
    url = info.get("url", "")
    if info.get("dir_info", {}).get("editable") and url.startswith("file://"):
        return url[len("file://"):]
    return None


def _stderr(text: str) -> None:
    print(text, file=sys.stderr)


def in_env(env: str, argv: Sequence[str], opts: Options,
           out: Callable[[str], None] = _stderr) -> int:
    """Run ``hivla setup`` with ``argv`` under another environment's Python.

    If hivla does not import there, install it first (from the same editable
    checkout as this one, else ``hivla==<this version>``): only in apply mode, and
    after asking unless ``--yes`` (no terminal: only report it). The exit code is
    the other run's (0 ready, 1 not ready, 2 bad arguments).
    """
    from hivla import __version__
    from hivla.serving.launch import LaunchError, resolve_python

    try:
        python = resolve_python(env)
    except LaunchError as exc:
        out(f"hivla setup: {exc}")
        return 2
    probe = _run([python, "-c", "import hivla.cli"], timeout=120)
    if probe.returncode != 0:
        src = _hivla_source()
        target = ["-e", src] if src else [f"hivla=={__version__}"]
        cmd = [python, "-m", "pip", "install", *target]
        shown = " ".join(_quote(c) for c in cmd)
        if not opts.act or (not opts.yes and not (_isatty() and _confirm([cmd]))):
            verb = "would run" if opts.dry_run else "run"
            if opts.act and not opts.yes and not _isatty():
                out(_NO_TTY)
            out(f"hivla is not installed in {python}; {verb}: {shown}")
            return 1
        out(f"installing hivla into {python}: {shown}")
        done = _run(cmd, timeout=3600)
        if done.returncode != 0:
            out("pip failed: " + _tail(done.stderr or done.stdout))
            return 1
    return _exec([python, "-m", "hivla.cli", "setup", *argv])
