"""``hivla setup <config> --install-env``: build a model type's environment.

Clones the model type's pinned checkout (``ModelSetup.checkout``), creates a new uv
environment with the model type's Python under ``--prefix``, installs the model type the
way its guide does and hiVLA into it, then runs ``hivla setup <config>`` in that
environment and puts its report in the target's ``delegated``. It never installs
into the running interpreter and never reuses a directory it did not create.

Layout of a prefix (default ``$HIVLA_HOME/envs/<type>``, ``HIVLA_HOME``
defaulting to ``~/.cache/hivla``)::

    <prefix>/<repo>/             the checkout
    <prefix>/env/                the environment
    <prefix>/hivla-env.json   what was installed and which steps are done

The report is :mod:`hivla.core.setup`'s (schema 1): one ``config`` target whose
``commands`` are the install's and whose items use :class:`~hivla.core.setup.Item`
and its readiness rule. The install's items are kind ``python`` (the checkout, the
environment, the packages: what a Python install is made of); the read-only
checks of this machine (uv, git, the prefix) are kind ``system``. Asking before
the install is ``setup``'s: one question for all commands, ``--yes`` to skip it,
check only with no terminal. Every command goes through ``setup._run`` and every
lookup through ``setup._which``, so the tests replace them.
"""

from __future__ import annotations

import dataclasses
import json
import os
import re
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from hivla.core import setup as _setup
from hivla.core.setup import BLOCKED, FAILED, INSTALLED, MISSING, OK, Item

RECORD = "hivla-env.json"
UV_INSTALL = "curl -LsSf https://astral.sh/uv/install.sh | sh   (installs to ~/.local/bin, no sudo)"
#: ``by`` of the new environment's report in ``delegated``.
CHILD_BY = "hivla setup"
_LONG = 3 * 3600.0


@dataclasses.dataclass
class InstallOptions(_setup.Options):
    prefix: Optional[str] = None   # where the checkout and the env go
    ref: Optional[str] = None      # commit or tag instead of the model type's pin


@dataclasses.dataclass
class Group:
    """One report item and the commands that make it true."""

    id: str                        # key in the record's ``done``
    name: str
    commands: List[List[str]]
    note: str = ""
    data: Optional[Dict[str, Any]] = None


# --- helpers ----------------------------------------------------------------------

def default_prefix(model_type: str) -> Path:
    home = os.environ.get("HIVLA_HOME") or "~/.cache/hivla"
    return Path(os.path.expanduser(home)) / "envs" / model_type


def _uv() -> Optional[str]:
    found = _setup._which("uv")
    if found:
        return found
    for cand in ("~/.local/bin/uv", "~/.cargo/bin/uv"):
        path = os.path.expanduser(cand)
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def _shown(cmd: Sequence[str]) -> str:
    return " ".join(_setup._quote(c) for c in cmd)


def _hivla_spec(extras: Sequence[str]) -> List[str]:
    """``-e <this checkout>[extras]`` when hivla runs from a source tree, else the release."""
    import hivla

    tag = "[" + ",".join(extras) + "]" if extras else ""
    root = Path(hivla.__file__).resolve().parents[2]
    project = root / "pyproject.toml"
    if project.is_file() and re.search(r'^name\s*=\s*"hivla"', project.read_text(), re.M):
        src: Optional[str] = str(root)
    else:
        src = _setup._hivla_source()
    return ["-e", src + tag] if src else [f"hivla{tag}=={hivla.__version__}"]


def read_record(prefix: Path) -> Optional[Dict[str, Any]]:
    try:
        return json.loads((prefix / RECORD).read_text())
    except (OSError, ValueError):
        return None


def _write_record(prefix: Path, record: Dict[str, Any]) -> None:
    tmp = prefix / (RECORD + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    os.replace(tmp, prefix / RECORD)


def check_prefix(prefix: Path, model_type: str, url: str, ref: str) -> Optional[str]:
    """Why ``prefix`` can't be used, or ``None``. Reuse needs a matching record."""
    here = Path(sys.prefix).resolve()
    if here in (prefix.resolve(), (prefix / "env").resolve()):
        return f"{prefix} is the running environment; setup never installs a model type into it"
    if not prefix.exists():
        return None
    if not prefix.is_dir():
        return f"{prefix} exists and is not a directory"
    if not any(prefix.iterdir()):
        return None
    record = read_record(prefix)
    if record is None:
        return f"{prefix} is not empty and was not created by hivla setup"
    want = {"model_type": model_type, "url": url, "ref": ref}
    have = {k: record.get(k) for k in want}
    if have != want:
        diff = ", ".join(f"{k} {have[k]!r} (want {want[k]!r})" for k in want if have[k] != want[k])
        return f"{prefix} holds another install: {diff}"
    return None


# --- the plan ---------------------------------------------------------------------

def _paths(co, prefix: Path) -> Dict[str, str]:
    env = prefix / "env"
    return {"src": str(prefix / co.dirname), "env": str(env), "python": str(env / "bin" / "python")}


def _fill(text: str, paths: Dict[str, str]) -> str:
    for key, value in paths.items():
        text = text.replace("{%s}" % key, value)
    return text


def plan_groups(fam, prefix: Path, ref: str, uv: str, git: str) -> List[Group]:
    """The commands that build the model type's environment under ``prefix``, in order."""
    co = fam.checkout
    paths = _paths(co, prefix)
    src, env, python = paths["src"], paths["env"], paths["python"]

    clone = [] if (Path(src) / ".git").exists() else [
        [git, "clone", "--filter=blob:none", "--no-checkout", co.url, src]]
    groups = [Group("checkout", f"{co.dirname} checkout",
                    clone + [[git, "-C", src, "checkout", "--detach", ref]],
                    f"{co.url} at {ref}",
                    {"git": {"url": co.url, "commit": ref, "dir": src}})]
    if co.sync:
        envs = [f"UV_PROJECT_ENVIRONMENT={env}"] + [f"{k}={v}" for k, v in co.sync_env]
        groups.append(Group("env", f"env (Python {co.python})",
                            [["env", *envs, uv, "sync", "--frozen", "--project", src,
                              "--python", co.python]],
                            f"uv sync from {co.dirname}'s uv.lock"))
    else:
        groups.append(Group("env", f"env (Python {co.python})",
                            [[uv, "venv", "--python", co.python, env]], f"uv venv at {env}"))
    for step in co.steps:
        args = [_fill(a, paths) for a in step.args]
        if step.tool == "uv-pip":
            cmd = [uv, "pip", "install", "--python", python, *args]
        elif step.tool == "uv":
            cmd = [uv, *args]
        else:
            cmd = args
        if step.env:
            cmd = ["env", *[f"{k}={_fill(v, paths)}" for k, v in step.env], *cmd]
        groups.append(Group("step:" + step.name, step.name, [cmd]))
    extras = list(dict.fromkeys([*co.hivla_extras, *fam.extras]))
    pip_reqs = [r.install for r in fam.requires if r.pip]
    groups.append(Group("hivla", "hivla",
                        [[uv, "pip", "install", "--python", python, "pip",
                          *_hivla_spec(extras), *co.hivla_with, *pip_reqs]],
                        f"hivla[{','.join(extras)}] and pip"))
    return groups


def manual_items(fam, prefix: Path) -> List[Item]:
    """Steps the model type needs that setup prints and does not run."""
    paths = _paths(fam.checkout, prefix)
    out = []
    for text in fam.checkout.manual:
        text = _fill(text, paths)
        words = text.split()
        name = words[words.index("install") + 1] if "install" in words[:-1] else words[-1]
        if "install.sh" in text:
            name = "policy install.sh"
        out.append(Item("python", name, MISSING,
                        "not run by setup: it builds against the env's torch / CUDA or is the "
                        "policy's own", text))
    return out


# --- run --------------------------------------------------------------------------

def _run_group(g: Group) -> Tuple[Item, Optional[str]]:
    """Run ``g``'s commands; the item and, when one failed, its error."""
    for cmd in g.commands:
        res = _setup._run(cmd, timeout=_LONG)
        if res.returncode != 0:
            error = f"`{_shown(cmd)}` exited {res.returncode}: " + _setup._tail(
                res.stderr or res.stdout)
            return Item("python", g.name, FAILED, error, auto=True, data=g.data), error
    return Item("python", g.name, INSTALLED, g.note, auto=True, data=g.data), None


def install_env(ref: str, opts: InstallOptions,
                   out: Callable[[str], None] = print) -> Dict[str, Any]:
    """Plan (and in apply mode, after asking, run) ``--install-env``; the report."""
    from hivla.core.config import load_config, resolve_config
    from hivla.core.spec import ModelSpec
    from hivla.models import get_adapter

    path = resolve_config(ref)
    config = load_config(path, missing=lambda name: f"<unset:{name}>")
    spec = ModelSpec.from_config(config)
    fam = get_adapter(spec.type).setup_requirements(spec)
    mode = opts.mode
    items: List[Item] = []
    notes: List[str] = []
    commands: List[List[str]] = []
    delegated: List[Dict[str, Any]] = []
    target: Dict[str, Any] = {"target": str(ref), "kind": "config", "path": str(path),
                              "model": spec.name, "model_type": spec.type,
                              "docs": _setup._DOCS + fam.docs if fam.docs else None}

    def finish() -> Dict[str, Any]:
        ready = all(i.ready(mode) for i in items) and all(d.get("ready") for d in delegated)
        target.update(ready=ready, items=[i.to_dict() for i in items], commands=commands,
                      notes=notes)
        if delegated:
            target["delegated"] = delegated
        return {"tool": _setup.TOOL, "schema": _setup.SCHEMA, "mode": mode, "ready": ready,
                "targets": [target]}

    co = fam.checkout
    if co is None:
        items.append(Item("python", spec.type, OK,
                          "this model type needs no checkout; plain `hivla setup` covers it"))
        return finish()

    pin = opts.ref or co.ref
    prefix = (Path(os.path.expanduser(opts.prefix)) if opts.prefix
              else default_prefix(spec.type)).absolute()
    target["prefix"] = str(prefix)
    target["python"] = _paths(co, prefix)["python"]
    if opts.ref:
        notes.append(f"{co.dirname} at {opts.ref} (from --ref), not verified; the verified "
                     f"pin is {co.ref or 'none'}")
    elif co.ref:
        notes.append(f"{co.dirname} pinned at {co.ref}: {co.pin_source}")

    uv, git = _uv(), _setup._which("git")
    items.append(Item("system", "uv", OK if uv else MISSING, uv or "not found",
                      "" if uv else UV_INSTALL))
    items.append(Item("system", "git", OK if git else MISSING, git or "not found",
                      "" if git else "install git with the system's package manager"))
    if not pin:
        items.append(Item("python", co.dirname, MISSING,
                          f"no verified pin: {co.no_pin}",
                          f"pass --ref <commit> to install a commit you choose, or follow "
                          f"{target['docs']}"))
        return finish()
    refusal = check_prefix(prefix, spec.type, co.url, pin)
    items.append(Item("system", "prefix", FAILED if refusal else OK,
                      refusal or str(prefix),
                      "pass another --prefix" if refusal else ""))
    blockers = [n for n, bad in (("prefix", refusal), ("uv", not uv), ("git", not git)) if bad]
    groups = plan_groups(fam, prefix, pin, uv or "uv", git or "git")
    if blockers:
        items += [Item("python", g.name, BLOCKED, g.note, auto=True, data=g.data,
                       blocked_by=blockers) for g in groups]
        items += manual_items(fam, prefix)
        return finish()

    record = read_record(prefix) or {}
    done = set(record.get("done", []))
    todo = [g for g in groups if g.id not in done]
    commands += [c for g in todo for c in g.commands]
    if done:
        notes.append(f"reusing {prefix}: {', '.join(sorted(done))} already done")

    # The same confirmation as plain `hivla setup`: one question for every command,
    # skipped with --yes; with no terminal, only check.
    if mode == "apply" and todo and not opts.yes:
        if not _setup._isatty():
            mode = "check"
            notes.append(_setup._NO_TTY)
            out(_setup._NO_TTY)
        elif not _setup._confirm(commands):
            mode = "check"
            notes.append("not confirmed: only checking")

    if mode != "apply":
        items += [Item("python", g.name, OK if g.id in done else MISSING, g.note, auto=True,
                       data=g.data) for g in groups]
    else:
        prefix.mkdir(parents=True, exist_ok=True)
        record = {"model_type": spec.type, "url": co.url, "ref": pin, "python": co.python,
                  "done": sorted(done), "by": "hivla setup --install-env",
                  **({"commit": record["commit"]} if record.get("commit") else {})}
        _write_record(prefix, record)
        failed: Optional[str] = None
        for g in groups:
            if g.id in done:
                items.append(Item("python", g.name, OK, g.note, auto=True, data=g.data))
            elif failed:
                items.append(Item("python", g.name, BLOCKED, g.note, auto=True, data=g.data,
                                  blocked_by=[failed]))
            else:
                out(f"hivla setup: {g.name}")
                item, error = _run_group(g)
                items.append(item)
                if error:
                    failed = g.name
                    continue
                if g.id == "checkout":
                    head = _setup._run([git, "-C", _paths(co, prefix)["src"], "rev-parse",
                                        "HEAD"])
                    if head.returncode == 0:
                        record["commit"] = head.stdout.strip()
                done.add(g.id)
                record["done"] = sorted(done)
                _write_record(prefix, record)
    items += manual_items(fam, prefix)

    if "hivla" in done:
        argv, why = child_argv(target["python"], str(path), mode, opts)
        notes += why
        delegated.append(_check_in_env(argv, mode))
    else:
        notes.append("the new environment's own `hivla setup` runs once it is installed")
    return finish()


def child_argv(python: str, config: str, mode: str,
               opts: InstallOptions) -> Tuple[List[str], List[str]]:
    """The new env's ``hivla setup`` command, and notes on what it leaves out.

    Its output is captured, so it can't ask; it gets ``--yes`` only for what needs
    no further approval. The smoke run installs nothing, so it runs whenever this
    run is still in apply mode (``--yes``, confirmed, or nothing to install);
    downloads were not part of the question, so they need ``--yes``. Otherwise it
    only checks.
    """
    argv = [python, "-m", "hivla.cli", "setup", config, "--json"]
    notes: List[str] = []
    smoke = opts.smoke and mode == "apply"
    download = opts.download_weights and mode == "apply" and opts.yes
    if opts.download_weights and not download:
        notes.append("weights not downloaded: pass --yes, or run "
                     f"`{_shown([python, '-m', 'hivla.cli', 'setup', config])} "
                     "--download-weights` yourself")
    if opts.smoke and not smoke:
        notes.append(f"smoke run skipped (mode {mode}, nothing approved): run "
                     f"`{_shown([python, '-m', 'hivla.cli', 'setup', config])} --smoke`")
    if smoke or download:
        argv.append("--yes")
        argv += ["--smoke"] if smoke else []
        argv += ["--download-weights"] if download else []
    else:
        argv.append("--check")
    return argv, notes


def _check_in_env(argv: List[str], mode: str) -> Dict[str, Any]:
    """Run the new env's ``hivla setup``; its report, with ``by``."""
    res = _setup._run(argv, timeout=_LONG)
    # A model may print to stdout while it loads (XPolicyLab's do); the report is
    # the JSON object starting on its own line after that.
    text = res.stdout or ""
    start = 0 if text.startswith("{") else text.find("\n{") + 1
    child = None
    if text.startswith("{") or start:
        try:
            child = json.loads(text[start:])
        except ValueError:
            child = None
    if not isinstance(child, dict):
        return {"by": CHILD_BY, "tool": _setup.TOOL, "schema": _setup.SCHEMA, "mode": mode,
                "ready": False, "targets": [], "command": argv,
                "error": f"exited {res.returncode}: " + _setup._tail(res.stderr or res.stdout)}
    return {"by": CHILD_BY, **child, "command": argv, "ready": bool(child.get("ready"))}


def format_install(report: Dict[str, Any]) -> str:
    """The report as text: setup's lines, the commands, then the new env's report."""
    lines = [_setup.format_report({**report, "ready": report["ready"]}).rsplit("\n", 1)[0]]
    for t in report["targets"]:
        if t.get("prefix"):
            lines.append(f"prefix: {t['prefix']}")
        if t["commands"]:
            verb = "ran" if report["mode"] == "apply" else "would run"
            lines.append(f"commands ({verb}):")
            lines += ["  " + _shown(c) for c in t["commands"]]
        for d in t.get("delegated") or []:
            lines.append(f"in the new env ({_shown(d.get('command', []))}):")
            if d.get("error"):
                lines.append("  error: " + d["error"])
            for sub in d.get("targets") or []:
                for i in sub.get("items", []):
                    if i.get("status") not in _setup.READY or i["kind"] == "smoke":
                        text = i.get("error") or i.get("note") or ""
                        lines.append(f"  [{i['status']}] {i['kind']} {i['name']}  {text}".rstrip())
            lines.append("  ready" if d.get("ready") else "  NOT READY")
    lines.append("OK" if report["ready"] else "NOT READY")
    return "\n".join(lines)
