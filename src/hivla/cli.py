"""Command-line entry point for hiVLA."""

from __future__ import annotations

import argparse
import json
import sys

from hivla import __version__


_CONFIG_HELP = "Serving config: path to a YAML file (see examples/ in the repository)."


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="hivla",
        description="Model deployment and inference serving for humanoid VLA models.",
    )
    parser.add_argument("--version", action="version", version=f"hivla {__version__}")

    sub = parser.add_subparsers(dest="command")

    serve = sub.add_parser("serve", help="Serve a model for inference over the network.")
    serve.add_argument("--config", required=True, help=_CONFIG_HELP)
    # None so server.host / server.port in the config apply (defaults 0.0.0.0:8000).
    serve.add_argument("--host", default=None, help="Host to bind (overrides server.host).")
    serve.add_argument("--port", type=int, default=None,
                       help="Port to bind (overrides server.port).")

    launch = sub.add_parser(
        "launch", help="Serve a model in its own env (config 'launch.env'), wait until ready.")
    launch.add_argument("--config", required=True, help=_CONFIG_HELP)
    launch.add_argument("--env", default=None,
                        help="Conda env name, env prefix or python path (overrides launch.env).")
    launch.add_argument("--host", default=None, help="Host to bind (overrides server.host).")
    launch.add_argument("--port", type=int, default=None,
                        help="Port to bind (overrides server.port).")
    launch.add_argument("--ready-timeout", type=float, default=None,
                        help="Seconds to wait for /health (overrides launch.ready_timeout).")
    launch.add_argument("--log", default=None,
                        help="Worker log file (default: a temp file, path printed).")

    inspect = sub.add_parser(
        "inspect", help="Resolve a config and print the manifest without loading weights."
    )
    inspect.add_argument("--config", required=True, help=_CONFIG_HELP)

    route = sub.add_parser(
        "route",
        help="Load-balance a pool of hivla serve backends behind one endpoint.",
        description="Put one endpoint in front of several `hivla serve` backends that serve the "
                    "same model. Stateless /act follows router.policy. On a stateful model "
                    "each X-Hivla-Session gets its own backend at /reset (the least recently "
                    "active one is taken over when all are in use) and keeps it for /observe "
                    "and /act, so with at least as many backends as parallel episodes no two "
                    "share one. Each /ws connection is pinned to one backend. At startup every backend's /metadata must answer "
                    "(within router.startup_timeout) and match.",
    )
    route.add_argument("--config", required=True, help="Router config: path to a YAML file.")
    route.add_argument("--host", default=None, help="Host to bind.")
    route.add_argument("--port", type=int, default=None, help="Port to bind.")

    setup = sub.add_parser(
        "setup",
        help="Check what a config needs to serve here, and install what pip can.",
        description="Check, for one config, the Python version, hiVLA's extras, the model type's "
                    "packages, GPU / CUDA / torch, the environment variables the config reads "
                    "and its weights. Missing pip packages are installed with this "
                    "interpreter's pip; the rest is printed with how to get it. Never runs "
                    "sudo. Asks before installing unless --yes. Exits 0 ready, 1 something "
                    "missing, 2 bad arguments or a config that does not load.",
    )
    setup.add_argument("config", help=_CONFIG_HELP)
    mode = setup.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check only; install nothing.")
    mode.add_argument("--dry-run", action="store_true",
                      help="Print what would be installed or downloaded, and do nothing.")
    setup.add_argument("--yes", "-y", action="store_true",
                       help="Install without asking (by default setup shows the commands "
                            "and asks; with no terminal it only checks).")
    setup.add_argument("--json", action="store_true", help="Print the report as JSON only.")
    setup.add_argument("--smoke", action="store_true",
                       help="Then load the model and run one inference on a synthetic "
                            "observation (a pokebot config makes one paid request).")
    setup.add_argument("--download-weights", action="store_true",
                       help="Download missing weights that come from Hugging Face.")
    setup.add_argument("--robot", default=None, metavar="HIROBOT_CONFIG",
                       help="Also run `hirobot setup HIROBOT_CONFIG` for the robot side.")
    setup.add_argument("--env", default=None,
                       help="Conda env name, env prefix or python path to set up instead of "
                            "this one (installs hivla there first if needed).")
    setup.add_argument("--install-env", action="store_true",
                       help="Build a new environment for the config's model type: clone its pinned "
                            "checkout, create a uv env with its Python under --prefix, install "
                            "the model type and hiVLA, then check the config there. Asks first "
                            "unless --yes.")
    setup.add_argument("--prefix", default=None, metavar="DIR",
                       help="Where --install-env puts the checkout and env (default "
                            "$HIVLA_HOME/envs/<type>, HIVLA_HOME=~/.cache/hivla).")
    setup.add_argument("--ref", default=None,
                       help="With --install-env: the commit or tag to check out instead of "
                            "the model type's pin (needed for model types without one).")

    mcp = sub.add_parser(
        "mcp", help="Serve a model's tools to an LLM agent over MCP (needs hivla[mcp]).")
    source = mcp.add_mutually_exclusive_group(required=True)
    source.add_argument("--config", help=_CONFIG_HELP + " Loads the model in this process.")
    source.add_argument("--endpoint", help="URL of a running `hivla serve` to use instead.")
    mcp.add_argument("--api-key", default=None, help="API key of the --endpoint server.")
    mcp.add_argument("--timeout", type=float, default=10.0,
                     help="Seconds per request to the --endpoint server.")
    mcp.add_argument("--transport", choices=("stdio", "http"), default="stdio",
                     help="stdio (default) or streamable HTTP.")
    mcp.add_argument("--host", default="127.0.0.1",
                     help="HTTP host (default local only).")
    mcp.add_argument("--port", type=int, default=8000, help="HTTP port.")
    mcp.add_argument("--path", default="/mcp", help="HTTP path.")
    mcp.add_argument("--name", default=None, help="Server name (default hivla-<model name>).")
    mcp.add_argument("--keep", type=int, default=8,
                     help="How many chunks' array resources stay readable (default 8).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "serve":
        from hivla import build_engine, load_config
        from hivla.serving.server import load_extensions, serve

        config = load_config(args.config)
        engine = build_engine(config)
        spec = config.get("server", {})
        host = args.host or spec.get("host", "0.0.0.0")
        port = args.port or spec.get("port", 8000)
        extensions = load_extensions(spec.get("extensions", []))
        serve(engine, host=host, port=port, api_key=spec.get("api_key"),
              extensions=extensions)
        return 0

    if args.command == "launch":
        from hivla.serving.launch import LaunchError, launch

        try:
            worker = launch(args.config, env=args.env, host=args.host, port=args.port,
                            ready_timeout=args.ready_timeout, log=args.log or True)
        except LaunchError as exc:
            print(f"hivla launch: {exc}", file=sys.stderr)
            return 1
        print(f"ready: {worker.url} (pid {worker.pid}, log {worker.log_path})", flush=True)
        try:
            return worker.process.wait() or 0
        except KeyboardInterrupt:
            return 0
        finally:
            worker.stop()

    if args.command == "inspect":
        from hivla import load_config
        from hivla.runtimes import infer_backend
        from hivla.models import available_models, get_adapter
        from hivla.core.spec import ModelSpec

        spec = ModelSpec.from_config(load_config(args.config))
        # Wrong and missing native_kwargs keys, found without loading the model.
        problems = get_adapter(spec.type).check_config(spec)
        if spec.type == "generic":
            backend = infer_backend(spec.checkpoint) if spec.backend == "auto" else spec.backend
        else:
            backend = f"model:{spec.type}"  # the model adapter builds its own backend
        report = {
            "metadata": spec.metadata(),
            "backend": spec.backend,
            "backend_resolved": backend,
            "model_type": spec.type,
            "transport": spec.transport,
            "available_models": available_models(),
            "problems": problems,
        }
        print(json.dumps(report, indent=2))
        for problem in problems:
            print(f"error: {problem}", file=sys.stderr)
        return 1 if problems else 0

    if args.command == "route":
        from hivla import load_config
        from hivla.serving.router import run_router

        config = load_config(args.config)
        spec = config.get("router", {})
        backends = spec.get("backends")
        if not backends:
            print("router config needs a non-empty 'router.backends' list", file=sys.stderr)
            return 1
        host = args.host or spec.get("host", "0.0.0.0")
        port = args.port or spec.get("port", 8000)
        run_router(
            backends,
            host=host,
            port=port,
            policy=spec.get("policy", "round_robin"),
            api_key=spec.get("api_key") or None,
            timeout=float(spec.get("timeout", 30.0)),
            startup_timeout=float(spec.get("startup_timeout", 60.0)),
        )
        return 0

    if args.command == "mcp":
        return _mcp(args)

    if args.command == "setup":
        return _setup(args, argv if argv is not None else sys.argv[1:])

    parser.print_help()
    return 0


def _setup(args: argparse.Namespace, argv: list) -> int:
    """`hivla setup`: 0 ready, 1 something missing or failed, 2 the config does not load."""
    from hivla.core import setup

    if args.install_env:
        return _install_env(args)
    if args.prefix or args.ref:
        print("hivla setup: --prefix and --ref go with --install-env", file=sys.stderr)
        return 2
    opts = setup.Options(check=args.check, dry_run=args.dry_run, yes=args.yes, smoke=args.smoke,
                         download_weights=args.download_weights, robot=args.robot)
    if args.env:
        return setup.in_env(args.env, _without_env(argv[argv.index("setup") + 1:]), opts)
    try:
        report = setup.run_setup(args.config, opts)
    except (FileNotFoundError, ValueError) as exc:
        if args.json:
            print(json.dumps(setup.error_report(args.config, opts.mode, str(exc))))
        else:
            print(f"hivla setup: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else setup.format_report(report))
    return 0 if report["ready"] else 1


def _install_env(args: argparse.Namespace) -> int:
    """`hivla setup --install-env`: 0 ready, 1 missing or failed, 2 bad arguments."""
    from hivla.core import env_install

    if args.env or args.robot:
        print("hivla setup: --install-env builds its own env; it does not take --env or "
              "--robot", file=sys.stderr)
        return 2
    from hivla.core import setup

    opts = env_install.InstallOptions(check=args.check, dry_run=args.dry_run, yes=args.yes,
                                         smoke=args.smoke,
                                         download_weights=args.download_weights,
                                         prefix=args.prefix, ref=args.ref)
    # Progress goes to stderr, so stdout stays the report (text or --json).
    out = lambda s: print(s, file=sys.stderr)  # noqa: E731
    try:
        report = env_install.install_env(args.config, opts, out=out)
    except (FileNotFoundError, ValueError) as exc:
        if args.json:
            print(json.dumps(setup.error_report(args.config, opts.mode, str(exc))))
        else:
            print(f"hivla setup: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2) if args.json else env_install.format_install(report))
    return 0 if report["ready"] else 1


def _without_env(argv: list) -> list:
    """``argv`` without ``--env X`` / ``--env=X``."""
    out, skip = [], False
    for arg in argv:
        if skip:
            skip = False
        elif arg == "--env":
            skip = True
        elif not arg.startswith("--env="):
            out.append(arg)
    return out


def _mcp(args: argparse.Namespace) -> int:
    """Serve one model's tools over MCP until the client goes away."""
    import importlib.util
    import logging

    if importlib.util.find_spec("mcp") is None:
        if sys.version_info < (3, 10):
            print("hivla mcp: the MCP server needs Python 3.10 or newer (the mcp package "
                  f"does not support Python {sys.version_info[0]}.{sys.version_info[1]})",
                  file=sys.stderr)
        else:
            print("hivla mcp: the MCP server needs the mcp package: pip install 'hivla[mcp]'",
                  file=sys.stderr)
        return 1
    # stdout is the MCP stream under stdio: logs go to stderr.
    logging.basicConfig(level=logging.INFO, stream=sys.stderr,
                        format="%(asctime)s %(name)s %(levelname)s %(message)s")
    from hivla.serving.mcp import serve_mcp

    try:
        serve_mcp(config=args.config, endpoint=args.endpoint, api_key=args.api_key,
                  timeout=args.timeout, transport=args.transport, host=args.host,
                  port=args.port, path=args.path, name=args.name, keep=args.keep)
    except (ValueError, FileNotFoundError, ImportError) as exc:
        print(f"hivla mcp: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
