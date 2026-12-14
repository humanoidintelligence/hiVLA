"""A stand-in for the Show-Harness vLLM server: no GPU, no model.

It answers each POST /v1/chat/completions with the next token from a fixed
script (default ``MV_FWD MV_FWD DONE``) and repeats the last one after that.
Use it with fake_done.yaml to test a client's handling of ``extra.done``:

    python examples/showharness/fake_vllm.py --port 8001 &
    hivla serve --config examples/showharness/fake_done.yaml

The third chunk then carries ``extra.done = true``. The script position lives
in this server, not in hivla: restart it before each run, or pass ``--loop`` to
start over after the last token.
"""
from __future__ import annotations

import argparse
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_handler(tokens, loop):
    state = {"i": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802 (http.server API)
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send_error(404)
                return
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            with lock:
                i = state["i"]
                token = tokens[i] if i < len(tokens) else tokens[-1]
                state["i"] = 0 if (loop and i + 1 >= len(tokens)) else i + 1
            body = json.dumps({"choices": [{"message": {"role": "assistant",
                                                        "content": token}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt, *args):
            pass

    return Handler


def serve(host="127.0.0.1", port=8001, tokens=("MV_FWD", "MV_FWD", "DONE"), loop=False):
    """Start the fake server; returns it (call ``shutdown()`` to stop)."""
    server = ThreadingHTTPServer((host, port), make_handler(list(tokens), loop))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--tokens", default="MV_FWD,MV_FWD,DONE",
                   help="comma-separated answers, in order")
    p.add_argument("--loop", action="store_true", help="start over after the last token")
    a = p.parse_args()
    tokens = [t.strip() for t in a.tokens.split(",") if t.strip()]
    server = ThreadingHTTPServer((a.host, a.port), make_handler(tokens, a.loop))
    print(f"fake vLLM on http://{a.host}:{a.port}/v1 answering {tokens}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
