"""A load-balancing gateway in front of a pool of ``hivla serve`` backends.

The router speaks the same API as a single server (:mod:`hivla.serving.server`):
``/act``, ``/reset``, ``/observe``, ``/metadata``, ``/health`` and ``/ws``, so a
client (``hivla.client``, hiBench's ``examples/benchmark/hibench_policy.py``) points at the router
exactly as it would at one backend. It forwards each request to one backend,
letting a pool of servers (one per GPU, across one or many hosts) sit behind a
single endpoint.

It is deliberately thin: it holds no model and runs no inference.

* **Startup.** The router reads every backend's ``/metadata`` and refuses to
  start unless all of them answer and all of them agree (every key, since the
  metadata is static facts about the model). A backend that is still loading
  its model is asked again every half second for up to ``startup_timeout``
  seconds (default 60), so the router can be started together with its
  backends.
* **Stateless models** (``stateful: false``). ``/act`` follows the routing
  policy (below). For round-robin and least-outstanding the raw request body is
  relayed untouched (no decode). Consistent-hash unpacks the observation to
  compute its signature, so a given observation sticks to one backend and keeps
  that backend's repeat-observation cache warm.
* **Stateful models** (``stateful: true``). An episode's ``/reset``,
  ``/observe`` and ``/act`` must reach the backend that holds its state, so
  the router keeps a :class:`SessionTable` keyed by the ``X-Hivla-Session``
  header, whatever the policy. A new session's ``/reset`` gets a backend
  nobody owns, or else takes over the backend whose owner was least recently
  active; with at least as many backends as concurrent episodes, no two of
  them share a backend. Requests without the header form one anonymous
  session on the first backend, as on a single server. The table is in
  memory: after a router restart a session falls back to
  :func:`session_backend` until its next ``/reset``. A stateless model's
  ``/reset`` and ``/observe`` use :func:`session_backend` directly.
* **``/ws``.** Each connection is one session, so it is pinned to one backend
  for its lifetime: the backend with the fewest open ``/ws`` connections through
  this router. Frames are relayed both ways unchanged (text stays text, binary
  stays binary), including the connect-time metadata frame.

There is no failover. If a session's backend is down, its requests get ``502``
(a ``/ws`` connection is closed with code 1011) instead of moving to another
backend, because the episode's state is lost with it; the client restarts the
episode.

Forwarding is async (``httpx.AsyncClient``, one keep-alive client per backend)
so one slow backend does not stall the others. This is separate from the sync
:class:`~hivla.runtimes.remote.RemoteBackend`; the two never share a client.
``fastapi``/``httpx``/``websockets`` are imported lazily.

(No ``from __future__ import annotations`` here: FastAPI resolves the
``Request`` and ``WebSocket`` parameters from their live annotations, which
stringized annotations would hide.)
"""

import json
import threading
import zlib
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

from hivla import __version__
from hivla.protocol import MSGPACK_MEDIA_TYPE, SESSION_HEADER, decode_observation, unpack

# --- routing policies -------------------------------------------------------
# A policy decides which backend server in a pool answers a given request.
# Round-robin ignores load but is free; least-outstanding tracks in-flight
# requests so a slow backend stops drawing work; consistent-hash pins each
# distinct observation to one backend, so that backend's repeat-observation
# cache (:class:`~hivla.serving.engine.ObservationCache`) keeps hitting.
# ``pick`` returns an index into the backend list. Only consistent-hash needs
# the observation content (``needs_signature``); the others route on the pool
# alone, so their requests are forwarded without unpacking the body. Counters
# are guarded by a lock: the gateway updates in-flight counts around ``await``
# points and from the threadpool.

class RoutingPolicy(Protocol):
    """Pick a backend index for each request.

    Implementations are constructed once per router and called concurrently.
    """

    name: str

    def needs_signature(self) -> bool:
        """True iff :meth:`pick` uses the observation signature.

        When False the router forwards the raw request body untouched (no
        unpack), which is the fast path for round-robin and least-outstanding.
        """

    def pick(self, n: int, signature: Optional[Tuple] = None) -> int:
        """Return a backend index in ``[0, n)``.

        Args:
            n: Number of backends in the pool (always >= 1).
            signature: The observation signature (from
                :func:`hivla.serving.engine._observation_signature`) when
                :meth:`needs_signature` is True, else ``None``.
        """


class RoundRobin:
    """Hand requests to backends in turn, ignoring load."""

    name = "round_robin"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._i = -1

    def needs_signature(self) -> bool:
        return False

    def pick(self, n: int, signature: Optional[Tuple] = None) -> int:
        with self._lock:
            self._i = (self._i + 1) % n
            return self._i


class LeastOutstanding:
    """Send to the backend with the fewest in-flight requests.

    The router owns the in-flight counts (incremented before dispatch,
    decremented on completion) and passes them in via :meth:`bind`. Ties go to
    the lowest index, so an idle pool still round-trips deterministically.
    """

    name = "least_outstanding"

    def __init__(self) -> None:
        self._inflight: Optional[list] = None

    def bind(self, inflight: list) -> None:
        """Attach the router's per-backend in-flight counter list."""
        self._inflight = inflight

    def needs_signature(self) -> bool:
        return False

    def pick(self, n: int, signature: Optional[Tuple] = None) -> int:
        counts = self._inflight
        if counts is None:
            return 0
        best, best_n = 0, counts[0]
        for i in range(1, n):
            if counts[i] < best_n:
                best, best_n = i, counts[i]
        return best


class ConsistentHash:
    """Pin each distinct observation to one backend by hashing its signature.

    Uses the same content signature the server-side cache keys on, so repeated
    observations land on the same backend and hit that backend's cache. Hashing
    is stable across processes (``zlib.crc32`` over the signature's repr), so a
    restarted router routes an identical observation the same way.
    """

    name = "consistent_hash"

    def needs_signature(self) -> bool:
        return True

    def pick(self, n: int, signature: Optional[Tuple] = None) -> int:
        if signature is None:
            return 0
        return zlib.crc32(repr(signature).encode()) % n


def make_policy(name: str) -> RoutingPolicy:
    """Construct a routing policy by name.

    Args:
        name: ``round_robin`` | ``least_outstanding`` | ``consistent_hash``.
    """
    policies = {
        "round_robin": RoundRobin,
        "least_outstanding": LeastOutstanding,
        "consistent_hash": ConsistentHash,
    }
    try:
        return policies[name]()
    except KeyError:
        raise ValueError(
            f"unknown routing policy {name!r}; choose from {sorted(policies)}"
        ) from None


# --- gateway ----------------------------------------------------------------


def _signature_from_body(body: bytes, binary: bool):
    """Compute the observation signature for consistent-hash routing.

    Unpacks just enough to key on content, reusing the server-side cache's
    signature so the router and the chosen backend agree on identity.
    """
    from hivla.serving.engine import _observation_signature

    payload = unpack(body) if binary else json.loads(body)
    if not isinstance(payload, dict):
        raise ValueError("observation payload must be a mapping")
    return _observation_signature(decode_observation(payload))




def session_backend(session: str, n: int) -> int:
    """The fallback backend index for a session the router has no record of.

    ``crc32(session) % n``: deterministic across processes and router restarts.
    The router uses it for a stateless model's ``/reset`` and ``/observe``, and
    for a stateful model's ``/observe`` and ``/act`` from a session that is not
    in its :class:`SessionTable`.
    """
    return zlib.crc32(session.encode()) % n


class SessionTable:
    """Which backend each session of a stateful model is on (in memory).

    ``assign`` (on ``/reset``) gives a session the router has not seen a
    backend that has no owner; when every backend has one, it takes the backend
    whose owner was least recently active, as a new ``reset`` takes the model
    over on a single server. The old owner's entry is dropped, so the table
    holds at most one session per backend; the dropped session's later requests
    fall back to :func:`session_backend`, whose backend does not hold it and
    answers ``409``. A known session keeps its backend. ``None`` is the
    anonymous session (requests without ``X-Hivla-Session``), always backend 0.

    So with at least as many backends as concurrent episodes, no two of them
    share a backend. The table is lost when the router restarts; sessions then
    fall back to the hash until their next ``reset``.
    """

    #: Owner of a backend nobody has reset through this router.
    FREE: Any = object()

    def __init__(self, n: int, clock: Any = None) -> None:
        import time

        self._n = n
        self._clock = clock or time.monotonic
        # A plain lock: every method is a few dict/list operations with no await,
        # so it never blocks the event loop for long, and it is also safe if the
        # table is used from threads.
        self._lock = threading.Lock()
        self._backend: Dict[Optional[str], int] = {}  # session -> backend
        self._owner: List[Any] = [self.FREE] * n      # backend -> session (or FREE)
        self._active: List[float] = [0.0] * n         # backend -> owner's last activity

    def assign(self, session: Optional[str]) -> int:
        """Backend for a ``/reset`` from ``session``; records it as that backend's owner."""
        with self._lock:
            if session is None:
                index = 0
            elif session in self._backend:
                index = self._backend[session]
            else:
                free = [i for i in range(self._n) if self._owner[i] is self.FREE]
                index = free[0] if free else min(range(self._n), key=self._active.__getitem__)
            old = self._owner[index]
            if old is not self.FREE and old != session:
                del self._backend[old]  # evicted: its requests now fall back to the hash
            self._owner[index] = session
            self._backend[session] = index
            self._active[index] = self._clock()
            return index

    def lookup(self, session: Optional[str]) -> int:
        """Backend for ``/observe`` or ``/act``: the session's own, else the hash fallback."""
        with self._lock:
            index = self._backend.get(session)
            if index is not None:
                self._active[index] = self._clock()
                return index
        return 0 if session is None else session_backend(session, self._n)

    def owners(self) -> List[Any]:
        """The session owning each backend; :attr:`FREE` where there is none."""
        with self._lock:
            return list(self._owner)


def check_metadata(urls: Sequence[str], metadata: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Return the pool's metadata; raise :class:`RuntimeError` if two backends differ.

    Every top-level key is compared. ``/metadata`` holds only static facts about
    the model and its config (name, model type, horizon, action dim, cameras, state
    layout, gripper, statefulness, type-specific extras), nothing per process, so two
    backends that differ in any key are not interchangeable: a client would read
    one handshake and get chunks from another model.
    """
    first = metadata[0]
    for url, other in zip(urls[1:], metadata[1:]):
        diff = sorted(k for k in set(first) | set(other) if first.get(k) != other.get(k))
        if diff:
            detail = "; ".join(f"{k}: {first.get(k)!r} vs {other.get(k)!r}" for k in diff)
            raise RuntimeError(
                f"hivla route: {urls[0]} and {url} serve different /metadata ({detail}). "
                "Every backend behind one router must serve the same model and config.")
    return dict(first)


class BackendPool:
    """Keep-alive async HTTP clients for a fixed list of backend servers.

    One :class:`httpx.AsyncClient` per backend (connection reuse), an in-flight
    request counter per backend (for least-outstanding routing), and the
    forward call that dispatches one request. Clients are opened in
    :meth:`start` (needs a running event loop) and closed in :meth:`aclose`.
    """

    def __init__(self, backends: Sequence[str], api_key: Optional[str] = None,
                 timeout: float = 30.0) -> None:
        if not backends:
            raise ValueError("router needs at least one backend URL")
        self.urls: List[str] = [u.rstrip("/") for u in backends]
        self.inflight: List[int] = [0] * len(self.urls)
        self.timeout = timeout
        self._api_key = api_key
        self._clients: List[Any] = []

    @property
    def auth_headers(self) -> Dict[str, str]:
        """The ``Authorization`` header the router sends upstream (empty without a key)."""
        return {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else {}

    def start(self) -> None:
        """Open one pooled async client per backend (call inside startup)."""
        import httpx

        self._clients = [
            httpx.AsyncClient(base_url=url, timeout=self.timeout, headers=self.auth_headers)
            for url in self.urls
        ]

    async def aclose(self) -> None:
        """Close every client (call inside shutdown)."""
        for client in self._clients:
            await client.aclose()
        self._clients = []

    async def forward(self, index: int, body: bytes, content_type: str, timings: str = "",
                      path: str = "/act", session: Optional[str] = None):
        """POST the raw ``body`` to ``path`` on backend ``index``; return its httpx response.

        The body is relayed byte-for-byte with its original content type, so no
        re-encode happens on the fast path. ``session`` goes upstream as the
        ``X-Hivla-Session`` header. The in-flight counter brackets the call so
        least-outstanding sees true concurrency.
        """
        client = self._clients[index]
        params = {"timings": timings} if timings else None
        headers: Dict[str, str] = {}
        if content_type:
            headers["Content-Type"] = content_type
        if session is not None:
            headers[SESSION_HEADER] = session
        self.inflight[index] += 1
        try:
            return await client.post(path, content=body, headers=headers or None, params=params)
        finally:
            self.inflight[index] -= 1

    async def get(self, index: int, path: str):
        """GET ``path`` on backend ``index``; return its httpx response."""
        return await self._clients[index].get(path)

    async def fetch_metadata(self, startup_timeout: float) -> List[Dict[str, Any]]:
        """Fetch ``/metadata`` from every backend, retrying until ``startup_timeout``.

        A backend that is still loading its model (connection refused, a non-200
        reply) is asked again every half second. Raises :class:`RuntimeError`
        naming the backends that never answered.
        """
        import asyncio
        import time

        deadline = time.monotonic() + startup_timeout
        found: List[Optional[Dict[str, Any]]] = [None] * len(self.urls)
        errors = [""] * len(self.urls)
        while True:
            for i, url in enumerate(self.urls):
                if found[i] is not None:
                    continue
                try:
                    resp = await self.get(i, "/metadata")
                    if resp.status_code == 200:
                        found[i] = resp.json()
                    else:
                        errors[i] = f"HTTP {resp.status_code}"
                except Exception as exc:  # refused, timeout, not JSON
                    errors[i] = f"{type(exc).__name__}: {exc}"
            if all(m is not None for m in found) or time.monotonic() >= deadline:
                break
            await asyncio.sleep(0.5)
        missing = [f"{url} ({errors[i]})" for i, url in enumerate(self.urls) if found[i] is None]
        if missing:
            raise RuntimeError(
                f"hivla route: no /metadata from {', '.join(missing)} within "
                f"{startup_timeout:g}s. Start every backend first, or raise "
                "router.startup_timeout.")
        return found  # type: ignore[return-value]

    def ws_url(self, index: int) -> str:
        """The ``/ws`` URL of backend ``index`` (``http`` becomes ``ws``)."""
        url = self.urls[index]
        if url.startswith("https://"):
            return "wss://" + url[len("https://"):] + "/ws"
        if url.startswith("http://"):
            return "ws://" + url[len("http://"):] + "/ws"
        return url + "/ws"


async def _connect_upstream(url: str, headers: Dict[str, str], timeout: float):
    """Open a websockets client connection to a backend's ``/ws``.

    Uses the asyncio API (websockets >= 13) and falls back to the legacy one on
    websockets 12. Compression is off and frames are unbounded, as in
    :class:`hivla.client.VlaWsClient`.
    """
    try:
        from websockets.asyncio.client import connect
        header_kw = "additional_headers"
    except ImportError:
        try:
            from websockets.legacy.client import connect
        except ImportError as exc:  # pragma: no cover - import guard
            raise ImportError(
                "routing /ws needs websockets; install the 'server' extra: "
                "pip install 'hivla[server,client]'.") from exc
        header_kw = "extra_headers"
    return await connect(url, compression=None, max_size=None, open_timeout=timeout,
                         **{header_kw: headers})


def create_router_app(backends: Sequence[str], policy: str = "round_robin",
                      api_key: Optional[str] = None, timeout: float = 30.0,
                      startup_timeout: float = 60.0):
    """Build the FastAPI app that routes requests across ``backends``.

    At startup the router reads every backend's ``/metadata`` (retrying while a
    backend is still loading, up to ``startup_timeout``) and refuses to start if
    one never answers or if two differ. Then:

    * on a stateful model, ``/reset`` assigns the ``X-Hivla-Session`` session a
      backend (:meth:`SessionTable.assign`), and its ``/observe`` and ``/act`` go
      there, whatever ``policy`` says (:meth:`SessionTable.lookup`);
    * on a stateless model, ``/act`` follows ``policy``, session or not, and
      ``/reset`` and ``/observe`` go to :func:`session_backend`;
    * requests without the header form one anonymous session on the first
      backend, as on one server;
    * ``/ws`` pins each connection to the backend with the fewest open ``/ws``
      connections and relays frames both ways.

    Args:
        backends: Base URLs of the backend servers (``http://host:port``).
        policy: Routing policy name (see :func:`hivla.serving.router.make_policy`).
        api_key: If set, required on the router's ``/act``, ``/reset``, ``/observe``
            and ``/ws`` (``Authorization: Api-Key <key>``) and forwarded to the
            backends.
        timeout: Per-request timeout to a backend, in seconds.
        startup_timeout: How long startup waits for every backend's ``/metadata``.
    """
    try:
        from contextlib import asynccontextmanager

        from fastapi import FastAPI, Header, HTTPException, Request, Response, WebSocket
        from fastapi.responses import JSONResponse
    except ImportError as exc:  # pragma: no cover - import guard
        raise ImportError(
            "the hiVLA router needs fastapi/uvicorn and httpx; install both extras: "
            "pip install 'hivla[server,client]'."
        ) from exc

    pool = BackendPool(backends, api_key=api_key, timeout=timeout)
    route: RoutingPolicy = make_policy(policy)
    if isinstance(route, LeastOutstanding):
        route.bind(pool.inflight)
    state: Dict[str, Any] = {"metadata": {}}
    sessions = SessionTable(len(pool.urls))
    ws_open = [0] * len(pool.urls)

    @asynccontextmanager
    async def lifespan(app):
        # Open the async clients once a loop is running, check the pool, close on shutdown.
        pool.start()
        try:
            metadata = await pool.fetch_metadata(startup_timeout)
            state["metadata"] = check_metadata(pool.urls, metadata)
        except BaseException:
            await pool.aclose()
            raise
        yield
        await pool.aclose()

    app = FastAPI(title="hiVLA router", version=__version__, lifespan=lifespan)

    def _authorized(authorization: Optional[str]) -> bool:
        return api_key is None or authorization == f"Api-Key {api_key}"

    def _check_auth(authorization: Optional[str]) -> None:
        if not _authorized(authorization):
            raise HTTPException(status_code=401, detail="invalid or missing API key")

    def _stateful() -> bool:
        return bool(state["metadata"].get("stateful"))

    def _hashed(session: Optional[str]) -> int:
        """Stateless pinning; the anonymous session (no header) is on backend 0."""
        return 0 if session is None else session_backend(session, len(pool.urls))

    def _pinned(session: Optional[str]) -> int:
        """Backend for a session's ``/observe`` or ``/act``."""
        return sessions.lookup(session) if _stateful() else _hashed(session)

    def _relay(resp) -> Any:
        if resp.status_code != 200:
            # Surface the backend's own error (e.g. 400 for a bad observation, 409 session).
            raise HTTPException(status_code=resp.status_code, detail=resp.text)
        media_type = resp.headers.get("content-type", "application/json")
        return Response(content=resp.content, media_type=media_type)

    async def _post(index: int, request: Request, path: str, session: Optional[str]):
        body = await request.body()
        content_type = request.headers.get("content-type", "")
        timings = request.query_params.get("timings", "") if path == "/act" else ""
        try:
            resp = await pool.forward(index, body, content_type, timings,
                                      path=path, session=session)
        except Exception as exc:  # httpx connect/read errors, etc.
            # No failover: a session's episode state lives on this backend.
            raise HTTPException(
                status_code=502, detail=f"backend {pool.urls[index]} failed: {exc}"
            ) from exc
        return _relay(resp)

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "backends": pool.urls, "policy": route.name,
                "stateful": _stateful()}

    @app.get("/metadata")
    async def metadata(request: Request):
        # Read-only, and every backend serves the same; not counted as activity.
        session = request.headers.get(SESSION_HEADER)
        index = _hashed(session)
        try:
            return _relay(await pool.get(index, "/metadata"))
        except HTTPException:
            raise
        except Exception:
            # Every backend served the same /metadata at startup; answer from that.
            return JSONResponse(state["metadata"])

    @app.post("/act")
    async def act(request: Request, authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        session = request.headers.get(SESSION_HEADER)
        if _stateful():
            return await _post(_pinned(session), request, "/act", session)

        signature = None
        if route.needs_signature():
            body = await request.body()
            binary = request.headers.get("content-type", "").startswith(MSGPACK_MEDIA_TYPE)
            try:
                signature = _signature_from_body(body, binary)
            except (ValueError, TypeError, KeyError) as exc:
                # Garbled payload is a client error; reject before forwarding so
                # a bad request never reaches a backend.
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return await _post(route.pick(len(pool.urls), signature), request, "/act", session)

    @app.post("/reset")
    async def reset(request: Request, authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        session = request.headers.get(SESSION_HEADER)
        index = sessions.assign(session) if _stateful() else _hashed(session)
        return await _post(index, request, "/reset", session)

    @app.post("/observe")
    async def observe(request: Request, authorization: Optional[str] = Header(default=None)):
        _check_auth(authorization)
        session = request.headers.get(SESSION_HEADER)
        return await _post(_pinned(session), request, "/observe", session)

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        import asyncio

        if not _authorized(websocket.headers.get("authorization")):
            await websocket.close(code=1008)  # policy violation; before accept -> HTTP 403
            return
        index = min(range(len(pool.urls)), key=lambda i: ws_open[i])
        ws_open[index] += 1
        try:
            await websocket.accept()
            try:
                upstream = await _connect_upstream(pool.ws_url(index), pool.auth_headers,
                                                   pool.timeout)
            except Exception:
                await websocket.close(code=1011, reason=f"backend {pool.urls[index]} unreachable")
                return
            try:
                await _pump(websocket, upstream, asyncio)
            finally:
                await upstream.close()
        finally:
            ws_open[index] -= 1

    return app


async def _pump(websocket: Any, upstream: Any, asyncio: Any) -> None:
    """Relay frames both ways until either side closes; keep text vs binary frame types."""

    async def client_to_backend() -> None:
        while True:
            frame = await websocket.receive()
            if frame["type"] == "websocket.disconnect":
                return
            if frame.get("bytes") is not None:
                await upstream.send(frame["bytes"])
            else:
                await upstream.send(frame.get("text", ""))

    async def backend_to_client() -> None:
        async for message in upstream:  # ends when the backend closes
            if isinstance(message, bytes):
                await websocket.send_bytes(message)
            else:
                await websocket.send_text(message)

    tasks = [asyncio.ensure_future(client_to_backend()), asyncio.ensure_future(backend_to_client())]
    done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in pending:
        task.cancel()
    await asyncio.gather(*pending, return_exceptions=True)
    client_left = tasks[0] in done and tasks[0].exception() is None
    if not client_left:
        # The backend closed or failed: tell the client the connection is gone.
        try:
            await websocket.close(code=1011)
        except Exception:
            pass


def run_router(backends: Sequence[str], host: str = "0.0.0.0", port: int = 8000,
               policy: str = "round_robin", api_key: Optional[str] = None,
               timeout: float = 30.0, startup_timeout: float = 60.0) -> None:
    """Build the router app and run it (blocking)."""
    try:
        import uvicorn
    except ImportError as exc:  # pragma: no cover - import guard
        raise ImportError(
            "the hiVLA router needs uvicorn; install the 'server' extra: "
            "pip install 'hivla[server]'."
        ) from exc
    from hivla.serving.server import UVICORN_WS_KWARGS

    app = create_router_app(backends, policy=policy, api_key=api_key, timeout=timeout,
                            startup_timeout=startup_timeout)
    uvicorn.run(app, host=host, port=port, **UVICORN_WS_KWARGS)
