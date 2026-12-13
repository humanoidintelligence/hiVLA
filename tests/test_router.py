"""Router gateway tests: policy picks + end-to-end /act dispatch.

The policies are unit-tested directly (deterministic). The app is tested with a
fake ``httpx.AsyncClient`` installed over ``BackendPool.start``, so each backend
is a counter that echoes a fixed chunk back; this asserts distribution per
policy, auth, bad-payload rejection before forwarding, backend-failure 502, and
raw msgpack passthrough — all without real servers.
"""

from __future__ import annotations

import json
from contextlib import contextmanager

import numpy as np
import pytest

from hivla.serving.router import ConsistentHash, LeastOutstanding, RoundRobin, make_policy
from hivla.protocol import encode_array, encode_observation

pytest.importorskip("fastapi")
from starlette.testclient import TestClient  # noqa: E402


# --- policies (no app) -------------------------------------------------------

def test_round_robin_cycles():
    p = RoundRobin()
    assert [p.pick(3) for _ in range(7)] == [0, 1, 2, 0, 1, 2, 0]


def test_least_outstanding_prefers_idle():
    p = LeastOutstanding()
    inflight = [5, 0, 2]
    p.bind(inflight)
    assert p.pick(3) == 1          # fewest in-flight
    inflight[1] = 9
    assert p.pick(3) == 2          # now index 2 is lightest


def test_consistent_hash_is_stable_and_spreads():
    p = ConsistentHash()
    sig_a = (("k", (1,)),)
    assert p.pick(4, sig_a) == p.pick(4, sig_a)      # same obs -> same backend
    picks = {p.pick(8, (("k", (i,)),)) for i in range(32)}
    assert len(picks) > 1                            # distinct obs spread out


def test_make_policy_unknown():
    with pytest.raises(ValueError):
        make_policy("nope")


# --- fake backend transport --------------------------------------------------

class _FakeResp:
    def __init__(self, status, content, content_type):
        self.status_code = status
        self.content = content
        self.headers = {"content-type": content_type}

    def json(self):
        return json.loads(self.content)

    @property
    def text(self):
        # Lazy + tolerant: the router only reads .text on an error status, and
        # binary (msgpack) bodies are not valid utf-8.
        return self.content.decode(errors="replace") if isinstance(self.content, bytes) \
            else str(self.content)


class _FakeClient:
    """Stand-in for one backend's httpx.AsyncClient; records every POST.

    ``hits`` gets the backend index per POST; ``calls`` gets ``(index, path,
    session)``. ``GET /metadata`` answers ``metadata``.
    """

    def __init__(self, tag, hits, fail=False, metadata=None, calls=None):
        self._tag = tag
        self._hits = hits
        self._fail = fail
        self._metadata = metadata if metadata is not None else dict(_META)
        self._calls = calls if calls is not None else []

    async def get(self, path, headers=None):
        assert path == "/metadata"
        if self._fail:
            raise RuntimeError("backend down")
        return _FakeResp(200, json.dumps(self._metadata).encode(), "application/json")

    async def post(self, path, content=None, headers=None, params=None):
        self._hits.append(self._tag)
        self._calls.append((self._tag, path, (headers or {}).get("X-Hivla-Session")))
        if self._fail:
            raise RuntimeError("backend down")
        if path != "/act":
            return _FakeResp(200, b'{"ok": true}', "application/json")
        ctype = (headers or {}).get("Content-Type", "application/json")
        # Echo the request body straight back, like a backend would a chunk.
        return _FakeResp(200, content if content is not None else b"{}", ctype)

    async def aclose(self):
        pass


_META = {"protocol_version": 3, "model": "m", "action_horizon": 4, "stateful": False,
         "observe": "chunk"}


@contextmanager
def _app(policy="round_robin", n=3, api_key=None, fail_index=None, metadata=None,
         calls=None, startup_timeout=60.0):
    """Yield ``(client, hits)`` with fake backend clients installed.

    Patches ``BackendPool.start`` to swap in counting fakes, then enters the
    ``TestClient`` as a context manager so FastAPI startup/shutdown fire (that
    is what installs and later closes the pool's clients). ``metadata`` is one
    dict for every backend or a list with one per backend.
    """
    from hivla.serving import router

    hits = []
    original_start = router.BackendPool.start
    metas = metadata if isinstance(metadata, list) else [metadata] * n

    def fake_start(self):
        self._clients = [
            _FakeClient(i, hits, fail=(i == fail_index), metadata=metas[i], calls=calls)
            for i in range(len(self.urls))
        ]

    router.BackendPool.start = fake_start
    try:
        app = router.create_router_app(
            [f"http://b{i}" for i in range(n)], policy=policy, api_key=api_key,
            startup_timeout=startup_timeout,
        )
        with TestClient(app) as client:
            yield client, hits
    finally:
        router.BackendPool.start = original_start


def _obs_json():
    return {"joint_pos": encode_array(np.zeros(7, np.float32)), "instruction": "go"}


def test_app_version_is_package_version():
    import hivla

    with _app(n=1) as (client, _):
        assert client.app.version == hivla.__version__


def test_health_reports_pool():
    with _app(policy="least_outstanding", n=2) as (client, _):
        body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["policy"] == "least_outstanding"
    assert len(body["backends"]) == 2


def test_round_robin_distributes_evenly():
    with _app(policy="round_robin", n=3) as (client, hits):
        for _ in range(9):
            assert client.post("/act", json=_obs_json()).status_code == 200
    assert sorted(hits) == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_consistent_hash_pins_same_observation():
    with _app(policy="consistent_hash", n=4) as (client, hits):
        for _ in range(6):
            client.post("/act", json=_obs_json())
    assert len(set(hits)) == 1          # identical obs -> one backend every time


def test_consistent_hash_matches_engine_signature():
    # The backend the router picks must match hashing the engine's own signature.
    from hivla.serving.engine import _observation_signature
    from hivla.serving.router import ConsistentHash
    from hivla.protocol import decode_observation

    with _app(policy="consistent_hash", n=4) as (client, hits):
        client.post("/act", json=_obs_json())
    sig = _observation_signature(decode_observation(_obs_json()))
    assert hits[0] == ConsistentHash().pick(4, sig)


def test_bad_payload_rejected_before_forwarding():
    with _app(policy="consistent_hash", n=3) as (client, hits):
        bad = {"joint_pos": {"__ndarray__": "", "dtype": "object", "shape": [0]}}
        assert client.post("/act", json=bad).status_code == 400
    assert hits == []                   # never reached a backend


def test_backend_failure_returns_502():
    # A backend that dies after startup: its share of /act gets 502, no failover.
    original = _FakeClient.post

    async def flaky(self, path, **kw):
        if self._tag == 1:
            raise RuntimeError("backend down")
        return await original(self, path, **kw)

    with _app(policy="round_robin", n=2) as (client, _):
        _FakeClient.post = flaky
        try:
            statuses = [client.post("/act", json=_obs_json()).status_code for _ in range(2)]
        finally:
            _FakeClient.post = original
    assert sorted(statuses) == [200, 502]


def test_auth_enforced():
    with _app(policy="round_robin", n=1, api_key="secret") as (client, _):
        assert client.post("/act", json=_obs_json()).status_code == 401
        ok = client.post("/act", json=_obs_json(),
                         headers={"Authorization": "Api-Key secret"})
        assert ok.status_code == 200


def test_msgpack_passthrough_unchanged():
    from hivla.protocol import MSGPACK_MEDIA_TYPE, pack

    pytest.importorskip("msgpack")
    with _app(policy="round_robin", n=1) as (client, hits):
        body = pack(encode_observation({"joint_pos": np.zeros(7, np.float32)}, binary=True))
        resp = client.post("/act", content=body, headers={"Content-Type": MSGPACK_MEDIA_TYPE})
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith(MSGPACK_MEDIA_TYPE)
        assert resp.content == body     # relayed byte-for-byte, no re-encode
    assert hits == [0]


# --- startup metadata check -------------------------------------------------

def test_metadata_is_served_from_the_pool():
    with _app(n=2) as (client, _):
        assert client.get("/metadata").json() == _META
        assert client.get("/health").json()["stateful"] is False


def test_backends_with_different_metadata_refuse_to_start():
    other = dict(_META, model="other", action_horizon=8)
    with pytest.raises(RuntimeError, match=r"different /metadata.*action_horizon.*model"):
        with _app(n=2, metadata=[dict(_META), other]):
            pass


def test_backend_that_never_answers_refuses_to_start():
    with pytest.raises(RuntimeError, match=r"no /metadata from http://b1"):
        with _app(n=2, fail_index=1, startup_timeout=0.1):
            pass


def test_slow_backend_is_waited_for():
    # Backend 0 refuses /metadata twice (still loading), then answers.
    tries = {"n": 0}
    original = _FakeClient.get

    async def slow(self, path, headers=None):
        if self._tag == 0 and tries["n"] < 2:
            tries["n"] += 1
            raise ConnectionError("refused")
        return await original(self, path, headers)

    _FakeClient.get = slow
    try:
        with _app(n=2, startup_timeout=10) as (client, _):
            assert client.get("/metadata").status_code == 200
    finally:
        _FakeClient.get = original
    assert tries["n"] == 2


# --- sessions ----------------------------------------------------------------

_STATEFUL = dict(_META, stateful=True, observe="every_step")


def _episode(client, session):
    h = {"X-Hivla-Session": session}
    assert client.post("/reset", headers=h).status_code == 200
    assert client.post("/observe", json=_obs_json(), headers=h).status_code == 200
    assert client.post("/act", json=_obs_json(), headers=h).status_code == 200


@pytest.mark.parametrize("policy", ["round_robin", "least_outstanding", "consistent_hash"])
def test_stateful_sessions_get_distinct_backends(policy):
    import uuid

    calls = []
    with _app(policy=policy, n=4, metadata=_STATEFUL, calls=calls) as (client, _):
        for _ in range(4):
            _episode(client, uuid.uuid4().hex)
    by_session = {}
    for backend, path, session in calls:
        by_session.setdefault(session, set()).add(backend)
    assert all(len(b) == 1 for b in by_session.values())       # never split
    assert sorted(next(iter(b)) for b in by_session.values()) == [0, 1, 2, 3]
    assert {p for _, p, _ in calls} == {"/reset", "/observe", "/act"}


# --- SessionTable ------------------------------------------------------------

class _Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        self.t += 1.0
        return self.t


@pytest.mark.parametrize("n", [1, 2, 4, 8, 16])
def test_session_table_gives_n_sessions_n_backends(n):
    import uuid

    from hivla.serving.router import SessionTable

    for _ in range(20):  # random ids every round; the hash would collide often
        table = SessionTable(n, clock=_Clock())
        ids = [uuid.uuid4().hex for _ in range(n)]
        assert sorted(table.assign(s) for s in ids) == list(range(n))
        assert [table.lookup(s) for s in ids] == [table.assign(s) for s in ids]


def test_session_table_evicts_the_least_recently_active_owner():
    from hivla.serving.router import SessionTable, session_backend

    table = SessionTable(3, clock=_Clock())
    a, b, c = table.assign("a"), table.assign("b"), table.assign("c")
    table.lookup("a")                       # a and c active after b
    table.lookup("c")
    assert table.assign("d") == b           # b was idle longest
    assert table.owners()[b] == "d"
    assert table.lookup("b") == session_backend("b", 3)   # evicted: hash fallback
    assert (table.lookup("a"), table.lookup("c"), table.lookup("d")) == (a, c, b)
    assert len(table._backend) == 3          # bounded by n


def test_session_table_known_session_keeps_its_backend():
    from hivla.serving.router import SessionTable

    table = SessionTable(2, clock=_Clock())
    first = table.assign("x")
    table.assign("y")
    for _ in range(3):
        assert table.assign("x") == first   # re-reset: same backend, nobody evicted
    assert table.owners() == (["x", "y"] if first == 0 else ["y", "x"])


def test_session_table_unknown_session_falls_back_to_the_hash():
    from hivla.serving.router import SessionTable, session_backend

    table = SessionTable(5)
    assert [table.lookup(f"s{i}") for i in range(10)] == \
        [session_backend(f"s{i}", 5) for i in range(10)]
    assert table.owners() == [SessionTable.FREE] * 5   # lookup never assigns
    assert table.lookup(None) == 0


def test_session_table_anonymous_session_is_backend_0():
    from hivla.serving.router import SessionTable

    table = SessionTable(3, clock=_Clock())
    assert table.assign(None) == 0
    assert table.assign("x") == 1           # backend 0 is owned by the anonymous session
    assert table.lookup(None) == 0


def test_stateful_unknown_session_routes_by_hash():
    # E.g. after a router restart: no /reset seen, so /act goes to the hash backend.
    from hivla.serving.router import session_backend

    calls = []
    with _app(n=4, metadata=_STATEFUL, calls=calls) as (client, _):
        for i in range(8):
            client.post("/act", json=_obs_json(), headers={"X-Hivla-Session": f"s{i}"})
    assert [b for b, _, _ in calls] == [session_backend(f"s{i}", 4) for i in range(8)]


def test_stateful_without_session_header_uses_first_backend():
    calls = []
    with _app(policy="round_robin", n=3, metadata=_STATEFUL, calls=calls) as (client, _):
        client.post("/reset")
        for _ in range(4):
            client.post("/act", json=_obs_json())
    assert {b for b, _, _ in calls} == {0}


def test_stateless_act_with_session_still_follows_policy():
    # A stateless model has no episode state, so /act keeps spreading;
    # /reset and /observe are still pinned by session.
    calls = []
    with _app(policy="round_robin", n=3, calls=calls) as (client, _):
        h = {"X-Hivla-Session": "one"}
        client.post("/reset", headers=h)
        for _ in range(3):
            client.post("/act", json=_obs_json(), headers=h)
    act_backends = sorted(b for b, p, _ in calls if p == "/act")
    assert act_backends == [0, 1, 2]
    assert all(s == "one" for _, _, s in calls)                 # header passed upstream


def test_session_routes_need_the_api_key():
    with _app(n=2, api_key="secret", metadata=_STATEFUL) as (client, hits):
        assert client.post("/reset").status_code == 401
        assert client.post("/observe", json=_obs_json()).status_code == 401
        assert client.get("/metadata").status_code == 200       # open, as on a server
        ok = client.post("/reset", headers={"Authorization": "Api-Key secret"})
        assert ok.status_code == 200
    assert hits == [0]


def test_backend_session_error_is_passed_through():
    original = _FakeClient.post

    async def conflict(self, path, **kw):
        return _FakeResp(409, b'{"detail": "another session holds it"}', "application/json")

    with _app(n=2, metadata=_STATEFUL) as (client, _):
        _FakeClient.post = conflict
        try:
            resp = client.post("/act", json=_obs_json(), headers={"X-Hivla-Session": "x"})
        finally:
            _FakeClient.post = original
    assert resp.status_code == 409
