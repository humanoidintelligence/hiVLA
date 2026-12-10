# Performance

**English** | [简体中文](./performance.zh-CN.md)

These measure two separate things: **(A)** how fast one server runs a model on
one GPU, and **(B)** how a pool of servers scales behind `hivla route`. Both use
a synthetic load generator (no simulator) against GR00T N1.6-3B (`gr1`) on one
datacenter GPU, with a 29-dim state and one 256×256 frame per request, so the
numbers show the serving stack rather than simulation time.

## A. One server

One `hivla serve`, 400 requests. Inference dominates (~211 ms per request at
baseline; decoding and encoding take under a millisecond), so what helps is a
faster forward pass and how concurrent requests reach it.

| Variant | Load | Throughput (req/s) | p50 (ms) | p99 (ms) |
| --- | --- | --- | --- | --- |
| baseline (batch 1) | sequential | 6.7 | 125 | 219 |
| `torch.compile` (DiT head) | sequential | 8.9 | 90 | 189 |
| concurrency 16, no batching | 16 in flight | 6.6 | 2404 | 2516 |
| concurrency 16, dynamic batching | 16 in flight | **44.4** | 319 | 669 |
| repeat-observation cache (80% hits) | sequential | 29.7 | **1.7** | 219 |

`torch.compile` on the DiT head gives the largest gain per request: the forward
pass drops from 211 to 62 ms. Under concurrency, dynamic batching raises
throughput from 6.7 to 44 req/s; without it, concurrent requests wait in line
for the model and only add latency. The cache answers a repeated observation in
about 1.7 ms, which helps when a control loop resends the same frame. JSON and
msgpack perform about the same here, because inference takes far longer than
the transfer.

## B. Many servers behind `hivla route`

Four `hivla serve` backends, one per GPU, behind one router, with 32 requests in
flight.

| Routing policy | Throughput (req/s) | p50 (ms) | p99 (ms) |
| --- | --- | --- | --- |
| round-robin | 26.0 | 1266 | 1894 |
| least-outstanding | 26.2 | 1234 | **1320** |
| consistent-hash | 24.9 | 1174 | 2684 |

Least-outstanding keeps the tail latency lowest because it sends requests away
from busy backends. Scaling is close to linear: one backend sustains 6.4 req/s
at this load and four sustain 26.0 req/s (**4.1×**); the router only passes
bytes through. When one backend was killed mid-run, the requests routed to it
got a `502` at once (134 of 600 over 23 s, none hung) while the other three kept
serving.
