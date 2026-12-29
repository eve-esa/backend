"""OTLP metrics: off without an endpoint, event loop lag, in-flight generations,
shutdown.

Gauges are read through the SDK in-memory reader on the same factory the
server uses; no global meter provider is registered here or in production.
"""

import asyncio
import logging
import time

import pytest
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.resources import Resource

from src import observability
from src.core.llm_health import EndpointHealth
from src.observability import metrics
from src.observability.metrics import (
    CIRCUIT_METRIC,
    COST_METRIC,
    IN_FLIGHT_METRIC,
    LOOP_LAG_METRIC,
    LoopLagMonitor,
    build_meter_provider,
)
from tests.test_llm_health import _Clock, _FakeRedis
from src.services.load_shedding import GenerationLimiter

pytestmark = pytest.mark.no_db

RESOURCE = Resource.create({"service.name": "eve-backend-test"})


def _points(reader, name):
    data = reader.get_metrics_data()
    if data is None:
        return []
    return [
        point
        for rm in data.resource_metrics
        for sm in rm.scope_metrics
        for metric in sm.metrics
        if metric.name == name
        for point in metric.data.data_points
    ]


@pytest.fixture
def clean_state(monkeypatch):
    """Telemetry state as a fresh worker sees it, restored afterwards."""
    saved = dict(observability._state)
    for key in observability._state:
        observability._state[key] = None
    observability._state["enabled"] = False
    yield
    observability._state.clear()
    observability._state.update(saved)


async def test_no_meter_provider_without_endpoint(monkeypatch, clean_state):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
    assert observability.init_telemetry() is False
    assert observability._state["meter_provider"] is None
    # The lifespan hook is a no-op: no probe task on the loop.
    assert observability.start_runtime_metrics() is False
    assert not [t for t in asyncio.all_tasks() if t.get_name() == "eve-loop-lag-probe"]


async def test_loop_lag_gauge_reports_a_blocked_loop():
    reader = InMemoryMetricReader()
    monitor = LoopLagMonitor(interval=0.05)
    provider = build_meter_provider(
        RESOURCE,
        reader=reader,
        monitor=monitor,
        limiter_getter=lambda: GenerationLimiter(1),
    )
    assert monitor.start() is True
    try:
        await asyncio.sleep(0.3)
        quiet = [p.value for p in _points(reader, LOOP_LAG_METRIC)]
        assert quiet and quiet[0] < 0.2

        async def blocker():
            time.sleep(0.3)  # the synchronous call the gauge exists to catch

        await asyncio.create_task(blocker())
        await asyncio.sleep(0.1)
        blocked = [p.value for p in _points(reader, LOOP_LAG_METRIC)]
        assert blocked and blocked[0] > 0.2
        # Max since the last observation: the next quiet interval is small again.
        await asyncio.sleep(0.2)
        after = [p.value for p in _points(reader, LOOP_LAG_METRIC)]
        assert after and after[0] < 0.2
    finally:
        monitor.stop()
        provider.shutdown()


async def test_loop_lag_counts_a_probe_still_waiting():
    monitor = LoopLagMonitor(interval=0.05)
    assert monitor.start() is True
    try:
        await asyncio.sleep(0.1)
        # Observed from inside the block, as the exporter thread would.
        time.sleep(0.3)
        assert monitor.observe() > 0.2
    finally:
        monitor.stop()


async def test_in_flight_gauge_equals_held_slots():
    reader = InMemoryMetricReader()
    limiter = GenerationLimiter(5)
    provider = build_meter_provider(
        RESOURCE,
        reader=reader,
        monitor=LoopLagMonitor(),
        limiter_getter=lambda: limiter,
    )
    try:
        slots = [await limiter.try_acquire("test") for _ in range(3)]
        points = _points(reader, IN_FLIGHT_METRIC)
        assert [p.value for p in points] == [3]
        assert dict(points[0].attributes) == {"eve.generations.limit": 5}
        slots[0].release()
        slots[0].release()  # idempotent, still one slot back
        assert [p.value for p in _points(reader, IN_FLIGHT_METRIC)] == [2]
        for slot in slots[1:]:
            slot.release()
        assert [p.value for p in _points(reader, IN_FLIGHT_METRIC)] == [0]
    finally:
        provider.shutdown()


def _circuits(reader):
    return {
        p.attributes["eve.llm.endpoint"]: p.value for p in _points(reader, CIRCUIT_METRIC)
    }


class _RateLimited(Exception):
    status_code = 429

_ENDPOINTS = ("eve_jsc", "jsc_large", "fallback")

@pytest.fixture
def circuit_reader():
    """``read(health)``: the gauge values a worker with that breaker exports."""
    providers = []

    def attach(health):
        reader = InMemoryMetricReader()
        providers.append(
            build_meter_provider(
                RESOURCE,
                reader=reader,
                circuits_getter=lambda: health.open_endpoints(_ENDPOINTS),
            )
        )
        return lambda: _circuits(reader)

    yield attach
    for provider in providers:
        provider.shutdown()

@pytest.mark.parametrize("shared", [False, True])
def test_circuit_gauge_follows_the_breaker(circuit_reader, shared):
    clock = _Clock()
    store = _FakeRedis(clock) if shared else None
    health = EndpointHealth(30, clock=clock, wall_clock=clock, redis_client=store)
    read = circuit_reader(health)
    assert read() == {}  # nothing has failed yet
    health.record_failure("eve_jsc", RuntimeError("down"))
    health.record_failure("jsc_large", _RateLimited())
    assert read() == {"eve_jsc": 1, "jsc_large": 1}
    health.record_success("eve_jsc")
    assert read() == {"eve_jsc": 0, "jsc_large": 1}
    clock.now += 86_400  # past the longest window
    assert read() == {"eve_jsc": 0, "jsc_large": 0}

def test_circuit_gauge_reads_the_fleet_and_takes_no_lease(circuit_reader):
    clock = _Clock()
    store = _FakeRedis(clock)

    def worker():
        return EndpointHealth(
            30, clock=clock, wall_clock=clock, redis_client=store, probe_s=20, refresh_s=0
        )

    first, second = worker(), worker()
    first.record_failure("eve_jsc", RuntimeError("down"))
    # Another worker, also one started after the failure, reports it.
    read_first, read_second = circuit_reader(first), circuit_reader(second)
    assert read_first() == read_second() == {"eve_jsc": 1}

    clock.now += 31  # half-open: nobody probes yet, the next turn may
    store.calls.clear()
    assert read_second() == {"eve_jsc": 0}
    assert store.calls == ["mget"]  # read only: the probe is still free
    assert not first.is_open("eve_jsc")  # takes it
    assert read_first() == read_second() == {"eve_jsc": 1}  # the others wait for it

    first.record_success("eve_jsc")
    assert read_first() == read_second() == {"eve_jsc": 0}

def test_circuit_gauge_uses_local_state_while_the_store_is_down(circuit_reader):
    clock = _Clock()
    store = _FakeRedis(clock)
    health = EndpointHealth(30, clock=clock, wall_clock=clock, redis_client=store)
    read = circuit_reader(health)
    store.down = True
    health.record_failure("eve_jsc", RuntimeError("down"))
    assert read() == {"eve_jsc": 1}
    clock.now += 31
    assert read() == {"eve_jsc": 0}

def test_the_manager_reads_every_endpoint():
    from src.core.llm_manager import LLMManager

    manager = LLMManager(health=EndpointHealth(30))
    manager._health.record_failure("fallback", RuntimeError("down"))
    verdicts = manager.skipped_endpoints()
    assert {"main", "eve_jsc", "jsc_large"} <= set(verdicts)
    assert [name for name, is_open in verdicts.items() if is_open] == ["fallback"]

def test_circuit_gauge_never_builds_a_manager(monkeypatch):
    from src.services import generate_answer

    monkeypatch.setattr(generate_answer, "_shared_llm_manager", None)
    reader = InMemoryMetricReader()
    provider = build_meter_provider(RESOURCE, reader=reader)
    try:
        assert _circuits(reader) == {}
        assert generate_answer._shared_llm_manager is None
    finally:
        provider.shutdown()


async def test_cost_counter_adds_each_priced_row(monkeypatch):
    from src.services import llm_usage

    async def insert(row, charge=False):
        return None

    monkeypatch.setattr(llm_usage, "_insert", insert)
    monkeypatch.setattr(metrics, "_cost_counter", None)
    monkeypatch.setattr(metrics, "_rate_limit_counter", None)

    def write(endpoint, purpose, cost):
        llm_usage.write_row(
            llm_usage.usage_row(
                timestamp=None, purpose=purpose, endpoint=endpoint, status="ok",
                response=None, user_id="someone", cost_nano_usd=cost,
            )
        )

    write("fallback", "agent_step", 5_000_000)  # metrics off: nothing to add to
    reader = InMemoryMetricReader()
    provider = build_meter_provider(RESOURCE, reader=reader, circuits_getter=dict)
    try:
        write("fallback", "agent_step", 1_500_000)
        write("fallback", "agent_step", 500_000)
        write("fallback", "gateway", 1_000_000)
        write("custom", "agent_step", 0)  # no price: not reported as free
        points = {tuple(sorted(p.attributes.items())): p.value for p in _points(reader, COST_METRIC)}
        assert points == {
            (("eve.llm.endpoint", "fallback"), ("purpose", "agent_step")): pytest.approx(0.002),
            (("eve.llm.endpoint", "fallback"), ("purpose", "gateway")): pytest.approx(0.001),
        }
        await llm_usage.drain()
    finally:
        provider.shutdown()


async def test_shutdown_flushes_and_never_raises(clean_state, caplog):
    reader = InMemoryMetricReader()
    provider = build_meter_provider(RESOURCE, reader=reader)
    observability._state["meter_provider"] = provider
    assert observability.start_runtime_metrics() is True
    await asyncio.sleep(0.15)
    with caplog.at_level(logging.WARNING, logger="src.observability"):
        observability.shutdown()
        observability.shutdown()  # second call: the SDK only logs
    assert "shutdown failed" not in caplog.text
    probes = [t for t in asyncio.all_tasks() if t.get_name() == "eve-loop-lag-probe"]
    await asyncio.sleep(0)
    assert all(t.done() for t in probes)
    # Telemetry off: nothing to flush, nothing raised.
    observability._state["meter_provider"] = None
    observability.shutdown()


async def test_init_builds_the_otlp_meter_provider(monkeypatch, clean_state):
    """The real path: OTLP exporter on an unroutable endpoint, init then shutdown."""
    from src.observability import metrics

    monkeypatch.setenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://127.0.0.1:1")
    monkeypatch.setenv("OTEL_EXPORTER_OTLP_TIMEOUT", "1")
    monkeypatch.delenv("OTEL_SDK_DISABLED", raising=False)
    # Only the provider wiring is under test: no global providers, no client
    # instrumentation, no root log handler left behind for other tests.
    monkeypatch.setattr("opentelemetry.trace.set_tracer_provider", lambda tp: None)
    monkeypatch.setattr(observability, "_instrument_clients", lambda tp: None)
    monkeypatch.setattr(observability, "instrument_genai", lambda tp: False)
    monkeypatch.setattr(observability, "_setup_logs", lambda resource: None)
    seen = []
    real_build = metrics.build_meter_provider

    def spy(resource, *args, **kwargs):
        seen.append(resource)
        return real_build(resource, *args, **kwargs)

    monkeypatch.setattr(metrics, "build_meter_provider", spy)
    assert observability.init_telemetry() is True
    assert observability._state["meter_provider"] is not None
    # Metrics carry the same resource as traces.
    assert seen == [observability._state["tracer_provider"].resource]
    assert observability.start_runtime_metrics() is True
    started = time.monotonic()
    observability.shutdown()
    assert time.monotonic() - started < 10
    await asyncio.sleep(0)
    assert not metrics.get_loop_lag_monitor().running
