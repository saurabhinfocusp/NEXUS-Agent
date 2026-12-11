"""Unit tests for the bus's validate-before-publish behavior.

Uses a stub in place of the real redis.Redis client so this stays a fast,
Docker-free test -- the integration-level "does it actually talk to Redis"
check belongs with test_graph_postgres.py-style infra tests, not here.
"""

import uuid

import pytest

from nexus_agent.bus.client import EnvelopeRejected, MessageBus
from nexus_agent.shared.schemas import AgentName, MessageEnvelope


class _StubRedis:
    def __init__(self):
        self.added: list[tuple[str, dict]] = []

    def xadd(self, stream, fields, **kwargs):
        self.added.append((stream, fields))
        return f"stub-id-{len(self.added)}"


def _valid_envelope() -> MessageEnvelope:
    return MessageEnvelope(
        run_id=uuid.uuid4(),
        task_id=uuid.uuid4(),
        from_agent=AgentName.COORDINATOR,
        to_agent=AgentName.VISION,
        payload={},
        confidence=0.75,
        trace_id=uuid.uuid4(),
    )


def test_valid_envelope_is_published():
    stub = _StubRedis()
    bus = MessageBus(client=stub)

    message_id = bus.publish("nexus.events", _valid_envelope())

    assert message_id == "stub-id-1"
    assert len(stub.added) == 1


def test_invalid_message_is_rejected_not_forwarded():
    stub = _StubRedis()
    bus = MessageBus(client=stub)

    with pytest.raises(EnvelopeRejected):
        bus.publish("nexus.events", {"confidence": 1.5})  # missing required fields, bad confidence

    assert stub.added == []


def test_graph_mirrors_real_path_messages_onto_the_bus_when_enabled(monkeypatch):
    from nexus_agent.graph import build
    from nexus_agent.shared.config import settings

    stub = _StubRedis()
    monkeypatch.setattr(settings, "bus_publish_enabled", True)
    monkeypatch.setattr(build, "_bus", MessageBus(client=stub, signing_secret="k"))
    envelope = _valid_envelope()
    node = build._with_message_logging(lambda state: {"history": [envelope]})

    monkeypatch.setattr("psycopg.connect", lambda *a, **k: (_ for _ in ()).throw(OSError("no db")))
    node({"run_id": envelope.run_id, "expression_uri": "s3://b/e.h5ad"})

    (stream, fields), = stub.added
    assert stream == settings.bus_stream and "sig" in fields


def test_stub_path_never_publishes(monkeypatch):
    from nexus_agent.graph import build
    from nexus_agent.shared.config import settings

    stub = _StubRedis()
    monkeypatch.setattr(settings, "bus_publish_enabled", True)
    monkeypatch.setattr(build, "_bus", MessageBus(client=stub))
    envelope = _valid_envelope()
    build._with_message_logging(lambda state: {"history": [envelope]})({"run_id": envelope.run_id})
    assert stub.added == []
