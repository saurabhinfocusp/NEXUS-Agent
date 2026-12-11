"""Redis Streams message bus (Constitution Art. XII §4).

"A message failing schema validation is rejected at the bus, not
forwarded — this is the enforcement mechanism behind Article III, Section
3." Concretely: `publish()` validates against MessageEnvelope before
XADD; a validation failure raises and nothing reaches the stream.

Signing (Constitution Art. X §5): with `BUS_SIGNING_SECRET` set, each
message carries an HMAC-SHA256 under a key derived for its `from_agent`, and
`consume()` drops (acknowledges and logs) any message whose signature is
missing or wrong -- so a message claiming to be from Critic must have been
signed with Critic's key. Per-agent keys are derived from one secret, so
this stops forgery by anything without the secret (another service on the
Redis instance, a compromised producer of another stream); it does not
isolate agents running in one process from each other.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import uuid

import redis
from pydantic import ValidationError

from nexus_agent.shared.config import settings
from nexus_agent.shared.schemas import AgentName, MessageEnvelope

logger = logging.getLogger(__name__)

_ENVELOPE_FIELD = "envelope"
_SIGNATURE_FIELD = "sig"


def agent_key(secret: str, agent: AgentName) -> bytes:
    """The signing key for one agent, derived from the shared secret."""
    return hmac.new(secret.encode(), f"nexus-bus:{agent.value}".encode(), hashlib.sha256).digest()


def sign(secret: str, agent: AgentName, body: str) -> str:
    return hmac.new(agent_key(secret, agent), body.encode(), hashlib.sha256).hexdigest()


def _signing_secret() -> str | None:
    secret = settings.bus_signing_secret
    return secret.get_secret_value() if secret is not None else None


class EnvelopeRejected(Exception):
    """Raised when a message fails MessageEnvelope validation and is not published."""


def get_redis_client() -> redis.Redis:
    return redis.Redis(host=settings.redis_host, port=settings.redis_port, decode_responses=True)


class MessageBus:
    def __init__(self, client: redis.Redis | None = None, *, signing_secret: str | None = None) -> None:
        self._client = client or get_redis_client()
        self._secret = signing_secret if signing_secret is not None else _signing_secret()

    def publish(self, stream: str, message: MessageEnvelope | dict) -> str:
        """Validate `message` as a MessageEnvelope and XADD it to `stream`.

        Raises EnvelopeRejected (never reaches the stream) if validation fails.
        """
        try:
            envelope = (
                message if isinstance(message, MessageEnvelope) else MessageEnvelope.model_validate(message)
            )
        except ValidationError as exc:
            raise EnvelopeRejected(str(exc)) from exc

        body = envelope.model_dump_json()
        fields = {_ENVELOPE_FIELD: body}
        if self._secret:
            fields[_SIGNATURE_FIELD] = sign(self._secret, envelope.from_agent, body)
        # Approximate trim keeps the stream bounded without slowing XADD.
        return self._client.xadd(stream, fields, maxlen=settings.bus_stream_maxlen, approximate=True)

    def ensure_group(self, stream: str, group: str) -> None:
        try:
            self._client.xgroup_create(stream, group, id="0", mkstream=True)
        except redis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    def consume(
        self,
        stream: str,
        group: str,
        consumer: str,
        count: int = 10,
        block_ms: int = 1000,
    ) -> list[tuple[str, MessageEnvelope]]:
        """Read up to `count` pending messages for `consumer` in `group`."""
        self.ensure_group(stream, group)
        response = self._client.xreadgroup(group, consumer, {stream: ">"}, count=count, block=block_ms)
        results: list[tuple[str, MessageEnvelope]] = []
        for _stream_name, entries in response or []:
            for message_id, fields in entries:
                envelope = self._verified(fields)
                if envelope is None:
                    logger.warning("dropping unsigned or forged message %s on %s", message_id, stream)
                    self.ack(stream, group, message_id)
                    continue
                results.append((message_id, envelope))
        return results

    def _verified(self, fields: dict) -> MessageEnvelope | None:
        body = fields.get(_ENVELOPE_FIELD)
        try:
            envelope = MessageEnvelope.model_validate_json(body)
        except (ValidationError, TypeError, ValueError):
            return None
        if not self._secret:
            return envelope
        expected = sign(self._secret, envelope.from_agent, body)
        return envelope if hmac.compare_digest(expected, fields.get(_SIGNATURE_FIELD) or "") else None

    def ack(self, stream: str, group: str, message_id: str) -> None:
        self._client.xack(stream, group, message_id)


def new_trace_id() -> uuid.UUID:
    return uuid.uuid4()
