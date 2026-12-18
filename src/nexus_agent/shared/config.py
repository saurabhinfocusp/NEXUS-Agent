"""Environment-based settings for local infra (Postgres, Redis, S3-compatible
object storage).

Mirrors the variables in .env.example / docker-compose.yml.
"""

from __future__ import annotations

from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "nexus_agent"
    postgres_user: str = "nexus"
    postgres_password: str = "nexus_dev_password"

    redis_host: str = "localhost"
    redis_port: int = 6379

    # S3-compatible object storage (Art. XII §8): images, masks, embeddings,
    # heatmaps. No client wrapper yet -- Phase 3+ is the first consumer, once
    # there's real per-cell data to store; this is just the connection
    # convention so later phases don't have to invent it.
    s3_endpoint_url: str = "http://localhost:9000"
    s3_access_key: str = "nexus"
    s3_secret_key: str = "nexus_dev_password"
    s3_bucket: str = "nexus-agent"

    # Chunked webapp uploads (webapp/chunked.py): where partial uploads are
    # assembled (needs room for the largest file being uploaded; a partial
    # upload survives a server restart there), how long an unfinished one
    # is kept, and the largest file accepted.
    upload_staging_dir: str | None = None  # None: <system temp>/nexus-uploads
    upload_staging_max_age_hours: float = 24.0
    max_upload_bytes: int = 100 * 1024**3

    # Torch/CellPose device for Vision's real inference path (Art. XII §2).
    # Defaults to "cpu" so a plain `environment.yml` install (CPU-only torch
    # wheels, see that file's comment) always works; set NEXUS_DEVICE=cuda
    # once a CUDA-enabled torch/torchvision is installed and a GPU is
    # present. Not validated against `torch.cuda.is_available()` here --
    # that check happens where the device is actually used, so the error if
    # it's wrong (no CUDA torch installed, or no GPU) is a real torch/
    # CellPose error at model-load time, not a silently-ignored setting.
    nexus_device: str = "cpu"

    # Morphology encoder (Art. XII §2 as amended in v1.3). "omiclip" (the
    # default) downloads a pinned 7.7 GB checkpoint on first use -- or reads
    # it from `omiclip_checkpoint_path`. "vgg16" is the low-compute fallback.
    vision_embedder: Literal["omiclip", "vgg16", "dinov2"] = "omiclip"
    omiclip_checkpoint_path: str | None = None

    # Object-store URI of a pretrained fusion base (`analyst/pretrain.py::
    # save_fusion_base` bytes). Unset (the default): Analyst uses the
    # fixed-seed untrained base. Changing this changes the coordinate space
    # of every fused embedding, so cell-type checkpoints trained under
    # another base stop being applied (see learning/celltyping.py).
    fusion_checkpoint_uri: str | None = None

    # Optional LLM layer (`nexus_agent/llm/`), off by default. Neither
    # switch lets a model create or alter a claim: intake only picks the
    # opt-in analyses for a free-text question, and the narrative is prose
    # over already-reviewed claims, verified sentence by sentence.
    llm_intake_enabled: bool = False
    llm_narrative_enabled: bool = False
    llm_model: str = "claude-opus-5-5"

    # Governance (`nexus_agent/governance/`, Art. X §4-5). NEXUS_KILL_SWITCH
    # halts every run in this process at its next agent step, no database
    # needed. GOVERNANCE_ADMIN_TOKEN enables the webapp's kill-switch
    # endpoints (disabled while unset). GOVERNANCE_ALLOWED_BUCKETS, a JSON
    # list, restricts the buckets a run's data URIs may name; empty means
    # any well-formed s3:// URI.
    nexus_kill_switch: bool = False
    # Per-agent data access (`governance/data_access.py`). Storage scopes are
    # enforced inside every agent step by default. AGENT_DB_ROLES makes each
    # agent's Postgres connections run as its own role -- provision the
    # roles first: `python -m nexus_agent.governance provision-db-roles`.
    enforce_agent_storage_scopes: bool = True
    agent_db_roles: bool = False
    agent_db_role_prefix: str = "nexus_agent_"
    governance_admin_token: SecretStr | None = None
    governance_allowed_buckets: list[str] = []

    # IAM (`nexus_agent/iam/`). "off" (local development): the API is open
    # and every request acts as an admin, with a startup warning. "token":
    # every API request needs `Authorization: Bearer <token>` of an active
    # principal (`python -m nexus_agent.iam create ...`) with the right role.
    auth_mode: Literal["off", "token", "oidc"] = "off"
    # Issued API tokens expire after this many days (`--expires-days` per token).
    api_token_default_days: int = 90
    api_token_max_days: int = 365
    # AUTH_MODE=oidc (`iam/oidc.py`): the identity provider's issuer URL and
    # this API's audience (client id); the JWKS URL is discovered unless set.
    # Roles come from OIDC_ROLES_CLAIM (dotted path), mapped through
    # OIDC_ROLE_MAP, a JSON object {"provider-group": "reviewer", ...}.
    oidc_issuer: str | None = None
    oidc_audience: str | None = None
    oidc_jwks_url: str | None = None
    oidc_roles_claim: str = "roles"
    oidc_name_claim: str = "preferred_username"
    oidc_role_map: dict[str, str] = {}
    oidc_algorithms: list[str] = ["RS256", "ES256"]
    # HMAC secret for signing Redis-bus messages per agent (bus/client.py).
    bus_signing_secret: SecretStr | None = None
    # Mirror every real-path graph message onto this Redis stream as an
    # outbound event feed (graph/build.py::_publish_to_bus). Off by default.
    bus_publish_enabled: bool = False
    bus_stream: str = "nexus.messages"
    bus_stream_maxlen: int = 100_000

    # Run execution (`nexus_agent/jobs/`). "inprocess": the webapp runs each
    # submission itself, at most `max_concurrent_runs` at a time. "queue":
    # the webapp only records the run; `python -m nexus_agent.jobs.worker`
    # processes (any number, on any machine) claim and execute them.
    run_executor: Literal["inprocess", "queue"] = "inprocess"
    max_concurrent_runs: int = 2
    # A running run whose heartbeat is older than this is presumed dead
    # (process killed/restarted): requeued up to `max_run_attempts`, else failed.
    run_heartbeat_timeout_seconds: int = 300
    max_run_attempts: int = 2

    # Unified data (`data/catalog.py`). "off": external reference data
    # (Enrichr gene-set libraries, OmniPath ligand-receptor pairs) is fetched
    # live, as before. "prefer": the latest catalog snapshot is used when
    # there is one, else a live fetch (logged). "required": only catalog
    # snapshots; a missing one is an error the agent records.
    data_catalog_mode: Literal["off", "prefer", "required"] = "off"

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


settings = Settings()
