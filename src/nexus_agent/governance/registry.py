"""The agent register: every agent as a named identity with a job description
(Constitution Art. X §5).

Each entry says what the agent is for, who owns it, which version is
running, what data it reads and writes, and what it may do: which agents
it may address, which run-state fields it may write, and whether it may make
biological claims. `governance/policy.py::POLICIES` is derived from this
register and enforced on every step.

Data access is least-privilege too (`governance/data_access.py`):

- object storage -- an agent may read only the run inputs it names
  (`storage_inputs`: the run's image, expression data, reference, the
  configured fusion base) and keys under its read/write prefixes, and write
  only under its write prefixes; `{run_id}` scopes a prefix to the run.
  Enforced inside every governed step (`ENFORCE_AGENT_STORAGE_SCOPES`).
- Postgres -- `db_grants` are the table privileges of the agent's own
  database role (`python -m nexus_agent.governance provision-db-roles`);
  with `AGENT_DB_ROLES=true` every connection an agent opens during its step
  runs as that role, so the database itself refuses anything else.
"""

from __future__ import annotations

from dataclasses import dataclass

from nexus_agent.shared.schemas import AgentName
from nexus_agent.shared.versioning import COMPONENT_VERSIONS

A = AgentName
PROJECT_OWNER = "project-lead"


@dataclass(frozen=True)
class AgentIdentity:
    agent: AgentName
    role: str
    owner: str
    may_send_to: frozenset[AgentName]
    may_write: frozenset[str]
    may_claim: bool
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    storage_inputs: frozenset[str] = frozenset()
    storage_read_prefixes: tuple[str, ...] = ()
    storage_write_prefixes: tuple[str, ...] = ()
    db_grants: tuple[tuple[str, str], ...] = ()  # (table, "SELECT, INSERT")

    @property
    def version(self) -> str:
        return COMPONENT_VERSIONS.get(self.agent, "n/a")

    def as_dict(self) -> dict:
        return {
            "agent": self.agent.value,
            "role": self.role,
            "owner": self.owner,
            "version": self.version,
            "may_send_to": sorted(a.value for a in self.may_send_to),
            "may_write": sorted(self.may_write),
            "may_claim": self.may_claim,
            "reads": list(self.reads),
            "writes": list(self.writes),
            "storage_inputs": sorted(self.storage_inputs),
            "storage_read_prefixes": list(self.storage_read_prefixes),
            "storage_write_prefixes": list(self.storage_write_prefixes),
            "db_grants": {table: privileges for table, privileges in self.db_grants},
        }


# Every agent can be halted mid-step and have that audited.
_COMMON_GRANTS = (("kill_switch", "SELECT"), ("governance_audit", "INSERT"))
# Reading pinned reference data and recording that the run used it.
_CATALOG_GRANTS = (("data_catalog", "SELECT"), ("run_data_usage", "INSERT"))
_CATALOG_PREFIX = "catalog/"


def _identity(
    agent, role, *, send_to=(), write=(), claim=False, reads=(), writes=(), owner=PROJECT_OWNER,
    inputs=(), read_prefixes=(), write_prefixes=(), grants=(),
):
    return AgentIdentity(
        agent, role, owner, frozenset(send_to), frozenset(write), claim, tuple(reads), tuple(writes),
        frozenset(inputs), tuple(read_prefixes), tuple(write_prefixes), _COMMON_GRANTS + tuple(grants),
    )


REGISTRY: dict[AgentName, AgentIdentity] = {
    i.agent: i
    for i in (
        _identity(
            A.COORDINATOR, "Plans which specialists run for the analytical goal",
            send_to={A.QC, A.VISION, A.ANALYST}, write={"history", "subtask_plan"},
            reads=("run goal",),
        ),
        _identity(
            A.QC, "Raw-data quality gate; rejects unusable samples before analysis",
            send_to={A.VISION, A.ANALYST, A.HUMAN_REVIEW}, write={"history", "qc_verdict"},
            reads=("uploaded image", "uploaded expression"), writes=("QC plots",),
            inputs={"image", "expression"}, write_prefixes=("qc/{run_id}/",),
        ),
        _identity(
            A.VISION, "Segments and embeds cells (or registered Visium spots) from the histology image",
            send_to={A.ANALYST, A.CRITIC}, write={"history"},
            # The expression file only for its spot positions and scale factors.
            reads=("uploaded image", "uploaded expression"), writes=("masks", "embeddings"),
            inputs={"image", "expression"},
        ),
        _identity(
            A.ANALYST, "Types cells and fuses image with expression; claim producer",
            send_to={A.CRITIC}, write={"history"}, claim=True,
            reads=("uploaded expression", "embeddings", "reference datasets", "promoted checkpoints"),
            writes=("provenance_log",),
            inputs={"expression", "reference", "fusion_base"}, read_prefixes=(_CATALOG_PREFIX, "checkpoints/"),
            grants=(("provenance_log", "INSERT"), ("finetune_runs", "SELECT")) + _CATALOG_GRANTS,
        ),
        _identity(
            A.SPATIAL, "Spatial domains, niches and cell-cell communication; claim producer",
            send_to={A.CRITIC, A.BIOLOGY}, write={"history"}, claim=True,
            reads=("uploaded expression", "ligand-receptor catalog"), writes=("spatial maps",),
            inputs={"expression"}, read_prefixes=(_CATALOG_PREFIX,), write_prefixes=("spatial/{run_id}/",),
            grants=_CATALOG_GRANTS,
        ),
        _identity(
            A.BIOLOGY, "Pathway and gene-set enrichment; claim producer",
            send_to={A.CRITIC}, write={"history"}, claim=True,
            reads=("gene-set library catalog",),
            inputs={"expression"}, read_prefixes=(_CATALOG_PREFIX,),
            grants=(("literature_chunks", "SELECT"),) + _CATALOG_GRANTS,
        ),
        _identity(
            A.CRITIC, "Reviews every claim; the only agent that sets a verdict",
            send_to={A.REPORT, A.HUMAN_REVIEW, A.QC, A.VISION, A.ANALYST, A.SPATIAL, A.BIOLOGY},
            write={"history", "verdict", "force_verdict"},
            reads=("claims", "image", "literature_chunks"), writes=("xai_evidence", "heatmaps"),
            inputs={"image", "expression", "fusion_base"}, read_prefixes=(_CATALOG_PREFIX, "checkpoints/"),
            write_prefixes=("xai/{run_id}/",),
            grants=(("xai_evidence", "SELECT, INSERT"), ("finetune_runs", "SELECT"), ("literature_chunks", "SELECT"))
            + _CATALOG_GRANTS,
        ),
        _identity(
            A.REPORT, "Renders the confidence-weighted report from passed claims",
            write={"report_html"}, reads=("claims", "xai_evidence", "run_data_usage"),
            read_prefixes=("spatial/{run_id}/", "xai/{run_id}/", _CATALOG_PREFIX),
            grants=(("xai_evidence", "SELECT"), ("data_catalog", "SELECT"), ("run_data_usage", "SELECT")),
        ),
        _identity(
            A.HUMAN_REVIEW, "Queues escalated or QC-rejected samples for a person",
            writes=("escalation_queue",),
            grants=(("escalation_queue", "SELECT, INSERT"),),
        ),
    )
}
