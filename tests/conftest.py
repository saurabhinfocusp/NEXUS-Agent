"""Shared fixtures.

The fast suite must not reach the network (CI has none, and a test that
quietly downloads passes locally and fails there). The Spatial agent's
ligand-receptor step fetches CellPhoneDB pairs from OmniPath; outside
integration tests it is made to fail the way it does offline, which the
agent records and carries on from.
"""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _no_omnipath_in_fast_tests(request, monkeypatch):
    if "integration" in request.keywords:
        return

    def _offline():
        raise RuntimeError("network disabled in fast tests")

    monkeypatch.setattr("nexus_agent.analysis.communication._cellphonedb_pairs", _offline)
