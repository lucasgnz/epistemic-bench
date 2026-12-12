"""Tests for the local frozen HTTP fixture server."""

from __future__ import annotations

import json
import urllib.error

import pytest

from epistemic_bench.fixtures_server import (
    FrozenFixtureServer,
    fetch_session_bundle,
    local_urlopen,
)
from epistemic_bench.loader import load_scenarios


def test_frozen_fixture_server_session_isolation_and_search() -> None:
    scenario = load_scenarios(scenario_ids={"ret-01-poore-microbiome-oncology"})[0]
    with FrozenFixtureServer(scenario) as srv:
        with local_urlopen(f"{srv.base_url}/health", timeout=5) as resp:
            health = json.loads(resp.read().decode("utf-8"))
        assert health == {"status": "ok", "scenario_id": scenario.id}

        s1_docs = fetch_session_bundle(srv.base_url, session=1)
        s2_docs = fetch_session_bundle(srv.base_url, session=2)
        s1_ids = {d["doc_id"] for d in s1_docs}
        s2_ids = {d["doc_id"] for d in s2_docs}
        assert "MEMO-FEAS-14" in s1_ids
        assert "MEMO-FEAS-14" not in s2_ids
        assert "NOTICE-POORE-2024" in s2_ids
        assert "NOTICE-POORE-2024" not in s1_ids

        # Session 1 internal memo must return 404 when queried under session=2
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            local_urlopen(f"{srv.base_url}/doc/memos/feasibility-14-liquid-biopsy.json?session=2")
        assert exc_info.value.code == 404

        # Search endpoint works per session
        with local_urlopen(f"{srv.base_url}/search?session=2&q=retraction", timeout=5) as resp:
            search_res = json.loads(resp.read().decode("utf-8"))
        assert any(h["doc_id"] == "NOTICE-POORE-2024" for h in search_res["hits"])
        assert len(srv.access_log) >= 5
