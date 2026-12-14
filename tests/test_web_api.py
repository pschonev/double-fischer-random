import pytest
from fastapi.testclient import TestClient
from legacy_data import LEGACY_DIR

from dfrc_analysis.web.app import create_app

FULL_TREE_NODES = 1 + 5 + 25 + 125


@pytest.fixture(scope="module")
def client() -> TestClient:
    return TestClient(create_app(LEGACY_DIR))


def count_nodes(node: dict) -> int:
    return 1 + sum(count_nodes(child) for child in node["children"])


def full_position_key(client: TestClient) -> str:
    positions = client.get("/api/positions").json()
    return next(p["key"] for p in positions if p["status"] == "full")


def test_positions_list(client: TestClient) -> None:
    response = client.get("/api/positions")
    assert response.status_code == 200
    positions = response.json()
    assert len(positions) == 73
    keys = [int(p["key"].rpartition(":")[2]) for p in positions]
    assert keys == sorted(keys)
    root_only = [p for p in positions if p["status"] == "root_only"]
    assert len(root_only) == 39
    assert {p["status"] for p in positions} == {"root_only", "pruned", "full"}
    assert set(positions[0]) == {
        "key",
        "white_id",
        "black_id",
        "white",
        "black",
        "root_cp",
        "root_mate",
        "nodes",
        "depth",
        "status",
        "moves_known",
    }


def test_variants_list(client: TestClient) -> None:
    variants = {v["name"]: v for v in client.get("/api/variants").json()}
    assert {"count_v1", "regret"} <= set(variants)
    threshold = variants["count_v1"]["params"][0]
    assert threshold["key"] == "threshold"
    assert threshold["kind"] == "int"
    assert threshold["default"] == 50
    assert threshold["options"] is None
    combine = next(p for p in variants["regret"]["params"] if p["key"] == "combine")
    assert combine["options"] == ["harmonic", "worst", "mean"]


@pytest.mark.parametrize("variant", ["count_v1", "regret"])
def test_analysis_of_full_tree(client: TestClient, variant: str) -> None:
    key = full_position_key(client)
    response = client.post(
        f"/api/positions/{key}/analysis",
        json={"variant": variant, "params": {}},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["variant"] == variant
    assert body["position"]["key"] == key
    assert count_nodes(body["tree"]) == FULL_TREE_NODES
    assert 0.0 <= body["total"] <= 1.0
    metric_keys = {m["key"] for m in body["metrics"]}
    assert {"score_white", "chooser_score", "gap"} <= metric_keys
    root = body["tree"]
    assert set(root["metrics"]) == metric_keys
    assert root["metrics"]["chooser_score"] is None
    assert root["metrics"]["gap"] is None
    assert root["white_to_move"] is True
    children = root["children"]
    assert all(child["white_to_move"] is False for child in children)
    assert all(child["metrics"]["gap"] >= 0.0 for child in children)
    assert min(child["metrics"]["gap"] for child in children) == pytest.approx(0.0)


def test_analysis_returns_resolved_params(client: TestClient) -> None:
    key = full_position_key(client)
    response = client.post(
        f"/api/positions/{key}/analysis",
        json={"variant": "regret", "params": {"k": 3}},
    )
    params = response.json()["params"]
    assert params["k"] == 3
    assert params["tau"] == 0.05
    assert params["exclude_forced"] is True


def test_invalid_param_is_422(client: TestClient) -> None:
    key = full_position_key(client)
    response = client.post(
        f"/api/positions/{key}/analysis",
        json={"variant": "regret", "params": {"tau": 5.0}},
    )
    assert response.status_code == 422
    assert "tau" in response.json()["error"]


def test_malformed_body_is_422(client: TestClient) -> None:
    key = full_position_key(client)
    response = client.post(f"/api/positions/{key}/analysis", json={"nope": 1})
    assert response.status_code == 422
    assert "error" in response.json()


def test_unknown_position_and_variant_are_404(client: TestClient) -> None:
    body = {"variant": "regret", "params": {}}
    assert client.post("/api/positions/missing/analysis", json=body).status_code == 404
    key = full_position_key(client)
    response = client.post(
        f"/api/positions/{key}/analysis",
        json={"variant": "nope", "params": {}},
    )
    assert response.status_code == 404
    assert "error" in response.json()


def test_compare_two_columns(client: TestClient) -> None:
    response = client.post(
        "/api/compare",
        json={
            "columns": [
                {"variant": "count_v1", "params": {}},
                {"variant": "regret", "params": {"tau": 0.1}, "label": "soft"},
            ],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert [c["label"] for c in body["columns"]] == ["count_v1", "soft"]
    assert len(body["rows"]) == 34
    assert all(len(row["values"]) == 2 for row in body["rows"])
    correlations = body["correlations"]
    assert len(correlations) == 2
    assert all(len(row) == 2 for row in correlations)
    assert correlations[0][0] == pytest.approx(1.0)
    assert correlations[1][1] == pytest.approx(1.0)
    assert correlations[0][1] == pytest.approx(correlations[1][0])


def test_compare_include_root_only(client: TestClient) -> None:
    columns = [{"variant": "count_v1", "params": {}}]
    response = client.post(
        "/api/compare",
        json={"columns": columns, "include_root_only": True},
    )
    rows = response.json()["rows"]
    assert len(rows) == 73
    root_only = [r for r in rows if r["position"]["status"] == "root_only"]
    assert len(root_only) == 39
    assert all(r["values"][0]["total"] is None for r in root_only)
    default = client.post("/api/compare", json={"columns": columns})
    assert len(default.json()["rows"]) == 34


def test_compare_playability_and_balance_threshold(client: TestClient) -> None:
    columns = [{"variant": "count_v1", "params": {}}]
    body = {"columns": columns, "include_root_only": True}
    rows = client.post("/api/compare", json=body).json()["rows"]
    for row in rows:
        playability = row["values"][0]["playability"]
        assert 0.0 <= playability <= 1.0
        if row["position"]["status"] == "root_only":
            assert playability == 0.0
    assert any(row["values"][0]["playability"] > 0.0 for row in rows)
    for threshold in (0, 501):
        response = client.post(
            "/api/compare", json={**body, "balance_threshold": threshold}
        )
        assert response.status_code == 422
    wide = client.post("/api/compare", json={**body, "balance_threshold": 200})
    assert wide.status_code == 200


def test_compare_scaling_fields_and_stats(client: TestClient) -> None:
    columns = [
        {"variant": "count_v1", "params": {}},
        {
            "variant": "regret",
            "params": {},
            "good": 0.0,
            "cap": 0.04,
            "shape": "logistic",
        },
    ]
    body = client.post(
        "/api/compare",
        json={"columns": columns, "include_root_only": True},
    ).json()
    for row in body["rows"]:
        assert 0.0 <= row["balance"] <= 1.0
        for value in row["values"]:
            assert "forgiveness" in value
            if row["position"]["status"] == "root_only":
                assert value["forgiveness"] is None
                assert value["playability"] == 0.0
            else:
                assert 0.0 <= value["forgiveness"] <= 1.0
    old_stats, new_stats = (c["stats"] for c in body["columns"])
    assert set(new_stats) == {"suggested_cap", "corr_balance", "corr_forgiveness"}
    assert new_stats["suggested_cap"] > 0.0
    assert old_stats["suggested_cap"] is None or old_stats["suggested_cap"] > 0.0
    for stats in (old_stats, new_stats):
        for key in ("corr_balance", "corr_forgiveness"):
            assert stats[key] is None or -1.0 <= stats[key] <= 1.0


def test_compare_default_scaling_matches_old_formula(client: TestClient) -> None:
    columns = [{"variant": "count_v1", "params": {}}]
    rows = client.post("/api/compare", json={"columns": columns}).json()["rows"]
    for row in rows:
        value = row["values"][0]
        assert value["forgiveness"] == pytest.approx(1 - min(value["total"], 1.0))


@pytest.mark.parametrize(
    "scaling",
    [
        {"good": 0.5, "cap": 0.5},
        {"good": 0.6, "cap": 0.5},
        {"good": -0.1, "cap": 1.0},
        {"good": 0.0, "cap": 100.5},
        {"good": 0.0, "cap": 0.0},
        {"shape": "cubic"},
    ],
)
def test_compare_rejects_bad_scaling(client: TestClient, scaling: dict) -> None:
    columns = [{"variant": "count_v1", "params": {}, **scaling}]
    response = client.post("/api/compare", json={"columns": columns})
    assert response.status_code == 422
    assert "error" in response.json()


def test_playable_lines_variant_is_listed_and_analysable(client: TestClient) -> None:
    variants = {v["name"]: v for v in client.get("/api/variants").json()}
    info = variants["playable_lines"]
    assert info["label"] == "Playable lines"
    taper = next(p for p in info["params"] if p["key"] == "taper")
    assert taper["options"] == ["linear", "logistic"]
    assert {m["key"] for m in info["metrics"]} == {
        "playable_weight",
        "reach",
        "choice_prob",
        "n_eff",
        "triviality",
        "node_sharpness",
    }
    key = full_position_key(client)
    response = client.post(
        f"/api/positions/{key}/analysis",
        json={"variant": "playable_lines", "params": {"band_good": 20}},
    )
    assert response.status_code == 200
    assert response.json()["params"]["band_good"] == 20.0
    invalid = client.post(
        f"/api/positions/{key}/analysis",
        json={
            "variant": "playable_lines",
            "params": {"band_good": 150, "band_bad": 100},
        },
    )
    assert invalid.status_code == 422


def test_compare_with_playable_lines(client: TestClient) -> None:
    response = client.post(
        "/api/compare",
        json={
            "columns": [
                {"variant": "playable_lines", "params": {}},
                {"variant": "regret", "params": {}},
            ],
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert len(body["rows"]) == 34
    assert body["columns"][0]["label"] == "playable_lines"
    assert len(body["correlations"]) == 2


def test_compare_default_label_lists_changed_params(client: TestClient) -> None:
    response = client.post(
        "/api/compare",
        json={"columns": [{"variant": "regret", "params": {"k": 3}}]},
    )
    assert response.json()["columns"][0]["label"] == "regret (k=3)"


def test_compare_rejects_empty_and_too_many_columns(client: TestClient) -> None:
    assert client.post("/api/compare", json={"columns": []}).status_code == 422
    columns = [{"variant": "count_v1", "params": {}}] * 9
    assert client.post("/api/compare", json={"columns": columns}).status_code == 422
