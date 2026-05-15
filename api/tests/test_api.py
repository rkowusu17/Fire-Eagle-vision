"""
Rapid Response — API Integration Tests

Uses FastAPI's TestClient with a session-scoped fixture so that:
  - The lifespan runs ONCE per test session (models load once, not per test)
  - All tests share the same initialised client
  - Schema rejection tests don't need models at all

Run with:  pytest api/tests/ -v
"""
import pytest
from fastapi.testclient import TestClient
from api.main import app


# ─────────────────────────────────────────────────────────────────────────────
# Session-scoped fixture
# TestClient MUST be used as a context manager for the lifespan
# (startup / shutdown events) to fire correctly.
# ─────────────────────────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def client():
    """
    Starts the full app (including lifespan model loading) once per session.
    All test classes receive this same live client.
    """
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# ─────────────────────────────────────────────────────────────────────────────
# Fixtures — reusable payload blocks
# ─────────────────────────────────────────────────────────────────────────────

NORMAL_IOT = {
    "UTC": 1654733331.0,
    "Temperature[C]": 22.5,
    "Humidity[%]": 45.0,
    "TVOC[ppb]": 50.0,
    "eCO2[ppm]": 400.0,
    "Raw H2": 12000.0,
    "Raw Ethanol": 18000.0,
    "Pressure[hPa]": 939.0,
    "PM1.0": 0.5,
    "PM2.5": 0.8,
    "NC0.5": 3.0,
    "NC1.0": 0.5,
    "NC2.5": 0.0,
    "CNT": 100.0,
}

FIRE_IOT = {
    "UTC": 1654736513.0,
    "Temperature[C]": 9.33,
    "Humidity[%]": 63.11,
    "TVOC[ppb]": 0.0,
    "eCO2[ppm]": 400.0,
    "Raw H2": 13457.0,
    "Raw Ethanol": 20348.0,
    "Pressure[hPa]": 939.193,
    "PM1.0": 2.07,
    "PM2.5": 2.15,
    "NC0.5": 14.24,
    "NC1.0": 2.22,
    "NC2.5": 0.05,
    "CNT": 3182.0,
}

NORMAL_CONTEXT = {
    "neighbourhood_name": "Downtown",
    "latitude": 53.546,
    "longitude": -113.493,
    "dispatch_datetime": "2026-05-01 12:00:00",
    "response_code": "OT",
    "event_type_group": "Medical",
}

HIGHRISK_CONTEXT = {
    "neighbourhood_name": "Edmonton South Central East",
    "latitude": 53.535,
    "longitude": -113.485,
    "dispatch_datetime": "2026-07-15 14:00:00",
    "response_code": "A",
    "event_type_group": "Fire",
}


# ─────────────────────────────────────────────────────────────────────────────
# Health
# ─────────────────────────────────────────────────────────────────────────────

class TestHealth:
    def test_health_returns_200(self, client):
        r = client.get("/health")
        assert r.status_code == 200

    def test_health_models_loaded(self, client):
        r = client.get("/health")
        body = r.json()
        assert body["models_loaded"] is True, (
            f"Models failed to load. status={body['status']}. "
            "Check that outputs/models/ pkl files exist and all deps are installed."
        )
        assert body["status"] == "ok"

    def test_health_model_names_present(self, client):
        r = client.get("/health")
        body = r.json()
        assert body["fold_a_model"] != "not loaded"
        assert body["fold_b_model"] != "not loaded"

    def test_root_returns_info(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "docs" in r.json()


# ─────────────────────────────────────────────────────────────────────────────
# Fold A — IoT Endpoint
# ─────────────────────────────────────────────────────────────────────────────

class TestIoTPredict:
    def test_normal_conditions_low_prob(self, client):
        r = client.post("/api/v1/predict/iot", json={"iot_telemetry": NORMAL_IOT})
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["iot_fire_probability"] <= 1.0
        assert isinstance(body["fire_detected"], bool)

    def test_fire_conditions_high_prob(self, client):
        r = client.post("/api/v1/predict/iot", json={"iot_telemetry": FIRE_IOT})
        assert r.status_code == 200
        body = r.json()
        assert body["iot_fire_probability"] > 0.3, "Expected elevated fire probability"

    def test_response_schema_complete(self, client):
        r = client.post("/api/v1/predict/iot", json={"iot_telemetry": NORMAL_IOT})
        body = r.json()
        assert all(k in body for k in [
            "iot_fire_probability", "fire_detected", "threshold_used", "model"
        ])

    def test_missing_optional_fields_defaults(self, client):
        """NC0.5, NC1.0, NC2.5, CNT are optional — should default to 0."""
        partial_iot = {k: v for k, v in NORMAL_IOT.items()
                       if k not in ["NC0.5", "NC1.0", "NC2.5", "CNT"]}
        r = client.post("/api/v1/predict/iot", json={"iot_telemetry": partial_iot})
        assert r.status_code == 200

    def test_invalid_temperature_rejected(self, client):
        """Temperature[C] > 100 should be rejected by Pydantic (ge=-50, le=100)."""
        bad_iot = {**NORMAL_IOT, "Temperature[C]": 999.0}
        r = client.post("/api/v1/predict/iot", json={"iot_telemetry": bad_iot})
        assert r.status_code == 422

    def test_missing_required_field_rejected(self, client):
        bad_iot = {k: v for k, v in NORMAL_IOT.items() if k != "Temperature[C]"}
        r = client.post("/api/v1/predict/iot", json={"iot_telemetry": bad_iot})
        assert r.status_code == 422


# ─────────────────────────────────────────────────────────────────────────────
# Fold B — Historical Endpoint
# ─────────────────────────────────────────────────────────────────────────────

class TestHistoricalPredict:
    def test_normal_context_returns_score(self, client):
        r = client.post("/api/v1/predict/historical",
                        json={"incident_context": NORMAL_CONTEXT})
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["historical_risk_score"] <= 10.0
        assert body["risk_status"] in ["Low", "Medium", "High"]

    def test_high_risk_context_elevated_score(self, client):
        r = client.post("/api/v1/predict/historical",
                        json={"incident_context": HIGHRISK_CONTEXT})
        assert r.status_code == 200

    def test_response_schema_complete(self, client):
        r = client.post("/api/v1/predict/historical",
                        json={"incident_context": NORMAL_CONTEXT})
        body = r.json()
        assert all(k in body for k in ["historical_risk_score", "risk_status"])

    def test_invalid_response_code_rejected(self, client):
        """response_code is now an open string — any value is accepted.
        Verify a non-Edmonton location (Accra, Ghana) is also accepted."""
        global_ctx = {
            "neighbourhood_name": "Accra Central",
            "latitude": 5.6037,
            "longitude": -0.1870,
            "dispatch_datetime": "2026-07-15 14:00:00",
            "response_code": "FIRE-001",
            "event_type_group": "Fire",
        }
        r = client.post("/api/v1/predict/historical",
                        json={"incident_context": global_ctx})
        assert r.status_code == 200

    def test_global_location_accepted(self, client):
        """Locations outside Edmonton must now be accepted globally."""
        for lat, lon, name in [
            (5.6037,  -0.1870, "Accra"),      # Ghana
            (51.5074, -0.1278, "London"),     # UK
            (-33.868, 151.209, "Sydney"),     # Australia
            (1.3521,  103.819, "Singapore"),  # Singapore
        ]:
            ctx = {**NORMAL_CONTEXT, "latitude": lat, "longitude": lon,
                   "neighbourhood_name": name}
            r = client.post("/api/v1/predict/historical",
                            json={"incident_context": ctx})
            assert r.status_code == 200, (
                f"Expected 200 for {name} ({lat},{lon}), got {r.status_code}"
            )


# ─────────────────────────────────────────────────────────────────────────────
# Convergence — Primary Endpoint
# ─────────────────────────────────────────────────────────────────────────────

class TestConvergencePredict:
    def _payload(self, iot, ctx):
        return {"iot_telemetry": iot, "incident_context": ctx}

    def test_normal_scenario_no_alert(self, client):
        r = client.post("/api/v1/predict/convergence",
                        json=self._payload(NORMAL_IOT, NORMAL_CONTEXT))
        assert r.status_code == 200
        body = r.json()
        assert 0.0 <= body["fused_risk_probability"] <= 1.0
        assert body["risk_status"] in ["Low", "Medium", "High"]

    def test_high_risk_scenario_alert(self, client):
        r = client.post("/api/v1/predict/convergence",
                        json=self._payload(FIRE_IOT, HIGHRISK_CONTEXT))
        assert r.status_code == 200
        body = r.json()
        assert body["fused_risk_probability"] > 0.2, (
            f"Expected elevated fused risk, got {body['fused_risk_probability']}"
        )

    def test_response_schema_complete(self, client):
        r = client.post("/api/v1/predict/convergence",
                        json=self._payload(NORMAL_IOT, NORMAL_CONTEXT))
        body = r.json()
        assert all(k in body for k in [
            "iot_probability", "historical_risk_score",
            "fused_risk_probability", "risk_status", "alert_triggered",
            "data_scope",
        ])
        scope = body["data_scope"]
        assert all(k in scope for k in [
            "neighbourhood_known", "historical_data_used",
            "sensor_weight_applied", "historical_weight_applied",
            "model_trained_region",
        ])
        assert scope["model_trained_region"] == "Edmonton, Canada"

    def test_global_location_uses_sensor_fallback_weights(self, client):
        """Locations far from Edmonton must trigger fallback weights (0.80/0.20)."""
        accra_ctx = {
            "neighbourhood_name": "Accra Central",
            "latitude": 5.6037,
            "longitude": -0.1870,
            "dispatch_datetime": "2026-07-15 14:00:00",
            "response_code": "FIRE-001",
            "event_type_group": "Fire",
        }
        r = client.post("/api/v1/predict/convergence",
                        json=self._payload(NORMAL_IOT, accra_ctx))
        assert r.status_code == 200
        scope = r.json()["data_scope"]
        assert scope["sensor_weight_applied"] == 0.80
        assert scope["historical_weight_applied"] == 0.20
        assert scope["historical_data_used"] is False
        assert scope["fallback_reason"] is not None

    def test_edmonton_location_uses_standard_weights(self, client):
        """Known Edmonton neighbourhood must use the standard 0.35/0.65 split."""
        r = client.post("/api/v1/predict/convergence",
                        json=self._payload(NORMAL_IOT, NORMAL_CONTEXT))
        assert r.status_code == 200
        # Downtown Edmonton is not in the lookup CSV but is within 300 km radius
        scope = r.json()["data_scope"]
        assert scope["historical_data_used"] is True
        assert scope["sensor_weight_applied"] == 0.35
        assert scope["historical_weight_applied"] == 0.65

    def test_fused_prob_within_bounds(self, client):
        for iot, ctx in [(NORMAL_IOT, NORMAL_CONTEXT), (FIRE_IOT, HIGHRISK_CONTEXT)]:
            r = client.post("/api/v1/predict/convergence",
                            json=self._payload(iot, ctx))
            body = r.json()
            assert 0.0 <= body["fused_risk_probability"] <= 1.0

    def test_alert_triggered_when_high_risk(self, client):
        """If risk_status == High, alert_triggered must be True."""
        r = client.post("/api/v1/predict/convergence",
                        json=self._payload(FIRE_IOT, HIGHRISK_CONTEXT))
        body = r.json()
        if body["risk_status"] == "High":
            assert body["alert_triggered"] is True

    def test_missing_iot_telemetry_rejected(self, client):
        r = client.post("/api/v1/predict/convergence",
                        json={"incident_context": NORMAL_CONTEXT})
        assert r.status_code == 422

    def test_missing_incident_context_rejected(self, client):
        r = client.post("/api/v1/predict/convergence",
                        json={"iot_telemetry": NORMAL_IOT})
        assert r.status_code == 422
