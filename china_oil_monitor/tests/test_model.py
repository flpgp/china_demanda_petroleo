from pathlib import Path
import math
import pandas as pd

from src.china_oil_monitor import calculate_history, calculate_scenarios, months_to_floor


def test_months_to_floor():
    value = months_to_floor(1400, 1000, 1000, 30.4375)
    assert 13.0 < value < 13.2
    assert math.isinf(months_to_floor(1400, 1000, -100, 30.4375))


def test_history_identity():
    raw = pd.DataFrame({
        "period": ["2026-01"],
        "imports_kbd": [12000.0],
        "production_kbd": [4400.0],
        "refinery_intake_kbd": [15000.0],
        "exports_kbd": [100.0],
    })
    cfg = {
        "initial_stock_period": "2025-12",
        "initial_stock_mmbbl": 1400.0,
        "baseline_imports_kbd": 11550.0,
        "other_uses_and_statistical_difference_kbd": 0.0,
        "prefer_external_stock_change": False,
    }
    result = calculate_history(raw, cfg)
    assert result.iloc[0]["implied_stock_change_kbd"] == 1300.0
    assert result.iloc[0]["estimated_stock_mmbbl"] > 1400.0


def test_forecast_intervals_are_reproducible():
    from src.china_oil_monitor import calculate_forecast_intervals

    history = pd.DataFrame({
        "period": ["2026-06"],
        "imports_kbd": [7000.0],
        "production_kbd": [4400.0],
        "refinery_intake_kbd": [12500.0],
        "exports_kbd": [0.0],
        "estimated_stock_mmbbl": [1370.0],
    })
    forecast_cfg = {
        "horizon_months": 3,
        "simulations": 500,
        "random_seed": 7,
        "percentiles": [5, 25, 50, 75, 95],
        "scenarios": {
            "base": {
                "probability": 1.0,
                "months_to_target": 2,
                "target_imports_kbd": 8000.0,
                "target_refinery_intake_kbd": 13000.0,
                "target_production_kbd": 4400.0,
                "target_exports_kbd": 0.0,
            }
        },
        "monthly_shocks_kbd": {
            "imports": 50.0,
            "refinery_intake": 50.0,
            "production": 10.0,
            "exports": 0.0,
            "other_uses_statdiff": 0.0,
        },
    }
    model_cfg = {
        "central_floor_mmbbl": 1000.0,
        "other_uses_and_statistical_difference_kbd": 0.0,
    }
    first = calculate_forecast_intervals(history, forecast_cfg, model_cfg)
    second = calculate_forecast_intervals(history, forecast_cfg, model_cfg)
    assert len(first) == 3
    assert first["stock_p50_mmbbl"].equals(second["stock_p50_mmbbl"])
    assert (first["stock_p5_mmbbl"] <= first["stock_p50_mmbbl"]).all()
    assert (first["stock_p50_mmbbl"] <= first["stock_p95_mmbbl"]).all()
