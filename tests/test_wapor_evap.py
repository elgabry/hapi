"""WaPOR v3 evaporation adapter -- GEE-free unit tests (water gate, units)."""
from core.ingestion import wapor_evap as W


def test_scale_factor_month_mean():
    # three dekads of raw ints (x0.1 mm/day): July Nasser ~103 raw = 10.3 mm/day
    assert abs(W.month_value_mm_day([103.0, 100.0, 106.0]) - 10.3) < 1e-9


def test_water_gate_accepts_open_water_rejects_vegetation():
    ok, why = W.passes_water_gate(0.68, 103.96, 72651)       # Nasser (live values)
    assert ok and why is None
    ok, why = W.passes_water_gate(9.63, 45.63, 1065)         # GERD (live values)
    assert not ok and why == W.GAP_VEGETATION
    ok, why = W.passes_water_gate(0.5, 50.0, 40)             # too few JRC pixels
    assert not ok and why == W.GAP_NO_WATER
    ok, why = W.passes_water_gate(None, None, 5000)          # no retrieval
    assert not ok and why == W.GAP_NO_WATER


def test_identity_is_derived_model_never_observation():
    assert W.SOURCE_CLASS == "DERIVED"
    assert "MODEL" in W.__doc__ and "never an observation" in W.__doc__
    assert "BRACKET" in W.__doc__ or "bracket" in W.__doc__.lower()


def test_regions_from_registry_bbox_polygon():
    regs = W.regions_from_registry(
        {"X": {"bbox": [1.0, 2.0, 3.0, 4.0], "display_name": "X Lake"}})
    [r] = regs
    assert r.kind == "reservoir" and r.region_id == "X"
    ring = r.geometry["coordinates"][0]
    assert ring[0] == ring[-1] == [1.0, 2.0] and [3.0, 4.0] in ring
