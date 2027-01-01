"""POC tests. Run from the snap-fit folder:  python -m pytest -q"""
import io
import math

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from ml import measure
import os

from ml.size_match import load_charts, recommend

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


def demo_charts():
    return load_charts(FIXTURES)


def fake_person(width_px, height_px=1000, img_w=800, img_h=1100, arms=True):
    """A simple standing 'person' mask and matching landmarks."""
    mask = np.zeros((img_h, img_w), bool)
    top, cx = 50, img_w // 2
    mask[top:top + height_px, cx - width_px // 2: cx + width_px // 2] = True       # body
    mask[top:top + 120, cx - 50: cx + 50] = True                                   # head
    if arms:                                                                       # arms with a gap
        mask[top + 200: top + 600, cx - width_px // 2 - 60: cx - width_px // 2 - 20] = True
        mask[top + 200: top + 600, cx + width_px // 2 + 20: cx + width_px // 2 + 60] = True
    pts = np.zeros((33, 3))
    shoulder_y, hip_y = top + 200, top + 550
    pts[measure.L_SHOULDER] = [cx + 80, shoulder_y, 1]
    pts[measure.R_SHOULDER] = [cx - 80, shoulder_y, 1]
    pts[measure.L_HIP] = [cx + 60, hip_y, 1]
    pts[measure.R_HIP] = [cx - 60, hip_y, 1]
    return pts, mask


def test_ellipse_circle():
    assert measure.ellipse_circumference(10, 10) == pytest.approx(math.pi * 10)


def test_arms_not_counted_in_width():
    pts, mask = fake_person(200)
    assert measure.width_at(mask, 450, 400) == 200


def test_estimate_scales_with_height():
    front, side = fake_person(200), fake_person(120, arms=False)
    m = measure.estimate_from_detections(front, side, 170)
    # 1000 px tall = 170 cm, so 200 px wide = 34 cm and 120 px deep = 20.4 cm
    assert m["chest_cm"] == pytest.approx(measure.ellipse_circumference(34, 20.4), abs=0.2)


def test_cut_off_feet_rejected():
    pts, mask = fake_person(200, height_px=1100, img_h=1100)
    with pytest.raises(measure.MeasurementError):
        measure.estimate_from_detections((pts, mask), (pts, mask), 170)


def test_demo_chart_loaded_in_cm_full_chest():
    rows = demo_charts()[("DemoBrand (sample data)", "kurta", "women")]
    assert rows[0]["size"] == "XS"
    assert rows[0]["chest"] == pytest.approx(17.5 * 2 * 2.54)


def test_recommend_picks_smallest_fitting_size():
    rows = demo_charts()[("DemoBrand (sample data)", "kurta", "women")]
    rec = recommend({"chest_cm": 85, "waist_cm": 70, "hip_cm": 92}, rows, "regular")
    assert rec["size"] == "S"      # S chest 94.0 cm >= 85 + 8 ease; XS 88.9 cm is too small


def test_looser_fit_gives_bigger_size():
    rows = demo_charts()[("DemoBrand (sample data)", "kurta", "women")]
    m = {"chest_cm": 86, "waist_cm": 70, "hip_cm": 92}
    assert rows.index(next(r for r in rows if r["size"] == recommend(m, rows, "loose")["size"])) > \
           rows.index(next(r for r in rows if r["size"] == recommend(m, rows, "fitted")["size"]))


def test_api_end_to_end(monkeypatch):
    from backend.app import main
    calls = iter([fake_person(200), fake_person(120, arms=False)])
    monkeypatch.setattr(measure, "detect", lambda img: next(calls))
    ok, buf = cv2.imencode(".jpg", np.full((50, 50, 3), 255, np.uint8))
    files = {"front": ("f.jpg", io.BytesIO(buf.tobytes()), "image/jpeg"),
             "side": ("s.jpg", io.BytesIO(buf.tobytes()), "image/jpeg")}
    r = TestClient(main.app).post("/estimate", files=files, data={
        "height_cm": "170", "fit": "regular", "chart": "J.|shirt|women"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["photos_stored"] is False
    assert body["recommendation"]["size"] is not None


def test_api_rejects_bad_height():
    from backend.app import main
    ok, buf = cv2.imencode(".jpg", np.full((50, 50, 3), 255, np.uint8))
    files = {"front": ("f.jpg", buf.tobytes(), "image/jpeg"), "side": ("s.jpg", buf.tobytes(), "image/jpeg")}
    r = TestClient(main.app).post("/estimate", files=files, data={"height_cm": "50"})
    assert r.status_code == 400


def test_touching_arms_are_cut_off_and_warned():
    pts, mask = fake_person(200, arms=False)
    top, cx, w = 50, 400, 200
    # arms glued to the body (no gap), 40 px wide each side
    mask[top + 200: top + 600, cx - w // 2 - 40: cx - w // 2] = True
    mask[top + 200: top + 600, cx + w // 2: cx + w // 2 + 40] = True
    # arm centre lines run down the middle of each arm
    for sh, el, wr, x in ((measure.R_SHOULDER, measure.R_ELBOW, measure.R_WRIST, cx - w // 2 - 20),
                          (measure.L_SHOULDER, measure.L_ELBOW, measure.L_WRIST, cx + w // 2 + 20)):
        pts[sh] = [x, top + 200, 1]
        pts[el] = [x, top + 420, 1]
        pts[wr] = [x, top + 600, 1]
    widths, info = measure.measure_view(pts, mask, 170, view="front")
    px = widths["waist"] / (170 / 1000)
    assert px < 200 + 2 * 20 + 2          # arms cut at their centre lines, not 280 px
    assert info["warnings"]


def test_debug_image_written(tmp_path):
    pts, mask = fake_person(200)
    _, info = measure.measure_view(pts, mask, 170)
    out = tmp_path / "d.jpg"
    measure.draw_debug(np.zeros((1100, 800, 3), np.uint8), info, str(out))
    assert out.exists()


def test_j_women_shirt_uses_chest_only():
    rows = load_charts()[("J.", "shirt", "women")]
    assert [r["size"] for r in rows] == ["XS", "S", "M", "L", "XL", "XXL"]
    assert rows[0]["chest"] == pytest.approx(36 * 2.54)          # 18 inch half chest -> 36 inch
    rec = recommend({"chest_cm": 83, "waist_cm": 70, "hip_cm": 95}, rows, "regular")
    assert rec["size"] == "XS"                                    # 91.4 >= 83 + 8 (waist/hip ignored)


def test_j_women_trouser_uses_hip_only():
    rows = load_charts()[("J.", "trouser", "women")]
    assert rows[0]["hip"] == pytest.approx(40 * 2.54)            # full hip, not doubled
    rec = recommend({"chest_cm": 84, "waist_cm": 75, "hip_cm": 98}, rows, "regular")
    assert rec["size"] == "S"                                     # needs 106 cm: XS 101.6 no, S 106.7 yes


def test_j_men_kurta_uses_row_ease():
    rows = load_charts()[("J.", "kurta", "men")]
    # 96.5 cm (38 inch) chest + 20 cm kurta ease = 116.5 -> M (24*2 = 48 inch = 121.9 cm); S is 116.8
    assert recommend({"chest_cm": 96.5}, rows, "regular")["size"] == "S"
    assert recommend({"chest_cm": 101.6}, rows, "regular")["size"] == "M"


def test_j_men_bottom_relaxed_waist():
    rows = load_charts()[("J.", "bottom (half elastic)", "men")]
    # 81 cm body waist, relaxed elastic may be 6 cm smaller: needs >= 75 cm -> L (31 inch = 78.7 cm)
    assert recommend({"waist_cm": 81}, rows, "regular")["size"] == "L"


def test_app_shows_only_real_brands():
    from backend.app import main
    charts = TestClient(main.app).get("/charts").json()
    assert {c["gender"] for c in charts} == {"men", "women"}
    assert {c["brand"] for c in charts} == {"J.", "Khaadi", "Gul Ahmed", "Sapphire"}


def test_every_chart_is_ordered_and_parsed():
    for key, rows in load_charts().items():
        assert len(rows) >= 4, key
        for r in rows:
            assert any(r.get(p) for p in r["match_on"]), (key, r["size"])  # each row has the value it is matched on


def _post(body):
    from backend.app import main
    return TestClient(main.app).post("/recommend", json=body)


def test_known_size_maps_between_brands():
    r = _post({"mode": "known_size", "chart": "Sapphire|straight shirt (boxy)|women",
               "source_chart": "Khaadi|kurta|women", "source_size": "S"})
    assert r.status_code == 200, r.text
    assert r.json()["recommendation"]["size"] in {"XS", "S"}


def test_known_size_rejects_top_vs_bottom():
    r = _post({"mode": "known_size", "chart": "J.|trouser|women",
               "source_chart": "Khaadi|kurta|women", "source_size": "S"})
    assert r.status_code == 400


def test_garment_mode_flat_inches():
    # a kurta measuring 22.5 inch flat across the chest = Gul Ahmed men M (22.5 in chart)
    r = _post({"mode": "garment", "chart": "Gul Ahmed|kurta|men", "unit": "inch", "flat": True, "chest": 22.5})
    assert r.status_code == 200, r.text
    assert r.json()["recommendation"]["size"] == "M"


def test_manual_body_measurements():
    r = _post({"mode": "manual", "chart": "J.|shirt|women", "unit": "cm", "chest": 86})
    assert r.json()["recommendation"]["size"] == "S"


def test_manual_rejects_impossible_values():
    r = _post({"mode": "manual", "chart": "J.|shirt|women", "unit": "cm", "chest": 19})
    assert r.status_code == 400


def test_charts_list_parts():
    from backend.app import main
    c = {x["id"]: x for x in TestClient(main.app).get("/charts").json()}
    assert c["J.|trouser|women"]["parts"] == ["hip"]
