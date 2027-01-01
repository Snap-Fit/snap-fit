"""
Snap-Fit size matching (POC).

Reads brand size charts from data/size_charts/*.csv (columns as in
size_charts.csv) and recommends a size.

Most Pakistani brands publish GARMENT measurements, so the garment must be
bigger than the body by some "ease". Ease depends on the fit the user wants.
"""
import csv
import glob
import os

INCH = 2.54
DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "size_charts")

# Extra room (cm) the garment needs over the body, per fit preference
EASE_CM = {"fitted": 4.0, "regular": 8.0, "loose": 13.0}


def _num(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def load_charts(data_dir=DATA_DIR):
    """Return {(brand, garment_type, gender): [size rows in cm, in chart order]}."""
    charts = {}
    for path in sorted(glob.glob(os.path.join(data_dir, "*.csv"))):
        with open(path, newline="", encoding="utf-8-sig") as f:
            for r in csv.DictReader(f):
                if not r.get("brand") or not r.get("size"):
                    continue
                factor = INCH if (r.get("unit") or "").strip().lower().startswith("in") else 1.0
                half = (r.get("is_half") or "").strip().lower() in ("yes", "true", "1")
                match_on = [m.strip() for m in (r.get("match_on") or "").replace(";", " ").split() if m.strip()]
                row = {"size": r["size"].strip(),
                       "type": (r.get("measurement_type") or "garment").strip().lower(),
                       "match_on": match_on or ["chest", "waist", "hip"],
                       "ease": _num(r.get("ease_cm"))}
                for part in ("chest", "waist", "hip", "shoulder"):
                    v = _num(r.get(part))
                    if v is not None:
                        v *= factor
                        if half and part != "shoulder":
                            v *= 2
                    row[part] = v
                key = (r["brand"].strip(), (r.get("garment_type") or "").strip(), (r.get("gender") or "").strip())
                charts.setdefault(key, []).append(row)
    return charts


def _room(row, fit="regular"):
    """Room (cm) a chart row needs over the body. A row can set its own
    regular-fit room in the ease_cm column (loose kurtas need more; a relaxed
    elastic waist can be smaller than the body, so negative)."""
    fit_shift = EASE_CM.get(fit, EASE_CM["regular"]) - EASE_CM["regular"]
    if row["type"] == "garment":
        base = row["ease"] if row.get("ease") is not None else EASE_CM["regular"]
        return base + fit_shift
    return row["ease"] if row.get("ease") is not None else 0.0


def matched_parts(chart_rows):
    """Body parts (chest/waist/hip) this chart is matched on."""
    parts = []
    for row in chart_rows:
        for p in row.get("match_on", ()):
            if row.get(p) is not None and p not in parts:
                parts.append(p)
    return parts


def recommend(measurements, chart_rows, fit="regular", garment_mode=False):
    """Pick the smallest size whose chest / waist / hip all fit the body.
    A chart row can limit this with the match_on column (e.g. only "hip" for
    elastic-waist trousers).

    measurements: dict with chest_cm, waist_cm, hip_cm (any may be missing)
    chart_rows  : list of rows from load_charts(), smallest size first
    garment_mode: True when the measurements are of a garment the user already
                  owns and likes (compared garment to garment: no ease, and up
                  to 1 cm smaller still counts as the same size)
    Returns dict with size, alternative (or None) and a short reason.
    """
    usable = [p for p in matched_parts(chart_rows) if measurements.get(f"{p}_cm") is not None]
    if not usable:
        return {"size": None, "alternative": None,
                "reason": "No matching measurement: this chart needs " + " or ".join(matched_parts(chart_rows)) + "."}
    tolerance = 1.0 if garment_mode else 0.0
    for i, row in enumerate(chart_rows):
        room = 0.0 if garment_mode else _room(row, fit)
        gaps = {}
        for part in row.get("match_on", ("chest", "waist", "hip")):
            if row.get(part) is not None and measurements.get(f"{part}_cm") is not None:
                gaps[part] = row[part] - (measurements[f"{part}_cm"] + room)
        if gaps and min(gaps.values()) >= -tolerance:
            tight = min(gaps, key=gaps.get)
            alternative = None
            if gaps[tight] < 2.0 and i + 1 < len(chart_rows):
                alternative = chart_rows[i + 1]["size"]   # close fit: suggest one size up too
            how = "compared with your garment" if garment_mode else f"{fit} fit"
            return {"size": row["size"], "alternative": alternative,
                    "reason": f"{how}; closest measurement is {tight} ({gaps[tight]:.1f} cm spare)"}
    return {"size": None, "alternative": chart_rows[-1]["size"],
            "reason": "Larger than the biggest size in this chart."}


def implied_body(chart_rows, size, fit="regular"):
    """Estimate body measurements (cm) of someone who wears `size` in this chart.
    Uses the middle of the range that fits this size but not the size below."""
    names = [r["size"] for r in chart_rows]
    if size not in names:
        raise ValueError(f"Size {size} is not in this chart ({', '.join(names)}).")
    i = names.index(size)
    row, below = chart_rows[i], (chart_rows[i - 1] if i > 0 else None)
    out = {}
    for p in row.get("match_on", ()):
        if row.get(p) is None:
            continue
        top = row[p] - _room(row, fit)                       # biggest body that fits this size
        if below is not None and below.get(p) is not None:
            low = below[p] - _room(below, fit)               # biggest body that fits the size below
        else:
            low = top - 5.0
        out[f"{p}_cm"] = round((top + low) / 2, 1)
    return out
