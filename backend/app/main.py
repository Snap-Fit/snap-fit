"""
Snap-Fit API + demo page (POC).

Run from the snap-fit folder:
    python -m uvicorn backend.app.main:app --reload
Then open http://127.0.0.1:8000 in the browser.

Privacy: photos are read into memory only, never written to disk, and are
discarded as soon as the measurements are calculated.
"""
from typing import Literal, Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from ml import measure
from ml.size_match import EASE_CM, implied_body, load_charts, matched_parts, recommend

app = FastAPI(title="Snap-Fit API", version="0.3.0-poc")
MAX_BYTES = 5 * 1024 * 1024


def _read_image(upload: UploadFile, label: str):
    data = upload.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(400, f"{label} photo is larger than 5 MB.")
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    del data                      # free the raw upload right away
    if img is None:
        raise HTTPException(400, f"{label} photo is not a valid JPG or PNG image.")
    return img


def _chart_key(text: str):
    brand, garment, gender = text.split("|")
    return brand, garment, gender


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/charts")
def charts():
    """List the brand / garment charts the API knows."""
    return [{"id": "|".join(k), "brand": k[0], "garment_type": k[1], "gender": k[2],
             "sizes": [r["size"] for r in rows], "parts": matched_parts(rows)}
            for k, rows in load_charts().items()]


def _rows(chart_id, label="chart"):
    try:
        return load_charts()[_chart_key(chart_id)]
    except (KeyError, ValueError):
        raise HTTPException(400, f"Unknown {label}. See /charts for the list.")


class RecommendRequest(BaseModel):
    """Size without photos.
    mode = manual     : the user's own body measurements
           garment    : measurements of a garment the user owns and likes
           known_size : the size the user wears in another brand's chart"""
    mode: Literal["manual", "garment", "known_size"]
    chart: str
    fit: str = "regular"
    unit: Literal["cm", "inch"] = "cm"
    chest: Optional[float] = None
    waist: Optional[float] = None
    hip: Optional[float] = None
    flat: bool = False                 # garment measured lying flat (front only)
    source_chart: Optional[str] = None
    source_size: Optional[str] = None


@app.post("/recommend")
def recommend_size(req: RecommendRequest):
    if req.fit not in EASE_CM:
        raise HTTPException(400, f"fit must be one of {list(EASE_CM)}.")
    rows = _rows(req.chart)
    if req.mode == "known_size":
        if not req.source_chart or not req.source_size:
            raise HTTPException(400, "Choose the brand, garment and size you already wear.")
        src = _rows(req.source_chart, "source chart")
        try:
            m = implied_body(src, req.source_size)
        except ValueError as e:
            raise HTTPException(400, str(e))
        if not any(f"{p}_cm" in m for p in matched_parts(rows)):
            raise HTTPException(400, "Pick a garment of the same kind (a top for a top, a bottom for a bottom).")
        rec = recommend(m, rows, req.fit)
    else:
        factor = 2.54 if req.unit == "inch" else 1.0
        if req.mode == "garment" and req.flat:
            factor *= 2
        m = {f"{p}_cm": round(v * factor, 1) for p, v in
             (("chest", req.chest), ("waist", req.waist), ("hip", req.hip)) if v is not None}
        if not m:
            raise HTTPException(400, "Enter at least one measurement.")
        for k, v in m.items():
            if not 40 <= v <= 200:
                raise HTTPException(400, f"{k.split('_')[0].title()} of {v} cm looks wrong. Check the unit and whether it is a flat (half) measurement.")
        rec = recommend(m, rows, req.fit, garment_mode=(req.mode == "garment"))
    return {"mode": req.mode, "measurements": m, "recommendation": rec,
            "chart": req.chart.split("|"), "photos_stored": False}


@app.post("/estimate")
def estimate(front: UploadFile = File(...), side: UploadFile = File(...),
             height_cm: float = Form(...), chart: str = Form(None), fit: str = Form("regular")):
    """Front photo + side photo + height -> body measurements (+ size if a chart is given)."""
    if not 100 <= height_cm <= 220:
        raise HTTPException(400, "Height must be between 100 and 220 cm.")
    if fit not in EASE_CM:
        raise HTTPException(400, f"fit must be one of {list(EASE_CM)}.")
    front_img = _read_image(front, "Front")
    side_img = _read_image(side, "Side")
    try:
        result = {"measurements": measure.estimate(front_img, side_img, height_cm)}
    except measure.MeasurementError as e:
        raise HTTPException(422, str(e))
    finally:
        del front_img, side_img   # photos are never stored
    if chart:
        all_charts = load_charts()
        try:
            rows = all_charts[_chart_key(chart)]
        except (KeyError, ValueError):
            raise HTTPException(400, "Unknown chart. See /charts for the list.")
        result["recommendation"] = recommend(result["measurements"], rows, fit)
        result["chart"] = chart.split("|")
    result["photos_stored"] = False
    return result


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Snap-Fit POC</title>
<style>
 body{font-family:system-ui,Arial,sans-serif;max-width:660px;margin:32px auto;padding:0 16px;color:#222}
 h1{margin-bottom:4px} .sub{color:#666;margin-top:0}
 label{display:block;margin:14px 0 4px;font-weight:600}
 input,select,button{font-size:16px;padding:8px;width:100%;box-sizing:border-box}
 input[type=checkbox]{width:auto;margin-right:8px}
 .row{display:flex;gap:10px} .row>div{flex:1}
 button.go{margin-top:18px;background:#6e1423;color:#fff;border:0;border-radius:6px;cursor:pointer}
 button:disabled{opacity:.6}
 .tabs{display:flex;gap:6px;margin:22px 0 4px;flex-wrap:wrap}
 .tabs button{flex:1;min-width:140px;padding:10px;border:1px solid #6e1423;background:#fff;color:#6e1423;border-radius:6px;cursor:pointer;font-size:14px}
 .tabs button.on{background:#6e1423;color:#fff}
 .pane{display:none} .pane.on{display:block}
 .card{border:1px solid #ddd;border-radius:8px;padding:16px;margin-top:20px}
 table{width:100%;border-collapse:collapse} td{padding:6px 0;border-bottom:1px solid #eee}
 .size{font-size:40px;font-weight:700;color:#6e1423} .err{color:#b00020} .note{color:#666;font-size:13px}
</style></head><body>
<h1>Snap-Fit</h1><p class="sub">Proof of concept: find your size in Pakistani brands</p>

<label>Gender</label>
<select id="gender"><option value="women">Women</option><option value="men">Men</option></select>
<label>I want to buy (brand and garment)</label><select id="chart"></select>
<label>Fit preference</label>
<select id="fit"><option value="fitted">Fitted</option><option value="regular" selected>Regular</option><option value="loose">Loose</option></select>

<div class="tabs">
 <button data-p="photo" class="on">From photos</button>
 <button data-p="known">I know my size</button>
 <button data-p="garment">My best-fitting kurta</button>
 <button data-p="manual">Enter measurements</button>
</div>

<div class="pane on" id="photo">
 <label>Front photo</label><input type="file" id="front" accept="image/*">
 <label>Side photo</label><input type="file" id="side" accept="image/*">
 <label>Height without shoes (cm)</label><input type="number" id="height" min="100" max="220" step="0.5">
 <p class="note">Fitted clothes, plain wall, full body in the photo, arms slightly away from your body in the front photo. Photos are not saved.</p>
</div>

<div class="pane" id="known">
 <p class="note">Tell us the size that fits you in another brand. We will find the same fit in the brand you want.</p>
 <label>Brand and garment I already wear</label><select id="src"></select>
 <label>My size in it</label><select id="srcsize"></select>
</div>

<div class="pane" id="garment">
 <p class="note">Lay your best-fitting kurta or shirt flat on a table, button it, and measure with a tape. <b>Chest:</b> straight across, 1 inch below the armpits. <b>Hip:</b> straight across at the widest part near the bottom.</p>
 <div class="row"><div><label>Unit</label><select id="g_unit"><option value="inch">inch</option><option value="cm">cm</option></select></div>
 <div><label>&nbsp;</label><label style="font-weight:400"><input type="checkbox" id="g_flat" checked>Measured lying flat (front only)</label></div></div>
 <div class="row"><div><label>Chest</label><input type="number" id="g_chest" step="0.25"></div>
 <div><label>Waist</label><input type="number" id="g_waist" step="0.25"></div>
 <div><label>Hip</label><input type="number" id="g_hip" step="0.25"></div></div>
 <p class="note" id="g_need"></p>
</div>

<div class="pane" id="manual">
 <p class="note">Your body measurements with a tape: around the fullest part of the chest, the natural waist and the widest part of the hips.</p>
 <div class="row"><div><label>Unit</label><select id="m_unit"><option value="inch">inch</option><option value="cm">cm</option></select></div><div></div></div>
 <div class="row"><div><label>Chest</label><input type="number" id="m_chest" step="0.25"></div>
 <div><label>Waist</label><input type="number" id="m_waist" step="0.25"></div>
 <div><label>Hip</label><input type="number" id="m_hip" step="0.25"></div></div>
 <p class="note" id="m_need"></p>
</div>

<button class="go" id="go">Get my size</button>
<div id="out"></div>

<script>
const $ = id => document.getElementById(id);
let charts = [], pane = 'photo';
const byId = id => charts.find(c => c.id === id);
const opt = c => `<option value="${c.id}">${c.brand} - ${c.garment_type} (sizes ${c.sizes.join(', ')})</option>`;
function fillAll() {
  const g = $('gender').value;
  $('chart').innerHTML = charts.filter(c => c.gender === g).map(opt).join('');
  fillSrc();
}
function fillSrc() {
  const t = byId($('chart').value); if (!t) return;
  $('src').innerHTML = charts.filter(c => c.gender === t.gender && c.id !== t.id && c.parts.some(p => t.parts.includes(p))).map(opt).join('');
  fillSizes();
  const need = 'This garment is sized by: ' + t.parts.join(' and ') + '.';
  $('g_need').textContent = need; $('m_need').textContent = need;
}
function fillSizes() { const s = byId($('src').value); $('srcsize').innerHTML = s ? s.sizes.map(x => `<option>${x}</option>`).join('') : ''; }
$('gender').onchange = fillAll; $('chart').onchange = fillSrc; $('src').onchange = fillSizes;
document.querySelectorAll('.tabs button').forEach(b => b.onclick = () => {
  pane = b.dataset.p;
  document.querySelectorAll('.tabs button').forEach(x => x.classList.toggle('on', x === b));
  document.querySelectorAll('.pane').forEach(x => x.classList.toggle('on', x.id === pane));
  $('out').innerHTML = '';
});
fetch('/charts').then(r => r.json()).then(list => { charts = list; fillAll(); });

const num = id => $(id).value === '' ? null : Number($(id).value);
async function call() {
  const chart = $('chart').value, fit = $('fit').value;
  if (pane === 'photo') {
    if (!$('front').files[0] || !$('side').files[0] || !$('height').value) throw new Error('Add both photos and your height.');
    const fd = new FormData();
    fd.append('front', $('front').files[0]); fd.append('side', $('side').files[0]);
    fd.append('height_cm', $('height').value); fd.append('chart', chart); fd.append('fit', fit);
    return fetch('/estimate', {method: 'POST', body: fd});
  }
  let body = {chart, fit};
  if (pane === 'known') body = {...body, mode: 'known_size', source_chart: $('src').value, source_size: $('srcsize').value};
  if (pane === 'garment') body = {...body, mode: 'garment', unit: $('g_unit').value, flat: $('g_flat').checked, chest: num('g_chest'), waist: num('g_waist'), hip: num('g_hip')};
  if (pane === 'manual') body = {...body, mode: 'manual', unit: $('m_unit').value, chest: num('m_chest'), waist: num('m_waist'), hip: num('m_hip')};
  return fetch('/recommend', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)});
}
const label = {chest_cm: 'Chest', waist_cm: 'Waist', hip_cm: 'Hip', shoulder_cm: 'Shoulder'};
const title = {known_size: 'Body measurements estimated from your size', garment: 'Your garment', manual: 'Your measurements'};
$('go').onclick = async () => {
  const btn = $('go'), out = $('out');
  btn.disabled = true; btn.textContent = 'Working...'; out.innerHTML = '';
  try {
    const r = await call(); const d = await r.json();
    if (!r.ok) throw new Error(typeof d.detail === 'string' ? d.detail : 'Please check the fields and try again.');
    const m = d.measurements, rec = d.recommendation || {};
    const rows = Object.keys(label).filter(k => m[k] != null).map(k => `<tr><td>${label[k]}</td><td>${m[k]} cm (${(m[k] / 2.54).toFixed(1)} in)</td></tr>`).join('');
    out.innerHTML = `<div class="card">
      <div>Recommended size</div><div class="size">${rec.size || 'Not available'}</div>
      ${rec.size && rec.alternative ? `<div>Between sizes? Also try <b>${rec.alternative}</b></div>` : ''}
      ${!rec.size && rec.alternative ? `<div>Biggest size in this chart: <b>${rec.alternative}</b></div>` : ''}
      ${(m.warnings || []).map(w => `<p class="err">&#9888; ${w}</p>`).join('')}
      <p class="note">${rec.reason || ''}</p>
      <p class="note">${d.chart ? d.chart.join(' · ') : ''}</p>
      <p class="note"><b>${title[d.mode] || 'Measured from your photos'}</b></p>
      <table>${rows}</table>
      <p class="note">Photos stored: no</p></div>`;
  } catch (err) { out.innerHTML = `<p class="err">${err.message}</p>`; }
  btn.disabled = false; btn.textContent = 'Get my size';
};
</script></body></html>"""


@app.get("/", response_class=HTMLResponse)
def home():
    return PAGE
