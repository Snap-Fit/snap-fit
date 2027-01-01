# Snap-Fit Proof of Concept (POC)

**Question the POC answers:** can we estimate body measurements from two phone photos
and turn them into a brand size?

## What it does
1. User uploads a **front photo**, a **side photo** and their **height**.
2. MediaPipe Pose finds 33 body points and the body outline in each photo.
3. Height is used to convert pixels to centimetres.
4. Body **width** (front photo) and **depth** (side photo) are read at the chest,
   waist and hip lines; each circumference is estimated as an ellipse.
5. Measurements are compared with a brand size chart (plus extra room for the
   chosen fit) and a size is recommended, with a second option when between sizes.
6. Photos are processed in memory only and never saved.

## Ways to get a size
| Tab | Input | Endpoint |
|---|---|---|
| From photos | front photo, side photo, height | `POST /estimate` |
| I know my size | brand, garment and size the user already wears | `POST /recommend` (mode `known_size`) |
| My best-fitting kurta | tape measurements of a garment the user owns (flat or around) | `POST /recommend` (mode `garment`) |
| Enter measurements | the user's body measurements | `POST /recommend` (mode `manual`) |

The last three need no photo, for users in loose clothes or who prefer not to share photos.

## Files
| File | Purpose |
|---|---|
| `ml/measure.py` | Measurement engine (pose + body outline + ellipse) |
| `ml/size_match.py` | Loads size charts, recommends a size |
| `backend/app/main.py` | FastAPI: `/estimate`, `/charts`, `/health` and the demo page `/` |
| `data/size_charts/khaadi_women.csv`, `gulahmed_men.csv`, `gulahmed_women.csv`, `sapphire_women.csv` | Charts collected from brand websites on 30 Dec 2026 (source link in each row) |
| `data/size_charts/j_men.csv` | J. men kurta (matched on chest, 20 cm ease) and half-elastic bottom (matched on relaxed waist) |
| `backend/tests/fixtures/demo_chart.csv` | Sample chart used only by the tests |
| `data/size_charts/j_women.csv` | J. women shirt (matched on chest) and trouser (matched on hip) |
| `backend/tests/test_poc.py` | 23 automated tests |

## How to run
```
cd snap-fit
pip install -r backend/requirements.txt
python -m pytest -q                              # should say 23 passed
python -m uvicorn backend.app.main:app --reload
```
Open http://127.0.0.1:8000, choose gender, two photos, height, garment and fit, then press **Get my size**.

Command-line version: `python -m ml.measure front.jpg side.jpg 170 --debug`
(saves debug_front.jpg and debug_side.jpg showing the body outline in green and each measurement line in red)

## Known limits (to improve in later sprints)
- Accuracy not yet measured: to be tested against tape measurements of volunteers.
- Measurement line positions (`LINE_POSITION` in `measure.py`) are first guesses
  and need tuning with real data.
- Loose clothing makes the body look bigger; fitted clothes are required.
- Brands so far: J., Khaadi, Gul Ahmed, Sapphire. Add a brand by adding a CSV to `data/size_charts/` (same columns; `match_on` and `ease_cm` are optional).
- Ease values for J. (8 cm women shirt, 20 cm men kurta, -6 cm elastic waist) are assumptions to check with people who wear J.
