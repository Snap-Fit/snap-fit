# Snap-Fit

AI-based clothing size recommendation for Pakistani clothing brands.

A user gives a front photo, a side photo and their height. Snap-Fit estimates their body measurements (chest, waist, hip, shoulder) and recommends the right size for a chosen brand, garment and fit. Photos are processed in memory and never saved.

**Final Year Project (FYP-I), BS Software Engineering, DHA Suffa University**
Supervisor: Mr. Abdul Rauf

## Team

| Name | ID | Role |
|---|---|---|
| Aliza Mehdi | SE231107 | Product Manager / Scrum Master |
| Faiz Ahmed Qazi | SE231016 | Software Engineer |
| Salman Baig Mughal | SE231048 | DevOps & Cloud Engineer |
| Syeda Sara Batool Jafari | SE231013 | SQA Engineer |

## Current status: proof of concept (Sprint 2)

The POC runs locally as a web page with four ways to get a size:

| Option | What the user gives |
|---|---|
| From photos | Front photo, side photo and height |
| I know my size | The size they wear in another brand (e.g. Khaadi kurta S) |
| My best-fitting kurta | Tape measurements of a garment they own and like |
| Enter measurements | Their own body measurements |

The last three need no photo, for users in loose clothes or who prefer not to share photos.

**Brands included:** J. (men, women), Khaadi (women), Gul Ahmed (men, women), Sapphire (women).

## How the photo measurement works

1. MediaPipe Pose finds 33 body points and the body outline in each photo.
2. The user's height is used to convert pixels to centimetres.
3. Body width (front photo) and depth (side photo) are read at the chest, waist and hip lines.
4. Each circumference is estimated as an ellipse from that width and depth.
5. The measurements are compared with the brand's size chart, with extra room for the chosen fit.

## Accuracy so far

Not yet proven. One controlled test (1 person, plain wall, no shirt) gave:

| Measurement | Tape | Snap-Fit | Difference |
|---|---|---|---|
| Shoulder | 39.4 cm | 41.7 cm | +5.8% |
| Waist | 68.6 cm | 64.7 cm | -5.7% |
| Chest | 71.1 cm | 82.3 cm | +15.7% (being re-checked) |

Loose clothes and arms close to the body make measurements too large. A test on 10 to 15 volunteers is planned for Sprint 3.

## Tech stack

- **Measurement:** Python, MediaPipe Pose, OpenCV, NumPy
- **Backend:** FastAPI
- **Size charts:** CSV files (database planned)
- **Tests:** pytest (23 tests)
- **Planned:** Flutter mobile app, online hosting, GitHub Actions CI

## Folder structure

```
ml/                 Measurement engine and size matching
  measure.py        Photos + height -> chest, waist, hip, shoulder
  size_match.py     Measurements -> recommended size
  pose_test.py      First keypoint detection test (33 body points)
backend/            FastAPI service
  app/main.py       API endpoints and the demo web page
  tests/            Automated tests
  requirements.txt  Python libraries
data/size_charts/   Brand size charts (one CSV per brand)
docs/POC.md         Proof of concept details
```

## How to run

```
pip install -r backend/requirements.txt
python -m pytest -q
python -m uvicorn backend.app.main:app --reload
```

Then open http://127.0.0.1:8000 in the browser. The first photo test downloads the pose model (about 9 MB).

Command-line test with debug pictures:

```
python -m ml.measure front.jpg side.jpg 170 --debug
```

### Photo tips
- Fitted clothes, plain wall, nothing else in the frame
- Full body from head to feet, with some space above and below
- Front photo: arms about 45 degrees away from the body
- Side photo: arms straight down
- Height entered without shoes

## API

| Endpoint | Purpose |
|---|---|
| `GET /charts` | List of brands, garments and sizes |
| `POST /estimate` | Photos + height -> measurements and size |
| `POST /recommend` | Size without photos (known size, garment, or manual) |
| `GET /health` | Health check |

## Adding a brand

Add a CSV file to `data/size_charts/` with the same columns as the existing files. The app picks it up automatically. Record the source product link and date in each row.

## Branching

- `main`: stable code, changed only through pull requests
- `dev`: work in progress
- Every pull request should be reviewed by another team member before merge.

## Sprint status

| Sprint | Dates | Goal | Status |
|---|---|---|---|
| Sprint 1 | 03 Dec – 19 Dec 2026 | Research, product backlog, tech stack, project setup | Done |
| Sprint 2 | 19 Dec 2026 – 02 Jan 2027 | Proof of concept: photos in, measurements and size out | Done (accuracy not yet proven) |
| Sprint 3 | 02 Jan – 16 Jan 2027 | Live camera guide, photo checks, volunteer accuracy test, online deployment | Planned |

## Privacy

Photos are read into memory, measured, and discarded. They are never written to disk or stored. Volunteer test photos must not be committed to this repository.
