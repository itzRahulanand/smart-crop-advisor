# 🌱 Smart Crop Advisor

An ML web app that helps farmers decide **what to grow** and **how much they can expect to harvest**.

1. **Crop recommendation (classification):** enter soil nutrients (N, P, K, pH) and weather (temperature, humidity, rainfall), and the app recommends the best of 22 crops, with its top 3 matches.
2. **Yield prediction (regression):** enter crop, season, state, area, rainfall, fertilizer and pesticide, and the app predicts yield per hectare and total production.

The two are linked. After a recommendation, click **"Estimate harvest"**. The harvest form opens with the crop and rainfall already filled in.

**Live demo:** https://YOUR-PROJECT.vercel.app *(add after deploying)*

## Tech stack

| Part | Tools |
|---|---|
| Machine learning | scikit-learn (Random Forest), joblib, pandas (training only) |
| Backend | Python, FastAPI, Pydantic, running as a Vercel serverless function |
| Frontend | One HTML page with plain CSS and JavaScript (`fetch`), no build step |
| Storage | Browser `localStorage` for prediction history. No database, no login |
| Hosting | Vercel |

## Model scores

Measured on a 20% test split that the models never saw while training.

| Model | Data | Score |
|---|---|---|
| Crop recommendation, `RandomForestClassifier` | 2,200 soil samples, 22 crops | **99.55% accuracy** |
| Yield prediction, `RandomForestRegressor` | 19,689 harvest records, 55 crops, 30 states | **R² = 0.965** |

Model files: `crop_model.pkl` 0.49 MB, `yield_model.pkl` 4.15 MB (joblib, compress=3).

## Project structure

```
smart-crop-advisor/
├── app/main.py            FastAPI app (Vercel detects app/main.py automatically)
├── public/index.html      the whole frontend, served by Vercel's CDN
├── models/                trained models + metadata.json (committed)
├── data/                  the two CSV datasets
├── train.py               trains both models and writes models/
├── requirements.txt       runtime packages (pinned), installed by Vercel
├── requirements-dev.txt   extra packages for training and local runs
├── .python-version        Python 3.12
└── .vercelignore          keeps data and training files out of the deployment
```

## Run it locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

python train.py                    # optional: models/ is already committed
uvicorn app.main:app --reload      # then open http://localhost:8000
```

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/api/health` | `{"status": "ok"}` |
| GET | `/api/options` | dropdown values (crops, seasons, states) and model scores |
| POST | `/api/recommend` | body `N, P, K, temperature, humidity, ph, rainfall`. Returns the best crop, top 3 with probabilities, and whether yield prediction is available |
| POST | `/api/yield` | body `crop, season, state, area, rainfall, fertilizer, pesticide`. Returns yield per hectare and total production |

```bash
curl -X POST http://localhost:8000/api/recommend -H "Content-Type: application/json" \
  -d '{"N":90,"P":42,"K":43,"temperature":20.9,"humidity":82,"ph":6.5,"rainfall":203}'
```

## How it works

1. **Training (`train.py`).** pandas reads both CSVs.
   - The crop model is a Random Forest: 100 decision trees that each vote for a crop. The crop with the most votes wins, and the share of votes is the confidence.
   - The yield model is a Random Forest regressor that averages the trees' predictions. Crop, season and state are text, so a `OneHotEncoder` turns them into 0/1 columns. It sits inside a scikit-learn `Pipeline`, so the saved model accepts raw text like `"Rice"`.
   - Both models are saved with joblib, plus a `metadata.json` holding the dropdown options, the scores and the crop-name mapping.
2. **API (`app/main.py`).** FastAPI loads the models once when the server starts. Pydantic checks every request (for example, pH must be between 0 and 14) and returns a clear error if a value is wrong. pandas isn't needed at runtime, so the deployed function stays small.
3. **Linking the models.** The datasets name crops differently: `rice` vs `Rice`, and `chickpea` vs `Gram` (the Indian name). `train.py` matches names ignoring capitalisation, plus a short alias list (chickpea → Gram, lentil → Masoor, pigeonpeas → Arhar/Tur…). 12 of the 22 recommended crops have yield data. For the other 10 (mostly fruits and coffee), the app says yield data isn't available.
4. **Frontend (`public/index.html`).** Plain JavaScript calls the API with `fetch`. The field drawing (SVG) follows the readings: temperature sets the sky, rainfall the rain, pH the soil colour, and N, P and K the grains in the soil. The recommended crop then grows in it. History is saved in the browser's `localStorage`, because a serverless function can't keep files between requests. It can be downloaded as CSV.
5. **Deployment.** Vercel detects FastAPI from `requirements.txt` and `app/main.py`, installs the pinned packages, and runs the app as a serverless function. Files in `public/` are served from Vercel's CDN.

## Data sources and limits

- Crop recommendation data: [Harvestify](https://github.com/Gladiator07/Harvestify) (2,200 rows).
- Crop yield data: "Crop Yield in Indian States" (Kaggle, 1997–2020), copy from [RamNaresh-2007/Ml-Agri](https://github.com/RamNaresh-2007/Ml-Agri).
- Coconut yield is counted in **nuts** per hectare in the source data, not tonnes. The app labels it that way.
- The recommendation dataset's rainfall (20–300 mm) is not yearly, while the yield model uses annual rainfall (300–6,500 mm). The prefilled value is a starting point to adjust.

---

Built by Rahul Anand · [github.com/itzRahulanand](https://github.com/itzRahulanand)
