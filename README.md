# 🌱 Smart Crop Advisor

A web app that helps farmers answer two questions: **what should I grow, and how much can I harvest?**

It uses machine learning trained on 2,200 soil samples and 19,689 real harvest records from India (1997 to 2020).

**🔗 Live demo: [smart-crop-advisor-nine.vercel.app](https://smart-crop-advisor-nine.vercel.app)**

![Find a crop page](docs/find-a-crop.jpg)

## What it does

- **Finds the best crop.** Enter 7 soil and weather readings and get the best match out of 22 crops.
- **Shows why.** A chart compares each of your readings with the range that crop usually grows in.
- **Says no when it should.** Extreme conditions get a warning, not a crop.
- **Estimates the harvest.** Pick a crop, season and state to see the yield per hectare and in total.
- **Shows the top 3 crops.** See which crops give the highest yield for your state and season.
- **Keeps your past results.** They are saved in your browser, and you can download them as a CSV file.
- **Works on phones** and has a dark mode.

| Estimate harvest | Dark mode |
|---|---|
| ![Estimate harvest page](docs/harvest.jpg) | ![Dark mode](docs/dark-mode.jpg) |

<p align="center">
  <img src="docs/phone-crop.jpg" width="240" alt="Find a crop on a phone">
  &nbsp;&nbsp;
  <img src="docs/phone-harvest.jpg" width="240" alt="Top 3 crops on a phone in dark mode">
</p>

## Model scores

Both models were tested on 20% of the data, which they never saw during training.

### 1. Crop recommendation (Random Forest classifier)

| Score | Value | In simple words |
|---|---|---|
| **Accuracy** | **99.55%** | 438 of 440 test samples were right |
| **Precision** | **99.57%** | when it names a crop, it is almost always right |
| **Recall** | **99.55%** | it finds almost every sample of each crop |
| **F1 score** | **99.55%** | precision and recall combined |
| Top 3 accuracy | 100% | the right crop was always in its top 3 |
| 5-fold cross-validation | 99.55% ± 0.32% | the score stays the same on different splits |

Precision, recall and F1 are averaged over all 22 crops. The two mistakes were a black gram sample called maize, and a rice sample called jute.

**Which readings matter most:** rainfall (23%), humidity (23%), potassium (18%), phosphorus (15%), nitrogen (10%), temperature (7%), pH (5%).

### 2. Harvest estimate (Random Forest regressor)

This model predicts a number, not a class, so accuracy and F1 score do not apply. These scores are used instead:

| Score | All crops | Crops counted in tonnes | In simple words |
|---|---|---|---|
| **R²** | **0.965** | **0.783** | how much of the variation it explains (1 is perfect) |
| **Median error** | 0.39 | **0.38 t/ha** | half of the estimates were closer than this |
| **MAE** | 11.45 | **1.14 t/ha** | average error |
| **RMSE** | 167.25 | **5.50 t/ha** | like MAE, but big mistakes count more |

**Why two columns?** The data counts coconut in nuts (thousands per hectare), and cotton, jute and mesta in bales. Coconut's huge numbers make the overall R² look better than it is, so the tonnes column is the fair one to judge.

**What could be better:** without coconut, simply averaging past yields for each crop and state scores R² 0.885, and this model scores 0.784. Training on log yield is the next thing to try.

## Boundary value analysis

A Random Forest always names some crop, even for impossible conditions. Before this check, 55 °C still gave "rice". Now the app compares every value with the lowest and highest ones recorded in the data, and only shows a crop if **all 7 readings** are inside that crop's recorded range.

| Conditions | Result |
|---|---|
| Inside a crop's recorded range, or exactly on its limit | The crop is shown |
| Beyond the range of all 22 crops | **Extreme conditions**, with the readings that are out of range |
| Each reading is normal, but no crop was recorded with all 7 together | **No suitable crop** |
| Not possible, such as pH 20 | Asks you to check the value |
| Harvest: the crop has no records in that state, such as coconut in Punjab | **Not grown in this state**, with the states that do grow it |
| Harvest: area, rain, fertilizer or pesticide beyond the crop's records | **Extreme conditions**, with no estimate |

`test_app.py` tests each limit, just inside it and just outside it, for every crop: **2,232 boundary cases, all passing**. It also checks all 1,650 crop and state pairs. For example, temperature across all crops:

| Temperature | 8.79 °C | 8.8 °C | 8.81 °C | 43.69 °C | 43.7 °C | 43.71 °C |
|---|---|---|---|---|---|---|
| Inside the limits? | No | Yes | Yes | Yes | Yes | No |

**The trade-off:** the check is strict. All 2,200 samples in the data still get a crop, but in 5-fold testing about 6% of samples the limits had not seen got no crop, because they sat just past an edge. The model scores above are for the model alone, without this check.

## Built with

| Part | Tools |
|---|---|
| Machine learning | Python, scikit-learn, pandas, NumPy |
| API | FastAPI, Pydantic |
| Website | HTML, CSS and JavaScript (no framework) |
| Hosting | Vercel |

## Run it on your computer

You need Python 3.12.

```bash
git clone https://github.com/itzRahulanand/smart-crop-advisor.git
cd smart-crop-advisor

python3 -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

uvicorn app.main:app --reload
```

Then open **http://localhost:8000**. Opening `index.html` directly will not work, because the page needs the API.

```bash
python train.py       # optional: train both models again and print the scores
python test_app.py    # optional: run the checks, including the boundary cases
```

## How it works

1. **Training.** `train.py` reads the two CSV files, trains both models and saves them in `models/`.
2. **API.** `app/main.py` loads the models once, checks every request, and sends back the prediction.
3. **Website.** `public/index.html` sends your readings to the API and draws the results.

A Random Forest is a group of decision trees. For crops, the trees vote and the confidence is their share of the vote. For yield, their answers are averaged.

## API

| Method | Path | What it does |
|---|---|---|
| GET | `/api/health` | checks that the server is running |
| GET | `/api/options` | lists the crops, seasons, states and model scores |
| POST | `/api/recommend` | returns the best crop, the top 3 and the usual ranges, or says the conditions are extreme |
| POST | `/api/yield` | returns the yield, the total and the top 3 crops, or says the conditions are extreme |

```bash
curl -X POST http://localhost:8000/api/recommend -H "Content-Type: application/json" \
  -d '{"N":90,"P":42,"K":43,"temperature":20.9,"humidity":82,"ph":6.5,"rainfall":203}'
```

You can also try it in the browser at `http://localhost:8000/docs`.

## Project files

```
smart-crop-advisor/
├── app/main.py        the API
├── public/            the website and its photos
├── models/            trained models and their details
├── data/              the two datasets
├── docs/              screenshots
├── train.py           trains the models
├── test_app.py        checks the top 3 and the boundary cases
├── vercel.json        hosting settings
└── requirements.txt   Python packages
```

## Good to know

- The top 3 ranks crops by weight, not price. Heavy crops such as sugarcane come first where they are grown.
- It only ranks crops with at least 3 past records for that state and season.
- 12 of the 22 recommended crops have harvest data. The app says so when a crop has none.
- The crop data's rainfall (20 to 300 mm) is not yearly, but the harvest model needs yearly rainfall, so enter that separately.
- Results come from past data. Check local advice before planting.

## Credits

- Crop data: [Harvestify](https://github.com/Gladiator07/Harvestify)
- Harvest data: "Crop Yield in Indian States" (Kaggle), copy from [Ml-Agri](https://github.com/RamNaresh-2007/Ml-Agri)
- Photos (CC0): [tea rows](https://wordpress.org/photos/photo/99369d7420/) and [leaves](https://wordpress.org/photos/photo/2146aeda6d/) from the WordPress Photo Directory

---

Built by **Rahul Anand** · [GitHub](https://github.com/itzRahulanand)
