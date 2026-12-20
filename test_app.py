"""Quick checks for the API logic, including boundary value analysis. Run:  python test_app.py"""
import csv

from app.main import ALL_CROPS_LIMITS, READINGS, SoilInput, YieldInput, metadata, predict_yield, recommend


def ask(crop, season, state):
    return predict_yield(YieldInput(crop=crop, season=season, state=state, area=1000, rainfall=1200, fertilizer=130000, pesticide=260))


# Every state and season: at most 3 crops, best first, all grown there, none counted in nuts or bales
for state, seasons in metadata["grown"].items():
    for season, grown in seasons.items():
        top = ask("Rice", season, state)["top_crops"]
        yields = [t["yield_per_hectare"] for t in top]
        assert len(top) <= min(3, len(grown)), (state, season)
        assert yields == sorted(yields, reverse=True), (state, season)
        assert all(t["crop"] in grown and t["crop"] not in metadata["units"] for t in top), (state, season)

# A crop outside the top 3 still gets its own yield, in the right unit
jute = ask("Jute", "Kharif", "West Bengal")
assert jute["unit"] == "bales" and jute["yield_per_hectare"] > 0

# A season with no records in that state gives an empty list, not an error
missing = next((st, se) for st in metadata["states"] for se in metadata["seasons"] if se not in metadata["grown"].get(st, {}))
assert ask("Rice", missing[1], missing[0])["top_crops"] == []

# ---------- Boundary value analysis: on each limit, just inside it and just outside it ----------
STEP, cases = 0.01, 0

# Crops: vary one reading at a time and keep the other six in the middle of that crop's range
for crop, limits in metadata["crop_limits"].items():
    middle = {f: (low + high) / 2 for f, (low, high) in limits.items()}
    assert recommend(SoilInput(**middle))["status"] == "ok", crop
    for f, (low, high) in limits.items():
        for value in (low, low + STEP, high - STEP, high):
            assert recommend(SoilInput(**{**middle, f: value}))["status"] == "ok", (crop, f, value)
            cases += 1
        for value in (low - STEP, high + STEP):
            if value < 0 or (f == "humidity" and value > 100):
                continue  # impossible, so Pydantic rejects it before it gets here
            result = recommend(SoilInput(**{**middle, f: value}))
            assert result["crop"] != crop, (crop, f, value)
            beyond_all = not ALL_CROPS_LIMITS[f][0] <= value <= ALL_CROPS_LIMITS[f][1]
            assert (result["status"] == "extreme") == beyond_all, (crop, f, value)
            cases += 1

# Harvests: the same for area, rain, and fertilizer and pesticide per hectare
for crop, limits in metadata["yield_limits"].items():
    middle = {f: (low + high) / 2 for f, (low, high) in limits.items()}
    for f, (low, high) in limits.items():
        for value, expected in ((low, "ok"), (low + STEP, "ok"), (high - STEP, "ok"), (high, "ok"), (low - STEP, "extreme"), (high + STEP, "extreme")):
            v = {**middle, f: value}
            body = YieldInput(crop=crop, season="Kharif", state=metadata["crop_states"][crop][0], area=v["area"], rainfall=v["rainfall"],
                              fertilizer=v["fertilizer"] * v["area"], pesticide=v["pesticide"] * v["area"])
            result = predict_yield(body)
            assert result["status"] == expected and (expected == "ok" or "yield_per_hectare" not in result), (crop, f, value)
            cases += 1

# Every crop in every state: an estimate only where the crop has records
with open("data/crop_yield.csv") as f:
    recorded = {(row["Crop"].strip(), row["State"].strip()) for row in csv.DictReader(f)}
for crop, limits in metadata["yield_limits"].items():
    v = {f: (low + high) / 2 for f, (low, high) in limits.items()}
    for state in metadata["states"]:
        result = predict_yield(YieldInput(crop=crop, season="Kharif", state=state, area=v["area"], rainfall=v["rainfall"],
                                          fertilizer=v["fertilizer"] * v["area"], pesticide=v["pesticide"] * v["area"]))
        assert result["status"] == ("ok" if (crop, state) in recorded else "not_grown"), (crop, state)
        assert ("yield_per_hectare" in result) == (result["status"] == "ok"), (crop, state)

# Extreme conditions never give a crop
normal = dict(N=90, P=42, K=43, temperature=20.9, humidity=82, ph=6.5, rainfall=203)
for change in (dict.fromkeys(READINGS, 0), dict(temperature=55), dict(temperature=-20), dict(N=300), dict(ph=0), dict(ph=14), dict(rainfall=5000)):
    result = recommend(SoilInput(**{**normal, **change}))
    assert result["status"] == "extreme" and result["crop"] is None, change

# Every real sample still gets a crop
with open("data/crop_recommendation.csv") as f:
    for row in csv.DictReader(f):
        assert recommend(SoilInput(**{name: float(row[name]) for name in READINGS}))["status"] == "ok", row

print(f"All checks passed, including {cases} boundary cases")
