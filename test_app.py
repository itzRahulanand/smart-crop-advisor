"""Quick checks for the API logic. Run:  python test_app.py"""
from app.main import YieldInput, metadata, predict_yield


def ask(crop, season, state):
    return predict_yield(YieldInput(crop=crop, season=season, state=state, area=1000, rainfall=1200, fertilizer=130000, pesticide=260))


# Every state and season: at most 3 crops, best first, all grown there, none counted in nuts or bales
for state, seasons in metadata["grown"].items():
    for season, grown in seasons.items():
        top = ask("Rice", season, state)["top_crops"]
        yields = [t["yield_per_hectare"] for t in top]
        assert len(top) == min(3, len(grown)), (state, season)
        assert yields == sorted(yields, reverse=True), (state, season)
        assert all(t["crop"] in grown and t["crop"] not in metadata["units"] for t in top), (state, season)

# A crop outside the top 3 still gets its own yield, in the right unit
jute = ask("Jute", "Kharif", "West Bengal")
assert jute["unit"] == "bales" and jute["yield_per_hectare"] > 0

# A season with no records in that state gives an empty list, not an error
missing = next((st, se) for st in metadata["states"] for se in metadata["seasons"] if se not in metadata["grown"].get(st, {}))
assert ask("Rice", missing[1], missing[0])["top_crops"] == []
print("All checks passed")
