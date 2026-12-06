import numpy as np
import pandas as pd

# Original Gemini script, kept unchanged for comparison.
data = {
    "coach": ["Kalen DeBoer", "Bob Chesney", "Jake Dickert"],
    "fbs_win_pct": [0.767, 0.795, 0.638],
    "2026_win_pct": [0.750, 0.833, 0.923],
    "2026_sos_adj_rating": [18.43, 15.50, 18.11],
    "turnaround_delta": [0.0, 7.0, 3.0],
    "p4_playoff_pedigree": [10.0, 7.5, 6.5],
    "est_annual_cost_m": [12.5, 10.8, 6.5],
    "hs_recruiting_score": [8.5, 8.0, 6.5],
    "portal_efficiency": [7.0, 9.0, 9.2],
    "player_dev_wat": [-0.8, 2.6, 3.8],
}

df = pd.DataFrame(data).set_index("coach")
lower_is_better = {"est_annual_cost_m"}

norm_df = pd.DataFrame(index=df.index)
for col in df.columns:
    min_val, max_val = df[col].min(), df[col].max()
    if max_val == min_val:
        norm_df[col] = 0.5
    elif col in lower_is_better:
        norm_df[col] = (max_val - df[col]) / (max_val - min_val)
    else:
        norm_df[col] = (df[col] - min_val) / (max_val - min_val)

weights = {
    "fbs_win_pct": 0.15, "2026_win_pct": 0.10, "2026_sos_adj_rating": 0.15,
    "turnaround_delta": 0.10, "p4_playoff_pedigree": 0.10, "est_annual_cost_m": 0.05,
    "hs_recruiting_score": 0.10, "portal_efficiency": 0.10, "player_dev_wat": 0.15,
}

norm_df["composite_score"] = sum(norm_df[col] * w for col, w in weights.items())

print("=== UPDATED BASELINE COMPOSITE SCORES (0 to 1) ===")
print(norm_df[["composite_score"]].sort_values(by="composite_score", ascending=False).round(3))

np.random.seed(42)
n_simulations = 10000
metrics = list(weights.keys())
random_weights = np.random.dirichlet(np.ones(len(metrics)), size=n_simulations)
score_matrix = norm_df[metrics].values @ random_weights.T
winners = np.argmax(score_matrix, axis=0)
win_rates = pd.Series(winners).value_counts(normalize=True).sort_index()
win_rates.index = [df.index[i] for i in win_rates.index]

print("\n=== UPDATED MONTE CARLO SENSITIVITY (10,000 Scenarios) ===")
for coach, rate in win_rates.sort_values(ascending=False).items():
    print(f"{coach:15s}: {rate:.1%}")
