#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn.model_selection as skm

np.random.seed(0)

#Load data
scores_path = "spreadspoke_scores.csv"
teams_path  = "nfl_teams.csv"

df  = pd.read_csv(scores_path)
tm  = pd.read_csv(teams_path)

#Define target early 
df["score_diff"] = df["score_home"] - df["score_away"]

#Keep a small numeric starter feature
base_cols = [
    "spread_favorite",
    "over_under_line", 
    "weather_temperature",
    "weather_wind_mph",
    "weather_humidity",
]

# Light coercion for over/under (some entries may be strings)
df["over_under_line"] = pd.to_numeric(df["over_under_line"], errors="coerce")

#Build X, y, and apply NA mask
X = df[base_cols].copy()
y = df["score_diff"].copy()
mask = X.notna().all(axis=1) & y.notna()
X = X[mask]
y = y[mask]

#Singlesplit reused by all models
X_train, X_test, y_train, y_test = skm.train_test_split(
    X, y, test_size=0.2, random_state=0
)

print("Shape (X_train, X_test):", X_train.shape, X_test.shape)
print("Shape (y_train, y_test):", y_train.shape, y_test.shape)
print("\nMissing (after mask) by column:\n", X.isna().sum())


plt.figure(figsize=(6,4))
plt.hist(y_train, bins=30)
plt.title("Score Differential (Training Set)")
plt.xlabel("score_diff (home - away)")
plt.ylabel("Count")
plt.tight_layout()
plt.show()


# In[2]:


import numpy as np
import pandas as pd
import sklearn.model_selection as skm

#Merge team metadata for home/away to get divisions/conferences
tm_home = tm[[
    "team_name", "team_id",
    "team_division", "team_conference",
    "team_division_pre2002", "team_conference_pre2002"
]].rename(columns={
    "team_name":"team_home",
    "team_id":"home_id",
    "team_division":"home_div",
    "team_conference":"home_conf",
    "team_division_pre2002":"home_div_pre2002",
    "team_conference_pre2002":"home_conf_pre2002"
})

tm_away = tm[[
    "team_name", "team_id",
    "team_division", "team_conference",
    "team_division_pre2002", "team_conference_pre2002"
]].rename(columns={
    "team_name":"team_away",
    "team_id":"away_id",
    "team_division":"away_div",
    "team_conference":"away_conf",
    "team_division_pre2002":"away_div_pre2002",
    "team_conference_pre2002":"away_conf_pre2002"
})

df = df.merge(tm_home, on="team_home", how="left")
df = df.merge(tm_away, on="team_away", how="left")

#Choose era-appropriate divisions/conferences (pre-2002 vs modern)
use_pre2002 = df["schedule_season"] < 2002
df["home_div_eff"] = np.where(use_pre2002, df["home_div_pre2002"], df["home_div"])
df["away_div_eff"] = np.where(use_pre2002, df["away_div_pre2002"], df["away_div"])
df["home_conf_eff"] = np.where(use_pre2002, df["home_conf_pre2002"], df["home_conf"])
df["away_conf_eff"] = np.where(use_pre2002, df["away_conf_pre2002"], df["away_conf"])

#Clean favorite code and create "home_is_favorite" flag
fav = df["team_favorite_id"].astype(str).str.upper().str.strip()
is_pick = fav.isin({"PICK", "PK", "PICKEM", "PICK'EM"})
df["home_is_favorite"] = np.where(is_pick, np.nan, (fav == df["home_id"].str.upper()).astype(int))

#Same-division flag
df["same_division"] = (df["home_div_eff"] == df["away_div_eff"]).astype(float)
# Ensure stadium_neutral is numeric 0/1
df["stadium_neutral"] = df["stadium_neutral"].astype(float)

#Rebuild X
feature_cols = [
    "spread_favorite",
    "over_under_line",
    "weather_temperature",
    "weather_wind_mph",
    "weather_humidity",
    "stadium_neutral",
    "home_is_favorite",
    "same_division"
]

#NA handling
X = df[feature_cols].copy()
y = df["score_diff"].copy()
mask = X.notna().all(axis=1) & y.notna()
X = X[mask]
y = y[mask]

#Re-split
X_train, X_test, y_train, y_test = skm.train_test_split(
    X, y, test_size=0.2, random_state=0
)

print("Features now:", feature_cols)
print("Shapes (train/test):", X_train.shape, X_test.shape)


# In[3]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

#Descriptive statistics on train
desc = pd.DataFrame({
    "mean":   X_train.mean(),
    "std":    X_train.std(),
    "min":    X_train.min(),
    "median": X_train.median(),
    "max":    X_train.max()
})
print("Descriptive statistics (training predictors):")
print(desc.round(2))

#Histograms for each predictor
for col in X_train.columns:
    plt.figure(figsize=(5,3))
    plt.hist(X_train[col].dropna(), bins=30)
    plt.title(f"{col} (Training Set)")
    plt.xlabel(col); plt.ylabel("Count")
    plt.tight_layout(); plt.show()

#Key relationship: spread vs score differential
plt.figure(figsize=(6,4))
plt.scatter(X_train["spread_favorite"], y_train, s=10)
#least-squares fit line
z = np.polyfit(X_train["spread_favorite"], y_train, 1)
xline = np.linspace(X_train["spread_favorite"].min(), X_train["spread_favorite"].max(), 100)
plt.plot(xline, z[0]*xline + z[1])
plt.title("Score Differential vs. Point Spread (Train)")
plt.xlabel("spread_favorite"); plt.ylabel("score_diff (home - away)")
plt.tight_layout(); plt.show()

corr = np.corrcoef(X_train["spread_favorite"], y_train)[0,1]
print(f"Corr(spread_favorite, score_diff) = {corr:.3f}")


# In[4]:


import statsmodels.formula.api as smf
from sklearn.metrics import mean_absolute_error, mean_squared_error
import numpy as np
import matplotlib.pyplot as plt

#Train dataframe for formula OLS
df_tr = X_train.copy()
df_tr["score_diff"] = y_train.values

#Formula
final_formula = (
    "score_diff ~ spread_favorite + I(spread_favorite**2) + "
    "over_under_line + weather_temperature + weather_wind_mph + "
    "weather_humidity + stadium_neutral + home_is_favorite + same_division"
)

#Fit on train
ols_final = smf.ols(formula=final_formula, data=df_tr).fit()

#Evaluate on test
df_te = X_test.copy()
df_te["score_diff"] = y_test.values
y_pred = ols_final.predict(df_te)

mae_poly  = mean_absolute_error(y_test, y_pred)
rmse_poly = np.sqrt(mean_squared_error(y_test, y_pred))
print(f"Polynomial OLS (quadratic) — Test MAE: {mae_poly:.3f}, RMSE: {rmse_poly:.3f}")

#Residuals vs fitted
fitted = ols_final.fittedvalues
resid  = ols_final.resid
plt.figure(figsize=(6,4))
plt.scatter(fitted, resid, s=10)
plt.axhline(0, color="k", lw=1)
plt.title("Residuals vs Fitted (Polynomial OLS, quadratic)")
plt.xlabel("Fitted values"); plt.ylabel("Residuals")
plt.tight_layout(); plt.show()


# In[5]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_absolute_error, mean_squared_error

#Get candidate pruning alphas from the training set
path = DecisionTreeRegressor(random_state=0).cost_complexity_pruning_path(X_train, y_train)
alphas = np.unique(path.ccp_alphas)
# keep a small subset of alphas
alpha_grid = np.quantile(alphas, np.linspace(0.05, 0.95, 12))

#GridSearchCV over ccp_alpha
param_grid = {
    "ccp_alpha": alpha_grid,
    "max_depth": [None, 6, 10],
    "min_samples_leaf": [1, 3],
}

grid = skm.GridSearchCV(
    estimator=DecisionTreeRegressor(random_state=0),
    param_grid=param_grid,
    scoring="neg_mean_squared_error",
    cv=5,
)
grid.fit(X_train, y_train)

best_tree = grid.best_estimator_
print("Best params:", grid.best_params_)

#Evaluate on test
y_pred_tree = best_tree.predict(X_test)
mae_tree  = mean_absolute_error(y_test, y_pred_tree)
rmse_tree = np.sqrt(mean_squared_error(y_test, y_pred_tree))
print(f"Decision Tree — Test MAE: {mae_tree:.3f}, RMSE: {rmse_tree:.3f}")

#Feature importances
importances = pd.Series(best_tree.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\nFeature importances:\n", importances.round(3))

#Tree snapshot
plt.figure(figsize=(10,6))
plot_tree(
    best_tree,
    feature_names=X_train.columns.tolist(),
    filled=True,
    max_depth=3,
    rounded=True,
    fontsize=8,
)
plt.title("Pruned Decision Tree (top 3 levels)")
plt.tight_layout()
plt.show()


# In[6]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import sklearn.model_selection as skm 

# Smaller grid to finish quick
param_grid = {
    "n_estimators": [200, 500],
    "max_depth": [None, 10],
    "min_samples_leaf": [1, 3],
    "max_features": ["sqrt"],
}

# parallelize tree building and CV folds
rf = RandomForestRegressor(random_state=0, n_jobs=-1)
grid = skm.GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    scoring="neg_mean_squared_error",
    cv=5,
    n_jobs=-1,
    verbose=2,
)
print("Fitting Random Forest grid...")
grid.fit(X_train, y_train)
print("Done.\n")

best_rf = grid.best_estimator_
print("Best RF params:", grid.best_params_)

y_pred_rf = best_rf.predict(X_test)
mae_rf  = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
print(f"Random Forest — Test MAE: {mae_rf:.3f}, RMSE: {rmse_rf:.3f}")

rf_imp = pd.Series(best_rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print("\nRF feature importances:\n", rf_imp.round(3))

plt.figure(figsize=(6,4))
rf_imp.plot(kind="bar")
plt.title("Random Forest Feature Importances")
plt.ylabel("Importance")
plt.tight_layout(); plt.show()


# In[7]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

#Baseline prediction
def signed_spread_pred(X):
    sp = X["spread_favorite"].values
    homefav = X["home_is_favorite"].values
    return np.where(homefav == 1, sp, -sp)

y_pred_base = signed_spread_pred(X_test)

#Model predictions
# Polynomial OLS
df_te = X_test.copy()
df_te["score_diff"] = y_test.values
y_pred_poly  = ols_final.predict(df_te)

# Pruned Decision Tree
y_pred_tree  = best_tree.predict(X_test)

# Random Forest
y_pred_rf    = best_rf.predict(X_test)

#Metrics table
def eval_preds(y_true, yhat):              #maybe I am not that bad at coding after all haha
    mae  = mean_absolute_error(y_true, yhat)
    rmse = np.sqrt(mean_squared_error(y_true, yhat))
    return mae, rmse

rows = []
rows.append(("Baseline (signed spread)",) + eval_preds(y_test, y_pred_base))
rows.append(("Polynomial OLS (quadratic)",) + eval_preds(y_test, y_pred_poly))
rows.append(("Decision Tree (pruned)",)     + eval_preds(y_test, y_pred_tree))
rows.append(("Random Forest (bagging)",)    + eval_preds(y_test, y_pred_rf))

results = pd.DataFrame(rows, columns=["Model", "MAE", "RMSE"]).set_index("Model")
print(results.round(3))

#RMSE bar chart
plt.figure(figsize=(6,4))
results["RMSE"].plot(kind="bar")
plt.ylabel("RMSE (test)")
plt.title("Test RMSE by Model")
plt.tight_layout(); plt.show()

#Predicted vs Actual for the best model
best_name = results["RMSE"].idxmin()
pred_map  = {
    "Baseline (signed spread)": y_pred_base,
    "Polynomial OLS (quadratic)": y_pred_poly,
    "Decision Tree (pruned)": y_pred_tree,
    "Random Forest (bagging)": y_pred_rf,
}
y_pred_best = pred_map[best_name]

plt.figure(figsize=(6,4))
plt.scatter(y_test, y_pred_best, s=10)
low, high = y_test.min(), y_test.max()
plt.plot([low, high], [low, high])
plt.xlabel("Actual score_diff"); plt.ylabel("Predicted score_diff")
plt.title(f"Predicted vs Actual — {best_name}")
plt.tight_layout(); plt.show()


# In[ ]:





# In[ ]:




