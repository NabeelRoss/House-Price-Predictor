import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

PLOTS_DIR = os.path.join('static', 'plots')
MODELS_DIR = 'models'
BEST_MODEL_PATH = os.path.join(MODELS_DIR, 'best_model.joblib')

os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# 1) Load dataset
cal = fetch_california_housing(as_frame=True)
df = cal.frame.copy()

# 2) Features
features = [
    'MedInc','HouseAge','AveRooms','AveBedrms','Population','AveOccup','Latitude','Longitude',
    'RoomsPerHousehold','BedsPerRoom'
]

# Add engineered features
df['RoomsPerHousehold'] = df['AveRooms'] / np.maximum(df['AveOccup'], 1)
df['BedsPerRoom'] = df['AveBedrms'] / np.maximum(df['AveRooms'], 1)

X = df[features]
y = df['MedHouseVal']

# 3) Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4) Define two simple models
linreg = Pipeline([
    ('scaler', StandardScaler()),
    ('model', LinearRegression())
])

rf = Pipeline([
    ('scaler', StandardScaler(with_mean=False)),  # scaler before RF is optional
    ('model', RandomForestRegressor(n_estimators=200, random_state=42))
])

# 5) Fit models
linreg.fit(X_train, y_train)
rf.fit(X_train, y_train)

# 6) Evaluate
models = {'LinearRegression': linreg, 'RandomForest': rf}
results = []
for name, model in models.items():
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    results.append((name, mae, r2))

# Choose best by MAE
best_name, best_mae, best_r2 = sorted(results, key=lambda t: t[1])[0]
best_model = models[best_name]

# 7) Persist best model
joblib.dump({
    'pipeline': best_model,
    'features': features,
    'target': 'MedHouseVal',
    'metrics': {'mae': best_mae, 'r2': best_r2},
    'best': best_name
}, BEST_MODEL_PATH)

print(f"Saved {best_name} to {BEST_MODEL_PATH} | MAE={best_mae:.3f} | R2={best_r2:.3f}")

# 8) Visualizations
# 8a) Feature histograms
fig1, axes = plt.subplots(nrows=2, ncols=5, figsize=(14, 6))
axes = axes.ravel()
for i, col in enumerate(features):
    axes[i].hist(df[col].values, bins=30)
    axes[i].set_title(col)
fig1.tight_layout()
fig1.savefig(os.path.join(PLOTS_DIR, 'feature_hist.png'), dpi=130)
plt.close(fig1)

# 8b) Correlation matrix
corr = df[features + ['MedHouseVal']].corr().to_numpy()
labels = features + ['MedHouseVal']
fig2 = plt.figure(figsize=(7,6))
plt.imshow(corr, interpolation='nearest', aspect='auto')
plt.xticks(range(len(labels)), labels, rotation=90)
plt.yticks(range(len(labels)), labels)
plt.colorbar()
plt.title('Correlation Matrix')
plt.tight_layout()
fig2.savefig(os.path.join(PLOTS_DIR, 'corr_matrix.png'), dpi=130)
plt.close(fig2)

# 8c) Predicted vs True
y_pred_best = best_model.predict(X_test)
fig3 = plt.figure(figsize=(6,6))
plt.scatter(y_test, y_pred_best, alpha=0.5)
miny = float(np.min([y_test.min(), y_pred_best.min()]))
maxy = float(np.max([y_test.max(), y_pred_best.max()]))
plt.plot([miny, maxy], [miny, maxy])
plt.xlabel('True MedHouseVal ($100k)')
plt.ylabel('Predicted MedHouseVal ($100k)')
plt.title(f'Predicted vs True — {best_name}')
plt.tight_layout()
fig3.savefig(os.path.join(PLOTS_DIR, 'y_pred_vs_true.png'), dpi=130)
plt.close(fig3)
