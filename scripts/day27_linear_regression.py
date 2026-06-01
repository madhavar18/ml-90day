import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# -- LOAD DATA --
housing = fetch_california_housing()
X = pd.DataFrame(housing.data, columns=housing.feature_names)
y = pd.Series(housing.target, name='MedHouseValue')

print("Dataset shape: ", X.shape)
print("Target range: ${:.2f}k to ${:.2f}k".format(y.min()*100, y.max()*100))
print("\nFeatures: ")
print(X.describe().round(2))

# ── UNDERSTAND THE FEATURES ───────────────────────────────────────────
# MedInc:    median income in block group (in tens of thousands)
# HouseAge:  median house age in years
# AveRooms:  average number of rooms per household
# AveBedrms: average number of bedrooms per household
# Population: block group population
# AveOccup:  average household members
# Latitude:  latitude of block group
# Longitude: longitude of block group

# ── TRAIN/TEST SPLIT ──────────────────────────────────────────────────
# WHY split: if you evaluate on the same data you trained on,
# the model can memorise the data and get perfect score on training
# but fail on new houses it has never seen.
# Test set = data the model never sees during training = honest evaluation
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTraining samples: {len(X_train)}")
print(f"Test samples: {len(X_test)}")

# ── FEATURE SCALING ───────────────────────────────────────────────────
# WHY scale: gradient descent moves in the direction of steepest descent
# If feature A is 0-1 and feature B is 0-10000, the gradient landscape
# is extremely elongated — gradient descent zigzags slowly
# After scaling: all features are mean=0, std=1 — gradient descent is efficient
#
# CRITICAL: fit scaler on TRAINING data only
# Then transform BOTH train and test with the same scaler
# WHY: if you fit on all data, test data influences the scaling
# That is called data leakage — your evaluation becomes dishonest
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train) # learns mean/std from training data
X_test_scaled = scaler.transform(X_test) # uses training mean/std on test data

# ── TRAIN LINEAR REGRESSION ───────────────────────────────────────────
# sklearn's LinearRegression uses the normal equation (closed form solution)
# It does NOT use gradient descent — for small datasets, closed form is faster
# Gradient descent is used when dataset is too large for normal equation
model = LinearRegression()
model.fit(X_train_scaled, y_train)

# ── EXAMINE COEFFICIENTS ─────────────────────────────────────────────
print("\n-- Model Coefficients --")
coefficients = pd.Series(model.coef_, index=housing.feature_names)
print(coefficients.sort_values(ascending=False).round(4))
print(f"Intercept: {model.intercept_:.4f}")

# WHY examine coefficients:
# Positive coefficient = feature increases → price increases
# Negative coefficient = feature increases → price decreases
# Magnitude = how much price changes per unit change in feature (after scaling)
# MedInc should have the largest positive coefficient (higher income = higher prices)

# ── EVALUATE ──────────────────────────────────────────────────────────
y_train_pred = model.predict(X_train_scaled)
y_test_pred = model.predict(X_test_scaled)

def evaluate(actual, predicted, dataset_name):
    mse = mean_squared_error(actual, predicted)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(actual, predicted)
    r2 = r2_score(actual, predicted)
    print(f"\n── {dataset_name} Performance ──")
    print(f"MSE:  {mse:.4f}")
    print(f"RMSE: {rmse:.4f}  (${rmse * 100:.1f}k average error)")
    print(f"MAE:  {mae:.4f}   (${mae * 100:.1f}k average error)")
    print(f"R²:   {r2:.4f}    (explains {r2 * 100:.1f}% of price variation)")
    return mse, rmse, mae, r2

train_metrics = evaluate(y_train, y_train_pred, "Training")
test_metrics = evaluate(y_test, y_test_pred, "Test")

# Compare train vs test R²
# Similar values: model generalises well
# Training R² much higher than test R²: overfitting
# Both R² low: underfitting (model too simple)
print(f"\nR² gap (train - test): {train_metrics[3] - test_metrics[3]:.4f}")
if train_metrics[3] - test_metrics[3] > 0.1:
    print("Warning: possible overfitting — test performance significantly below training")
else:
    print("Good: model generalises well to unseen data")


# ── VISUALISE ────────────────────────────────────────────────────────
fig = plt.figure(figsize=(15, 10))
gs = gridspec.GridSpec(2, 3, figure=fig)

# Plot 1: Actual vs Predicted (test set)
ax1 = fig.add_subplot(gs[0, 0])
ax1.scatter(y_test, y_test_pred, alpha=0.3, s=10, color='#2563eb')
ax1.plot([y_test.min(), y_test.max()],
         [y_test.min(), y_test.max()],
         'r--', lw=2, label='Perfect prediction')
ax1.set_xlabel('Actual Price ($100k)')
ax1.set_ylabel('Predicted Price ($100k)')
ax1.set_title(f'Actual vs Predicted\nR² = {test_metrics[3]:.3f}')
ax1.legend()

# Plot 2: Residuals (errors)
# A good model has residuals randomly scattered around 0
# Patterns in residuals = the model is missing something systematic
residuals = y_test - y_test_pred
ax2 = fig.add_subplot(gs[0, 1])
ax2.scatter(y_test_pred, residuals, alpha=0.3, s=10, color='#16a34a')
ax2.axhline(y=0, color='r', linestyle='--', lw=2)
ax2.set_xlabel('Predicted Price')
ax2.set_ylabel('Residual (Actual - Predicted)')
ax2.set_title('Residual Plot\n(random scatter around 0 = good)')

# Plot 3: Residuals distribution
# Should be approximately normal (bell curve centered at 0)
ax3 = fig.add_subplot(gs[0, 2])
ax3.hist(residuals, bins=50, color='#7c3aed', alpha=0.7, edgecolor='white')
ax3.axvline(x=0, color='r', linestyle='--', lw=2)
ax3.set_xlabel('Residual Value')
ax3.set_ylabel('Count')
ax3.set_title('Residuals Distribution\n(should be bell curve at 0)')

# Plot 4: Feature coefficients
ax4 = fig.add_subplot(gs[1, 0])
coeff_sorted = coefficients.sort_values()
colors = ['#e74c3c' if c < 0 else '#2563eb' for c in coeff_sorted]
ax4.barh(coeff_sorted.index, coeff_sorted.values, color=colors)
ax4.axvline(x=0, color='black', lw=0.5)
ax4.set_xlabel('Coefficient Value')
ax4.set_title('Feature Coefficients\n(blue=positive, red=negative)')

# Plot 5: Learning curve — does more data help?
from sklearn.model_selection import learning_curve

train_sizes, train_scores, val_scores = learning_curve(
    LinearRegression(), X_train_scaled, y_train,
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='r2', cv=5
)

ax5 = fig.add_subplot(gs[1, 1:])
ax5.plot(train_sizes, train_scores.mean(axis=1), 'b-o', label='Training R²')
ax5.plot(train_sizes, val_scores.mean(axis=1), 'r-o', label='Validation R²')
ax5.fill_between(train_sizes,
                  train_scores.mean(axis=1) - train_scores.std(axis=1),
                  train_scores.mean(axis=1) + train_scores.std(axis=1),
                  alpha=0.1, color='blue')
ax5.fill_between(train_sizes,
                  val_scores.mean(axis=1) - val_scores.std(axis=1),
                  val_scores.mean(axis=1) + val_scores.std(axis=1),
                  alpha=0.1, color='red')
ax5.set_xlabel('Training Set Size')
ax5.set_ylabel('R² Score')
ax5.set_title('Learning Curve\n(gap between curves = overfitting, both low = underfitting)')
ax5.legend()
ax5.grid(True, alpha=0.3)

plt.suptitle('Linear Regression — California Housing', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('day27_linear_regression.png', dpi=120, bbox_inches='tight')
plt.show()

# ── IMPLEMENT GRADIENT DESCENT MANUALLY ──────────────────────────────
# This is for understanding — sklearn does this internally
# Seeing it explicitly makes the algorithm concrete

print("\n -- Manual Gradient Descent (1 feature: MedInc -- ")

# Use only MedInc (median income) for 2D visualisation
X_simple = X_train_scaled[:,0].reshape(-1, 1) # just first feature

# Initialise parameters randomly
np.random.seed(42)
weight = np.random.randn()
bias = 0.0
learning_rate = 0.01
n = len(X_simple)
loss_history = []

for epoch in range(100):
    # Forward pass: predict
    y_pred = X_simple.flatten() * weight + bias

    # Compute loss (MSE)
    loss = np.mean(y_train.values - y_pred ** 2)
    loss_history.append(loss)

    # Compute gradients (derivatives of MSE w.r.t. weight and bias)
    error = y_pred - y_train.values # predicted - actual
    grad_weight = (2/n) * np.dot(X_simple.flatten(), error)
    grad_bias = (2/n) * np.sum(error)

    # Update parameters in the direction that reduces loss
    weight -= learning_rate * grad_weight
    bias -= learning_rate * grad_bias

    if epoch % 20 == 0:
        print(f"Epoch {epoch:3d}: loss={loss:.4f}, weight={weight:.4f}, bias={bias:.4f}")


print(f"\nFinal: weight={weight:.4f}, bias={bias:.4f}")
print(f"sklearn coefficient for MedInc: {model.coef_[0]:.4f}")
print("They should be similar (gradient descent approximates the exact solution)")

# Plot loss over epochs
plt.figure(figsize=(8, 4))
plt.plot(loss_history, color='#2563eb', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('MSE Loss')
plt.title('Loss Decreasing Over Training\n(this is gradient descent working)')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('day27_gradient_descent.png', dpi=120, bbox_inches='tight')
plt.show()

print("\n── Summary ──")
print(f"Test R²: {test_metrics[3]:.3f} — model explains {test_metrics[3]*100:.1f}% of price variation")
print(f"Test RMSE: ${test_metrics[1]*100:.0f}k — average prediction error")
print(f"Top predictors: {coefficients.abs().sort_values(ascending=False).head(3).index.tolist()}")
print("\nLinear regression assumes: the relationship is linear.")
print("California house prices are NOT purely linear.")
print("Day 39: Random Forest will capture non-linear patterns and improve significantly.")