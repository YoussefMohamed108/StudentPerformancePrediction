import joblib
import numpy as np
import pandas as pd
import warnings
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

warnings.filterwarnings("ignore", category=FutureWarning)
np.random.seed(42)

# ---------------------------
# 0. Paths (EDIT if needed)
# ---------------------------
# !!! IMPORTANT: Place the 'student-mat.csv' file in the same directory as this script. !!!
por_path = "student-por.csv"

# ---------------------------
# 1. Load Dataset
# ---------------------------
try:
    data = pd.read_csv(por_path, sep=";")
    print(f"Data loaded. Total samples: {data.shape[0]}")

except FileNotFoundError:
    print(f"!!! ERROR: Data file not found at '{por_path}'. Please ensure 'student-mat.csv' is in the same directory as this script. !!!")
    exit()

# ---------------------------
# 2. Feature Engineering and Target Definition
# ---------------------------

# New Feature Engineering: Create the average of G1 and G2
data['G1_G2_Avg'] = (data['G1'] + data['G2']) / 2
print("New feature 'G1_G2_Avg' created.")

target = "G3"   # Predicting the final Math grade (G3)
y = data[target].astype(float)

# Drop only G3 from the features, keeping G1, G2, and the new G1_G2_Avg
drop_cols = ["G3"]
X = data.drop(columns=drop_cols)

# Split features into numeric and categorical
numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=['object','category']).columns.tolist()

# ---------------------------
# 3. Preprocessing Pipeline
# ---------------------------
numeric_transformer = Pipeline([
    ('scaler', StandardScaler()) # Standardize numeric features
])

categorical_transformer = Pipeline([
    ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore')) # One-hot encode categorical features
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_cols),
    ('cat', categorical_transformer, cat_cols)
], remainder='drop')

# ---------------------------
# 4. Train/Test Split
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42
)
print(f"Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")

# ---------------------------
# 5. Define MLP Pipeline and Hyperparameter Grid
# ---------------------------
print("\n--- Starting Optimized Hyperparameter Tuning (Grid Search) for MLP Regressor ---")

# Base MLP Regressor (parameters will be overridden by the grid search)
# We increase max_iter to give the model more time to converge
mlp = MLPRegressor(random_state=42, max_iter=3000, early_stopping=True, n_iter_no_change=150)

# Define the full pipeline with the preprocessor and the MLP
mlp_pipeline = Pipeline([
    ('pre', preprocessor),
    ('mlp', mlp)
])

# Define the grid of hyperparameters for RandomForestRegressor
param_grid_mlp = {
    'mlp__hidden_layer_sizes': [(50,), (100,), (50,50), (100,50)],
    'mlp__activation': ['relu', 'tanh'],
    'mlp__solver': ['adam', 'lbfgs'],
    'mlp__alpha': [0.0001, 0.001, 0.01],
    'mlp__learning_rate_init': [0.001, 0.01],
}

# Use GridSearchCV to find the best parameters using 5-fold cross-validation
grid_search = GridSearchCV(
    mlp_pipeline,
    param_grid_mlp,
    cv=5,
    scoring='r2',
    n_jobs=-1,
    verbose=1
)

# Train the Grid Search (this trains many models)
h=grid_search.fit(X_train, y_train)

# The best model found by the grid search
best_model = grid_search.best_estimator_

# Make predictions on the test set using the best model
y_pred = best_model.predict(X_test)

# ---------------------------
# 6. Evaluate Performance of the Best Model
# ---------------------------
print("\n--- Best Model Found ---")
print("Best Parameters:", grid_search.best_params_)

# R-squared (R2) is a common metric for regression "accuracy"
r2 = r2_score(y_test, y_pred)
# Root Mean Squared Error (RMSE) is a common error metric
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n--- Best Model Performance on Test Data ---")
print(f"R-squared (R2) Score (The 'Accuracy'): {r2:.4f}")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print("\nInterpretation:")
print(f"- R2 Score of {r2:.4f} means the model explains {r2*100:.2f}% of the variance in the final grade.")
print(f"- RMSE of {rmse:.4f} means the average prediction error is about {rmse:.2f} points on the final grade scale (0-20).")

# ---------------------------
# 7. Show Sample Predictions
# ---------------------------
print("\n--- Sample of Actual vs. Predicted Grades (Best Model) ---")

# Create a DataFrame for clear comparison
results_df = pd.DataFrame({
    'Actual G3': y_test,
    'Predicted G3': y_pred,
    'Residual (Error)': y_test - y_pred
}).sort_index()

# Display the first 10 samples
print(results_df.head(10).to_string(float_format="%.2f"))

# ---------------------------
# 8. Conclusion
# ---------------------------
print("\nMLP Regressor hyperparameter tuning and evaluation complete.")
# ---------------------------
# 9. Deployment
# ---------------------------
joblib.dump(best_model, "final_model.pkl")
print("Model saved as final_model.pkl")
