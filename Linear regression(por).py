import numpy as np
import pandas as pd
import warnings
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore", category=FutureWarning)
np.random.seed(42)

# ---------------------------
# 0. Paths
# ---------------------------
por_path = "student-por.csv"

# ---------------------------
# 1. Load Dataset
# ---------------------------
try:
    data = pd.read_csv(por_path, sep=";")
    print(f"Data loaded. Total samples: {data.shape[0]}")
except FileNotFoundError:
    print(f"!!! ERROR: Data file not found at '{por_path}'. !!!")
    exit()

# ---------------------------
# 2. Feature Engineering
# ---------------------------
data['G1_G2_Avg'] = (data['G1'] + data['G2']) / 2
print("New feature 'G1_G2_Avg' created.")

target = "G3"
y = data[target].astype(float)
X = data.drop(columns=[target])

numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()

# ---------------------------
# 3. Preprocessing Pipeline
# ---------------------------
numeric_transformer = Pipeline([
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline([
    ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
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
# 5. Simple Fast Model – Linear Regression
# ---------------------------
print("\n--- Training Linear Regression Model ---")

lr_model = Pipeline([
    ('pre', preprocessor),
    ('lr', LinearRegression())
])

lr_model.fit(X_train, y_train)
y_pred = lr_model.predict(X_test)

# ---------------------------
# 6. Evaluate Performance
# ---------------------------
r2 = r2_score(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\n--- Performance on Test Data ---")
print(f"R-squared (R2): {r2:.4f}")
print(f"RMSE: {rmse:.4f}")

# ---------------------------
# 7. Sample Predictions
# ---------------------------
results_df = pd.DataFrame({
    'Actual G3': y_test,
    'Predicted G3': y_pred,
    'Residual': y_test - y_pred
}).sort_index()

print("\n--- Sample of Actual vs. Predicted Grades ---")
print(results_df.head(30).to_string(float_format="%.2f"))

print("\nLinear Regression training & evaluation complete.")
