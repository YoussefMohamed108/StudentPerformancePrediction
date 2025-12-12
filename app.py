import streamlit as st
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

st.title("MLP Regressor for Student Grades Prediction")

# Upload dataset
uploaded_file = st.file_uploader("Upload student-por.csv", type="csv")
if uploaded_file:
    data = pd.read_csv(uploaded_file, sep=";")
    st.success(f"Data loaded. Total samples: {data.shape[0]}")

    data['G1_G2_Avg'] = (data['G1'] + data['G2']) / 2
    target = "G3"
    y = data[target].astype(float)
    X = data.drop(columns=[target])

    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=['object','category']).columns.tolist()

    numeric_transformer = Pipeline([('scaler', StandardScaler())])
    categorical_transformer = Pipeline([
        ('onehot', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'))
    ])
    preprocessor = ColumnTransformer(
        transformers=[('num', numeric_transformer, numeric_cols),
                      ('cat', categorical_transformer, cat_cols)],
        remainder="drop"
    )

    st.write("### Splitting data ...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=42)

    if st.button("Train Model"):
        with st.spinner("Training and hyperparameter tuning..."):
            mlp = MLPRegressor(random_state=42, max_iter=3000,
                               early_stopping=True, n_iter_no_change=150)
            mlp_pipeline = Pipeline([('pre', preprocessor), ('mlp', mlp)])

            param_grid_mlp = {
                'mlp__hidden_layer_sizes': [(50,), (100,), (50,50), (100,50)],
                'mlp__activation': ['relu', 'tanh'],
                'mlp__solver': ['adam', 'lbfgs'],
                'mlp__alpha': [0.0001, 0.001, 0.01],
                'mlp__learning_rate_init': [0.001, 0.01],
            }

            grid_search = GridSearchCV(
                mlp_pipeline, param_grid_mlp, cv=5, scoring="r2", n_jobs=-1
            )
            grid_search.fit(X_train, y_train)

            best_model = grid_search.best_estimator_
            y_pred = best_model.predict(X_test)

            st.write("### Best Parameters")
            st.write(grid_search.best_params_)

            r2 = r2_score(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

            st.write(f"R2 Score: {r2:.4f}")
            st.write(f"RMSE: {rmse:.4f}")

            joblib.dump(best_model, "final_model.pkl")
            st.success("Model trained and saved as final_model.pkl")

else:
    st.info("Please upload the dataset to start.")
