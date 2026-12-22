# Step 1: train the model and save it to model.joblib
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

df = pd.read_csv("data.csv")

X = df.drop(columns="Layoff_Risk")   # inputs
y = df["Layoff_Risk"]                # what we want to predict

# Keep 20% of rows hidden, to test the model on data it has not seen
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Models need numbers, so turn text columns into 0/1 columns
text_columns = X.select_dtypes(exclude="number").columns.tolist()
prepare = ColumnTransformer(
    [("text", OneHotEncoder(handle_unknown="ignore"), text_columns)],
    remainder="passthrough",
)

model = Pipeline([
    ("prepare", prepare),
    ("forest", RandomForestClassifier(
        n_estimators=100, min_samples_leaf=5, random_state=42)),
])
model.fit(X_train, y_train)

predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print("Accuracy:", round(accuracy, 3))
print(classification_report(y_test, predictions))

joblib.dump({"model": model, "accuracy": accuracy}, "model.joblib")
