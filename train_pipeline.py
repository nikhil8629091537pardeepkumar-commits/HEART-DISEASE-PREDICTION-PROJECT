import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import joblib

# -----------------------
# Step 1: Prepare dataset
# -----------------------
# Sample dataset (replace with your real data)
data = pd.DataFrame({
    'Age': [63, 37, 41, 56, 57],
    'Resting_BP': [145, 130, 130, 120, 120],
    'Cholesterol': [233, 250, 204, 236, 354],
    'Max_HR': [150, 187, 172, 178, 163],
    'Fasting_Blood_Sugar': [1, 0, 0, 0, 0],
    'Exercise_Angina': [0, 0, 0, 0, 1],
    'Heart_Disease': [1, 1, 0, 1, 0]
})

X = data.drop('Heart_Disease', axis=1)
y = data['Heart_Disease']

# -----------------------
# Step 2: Preprocessing
# -----------------------
numeric_features = ['Age', 'Resting_BP', 'Cholesterol', 'Max_HR']
categorical_features = ['Fasting_Blood_Sugar', 'Exercise_Angina']

numeric_transformer = StandardScaler()
categorical_transformer = OneHotEncoder(drop='if_binary', dtype=int)

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ]
)

# -----------------------
# Step 3: Pipeline
# -----------------------
pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42))
])

# -----------------------
# Step 4: Train
# -----------------------
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
pipeline.fit(X_train, y_train)

# -----------------------
# Step 5: Save pipeline
# -----------------------
joblib.dump(pipeline, "heart_disease_pipeline.pkl")
print("Pipeline saved successfully!")
