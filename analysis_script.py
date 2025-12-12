import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn modules
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ==========================================
# Helper: Pretty Section Headers for UI
# ==========================================
def pretty_header(title):
    print("\n" + "=" * 60)
    print(title.center(60))
    print("=" * 60)

# ==========================================
# 0. SYNTHETIC DATA GENERATOR
# ==========================================
# Creates a dummy dataset so the script runs without external files.
def create_dummy_data(filename):
    np.random.seed(42)
    n_samples = 1000
    data = {
        'household_id': range(1, n_samples + 1),
        'income': np.random.normal(50000, 15000, n_samples),
        'family_size': np.random.randint(1, 10, n_samples),
        'education_level': np.random.choice(['None', 'Primary', 'Secondary', 'Higher'], n_samples),
        'region': np.random.choice(['Mountain', 'Hill', 'Terai'], n_samples),
        'electricity_access': np.random.choice(['Yes', 'No'], n_samples),
        'poverty_status': np.random.choice([0, 1], n_samples)
    }
    df_dummy = pd.DataFrame(data)
    df_dummy.to_csv(filename, index=False)
    print(f"✔ Dummy dataset generated: {filename}")

filename = 'nepal_poverty_dataset.csv'
create_dummy_data(filename)

# ==========================================
# 1. LOAD DATA
# ==========================================
pretty_header("LOADING DATA")

try:
    df = pd.read_csv(filename)
    print(f"📥 Data loaded successfully. Shape: {df.shape}")
except FileNotFoundError:
    print(f"❌ Error: '{filename}' not found.")

# ==========================================
# 2. DATA PRE-PROCESSING
# ==========================================
pretty_header("DATA PREPARATION & PREPROCESSING")

target_col = 'poverty_status'
X = df.drop(columns=['household_id', target_col])
y = df[target_col]

numeric_features = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
categorical_features = X.select_dtypes(include=['object']).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='mean')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print("✔ Data split into training and testing sets.")

# ==========================================
# 3. CLASSIFICATION MODELS
# ==========================================
pretty_header("MODEL TRAINING & EVALUATION")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42)
}

results = {}
best_model_name = ""
best_model_acc = 0
trained_pipelines = {}

for name, model in models.items():
    
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('selector', SelectKBest(f_classif, k='all')),
        ('classifier', model)
    ])
    
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    trained_pipelines[name] = pipeline
    results[name] = acc

    if acc > best_model_acc:
        best_model_acc = acc
        best_model_name = name

    print(f"\n🔹 Model: {name}")
    print(f"   → Accuracy: {acc:.4f}")

pretty_header("BEST MODEL SUMMARY")
print(f"🏆 Best Model: {best_model_name}")
print(f"📈 Accuracy:  {best_model_acc:.4f}")

# ==========================================
# 4. RANKING RISK FACTORS
# ==========================================
pretty_header("FEATURE IMPORTANCE ANALYSIS")

if "Random Forest" in trained_pipelines:
    print("Extracting feature importance from Random Forest...\n")

    rf_pipeline = trained_pipelines["Random Forest"]
    rf_model = rf_pipeline.named_steps['classifier']
    preprocessor_step = rf_pipeline.named_steps['preprocessor']
    selector_step = rf_pipeline.named_steps['selector']

    try:
        # Retrieve processed feature names
        cat_encoder = preprocessor_step.named_transformers_['cat'].named_steps['encoder']
        cat_feature_names = cat_encoder.get_feature_names_out(categorical_features)
        all_feature_names = np.array(numeric_features + list(cat_feature_names))
        
        # Apply SelectKBest mask
        selected_mask = selector_step.get_support()
        final_feature_names = all_feature_names[selected_mask]
        
        # Get feature importance values
        importances = rf_model.feature_importances_
        
        # Build DataFrame
        importance_df = pd.DataFrame({
            'Feature': final_feature_names,
            'Importance': importances
        }).sort_values(by='Importance', ascending=False)

        print("🔍 Top Predictors:\n")
        print(importance_df.head(10).to_string(index=False))

        # Visualization
        plt.figure(figsize=(11, 6))
        sns.barplot(
            x='Importance',
            y='Feature',
            data=importance_df.head(10),
            edgecolor='black'
        )
        plt.title('Top Predictors of Poverty Status', fontsize=14, weight='bold')
        plt.xlabel("Importance Score")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.show()
        
    except Exception as e:
        print(f"❌ Could not generate feature importance: {e}")

# ==========================================
# 5. COMPLETION MESSAGE
# ==========================================
pretty_header("PROCESS COMPLETE")

print("✔ Data loaded and processed")
print("✔ Models trained and evaluated")
print("✔ Feature importance extracted")
print("\n🎉 All tasks completed successfully!\n")
