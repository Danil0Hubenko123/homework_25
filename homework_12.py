"""
Binary Classification ML Pipeline
===================================
Dataset: 10,000 samples, 230 features (190 numeric + 40 categorical), target = y
Metric: Balanced Accuracy
"""

from pathlib import Path
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

BASE_DIR = Path(__file__).resolve().parent
CANDIDATE_PATHS = [
    BASE_DIR / 'final_proj_data.csv',
    BASE_DIR / 'MACHINE-LEARNING-NEO-main' / 'competition' / 'final_proj_data.csv',
    BASE_DIR / 'competition' / 'final_proj_data.csv',
]

for candidate in CANDIDATE_PATHS:
    if candidate.exists():
        DATA_DIR = candidate.parent
        break
else:
    raise FileNotFoundError('Could not find final_proj_data.csv. Expected it near the script or inside the extracted archive folder.')

train_path = DATA_DIR / 'final_proj_data.csv'
test_path = DATA_DIR / 'final_proj_test.csv'
submission_path = BASE_DIR / 'submission.csv'

# ─────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────
print("=" * 60)
print("1. LOADING DATA")
print("=" * 60)

train = pd.read_csv(train_path)
test  = pd.read_csv(test_path)

print(f"Train shape: {train.shape}")
print(f"Test shape:  {test.shape}")
print(f"Columns sample: {list(train.columns[:5])} ... {list(train.columns[-5:])}")

# ─────────────────────────────────────────────
# 2. BASIC EDA
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("2. EXPLORATORY DATA ANALYSIS")
print("=" * 60)

# Target distribution
y_counts = train['y'].value_counts()
print(f"\nTarget distribution:\n{y_counts}")
print(f"Class balance ratio: {y_counts[0]/y_counts[1]:.2f}")

# Identify numeric vs categorical columns
numeric_cols = [c for c in train.columns if c not in ['y', 'index'] and train[c].dtype in ['int64', 'float64']]
cat_cols     = [c for c in train.columns if c not in ['y', 'index'] and train[c].dtype == 'object']

print(f"\nNumeric features:     {len(numeric_cols)}")
print(f"Categorical features: {len(cat_cols)}")

# Missing values
num_missing_train = train.isnull().sum().sum()
num_missing_test  = test.isnull().sum().sum()
print(f"\nMissing values in train: {num_missing_train}")
print(f"Missing values in test:  {num_missing_test}")

# Top columns with missing values
missing_pct = (train.isnull().sum() / len(train) * 100).sort_values(ascending=False)
top_missing = missing_pct[missing_pct > 0].head(20)
if not top_missing.empty:
    print(f"\nTop columns with missing values (%):\n{top_missing.to_string()}")

# Categorical unique counts
if cat_cols:
    print("\nCategorical features - unique value counts:")
    for c in cat_cols:
        print(f"  {c}: {train[c].nunique()} unique")

# ─────────────────────────────────────────────
# 3. PREPROCESSING PIPELINE
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("3. BUILDING PREPROCESSING PIPELINE")
print("=" * 60)

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer

# Numeric transformer: impute median → scale
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler',  StandardScaler()),
])

# Categorical transformer: impute mode → ordinal encode
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='most_frequent')),
    ('encoder', OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)),
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_cols),
    ('cat', categorical_transformer, cat_cols),
])

print("Preprocessor built: median impute + scale (numeric) | mode impute + ordinal encode (categorical)")

# ─────────────────────────────────────────────
# 4. MODEL SELECTION & CROSS-VALIDATION
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("4. MODEL EVALUATION WITH CROSS-VALIDATION")
print("=" * 60)

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE

X_train = train.drop(columns=['y'] + (['index'] if 'index' in train.columns else []))
y_train = train['y']

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'RandomForest':       RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1),
}

# Try importing LightGBM
try:
    from lightgbm import LGBMClassifier
    models['LightGBM'] = LGBMClassifier(n_estimators=300, learning_rate=0.05,
                                         random_state=42, n_jobs=-1, verbose=-1)
    print("LightGBM available ✓")
except ImportError:
    print("LightGBM not available, skipping")

results = {}
for name, model in models.items():
    pipe = ImbPipeline(steps=[
        ('preprocessor', preprocessor),
        ('smote',  SMOTE(random_state=42)),
        ('model',  model),
    ])
    scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                              scoring='balanced_accuracy', n_jobs=-1)
    results[name] = scores
    print(f"  {name:25s} | BA = {scores.mean():.4f} ± {scores.std():.4f}")

# Choose best model
best_name = max(results, key=lambda k: results[k].mean())
print(f"\nBest model: {best_name} (BA = {results[best_name].mean():.4f})")

# ─────────────────────────────────────────────
# 5. HYPERPARAMETER TUNING (best model)
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("5. HYPERPARAMETER TUNING")
print("=" * 60)

from sklearn.model_selection import RandomizedSearchCV

if best_name == 'LightGBM':
    param_dist = {
        'model__n_estimators':   [200, 300, 500],
        'model__learning_rate':  [0.01, 0.05, 0.1],
        'model__max_depth':      [4, 6, 8, -1],
        'model__num_leaves':     [31, 63, 127],
        'model__min_child_samples': [20, 50, 100],
        'model__subsample':      [0.7, 0.85, 1.0],
        'model__colsample_bytree': [0.7, 0.85, 1.0],
    }
elif best_name == 'RandomForest':
    param_dist = {
        'model__n_estimators':   [200, 300, 500],
        'model__max_depth':      [None, 10, 20, 30],
        'model__min_samples_split': [2, 5, 10],
        'model__min_samples_leaf':  [1, 2, 4],
        'model__max_features':   ['sqrt', 'log2', 0.5],
    }
else:
    param_dist = {
        'model__C':      [0.01, 0.1, 1, 10],
        'model__solver': ['lbfgs', 'saga'],
    }

best_pipe = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote',  SMOTE(random_state=42)),
    ('model',  models[best_name]),
])

search = RandomizedSearchCV(
    best_pipe, param_dist,
    n_iter=20, cv=cv,
    scoring='balanced_accuracy',
    random_state=42, n_jobs=-1, verbose=1,
)
search.fit(X_train, y_train)

print(f"\nBest CV Balanced Accuracy: {search.best_score_:.4f}")
print(f"Best params: {search.best_params_}")

# ─────────────────────────────────────────────
# 6. FINAL MODEL — TRAIN ON ALL DATA
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("6. FINAL TRAINING ON ALL DATA")
print("=" * 60)

# Combine train + test (unlabeled) for semi-supervised? No – train only.
# Retrain best estimator on full training data
final_model = search.best_estimator_
final_model.fit(X_train, y_train)
print("Final model trained on full training set ✓")

# ─────────────────────────────────────────────
# 7. PREDICT ON VALIDATION SET
# ─────────────────────────────────────────────
print("\n" + "=" * 60)
print("7. GENERATING PREDICTIONS FOR VALIDATION SET")
print("=" * 60)

X_test = test.drop(columns=['index'] if 'index' in test.columns else [])
# Ensure same columns as training
X_test = X_test[[c for c in X_train.columns if c in X_test.columns]]

preds = final_model.predict(X_test)

# Build submission
if 'index' in test.columns:
    submission = pd.DataFrame({'index': test['index'], 'y': preds})
else:
    submission = pd.DataFrame({'index': range(len(preds)), 'y': preds})

submission.to_csv(submission_path, index=False)
print(f"Submission saved: {submission_path}")
print(f"Shape: {submission.shape}")
print(f"Prediction distribution:\n{submission['y'].value_counts().to_string()}")
print("\nFirst 10 rows:")
print(submission.head(10).to_string(index=False))

print("\n" + "=" * 60)
print("DONE! Submit 'submission.csv' to the competition.")
print("=" * 60)
