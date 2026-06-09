# ============================================================
#  PowerShield EDTS — ML Model Training
#  Electricity Theft Detection System
#  Model: Random Forest Classifier
# ============================================================

import pandas as pd
import numpy as np
import os
import pickle
import json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
    roc_auc_score
)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────
#  1. GENERATE SYNTHETIC TRAINING DATA
# ─────────────────────────────────────────
def generate_dataset(n_samples=5000, random_state=42):
    """
    Generate synthetic electricity consumption dataset.
    Replace this with your real CSV loader in production.
    """
    np.random.seed(random_state)

    data = []
    for i in range(n_samples):
        label = np.random.choice([0, 1, 2], p=[0.80, 0.12, 0.08])
        # 0 = Normal, 1 = Suspicious, 2 = Theft

        if label == 0:   # Normal consumer
            usage_kwh          = np.random.normal(280, 80)
            monthly_avg        = np.random.normal(270, 60)
            usage_variance     = np.random.uniform(10, 40)
            night_usage_ratio  = np.random.uniform(0.15, 0.35)
            meter_reading_gap  = np.random.uniform(0, 5)
            payment_delay_days = np.random.randint(0, 10)
            complaint_count    = np.random.randint(0, 2)
            phase              = np.random.choice([1, 3])

        elif label == 1:  # Suspicious
            usage_kwh          = np.random.normal(100, 40)
            monthly_avg        = np.random.normal(240, 60)
            usage_variance     = np.random.uniform(40, 80)
            night_usage_ratio  = np.random.uniform(0.30, 0.55)
            meter_reading_gap  = np.random.uniform(5, 15)
            payment_delay_days = np.random.randint(10, 30)
            complaint_count    = np.random.randint(1, 4)
            phase              = np.random.choice([1, 3])

        else:             # Theft
            usage_kwh          = np.random.normal(45, 25)
            monthly_avg        = np.random.normal(260, 50)
            usage_variance     = np.random.uniform(60, 120)
            night_usage_ratio  = np.random.uniform(0.50, 0.90)
            meter_reading_gap  = np.random.uniform(15, 60)
            payment_delay_days = np.random.randint(30, 90)
            complaint_count    = np.random.randint(2, 8)
            phase              = np.random.choice([1, 3])

        data.append({
            'consumer_id'        : f'C-{i+1000:04d}',
            'usage_kwh'          : max(0, round(usage_kwh, 2)),
            'monthly_avg_kwh'    : max(0, round(monthly_avg, 2)),
            'usage_variance'     : round(usage_variance, 2),
            'night_usage_ratio'  : round(np.clip(night_usage_ratio, 0, 1), 3),
            'meter_reading_gap'  : round(max(0, meter_reading_gap), 2),
            'payment_delay_days' : int(max(0, payment_delay_days)),
            'complaint_count'    : int(complaint_count),
            'phase'              : int(phase),
            'label'              : int(label),
        })

    df = pd.DataFrame(data)
    print(f"[DATA] Generated {len(df)} records")
    print(f"       Normal:     {(df.label==0).sum()} ({(df.label==0).mean()*100:.1f}%)")
    print(f"       Suspicious: {(df.label==1).sum()} ({(df.label==1).mean()*100:.1f}%)")
    print(f"       Theft:      {(df.label==2).sum()} ({(df.label==2).mean()*100:.1f}%)")
    return df


# ─────────────────────────────────────────
#  2. FEATURE ENGINEERING
# ─────────────────────────────────────────
def engineer_features(df):
    """Add derived features to improve model accuracy."""
    df = df.copy()

    # Ratio of current usage to monthly average
    df['usage_to_avg_ratio'] = df['usage_kwh'] / (df['monthly_avg_kwh'] + 1e-6)

    # Anomaly score: how far current usage deviates from avg relative to variance
    df['anomaly_score'] = abs(df['usage_kwh'] - df['monthly_avg_kwh']) / (df['usage_variance'] + 1e-6)

    # High night usage flag
    df['high_night_flag'] = (df['night_usage_ratio'] > 0.5).astype(int)

    # Large meter gap flag
    df['large_gap_flag'] = (df['meter_reading_gap'] > 20).astype(int)

    # Payment risk score
    df['payment_risk'] = df['payment_delay_days'] * df['complaint_count']

    print(f"[FEATURES] Total features after engineering: {df.shape[1]-2}")
    return df


# ─────────────────────────────────────────
#  3. PREPARE DATA
# ─────────────────────────────────────────
FEATURE_COLS = [
    'usage_kwh', 'monthly_avg_kwh', 'usage_variance',
    'night_usage_ratio', 'meter_reading_gap', 'payment_delay_days',
    'complaint_count', 'phase',
    'usage_to_avg_ratio', 'anomaly_score',
    'high_night_flag', 'large_gap_flag', 'payment_risk'
]

def prepare_data(df):
    df = engineer_features(df)
    X = df[FEATURE_COLS]
    y = df['label']
    return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)


# ─────────────────────────────────────────
#  4. TRAIN MODEL
# ─────────────────────────────────────────
def train_model(X_train, y_train, tune_hyperparams=False):
    print("\n[TRAIN] Training Random Forest Classifier...")

    if tune_hyperparams:
        print("[TRAIN] Running GridSearchCV (this may take a few minutes)...")
        param_grid = {
            'n_estimators'     : [100, 200],
            'max_depth'        : [10, 20, None],
            'min_samples_split': [2, 5],
            'min_samples_leaf' : [1, 2],
        }
        base_rf = RandomForestClassifier(random_state=42, class_weight='balanced', n_jobs=-1)
        grid    = GridSearchCV(base_rf, param_grid, cv=3, scoring='f1_macro', n_jobs=-1, verbose=1)
        grid.fit(X_train, y_train)
        model = grid.best_estimator_
        print(f"[TRAIN] Best params: {grid.best_params_}")
    else:
        model = RandomForestClassifier(
            n_estimators     = 200,
            max_depth        = 20,
            min_samples_split= 2,
            min_samples_leaf = 1,
            class_weight     = 'balanced',
            random_state     = 42,
            n_jobs           = -1
        )
        model.fit(X_train, y_train)

    # Cross-validation
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='f1_macro')
    print(f"[TRAIN] Cross-val F1 (5-fold): {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return model


# ─────────────────────────────────────────
#  5. EVALUATE MODEL
# ─────────────────────────────────────────
def evaluate_model(model, X_test, y_test):
    print("\n[EVAL] Evaluating model on test set...")
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='macro')
    rec  = recall_score(y_test, y_pred, average='macro')
    f1   = f1_score(y_test, y_pred, average='macro')
    auc  = roc_auc_score(y_test, y_prob, multi_class='ovr', average='macro')
    cm   = confusion_matrix(y_test, y_pred)

    print(f"\n{'='*45}")
    print(f"  Accuracy  : {acc*100:.2f}%")
    print(f"  Precision : {prec*100:.2f}%")
    print(f"  Recall    : {rec*100:.2f}%")
    print(f"  F1 Score  : {f1:.4f}")
    print(f"  ROC-AUC   : {auc:.4f}")
    print(f"{'='*45}")
    print(f"\nConfusion Matrix:\n{cm}")
    print(f"\nClassification Report:\n")
    print(classification_report(y_test, y_pred,
          target_names=['Normal','Suspicious','Theft']))

    metrics = {
        'accuracy' : round(acc, 4),
        'precision': round(prec, 4),
        'recall'   : round(rec, 4),
        'f1_score' : round(f1, 4),
        'roc_auc'  : round(auc, 4),
        'confusion_matrix': cm.tolist()
    }
    return metrics


# ─────────────────────────────────────────
#  6. FEATURE IMPORTANCE
# ─────────────────────────────────────────
def print_feature_importance(model):
    importance = pd.Series(model.feature_importances_, index=FEATURE_COLS)
    importance = importance.sort_values(ascending=False)
    print("\n[FEATURES] Feature Importance:")
    for feat, score in importance.items():
        bar = '█' * int(score * 60)
        print(f"  {feat:<25} {score:.4f}  {bar}")
    return importance.to_dict()


# ─────────────────────────────────────────
#  7. SAVE MODEL
# ─────────────────────────────────────────
def save_model(model, metrics, feature_importance, output_dir='model'):
    os.makedirs(output_dir, exist_ok=True)

    # Save model
    model_path = os.path.join(output_dir, 'theft_detector.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model, f)
    print(f"\n[SAVE] Model saved → {model_path}")

    # Save feature columns list
    feat_path = os.path.join(output_dir, 'feature_cols.pkl')
    with open(feat_path, 'wb') as f:
        pickle.dump(FEATURE_COLS, f)

    # Save metrics as JSON
    meta = {
        'model'            : 'RandomForestClassifier',
        'version'          : '2.4',
        'features'         : FEATURE_COLS,
        'metrics'          : metrics,
        'feature_importance': feature_importance,
        'thresholds'       : {'theft': 0.75, 'suspicious': 0.40},
        'classes'          : {0: 'Normal', 1: 'Suspicious', 2: 'Theft'}
    }
    meta_path = os.path.join(output_dir, 'model_meta.json')
    with open(meta_path, 'w') as f:
        json.dump(meta, f, indent=2)
    print(f"[SAVE] Metadata saved → {meta_path}")


# ─────────────────────────────────────────
#  8. MAIN
# ─────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 50)
    print("  PowerShield EDTS — Model Training Pipeline")
    print("=" * 50)

    # Step 1: Load / generate data
    df = generate_dataset(n_samples=5000)

    # To load your real CSV instead, use:
    # df = pd.read_csv('data/consumers.csv')

    # Step 2: Split data
    X_train, X_test, y_train, y_test = prepare_data(df)
    print(f"\n[SPLIT] Train: {len(X_train)} | Test: {len(X_test)}")

    # Step 3: Train
    model = train_model(X_train, y_train, tune_hyperparams=False)

    # Step 4: Evaluate
    metrics = evaluate_model(model, X_test, y_test)

    # Step 5: Feature importance
    fi = print_feature_importance(model)

    # Step 6: Save
    save_model(model, metrics, fi)

    print("\n[DONE] Training complete! Model ready for inference.")
