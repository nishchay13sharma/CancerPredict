import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_score, cross_val_predict, StratifiedKFold, train_test_split
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier, early_stopping
from catboost import CatBoostClassifier
import optuna
import warnings
warnings.filterwarnings('ignore')

def load_data():
    train_df = pd.read_csv("train.csv", header=None)
    test_df = pd.read_csv("test.csv", header=None)

    feature_cols = [f'Gene_{i}' for i in range(1, train_df.shape[1])]
    train_df.columns = ['Label'] + feature_cols
    test_df.columns = ['ID'] + feature_cols
    
    # Handle missing values with median imputation
    train_df[feature_cols] = train_df[feature_cols].fillna(train_df[feature_cols].median())
    test_df[feature_cols] = test_df[feature_cols].fillna(train_df[feature_cols].median())
    
    print(f"Training data shape: {train_df.shape}")
    print(f"Class distribution: {train_df['Label'].value_counts().to_dict()}")

    return train_df, test_df, feature_cols

def select_top_features(X, y, k=50):
    # Use XGBoost for feature importance
    xgb = XGBClassifier(
        objective='binary:logistic',
        eval_metric='auc',
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1
    )
    
    xgb.fit(X, y)
    importance = xgb.feature_importances_
    sorted_idx = np.argsort(importance)[::-1]
    selected_features = X.columns[sorted_idx[:k]]
    print(f"Top 5 features: {', '.join(selected_features[:5])}")
    return selected_features

def preprocess_data(X, scaler=None, fit_scaler=True):
    if scaler is None:
        scaler = StandardScaler()
    if fit_scaler:
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)
    return X_scaled, scaler

def train_random_forest(X, y):
    """Train Random Forest with exact parameters"""
    print("\n=== Training Random Forest ===")
    
    # Exact parameters as specified
    params = {
        'class_weight': 'balanced',
        'max_depth': 10,
        'max_features': 'log2',
        'min_samples_leaf': 1,
        'min_samples_split': 5,
        'n_estimators': 100,
        'random_state': 42,
        'n_jobs': -1
    }
    
    model = RandomForestClassifier(**params)
    X_scaled, scaler = preprocess_data(X, fit_scaler=True)
    
    # Evaluate with cross-validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc = cross_val_score(model, X_scaled, y, cv=cv, scoring='roc_auc')
    print(f"Cross-val AUC: {cv_auc.mean():.4f} ± {cv_auc.std():.4f}")
    
    # Train final model
    model.fit(X_scaled, y)
    return model, scaler

def train_xgboost(X, y):
    """Train XGBoost with Optuna optimization"""
    print("\n=== Training XGBoost with Optuna ===")
    
    X_scaled, scaler = preprocess_data(X, fit_scaler=True)
    
    def objective(trial):
        params = {
            'objective': 'binary:logistic',
            'eval_metric': 'auc',
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 8),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
            'subsample': trial.suggest_float('subsample', 0.6, 0.9),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 0.9),
            'gamma': trial.suggest_float('gamma', 0, 0.5),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'random_state': 42,
            'n_jobs': -1
        }
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(
            XGBClassifier(**params),
            X_scaled, y,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1
        )
        return scores.mean()
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50, n_jobs=-1)
    
    print(f"Best trial: {study.best_trial.value:.4f}")
    print(f"Best params: {study.best_params}")
    
    final_model = XGBClassifier(**study.best_params, random_state=42, n_jobs=-1)
    final_model.fit(X_scaled, y)
    
    return final_model, scaler

def train_lightgbm(X, y):
    """Train LightGBM with Optuna optimization"""
    print("\n=== Training LightGBM with Optuna ===")
    
    X_scaled, scaler = preprocess_data(X, fit_scaler=True)
    
    def objective(trial):
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 8),
            'num_leaves': trial.suggest_int('num_leaves', 15, 63),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.6, 0.9),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.6, 0.9),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 30),
            'random_state': 42,
            'n_jobs': -1
        }
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(
            LGBMClassifier(**params),
            X_scaled, y,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1
        )
        return scores.mean()
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50, n_jobs=-1)
    
    print(f"Best trial: {study.best_trial.value:.4f}")
    print(f"Best params: {study.best_params}")
    
    final_model = LGBMClassifier(**study.best_params, random_state=42, n_jobs=-1)
    final_model.fit(X_scaled, y)
    
    return final_model, scaler

def train_catboost(X, y):
    """Train CatBoost with Optuna optimization"""
    print("\n=== Training CatBoost with Optuna ===")
    
    def objective(trial):
        params = {
            'iterations': trial.suggest_int('iterations', 100, 500),
            'depth': trial.suggest_int('depth', 3, 8),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.2),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1, 10),
            'random_seed': 42,
            'verbose': 0,
            'task_type': 'CPU'
        }
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(
            CatBoostClassifier(**params),
            X, y,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1
        )
        return scores.mean()
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50, n_jobs=-1)
    
    print(f"Best trial: {study.best_trial.value:.4f}")
    print(f"Best params: {study.best_params}")
    
    final_model = CatBoostClassifier(**study.best_params, random_seed=42, verbose=0, task_type='CPU')
    final_model.fit(X, y)
    
    return final_model, None

def train_extratrees(X, y):
    """Train ExtraTrees with Optuna optimization"""
    print("\n=== Training ExtraTrees with Optuna ===")
    
    X_scaled, scaler = preprocess_data(X, fit_scaler=True)
    
    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 500),
            'max_depth': trial.suggest_int('max_depth', 3, 8),
            'min_samples_split': trial.suggest_int('min_samples_split', 2, 10),
            'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 5),
            'max_features': trial.suggest_categorical('max_features', ['sqrt', 'log2']),
            'class_weight': 'balanced',
            'random_state': 42,
            'n_jobs': -1
        }
        
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(
            ExtraTreesClassifier(**params),
            X_scaled, y,
            cv=cv,
            scoring='roc_auc',
            n_jobs=-1
        )
        return scores.mean()
    
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50, n_jobs=-1)
    
    print(f"Best trial: {study.best_trial.value:.4f}")
    print(f"Best params: {study.best_params}")
    
    final_model = ExtraTreesClassifier(**study.best_params, random_state=42, n_jobs=-1)
    final_model.fit(X_scaled, y)
    
    return final_model, scaler

def evaluate_model(model, X, y, model_name="Model", cv=5):
    """Evaluate model performance"""
    if model_name == 'CatBoost':
        X_eval = X  # CatBoost doesn't need scaling
    else:
        X_eval, _ = preprocess_data(X)
    
    cv = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    y_pred_proba = cross_val_predict(model, X_eval, y, cv=cv, method='predict_proba')[:, 1]
    
    metrics = {
        'AUC': roc_auc_score(y, y_pred_proba),
        'Accuracy': accuracy_score(y, (y_pred_proba > 0.5).astype(int)),
        'Precision': precision_score(y, (y_pred_proba > 0.5).astype(int)),
        'Recall': recall_score(y, (y_pred_proba > 0.5).astype(int)),
        'F1': f1_score(y, (y_pred_proba > 0.5).astype(int))
    }
    
    print(f"\n{model_name} Evaluation Metrics:")
    print("-" * 40)
    for name, value in metrics.items():
        print(f"{name}: {value:.4f}")
    
    return metrics

def apply_thresholds(probs):
    """Apply probability thresholds as specified:
    - <0.1 becomes -1 (low risk)
    - >0.85 becomes 1 (high risk)
    - Between 0.1 and 0.85 remains as probability
    """
    return np.where(probs < 0.1, -1, np.where(probs > 0.85, 1, probs))

def predict_and_save(model, scaler, test_df, selected_features, model_name="model"):
    """Generate predictions and save submission file"""
    if model_name == 'CatBoost':
        X_test = test_df[selected_features]
        probs = model.predict_proba(X_test)[:, 1]
    else:
        X_test = test_df[selected_features]
        X_test_scaled, _ = preprocess_data(X_test, scaler=scaler, fit_scaler=False)
        probs = model.predict_proba(X_test_scaled)[:, 1]
    
    # Create histogram of prediction probabilities
    plt.figure(figsize=(10, 6))
    plt.hist(probs, bins=20, alpha=0.7)
    plt.title(f'{model_name} Test Prediction Distribution')
    plt.xlabel('Probability')
    plt.ylabel('Count')
    plot_filename = f'{model_name.lower().replace(" ", "_")}_prediction_distribution.png'
    plt.savefig(plot_filename)
    plt.close()
    print(f"Prediction distribution saved as '{plot_filename}'")
    
    # Print basic statistics
    print(f"\n{model_name} Prediction statistics:")
    print(f"Mean: {np.mean(probs):.4f}")
    print(f"Median: {np.median(probs):.4f}")
    print(f"Min: {np.min(probs):.4f}, Max: {np.max(probs):.4f}")
    
    # Save predictions
    submission_filename = f"submission_{model_name.lower().replace(' ', '_')}.csv"
    submission = pd.DataFrame({
        'ID': test_df['ID'],
        'Labels': probs  # No thresholding applied
    })
    submission.to_csv(submission_filename, index=False)
    print(f"{submission_filename} saved.")
    
    return probs

def create_blender(all_probs, all_metrics, test_df=None):
    """Create blended predictions weighted by model performance"""
    # Use AUC scores as weights
    weights = {model: metrics['AUC'] for model, metrics in all_metrics.items()}
    total_weight = sum(weights.values())
    
    # Calculate weighted average
    blended_probs = sum(
        probs * (weights[model]/total_weight)
        for model, probs in all_probs.items()
    )
    
    if test_df is not None:
        submission = pd.DataFrame({
            'ID': test_df['ID'],
            'Labels': blended_probs  # No thresholding applied
        })
        submission.to_csv("submission_blended.csv", index=False)
        
        print("\nBlender weights:")
        for model, weight in weights.items():
            print(f"- {model}: {weight/total_weight:.4f}")
        print("submission_blended.csv saved.")
    
    return blended_probs

if __name__ == "__main__":
    np.random.seed(42)
    
    # Load data
    train_df, test_df, feature_cols = load_data()
    
    # Select top features using XGBoost
    selected = select_top_features(train_df[feature_cols], train_df['Label'], k=50)
    X = train_df[selected]
    y = train_df['Label']
    
    # Dictionary to store models and metrics
    all_models = {}
    all_probs = {}
    all_metrics = {}
    
    # Train all models
    print("\n" + "="*50)
    print("TRAINING MODELS")
    print("="*50)
    
    # Random Forest (kept exactly as is)
    rf_model, rf_scaler = train_random_forest(X, y)
    all_models['Random Forest'] = {'model': rf_model, 'scaler': rf_scaler}
    all_metrics['Random Forest'] = evaluate_model(rf_model, X, y, "Random Forest")
    
    # XGBoost (with Optuna)
    xgb_model, xgb_scaler = train_xgboost(X, y)
    all_models['XGBoost'] = {'model': xgb_model, 'scaler': xgb_scaler}
    all_metrics['XGBoost'] = evaluate_model(xgb_model, X, y, "XGBoost")
    
    # LightGBM (with Optuna)
    lgbm_model, lgbm_scaler = train_lightgbm(X, y)
    all_models['LightGBM'] = {'model': lgbm_model, 'scaler': lgbm_scaler}
    all_metrics['LightGBM'] = evaluate_model(lgbm_model, X, y, "LightGBM")
    
    # CatBoost (with Optuna)
    cb_model, _ = train_catboost(X, y)
    all_models['CatBoost'] = {'model': cb_model, 'scaler': None}
    all_metrics['CatBoost'] = evaluate_model(cb_model, X, y, "CatBoost")
    
    # ExtraTrees (with Optuna)
    et_model, et_scaler = train_extratrees(X, y)
    all_models['ExtraTrees'] = {'model': et_model, 'scaler': et_scaler}
    all_metrics['ExtraTrees'] = evaluate_model(et_model, X, y, "ExtraTrees")
    
    # Generate predictions
    print("\n" + "="*50)
    print("GENERATING PREDICTIONS")
    print("="*50)
    
    for model_name, model_data in all_models.items():
        all_probs[model_name] = predict_and_save(
            model_data['model'],
            model_data.get('scaler'),
            test_df,
            selected,
            model_name
        )
    
    # Create blended predictions
    print("\n" + "="*50)
    print("CREATING BLENDED PREDICTIONS")
    print("="*50)
    
    blended_probs = create_blender(all_probs, all_metrics, test_df)
    
    # Save best single model
    best_model = max(all_metrics.items(), key=lambda x: x[1]['AUC'])[0]
    submission = pd.DataFrame({
        'ID': test_df['ID'],
        'Labels': all_probs[best_model]
    })
    submission.to_csv("submission.csv", index=False)
    print(f"\nSaved best single model ({best_model}) as submission.csv")