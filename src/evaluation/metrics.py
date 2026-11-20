#!/usr/bin/env python3
"""
Evaluation Metrics for VYRA.
Computes standard affective computing metrics:
- Categorical: Accuracy, Macro F1, UAR (Unweighted Average Recall), Confusion Matrix, Per-class stats
- Continuous: CCC (Concordance Correlation Coefficient), Pearson r, MAE, RMSE
"""

import numpy as np
from typing import Dict, Any, List, Optional
from sklearn.metrics import accuracy_score, f1_score, recall_score, precision_score, confusion_matrix

def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Computes standard paralinguistic classification metrics:
    - Accuracy
    - Macro F1
    - Unweighted Average Recall (UAR)
    - Confusion Matrix
    - Per-class Precision, Recall, F1
    """
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    uar = float(recall_score(y_true, y_pred, average="macro", zero_division=0))
    
    cm = confusion_matrix(y_true, y_pred, labels=class_names if class_names else None)
    
    per_class_recall = recall_score(y_true, y_pred, average=None, labels=class_names, zero_division=0)
    per_class_prec = precision_score(y_true, y_pred, average=None, labels=class_names, zero_division=0)
    per_class_f1 = f1_score(y_true, y_pred, average=None, labels=class_names, zero_division=0)
    
    per_class_dict = {}
    if class_names:
        for idx, name in enumerate(class_names):
            per_class_dict[name] = {
                "precision": round(float(per_class_prec[idx]), 4),
                "recall": round(float(per_class_recall[idx]), 4),
                "f1": round(float(per_class_f1[idx]), 4)
            }
            
    return {
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "uar": round(uar, 4),
        "confusion_matrix": cm.tolist(),
        "per_class": per_class_dict
    }

def concordance_correlation_coefficient(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Computes Lin's Concordance Correlation Coefficient (CCC).
    Standard gold metric for continuous arousal/valence estimation.
    CCC = 2 * cov(x, y) / (var(x) + var(y) + (mean(x) - mean(y))^2)
    """
    x = np.asarray(y_true, dtype=np.float64)
    y = np.asarray(y_pred, dtype=np.float64)
    
    if len(x) < 2:
        return 0.0
        
    mean_x = np.mean(x)
    mean_y = np.mean(y)
    
    var_x = np.var(x, ddof=0)
    var_y = np.var(y, ddof=0)
    
    cov_xy = np.mean((x - mean_x) * (y - mean_y))
    
    denominator = var_x + var_y + (mean_x - mean_y) ** 2
    if denominator < 1e-8:
        return 0.0
        
    ccc = (2.0 * cov_xy) / denominator
    return float(np.clip(ccc, -1.0, 1.0))

def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Computes continuous affect evaluation metrics:
    - CCC
    - Pearson Correlation (r)
    - MAE
    - RMSE
    """
    x = np.asarray(y_true, dtype=np.float64)
    y = np.asarray(y_pred, dtype=np.float64)
    
    ccc = concordance_correlation_coefficient(x, y)
    mae = float(np.mean(np.abs(x - y)))
    rmse = float(np.sqrt(np.mean((x - y) ** 2)))
    
    std_x = np.std(x)
    std_y = np.std(y)
    if std_x > 1e-8 and std_y > 1e-8:
        pearson_r = float(np.corrcoef(x, y)[0, 1])
    else:
        pearson_r = 0.0
        
    return {
        "ccc": round(ccc, 4),
        "pearson_r": round(pearson_r, 4),
        "mae": round(mae, 4),
        "rmse": round(rmse, 4)
    }
