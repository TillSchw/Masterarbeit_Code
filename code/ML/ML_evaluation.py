import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score,
    balanced_accuracy_score,
    average_precision_score,
)


def calculateMetrics(y_true, y_pred, threshold=0.5):

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_pred.ndim == 2:
        y_pred_scores = y_pred[:, 1]
    else:
        y_pred_scores = y_pred

        # Convert scores into binary predictions
    y_pred_binary = (y_pred_scores >= threshold).astype(int)

    """
    # Convert predictions to binary labels
    if y_pred.ndim == 2:
        y_pred_binary = np.argmax(y_pred, axis=1)
    else:
        y_pred_binary = (y_pred >= threshold).astype(int)
    
    y_pred_binary = (np.asarray(y_pred) >= threshold).astype(int)
    print("y_true shape:", np.asarray(y_true).shape)
    print("y_pred shape:", np.asarray(y_pred_binary).shape)
    print("y_true:", np.asarray(y_true)[:5])
    print("y_pred:", np.asarray(y_pred_binary)[:5])"""



    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred_binary),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred_binary),
        "Precision": precision_score(y_true, y_pred_binary, zero_division=0),
        "Recall (Sensitivity)": recall_score(y_true, y_pred_binary, zero_division=0),
        "Specificity": recall_score(y_true, y_pred_binary, pos_label=0, zero_division=0),
        "F1-Score": f1_score(y_true, y_pred_binary, zero_division=0),

    }

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred_binary, labels=[0, 1]
    ).ravel()

    metrics["Confusion Matrix"] = {
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp)
    }

    metrics["ROC-AUC"] = roc_auc_score(y_true, y_pred_scores)
    metrics["Average Precision (AP)"] = average_precision_score(y_true, y_pred_scores)

    metrics["Classification Report"] = classification_report(
        y_true,
        y_pred_binary,
        output_dict=True,
        zero_division=0
    )
    return metrics



def calculateMetrics_NN(y_true, y_pred, threshold=0.5):
    y_true = np.asarray(y_true).ravel()
    y_pred = np.asarray(y_pred)

    # Extract positive class probabilities
    if y_pred.ndim == 2:
        y_pred_scores = y_pred[:, 1]
    else:
        y_pred_scores = y_pred.ravel()

    # Convert scores into binary predictions
    y_pred_binary = (y_pred_scores >= threshold).astype(int)

    # Ensure labels are binary integers
    y_true = y_true.astype(int)

    print("AUC:", roc_auc_score(y_true, y_pred_scores))

    print("Inverted AUC:",  roc_auc_score(y_true, 1 - y_pred_scores))



    metrics = {
        "Accuracy": accuracy_score(y_true, y_pred_binary),
        "Precision": precision_score(y_true, y_pred_binary, zero_division=0),
        "Recall": recall_score(y_true, y_pred_binary, zero_division=0),
        "F1": f1_score(y_true, y_pred_binary, zero_division=0),
        "AUC": roc_auc_score(y_true, y_pred_scores)
    }
    
    return metrics