import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import sparse
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    mean_absolute_error, root_mean_squared_error, r2_score
)
from preprocessing import load_and_prepare_base, get_task_splits, SEED

torch.manual_seed(SEED)
np.random.seed(SEED)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class TabularMLP(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def _dense_batch(matrix, indices):
    """
    Convert only the requested sparse rows to dense float32 arrays.
    This keeps the full preprocessed dataset sparse in memory.
    """
    batch = matrix[indices]
    if sparse.issparse(batch):
        batch = batch.toarray()
    return np.asarray(batch, dtype=np.float32)


def _predict_in_batches(model, X, batch_size: int = 2048):
    outputs = []
    model.eval()
    with torch.no_grad():
        for start in range(0, X.shape[0], batch_size):
            indices = np.arange(start, min(start + batch_size, X.shape[0]))
            xb = torch.from_numpy(_dense_batch(X, indices)).to(DEVICE)
            outputs.append(model(xb).cpu().numpy())
    return np.concatenate(outputs)


def train_and_evaluate(
    df: pd.DataFrame,
    task: str,
    task_type: str,
    epochs: int = 10,
    batch_size: int = 512
):
    X_train, X_test, y_train, y_test = get_task_splits(df, task=task, seed=SEED)

    model = TabularMLP(input_dim=X_train.shape[1]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    if task_type == 'classification':
        pos_count = max(float(y_train.sum()), 1.0)
        neg_count = float(len(y_train) - pos_count)
        pos_weight = torch.tensor([min(neg_count / pos_count, 10.0)], device=DEVICE)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    else:
        criterion = nn.MSELoss()

    # Densify one mini-batch at a time. Do not call .toarray() on all of X_train.
    sample_indices = np.arange(X_train.shape[0])
    for _ in range(epochs):
        np.random.shuffle(sample_indices)
        model.train()
        for start in range(0, len(sample_indices), batch_size):
            batch_indices = sample_indices[start:start + batch_size]

            # BatchNorm needs at least two rows while training.
            if len(batch_indices) == 1:
                continue

            xb = torch.from_numpy(_dense_batch(X_train, batch_indices)).to(DEVICE)
            yb = torch.as_tensor(y_train[batch_indices], dtype=torch.float32, device=DEVICE)

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

    raw_out = _predict_in_batches(model, X_test)

    result = {
        'model': 'Neural Network (MLP)',
        'task': task,
        'task_type': task_type,
        'split_seed': SEED
    }

    if task_type == 'classification':
        probs = 1.0 / (1.0 + np.exp(-raw_out))
        preds = (probs >= 0.5).astype(int)
        result.update({
            'accuracy': round(accuracy_score(y_test, preds), 4),
            'precision': round(precision_score(y_test, preds, zero_division=0), 4),
            'recall': round(recall_score(y_test, preds, zero_division=0), 4),
            'f1_score': round(f1_score(y_test, preds, zero_division=0), 4),
            'roc_auc': round(roc_auc_score(y_test, probs), 4),
            'mae': np.nan,
            'rmse': np.nan,
            'r2': np.nan
        })
    else:
        result.update({
            'accuracy': np.nan,
            'precision': np.nan,
            'recall': np.nan,
            'f1_score': np.nan,
            'roc_auc': np.nan,
            'mae': round(mean_absolute_error(y_test, raw_out), 4),
            'rmse': round(root_mean_squared_error(y_test, raw_out), 4),
            'r2': round(r2_score(y_test, raw_out), 4)
        })

    print(f"[{task}] Done -> {result}")
    return result


def main():
    os.makedirs('results', exist_ok=True)
    df = load_and_prepare_base('data/DataCoSupplyChainDataset.csv')

    tasks = [
        ('fraud', 'classification'),
        ('late_delivery', 'classification'),
        ('sales', 'regression'),
        ('benefit_per_order', 'regression')
    ]

    results = [train_and_evaluate(df, task, t_type) for task, t_type in tasks]
    results_df = pd.DataFrame(results)
    results_df.to_csv('results/nn_results.csv', index=False)
    print("\nSaved all NN results to results/nn_results.csv")


if __name__ == '__main__':
    main()
