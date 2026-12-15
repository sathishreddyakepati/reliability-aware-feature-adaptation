"""PyTorch MLP tabular classifier with BatchNorm, Dropout, AdamW, and early stopping."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class TabularMLP(nn.Module):
    """2-hidden-layer MLP [256, 128] with ReLU, BatchNorm1d, and Dropout."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        hidden_dims: List[int] | None = None,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        hidden_dims = hidden_dims or [256, 128]
        layers: List[nn.Module] = []
        prev_dim = in_features
        for h_dim in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, h_dim),
                    nn.BatchNorm1d(h_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MLPClassifierWrapper:
    """Scikit-learn-compatible wrapper around TabularMLP with early stopping."""

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        seed: int = 42,
        cfg: Dict[str, Any] | None = None,
    ) -> None:
        cfg = cfg or {}
        self.in_features = in_features
        self.num_classes = num_classes
        self.seed = seed
        self.hidden_dims = cfg.get("hidden_dims", [256, 128])
        self.dropout = float(cfg.get("dropout", 0.2))
        self.lr = float(cfg.get("lr", 1e-3))
        self.weight_decay = float(cfg.get("weight_decay", 1e-4))
        self.batch_size = int(cfg.get("batch_size", 256))
        self.max_epochs = int(cfg.get("max_epochs", 100))
        self.patience = int(cfg.get("patience", 10))

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(seed)
        np.random.seed(seed)

        self.model = TabularMLP(
            in_features=in_features,
            num_classes=num_classes,
            hidden_dims=self.hidden_dims,
            dropout=self.dropout,
        ).to(self.device)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "MLPClassifierWrapper":
        """Train with AdamW and early stopping on X_val cross-entropy loss."""
        train_ds = TensorDataset(
            torch.tensor(X_train, dtype=torch.float32),
            torch.tensor(y_train, dtype=torch.long),
        )
        g = torch.Generator().manual_seed(self.seed)
        train_loader = DataLoader(
            train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            generator=g,
            drop_last=len(X_train) > self.batch_size and (len(X_train) % self.batch_size == 1),
        )

        X_val_t = torch.tensor(X_val, dtype=torch.float32, device=self.device)
        y_val_t = torch.tensor(y_val, dtype=torch.long, device=self.device)

        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )

        best_val_loss = float("inf")
        best_state = None
        epochs_no_improve = 0

        for _ in range(self.max_epochs):
            self.model.train()
            for xb, yb in train_loader:
                xb, yb = xb.to(self.device), yb.to(self.device)
                optimizer.zero_grad()
                logits = self.model(xb)
                loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()

            self.model.eval()
            with torch.no_grad():
                val_logits = self.model(X_val_t)
                val_loss = float(criterion(val_logits, y_val_t).item())

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        self.model.eval()
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return class probability matrix of shape (N, num_classes)."""
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
        logits = self.model(X_t)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
        return probs

    def save(self, save_dir: str | Path, dataset_name: str, seed: int) -> Path:
        """Save frozen PyTorch weights and architecture config."""
        out_dir = Path(save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / f"{dataset_name}_MLP_seed{seed}.pt"
        torch.save(
            {
                "state_dict": self.model.state_dict(),
                "in_features": self.in_features,
                "num_classes": self.num_classes,
                "hidden_dims": self.hidden_dims,
                "dropout": self.dropout,
                "seed": self.seed,
            },
            ckpt_path,
        )
        return ckpt_path
