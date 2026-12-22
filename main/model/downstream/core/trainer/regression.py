from abc import ABC, abstractmethod

import lightning
import torch
import torch.nn.functional as F
from lightning.pytorch.utilities.types import OptimizerLRScheduler
from torch import nn
from torchmetrics import MeanSquaredError, MeanAbsoluteError

from main.core_data.media.audio import Audio
from main.core_data.media.ecg import ECG
from main.core_data.media.eeg import EEG
from main.core_data.media.video import Video
from main.model.downstream.core.utils import dequantize


class RegressionTrainer(lightning.LightningModule, ABC):
    default_dequantize_keys = [EEG.modality_code(), Video.modality_code(), Audio.modality_code(), ECG.modality_code()]

    def __init__(self, model: nn.Module, seed: int, out_dim: int = 3, lr=3e-4, backbone_lr=3e-5):
        super().__init__()
        self.model: nn.Module = model
        self.save_hyperparameters(ignore=["model"])
        # Train metrics
        self.train_rmse = MeanSquaredError(squared=False)
        # Validation metrics
        self.val_rmse = MeanSquaredError(squared=False)
        self.val_mae = MeanAbsoluteError()
        # Test metrics
        self.test_rmse = MeanSquaredError(squared=False)
        self.test_mae = MeanAbsoluteError()

        # Per-dimension validation metrics
        self.val_rmse_dims = nn.ModuleList([MeanSquaredError(squared=False) for _ in range(out_dim)])
        self.val_mae_dims = nn.ModuleList([MeanAbsoluteError() for _ in range(out_dim)])

        # Per-dimension test metrics
        self.test_rmse_dims = nn.ModuleList([MeanSquaredError(squared=False) for _ in range(out_dim)])
        self.test_mae_dims = nn.ModuleList([MeanAbsoluteError() for _ in range(out_dim)])
        self.out_dim: int = out_dim

    def configure_optimizers(self) -> OptimizerLRScheduler:
        return torch.optim.AdamW([{"params": [p for p in self.model.parameters() if p.requires_grad],
                                  "lr": self.hparams.lr}])

    @abstractmethod
    def extract_target(self, batch):
        pass

    def _masked_predictions(self, batch):
        y = self.extract_target(batch).reshape(-1, self.out_dim)
        valid = y.isfinite()
        targets = y[valid]
        if targets.numel() == 0:
            return None

        x = dequantize(batch, self.default_dequantize_keys)
        pred = self.model(x).reshape_as(y)
        return pred, y, valid, targets

    def training_step(self, batch):
        result = self._masked_predictions(batch)
        if result is None:
            return None
        pred, _, valid, targets = result
        predictions = pred[valid]

        loss = F.mse_loss(predictions, targets)
        self.train_rmse.update(predictions, targets)
        self.log("train_loss", loss, prog_bar=True, batch_size=targets.numel())
        self.log("train_rmse", self.train_rmse, prog_bar=True)
        return loss

    def validation_step(self, batch):
        return self._evaluation_step(
            batch, "val", self.val_rmse, self.val_mae, self.val_rmse_dims, self.val_mae_dims
        )

    def test_step(self, batch):
        return self._evaluation_step(
            batch, "test", self.test_rmse, self.test_mae, self.test_rmse_dims, self.test_mae_dims
        )

    def _evaluation_step(self, batch, stage, rmse, mae, rmse_dims, mae_dims):
        result = self._masked_predictions(batch)
        if result is None:
            return None
        pred, y, valid, targets = result
        predictions = pred[valid]
        loss = F.mse_loss(predictions, targets)
        rmse.update(predictions, targets)
        mae.update(predictions, targets)
        self.log(f"{stage}_loss", loss, prog_bar=True, batch_size=targets.numel())
        self.log(f"{stage}_rmse", rmse, prog_bar=True)
        self.log(f"{stage}_mae", mae, prog_bar=True, on_step=False, on_epoch=True)

        for i in range(self.out_dim):
            rows = valid[:, i]
            dimension_targets = y[rows, i]
            if dimension_targets.numel() == 0:
                continue
            dimension_predictions = pred[rows, i]
            rmse_dims[i].update(dimension_predictions, dimension_targets)
            mae_dims[i].update(dimension_predictions, dimension_targets)
            self.log(f"{stage}_rmse_dim_{i}", rmse_dims[i], on_step=False, on_epoch=True)
            self.log(f"{stage}_mae_dim_{i}", mae_dims[i], on_step=False, on_epoch=True)

        return loss
