"""Lightning callback that prints the confusion matrix from `rslearn model test`."""

import json
import os
from typing import Any

import lightning.pytorch as pl
import torch

from rslearn.train.metrics import ConfusionMatrixMetric


class ConfusionMatrixPrinter(pl.Callback):
    """Prints the test confusion matrix and per-class scores, and saves them as JSON in the run folder.

    Needs `enable_confusion_matrix: true` on the SegmentationTask.
    """

    def __init__(self, file_name: str = 'confusion_matrix.json') -> None:
        """Create the callback; `file_name` is written inside the run's checkpoint folder."""
        super().__init__()
        self.file_name = file_name

    def on_test_epoch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
    ) -> None:
        """Print and save the confusion matrix before the module resets its metrics."""
        confusion_matrix = self.get_confusion_matrix(pl_module)
        if not trainer.is_global_zero:
            return

        report = self.to_report(confusion_matrix)
        print(self.to_text(report), flush = True)

        output_path = os.path.join(trainer.default_root_dir, self.file_name)
        with open(output_path, 'w') as file:
            json.dump(report, file, indent = 2)
        print(f'Saved confusion matrix to {output_path}', flush = True)

    @staticmethod
    def get_confusion_matrix(pl_module: pl.LightningModule) -> torch.Tensor:
        """Return the summed (true, predicted) pixel counts from the test metrics."""
        for metric in pl_module.test_metrics.values():
            inner_metric = getattr(metric, 'metric', None)
            if isinstance(inner_metric, ConfusionMatrixMetric):
                confusion_matrix = inner_metric.compute().confusion_matrix.detach().cpu()
                return confusion_matrix.sum(dim = 0) if confusion_matrix.dim() > 2 else confusion_matrix

        raise ValueError(
            'No confusion matrix metric found. Pass '
            '--data.init_args.task.init_args.enable_confusion_matrix=true'
        )

    @staticmethod
    def to_report(confusion_matrix: torch.Tensor) -> dict[str, Any]:
        """Convert a (true, predicted) count matrix to per-class precision, recall, IoU and F1."""
        counts = confusion_matrix.double()
        true_positives = counts.diag()
        actual = counts.sum(dim = 1)
        predicted = counts.sum(dim = 0)
        precision = true_positives / predicted.clamp(min = 1)
        recall = true_positives / actual.clamp(min = 1)
        iou = true_positives / (actual + predicted - true_positives).clamp(min = 1)
        f1 = 2 * precision * recall / (precision + recall).clamp(min = 1e-12)

        return {
            'confusion_matrix': confusion_matrix.long().tolist(),
            'pixels': int(counts.sum().item()),
            'accuracy': (true_positives.sum() / counts.sum().clamp(min = 1)).item(),
            'mean_iou': iou.mean().item(),
            'classes': [
                {
                    'class': index,
                    'true_pixels': int(actual[index].item()),
                    'predicted_pixels': int(predicted[index].item()),
                    'precision': precision[index].item(),
                    'recall': recall[index].item(),
                    'iou': iou[index].item(),
                    'f1': f1[index].item(),
                }
                for index in range(len(actual))
            ],
        }

    @staticmethod
    def to_text(report: dict[str, Any]) -> str:
        """Format the report as a plain-text table for the job log."""
        matrix = report['confusion_matrix']
        width = max(12, *(len(f'{count:,}') + 2 for row in matrix for count in row))
        header = ' ' * 10 + ''.join(f'pred {index}'.rjust(width) for index in range(len(matrix)))
        rows = [
            f'true {index}'.ljust(10) + ''.join(f'{count:,}'.rjust(width) for count in row)
            for index, row in enumerate(matrix)
        ]
        scores = [
            f"class {score['class']}: precision {score['precision']:.4f}  recall {score['recall']:.4f}"
            f"  IoU {score['iou']:.4f}  F1 {score['f1']:.4f}"
            for score in report['classes']
        ]

        return '\n'.join([
            '',
            'Confusion matrix (rows = true label, columns = predicted, counts = valid pixels)',
            header,
            *rows,
            '',
            *scores,
            f"accuracy {report['accuracy']:.4f}  mean IoU {report['mean_iou']:.4f}  pixels {report['pixels']:,}",
            '',
        ])
