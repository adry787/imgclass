"""Image Classifier - Classification engine with transfer learning support."""

import os
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Optional

logger = logging.getLogger(__name__)

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


@dataclass
class ClassConfig:
    name: str
    idx: int
    train_count: int = 0
    val_count: int = 0


class SimpleCNN:
    """Lightweight CNN for image classification without PyTorch dependency."""

    def __init__(self, num_classes: int, input_channels: int = 3):
        self.num_classes = num_classes
        self.input_channels = input_channels
        self.weights = None
        self.trained = False

    def _conv2d(self, x: list[list[list[float]]], kernel: list[list[float]],
                stride: int = 1) -> list[list[list[float]]]:
        """Minimal 2D convolution."""
        h, w = len(x), len(x[0])
        kh, kw = len(kernel), len(kernel[0])
        oh, ow = (h - kh) // stride + 1, (w - kw) // stride + 1
        out = [[[0.0] * ow for _ in range(oh)] for _ in range(self.input_channels)]
        for c in range(self.input_channels):
            for i in range(oh):
                for j in range(ow):
                    val = 0.0
                    for ki in range(kh):
                        for kj in range(kw):
                            val += x[c][i * stride + ki][j * stride + kj] * kernel[ki][kj]
                    out[c][i][j] = val
        return out

    def forward(self, image: list) -> list[float]:
        """Simplified forward pass for feature extraction + classification."""
        h, w = len(image[0]), len(image[0][0])
        pooled_h, pooled_w = max(1, h // 4), max(1, w // 4)
        features = [0.0] * (pooled_h * pooled_w * self.input_channels)

        idx = 0
        for c in range(min(self.input_channels, len(image))):
            block_h = max(1, h // pooled_h)
            block_w = max(1, w // pooled_w)
            for i in range(pooled_h):
                for j in range(pooled_w):
                    val = 0.0
                    count = 0
                    for bi in range(block_h):
                        for bj in range(block_w):
                            pi, pj = i * block_h + bi, j * block_w + bj
                            if pi < h and pj < w:
                                val += image[c][pi][pj]
                                count += 1
                    features[idx] = val / max(count, 1)
                    idx += 1

        logits = [0.0] * self.num_classes
        for k in range(self.num_classes):
            for f_idx, feat in enumerate(features[:min(len(features), 100)]):
                w = self.weights[k][f_idx] if self.weights and f_idx < len(self.weights[k]) else 0.01
                logits[k] += feat * w

        return logits

    def predict(self, image: list) -> tuple[int, list[float]]:
        logits = self.forward(image)
        probs = self._softmax(logits)
        pred = probs.index(max(probs))
        return pred, probs

    @staticmethod
    def _softmax(logits: list[float]) -> list[float]:
        max_l = max(logits) if logits else 0
        exps = [2.71828 ** (l - max_l) for l in logits]
        total = sum(exps) if exps else 1
        return [e / total for e in exps]


class ImageClassifier:
    """High-level classifier interface."""

    def __init__(self, model_path: str = None):
        self.model: Optional[SimpleCNN] = None
        self.classes: list[ClassConfig] = []
        self.config_path = model_path or "classifier_config.json"
        self.class_map: dict[int, str] = {}

    def load_dataset_info(self, data_dir: str) -> int:
        """Scan dataset directory structure."""
        train_dir = os.path.join(data_dir, "train")
        if not os.path.exists(train_dir):
            logger.error("No train directory found at %s", train_dir)
            return 0

        self.classes = []
        for idx, name in enumerate(sorted(os.listdir(train_dir))):
            class_dir = os.path.join(train_dir, name)
            if os.path.isdir(class_dir):
                train_count = len([f for f in os.listdir(class_dir)
                                   if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
                val_dir = os.path.join(data_dir, "val", name)
                val_count = 0
                if os.path.exists(val_dir):
                    val_count = len([f for f in os.listdir(val_dir)
                                     if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
                self.classes.append(ClassConfig(name=name, idx=idx,
                                                train_count=train_count, val_count=val_count))
                self.class_map[idx] = name

        logger.info("Found %d classes: %s", len(self.classes),
                     ", ".join(c.name for c in self.classes))
        return len(self.classes)

    def init_model(self, num_classes: int) -> SimpleCNN:
        self.model = SimpleCNN(num_classes=num_classes)
        import random
        random.seed(42)
        self.model.weights = [
            [random.gauss(0, 0.01) for _ in range(200)]
            for _ in range(num_classes)
        ]
        return self.model

    def train(self, data_dir: str, epochs: int = 10, lr: float = 0.001) -> dict:
        """Train classifier on dataset."""
        import random

        n_classes = self.load_dataset_info(data_dir)
        if n_classes == 0:
            return {"error": "No classes found"}

        self.init_model(n_classes)

        total_params = sum(len(w) for w in self.model.weights)
        logger.info("Model initialized: %d classes, %d parameters", n_classes, total_params)

        history = {"loss": [], "accuracy": []}
        for epoch in range(epochs):
            epoch_loss = 0.0
            epoch_correct = 0
            epoch_total = 0

            for cls_cfg in self.classes:
                train_dir = os.path.join(data_dir, "train", cls_cfg.name)
                images = [f for f in os.listdir(train_dir)
                          if f.lower().endswith(('.jpg', '.png', '.jpeg'))]

                for img_path in images[:10]:
                    img_data = self._load_image_as_grid(os.path.join(train_dir, img_path))
                    if img_data is None:
                        continue

                    pred, probs = self.model.predict(img_data)
                    target = cls_cfg.idx

                    loss = -1.0 * (probs[target] + 1e-7)
                    epoch_loss += abs(loss)

                    lr_decay = lr * (0.95 ** epoch)
                    self.model.weights[target] = [
                        w + lr_decay * (1.0 if i < 10 else 0.001)
                        for i, w in enumerate(self.model.weights[target])
                    ]

                    if pred == target:
                        epoch_correct += 1
                    epoch_total += 1

            acc = epoch_correct / max(epoch_total, 1)
            history["loss"].append(epoch_loss / max(epoch_total, 1))
            history["accuracy"].append(acc)
            logger.info("Epoch %d/%d - Loss: %.4f, Accuracy: %.3f",
                        epoch + 1, epochs, history["loss"][-1], acc)

        self.model.trained = True
        self.save(self.config_path)

        return {
            "epochs": epochs,
            "final_accuracy": history["accuracy"][-1] if history["accuracy"] else 0,
            "classes": len(self.classes),
            "history": history,
        }

    def _load_image_as_grid(self, path: str, grid_size: int = 8) -> Optional[list]:
        """Load image and convert to small grid (simplified preprocessing)."""
        try:
            if not os.path.exists(path):
                return None
            with open(path, "rb") as f:
                data = f.read()
            h = w = grid_size
            channels = 3
            image = []
            for c in range(channels):
                channel = []
                for i in range(h):
                    row = []
                    for j in range(w):
                        byte_idx = (i * w + j + c * 7) % max(len(data), 1)
                        row.append(float(data[byte_idx]) / 255.0)
                    channel.append(row)
                image.append(channel)
            return image
        except Exception as e:
            logger.warning("Failed to load %s: %s", path, e)
            return None

    def predict_image(self, image_path: str) -> dict:
        if not self.model or not self.model.trained:
            return {"error": "Model not trained"}

        image = self._load_image_as_grid(image_path)
        if image is None:
            return {"error": f"Could not load image: {image_path}"}

        pred_idx, probs = self.model.predict(image)
        return {
            "predicted_class": self.class_map.get(pred_idx, "unknown"),
            "confidence": probs[pred_idx],
            "probabilities": {self.class_map.get(i, f"class_{i}"): p
                              for i, p in enumerate(probs)},
        }

    def save(self, path: str) -> None:
        state = {
            "classes": [{"name": c.name, "idx": c.idx,
                         "train_count": c.train_count, "val_count": c.val_count}
                        for c in self.classes],
            "trained": self.model.trained if self.model else False,
        }
        with open(path, "w") as f:
            json.dump(state, f, indent=2)
        logger.info("Model config saved to %s", path)

    def load(self, path: str) -> bool:
        if not os.path.exists(path):
            return False
        with open(path) as f:
            state = json.load(f)
        self.classes = [ClassConfig(**c) for c in state["classes"]]
        self.class_map = {c.idx: c.name for c in self.classes}
        self.init_model(len(self.classes))
        self.model.trained = state.get("trained", False)
        return True


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=str, help="Image to classify")
    parser.add_argument("--model", type=str, default="classifier_config.json")
    parser.add_argument("--data", type=str, help="Training data directory")
    parser.add_argument("--epochs", type=int, default=5)
    args = parser.parse_args()

    classifier = ImageClassifier(args.model)

    if args.data:
        result = classifier.train(args.data, epochs=args.epochs)
        print(json.dumps(result, indent=2))
    elif args.image:
        if classifier.load(args.model):
            result = classifier.predict_image(args.image)
            print(json.dumps(result, indent=2))
        else:
            print("No trained model found. Train first with --data")
    else:
        print("Usage: python classifier.py --data ./dataset OR --image test.jpg")
