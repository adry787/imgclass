"""Train Image Classifier on custom dataset."""

import argparse
import json
import logging
import os

from classifier import ImageClassifier


def main():
    parser = argparse.ArgumentParser(description="Train image classifier")
    parser.add_argument("--data", type=str, required=True, help="Dataset root directory")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--output", type=str, default="classifier_config.json")
    args = parser.parse_args()

    if not os.path.exists(os.path.join(args.data, "train")):
        print(f"Error: No 'train' directory found in {args.data}")
        print("Expected structure: {data}/train/{class_name}/images...")
        return

    classifier = ImageClassifier(args.output)
    result = classifier.train(args.data, epochs=args.epochs, lr=args.lr)

    print("\n=== Training Results ===")
    print(json.dumps(result, indent=2))

    if "error" not in result:
        print(f"\nModel saved to {args.output}")
        print(f"Classes: {result['classes']}")
        print(f"Final accuracy: {result['final_accuracy']:.3f}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    main()
