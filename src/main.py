import argparse
import os
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR

import config
from dataset import get_dataloaders
from evaluate import eval_fn
from model import Net
from train import train_fn


def parse_args():
    parser = argparse.ArgumentParser(description="Train lung disease classifier")
    parser.add_argument("--data-path", type=str, default=config.DATA_PATH)
    parser.add_argument("--model-save-path", type=str, default=config.MODEL_SAVE_PATH)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.data_path or not args.data_path.strip():
        raise ValueError(
            "Dataset path is empty. Pass --data-path or set DATA_PATH in src/config.py."
        )

    train_loader, test_loader = get_dataloaders(
        data_path=args.data_path,
        batch_size=args.batch_size,
        num_workers=config.NUM_WORKERS,
    )

    model = Net(num_classes=config.NUM_CLASSES).to(config.DEVICE)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=args.lr, momentum=config.MOMENTUM
    )
    scheduler = StepLR(optimizer, step_size=config.STEP_SIZE, gamma=config.GAMMA)
    loss_fn = nn.CrossEntropyLoss()

    best_test_accuracy = 0.0
    os.makedirs(os.path.dirname(os.path.abspath(args.model_save_path)), exist_ok=True)
    
    for epoch in range(args.epochs):
        print(f"Starting Epoch {epoch + 1}/{args.epochs}")
        train_accuracy, train_loss = train_fn(
            model, train_loader, optimizer, config.DEVICE, loss_fn
        )
        test_accuracy, test_loss = eval_fn(
            model, test_loader, config.DEVICE, loss_fn
        )
        scheduler.step()

        print(
            f"Epoch {epoch + 1}/{args.epochs} |"
            f"Train Accuracy: {train_accuracy:.2f}% | Train Loss: {train_loss:.2f} |"
            f"Test Accuracy: {test_accuracy:.2f}% | Test Loss: {test_loss:.2f}"
        )

        if test_accuracy > best_test_accuracy:
            best_test_accuracy = test_accuracy
            torch.save(model.state_dict(), args.model_save_path)

    print(f"Saved best model ({best_test_accuracy:.2f}%) to {args.model_save_path}")


if __name__ == "__main__":
    main()
