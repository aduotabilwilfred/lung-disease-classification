import os
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import StepLR
import config
from dataset import get_dataloaders
from evaluate import eval_fn
from model import Net
from train import train_fn


def main():
    train_loader, test_loader = get_dataloaders(
        data_path=config.DATA_PATH,
        batch_size=config.BATCH_SIZE,
        num_workers=config.NUM_WORKERS,
    )

    model = Net(num_classes=config.NUM_CLASSES).to(config.DEVICE)
    optimizer = torch.optim.SGD(
        model.parameters(), lr=config.LEARNING_RATE, momentum=config.MOMENTUM
    )
    scheduler = StepLR(optimizer, step_size=config.STEP_SIZE, gamma=config.GAMMA)
    loss_fn = nn.CrossEntropyLoss()

    best_test_accuracy = 0.0
    os.makedirs(os.path.dirname(config.MODEL_SAVE_PATH), exist_ok=True)

    for epoch in range(config.EPOCHS):
        train_accuracy, train_loss = train_fn(
            model, train_loader, optimizer, config.DEVICE, loss_fn
        )
        test_accuracy, test_loss = eval_fn(
            model, test_loader, config.DEVICE, loss_fn
        )
        scheduler.step()

        print(
            f"Epoch {epoch + 1}/{config.EPOCHS} "
            f"Train Accuracy: {train_accuracy:.4f} Train Loss: {train_loss:.4f} "
            f"Test Accuracy: {test_accuracy:.4f} Test Loss: {test_loss:.4f}"
        )

        if test_accuracy > best_test_accuracy:
            best_test_accuracy = test_accuracy
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)


if __name__ == "__main__":
    main()