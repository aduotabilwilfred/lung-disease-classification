import torch
from tqdm import tqdm


def eval_fn(model, dataloader, device, criterion):
    model.eval()
    test_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for _, (data, label) in enumerate(tqdm(dataloader, desc="Evaluating", leave=False)):
            data, label = data.to(device), label.to(device)

            output = model(data)
            loss = criterion(output, label)

            pred = output.argmax(dim=1, keepdim=True)

            test_loss += loss.item()
            correct += pred.eq(label.view_as(pred)).sum().item()
            total += label.size(0)

    test_loss = test_loss / len(dataloader)
    accuracy = 100 * correct / total
    return accuracy, test_loss
