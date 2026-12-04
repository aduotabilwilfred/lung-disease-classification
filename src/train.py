from tqdm import tqdm


def train_fn(model, train_loader, optimizer, device, criterion):
    model.train()
    train_loss = 0.0
    correct = 0
    total = 0

    for _, (data, label) in enumerate(tqdm(train_loader, desc="Training", leave=False)):
        data, label = data.to(device), label.to(device)

        optimizer.zero_grad()
        output = model(data)

        loss = criterion(output, label)
        loss.backward()
        optimizer.step()

        pred = output.argmax(dim=1, keepdim=True)
        correct += pred.eq(label.view_as(pred)).sum().item()

        train_loss += loss.item()
        total += label.size(0)

    train_loss = train_loss / len(train_loader)
    train_accuracy = 100 * correct / total
    return train_accuracy, train_loss
