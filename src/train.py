"""Train the small CNN on MNIST (CPU, a few epochs) and save the weights."""
import json
import time

import torch
from torch.utils.data import DataLoader

from common import RESULTS, WEIGHTS, SmallCNN, mnist


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    return correct / total


def main(epochs=3, seed=0):
    torch.manual_seed(seed)
    train = DataLoader(mnist(True), batch_size=128, shuffle=True)
    test = DataLoader(mnist(False), batch_size=512)
    model = SmallCNN()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.CrossEntropyLoss()
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        for x, y in train:
            opt.zero_grad()
            loss_fn(model(x), y).backward()
            opt.step()
        print(f"epoch {ep + 1}: test accuracy {evaluate(model, test):.4f}")
    torch.save(model.state_dict(), WEIGHTS)
    acc = evaluate(model, test)
    info = {"epochs": epochs, "seed": seed, "test_accuracy": acc,
            "params": sum(p.numel() for p in model.parameters()),
            "train_seconds": round(time.time() - t0, 1)}
    (RESULTS / "train.json").write_text(json.dumps(info, indent=2))
    print(info)


if __name__ == "__main__":
    main()
