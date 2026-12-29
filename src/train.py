import argparse, json, os, random, time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
import torchvision.transforms as transforms
from mixup import mixup_data, mixup_criterion
from model import get_resnet18_cifar

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def get_dataloaders(batch_size=256, noise_rate=0.0, seed=42):
    mean, std = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    train_set = torchvision.datasets.CIFAR10(root="/content/data", train=True, download=True, transform=train_tf)
    test_set = torchvision.datasets.CIFAR10(root="/content/data", train=False, download=True, transform=test_tf)

    if noise_rate > 0:
        rng = np.random.RandomState(seed)
        n = len(train_set.targets)
        noisy_idx = rng.choice(n, int(noise_rate * n), replace=False)
        for idx in noisy_idx:
            train_set.targets[idx] = int(rng.randint(0, 10))

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True, persistent_workers=True)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=True, persistent_workers=True)
    return train_loader, test_loader

def train_one_epoch(model, loader, criterion, optimizer, scaler, device, alpha):
    model.train()
    use_amp = (device.type == "cuda")
    total_loss, correct, total = 0.0, 0.0, 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", enabled=use_amp):
            if alpha > 0:
                mixed_x, y_a, y_b, lam = mixup_data(inputs, targets, alpha)
                outputs = model(mixed_x)
                loss = mixup_criterion(criterion, outputs, y_a, y_b, lam)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        _, predicted = outputs.max(1)
        if alpha > 0:
            correct += (lam * predicted.eq(y_a).float() + (1 - lam) * predicted.eq(y_b).float()).sum().item()
        else:
            correct += predicted.eq(targets).sum().item()
        total_loss += loss.item() * inputs.size(0)
        total += targets.size(0)
    return total_loss / total, 100.0 * correct / total

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        total_loss += loss.item() * inputs.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(targets).sum().item()
        total += targets.size(0)
    return total_loss / total, 100.0 * correct / total

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--noise_rate", type=float, default=0.0)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, required=True)
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    name = f"history_alpha_{args.alpha}.json" if args.noise_rate == 0.0 else f"history_alpha_{args.alpha}_noise_{args.noise_rate}.json"
    out_path = os.path.join(args.save_dir, name)

    if os.path.exists(out_path):
        print(f">>> Already exists, skipping: {name}")
        return

    set_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n>>> Running on {device} | alpha={args.alpha} | noise={args.noise_rate}")
    t0 = time.time()

    train_loader, test_loader = get_dataloaders(args.batch_size, args.noise_rate, args.seed)
    model = get_resnet18_cifar().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_loader, criterion, optimizer, scaler, device, args.alpha)
        te_loss, te_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        history["train_loss"].append(tr_loss)
        history["train_acc"].append(tr_acc)
        history["test_loss"].append(te_loss)
        history["test_acc"].append(te_acc)
        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:02d}/{args.epochs} | Train Acc: {tr_acc:.2f}% | Test Acc: {te_acc:.2f}%")

    with open(out_path, "w") as f:
        json.dump(history, f, indent=2)
    print(f"Done in {(time.time()-t0)/60:.1f} min | Best Test Acc: {max(history['test_acc']):.2f}% | Saved to Drive: {name}")

if __name__ == "__main__":
    main()
