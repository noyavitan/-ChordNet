"""Training loop with progress bars, mixup, early stopping, and keyboard exit."""
import sys
import select
import torch
import torch.nn as nn
import numpy as np
from tqdm import tqdm
from config import (
    LEARNING_RATE, WEIGHT_DECAY, MIN_LR, MAX_EPOCHS,
    EARLY_STOP_PATIENCE, LABEL_SMOOTHING, MIXUP_ALPHA, MODELS_DIR
)


def mixup_data(x, y, alpha, n_classes):
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0
    batch_size = x.size(0)
    index = torch.randperm(batch_size, device=x.device)
    mixed_x = lam * x + (1 - lam) * x[index]
    y_onehot = torch.zeros(batch_size, n_classes, device=x.device)
    y_onehot.scatter_(1, y.unsqueeze(1), 1.0)
    mixed_y = lam * y_onehot + (1 - lam) * y_onehot[index]
    return mixed_x, mixed_y


def check_quit():
    try:
        if select.select([sys.stdin], [], [], 0.0)[0]:
            key = sys.stdin.readline().strip()
            if key.lower() == 'q':
                return True
    except Exception:
        pass
    return False


def train_model(model, train_loader, test_loader, class_weights, n_classes, device):
    model = model.to(device)
    class_weights = class_weights.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=LABEL_SMOOTHING)
    criterion_soft = nn.KLDivLoss(reduction='batchmean')
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS, eta_min=MIN_LR)

    best_test_acc = 0.0
    patience_counter = 0
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    best_model_path = MODELS_DIR / "best_model.pt"

    print(f"\nTraining")
    print(f"{'='*70}")
    print(f"Device: {device}")
    print(f"Train batches: {len(train_loader)} | Test batches: {len(test_loader)}")
    print(f"Press 'q' + Enter to stop training early and save model.\n")

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch:3d}/{MAX_EPOCHS}", ncols=100, leave=False)
        for batch_x, batch_y in pbar:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            mixed_x, mixed_y = mixup_data(batch_x, batch_y, MIXUP_ALPHA, n_classes)

            optimizer.zero_grad()
            logits = model(mixed_x)
            log_probs = torch.log_softmax(logits, dim=1)
            loss = criterion_soft(log_probs, mixed_y)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * batch_x.size(0)
            with torch.no_grad():
                preds = model(batch_x).argmax(dim=1)
                train_correct += (preds == batch_y).sum().item()
            train_total += batch_x.size(0)
            pbar.set_postfix({'loss': f'{train_loss/train_total:.4f}', 'acc': f'{100*train_correct/train_total:.1f}%'})

        pbar.close()
        scheduler.step()
        train_loss /= train_total
        train_acc = 100 * train_correct / train_total

        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x, batch_y = batch_x.to(device), batch_y.to(device)
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                test_loss += loss.item() * batch_x.size(0)
                test_correct += (logits.argmax(dim=1) == batch_y).sum().item()
                test_total += batch_x.size(0)

        test_loss /= max(test_total, 1)
        test_acc = 100 * test_correct / max(test_total, 1)
        lr = optimizer.param_groups[0]['lr']

        print(f"Epoch {epoch:3d}/{MAX_EPOCHS} | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:5.1f}% | "
              f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:5.1f}% | LR: {lr:.6f}")

        if test_acc > best_test_acc:
            best_test_acc = test_acc
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  >> New best test accuracy: {test_acc:.1f}% (model saved)")
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOP_PATIENCE:
            print(f"\nEarly stopping: no improvement for {EARLY_STOP_PATIENCE} epochs.")
            break

        if check_quit():
            print(f"\nUser requested stop. Saving current model...")
            torch.save(model.state_dict(), best_model_path)
            break

    print(f"\nTraining complete. Best test accuracy: {best_test_acc:.1f}%")
    model.load_state_dict(torch.load(best_model_path, weights_only=True))
    print(f"{'='*70}\n")
    return model
