 
import torch
import torch.nn as nn
import torch.optim as optim
import time 
from sklearn.metrics import precision_score, recall_score, f1_score

# REPLACE the entire get_model_efficiency function with:
def get_model_efficiency(model, input_dim):
    """Returns param count, FLOPs (approx), avg latency (s), peak memory (MB)."""
    import torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    # 1. Parameter count
    total_params = sum(p.numel() for p in model.parameters())

    # 2. Approximate FLOPs — for Linear layers: FLOPs = 2 * in_features * out_features
    flops = 0
    for module in model.modules():
        if isinstance(module, torch.nn.Linear):
            flops += 2 * module.in_features * module.out_features

    # 3. Latency — average of 100 forward passes
    dummy_input = torch.randn(1, input_dim).to(device)
    # Warm-up
    with torch.no_grad():
        for _ in range(10):
            _ = model(dummy_input)
    start = time.time()
    with torch.no_grad():
        for _ in range(100):
            _ = model(dummy_input)
    avg_latency = (time.time() - start) / 100

    # 4. Peak memory (MB) — GPU if available, else estimate from params
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            _ = model(dummy_input)
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    else:
        # CPU fallback: estimate from parameter bytes (float32 = 4 bytes)
        peak_memory_mb = (total_params * 4) / (1024 ** 2)

    return total_params, flops, avg_latency, peak_memory_mb

def train_and_evaluate(model, train_loader, val_loader, lr, optimizer_name, input_dim):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr) if optimizer_name == 'adam' else optim.SGD(model.parameters(), lr=lr)

    epochs = 12  # Train for 12 epochs

    for epoch in range(epochs):
        model.train()

        for x, y in train_loader:
            x, y = x.view(x.size(0), -1).to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            optimizer.step()

        # ----- Validation every epoch -----
        correct = 0
        total = 0
        all_preds = []
        all_labels = []

        model.eval()
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.view(x.size(0), -1).to(device), y.to(device)
                outputs = model(x)
                _, predicted = torch.max(outputs.data, 1)

                total += y.size(0)
                correct += (predicted == y).sum().item()

                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        accuracy = correct / total
        precision = precision_score(all_labels, all_preds, average='macro', zero_division=0)
        recall = recall_score(all_labels, all_preds, average='macro', zero_division=0)
        f1 = f1_score(all_labels, all_preds, average='macro', zero_division=0)
        # ----- Early stopping for bad architectures -----
        if epoch == 1 and accuracy < 0.03:
            break

    params, flops, latency, memory_mb = get_model_efficiency(model, input_dim)
    return accuracy, precision, recall, f1, params, flops, latency, memory_mb

def save_checkpoint(model, path):
    import os
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)
