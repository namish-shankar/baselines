import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score as sk_f1
# Added Precision and Recall imports
from sklearn.metrics import precision_score as sk_precision
from sklearn.metrics import recall_score as sk_recall
from utils import get_model_efficiency

class DartsCell(nn.Module):
    HIDDEN = 128  # shared output dim for all options

    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.options = nn.ModuleList([
            nn.Sequential(nn.Linear(in_dim, 64),  nn.ReLU(), nn.Linear(64,  self.HIDDEN)),  # narrow
            nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU(), nn.Linear(128, self.HIDDEN)),  # medium
            nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, self.HIDDEN)),  # wide
        ])  
        self.alphas = nn.Parameter(torch.randn(3) * 1e-3)
        self.classifier = nn.Linear(self.HIDDEN, out_dim)

    def forward(self, x):
        weights = F.softmax(self.alphas, dim=-1)
        mixed = sum(w * op(x) for w, op in zip(weights, self.options))
        return self.classifier(mixed)

def run_darts_search(train_loader, val_loader, input_dim, output_dim, epochs=4):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DartsCell(input_dim, output_dim).to(device)
    criterion = nn.CrossEntropyLoss()

    optimizer_w = torch.optim.Adam(
        [p for n, p in model.named_parameters() if n != 'alphas'], lr=1e-3
    )
    optimizer_a = torch.optim.Adam([model.alphas], lr=3e-4)

    results = []
    
    for epoch in range(epochs):
        model.train()
        val_iter = iter(val_loader) # Reset iterator each epoch for the alpha update
        
        # --- Step 1: Update architecture params (alphas) on val batch ---
        try:
            x_val, y_val = next(val_iter)
        except StopIteration:
            val_iter = iter(val_loader)
            x_val, y_val = next(val_iter)

        x_val = x_val.view(x_val.size(0), -1).to(device)
        y_val = y_val.to(device)
        
        optimizer_a.zero_grad()
        loss_a = criterion(model(x_val), y_val)
        loss_a.backward()
        optimizer_a.step()

        # --- Step 2: Update weights on training batches ---
        for x, y in train_loader:
            x = x.view(x.size(0), -1).to(device)
            y = y.to(device)
            optimizer_w.zero_grad()
            loss_w = criterion(model(x), y)
            loss_w.backward()
            optimizer_w.step()

        # --- Evaluate on full val set ---
        model.eval()
        correct, total = 0, 0
        all_preds, all_labels = [], []
        
        with torch.no_grad():
            for x, y in val_loader:
                x = x.view(x.size(0), -1).to(device)
                y = y.to(device)
                outputs = model(x)
                preds = outputs.argmax(dim=1)
                
                correct += (preds == y).sum().item()
                total += y.size(0)
                
                # Move to CPU for sklearn metrics
                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(y.cpu().numpy())

        # Metric Calculations
        acc = correct / total
        # average='macro' is best for balanced comparison in multi-class (CIFAR/MNIST)
        f1 = sk_f1(all_labels, all_preds, average='macro', zero_division=0)
        precision = sk_precision(all_labels, all_preds, average='macro', zero_division=0)
        recall = sk_recall(all_labels, all_preds, average='macro', zero_division=0)
        
        params, flops, latency, memory_mb = get_model_efficiency(model, input_dim)
        
        results.append({
            "accuracy": acc, 
            "f1_score": f1,
            "precision": precision, # Matches your plotting script key
            "recall": recall,       # Matches your plotting script key
            "params": params, 
            "flops": flops,
            "latency": latency, 
            "memory_mb": memory_mb
        })
        
        print(f"DARTS Epoch {epoch+1}/{epochs} | Acc: {acc:.4f} | Prec: {precision:.4f} | Rec: {recall:.4f}")

    return results