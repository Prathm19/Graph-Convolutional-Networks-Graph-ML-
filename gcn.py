"""
gcn.py
Part B - 2-layer GCN on Cora using PyTorch Geometric (Planetoid)
- Auto-downloads dataset
- Saves: part_b/plots/loss_acc.png and part_b/checkpoints/gcn_best.pth
- Prints final test accuracy
"""

import os
import random
import argparse
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

# PyTorch Geometric imports
try:
    from torch_geometric.datasets import Planetoid
    import torch_geometric.transforms as T
    from torch_geometric.nn import GCNConv
except Exception as e:
    raise ImportError("PyTorch Geometric not found. Follow instructions in requirements.txt to install torch-geometric.") from e

# ---------------------------
# Reproducibility
# ---------------------------
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------
# GCN model
# ---------------------------
class GCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, out_channels, dropout=0.5):
        super().__init__()
        self.conv1 = GCNConv(in_channels, hidden_channels, cached=True)
        self.conv2 = GCNConv(hidden_channels, out_channels, cached=True)
        self.dropout = dropout

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        return x


# ---------------------------
# Train & eval
# ---------------------------
def train_and_eval(args):
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.use_cuda else "cpu")

    dataset = Planetoid(root='part_b/data', name='Cora', transform=T.NormalizeFeatures())
    data = dataset[0].to(device)

    model = GCN(dataset.num_node_features, args.hidden, dataset.num_classes, dropout=args.dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_hist = []
    val_acc_hist = []
    test_acc = None

    os.makedirs("part_b/plots", exist_ok=True)
    os.makedirs("part_b/checkpoints", exist_ok=True)

    best_val = 0.0
    best_test = 0.0

    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad()
        out = model(data)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        out = model(data)
        pred = out.argmax(dim=1)

        train_acc = int((pred[data.train_mask] == data.y[data.train_mask]).sum()) / int(data.train_mask.sum())
        val_acc = int((pred[data.val_mask] == data.y[data.val_mask]).sum()) / int(data.val_mask.sum())
        test_acc_cur = int((pred[data.test_mask] == data.y[data.test_mask]).sum()) / int(data.test_mask.sum())

        loss_hist.append(loss.item())
        val_acc_hist.append(val_acc)

        if val_acc > best_val:
            best_val = val_acc
            best_test = test_acc_cur
            torch.save(model.state_dict(), "part_b/checkpoints/gcn_best.pth")

        if epoch % args.log_interval == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} Loss: {loss.item():.4f} TrainAcc: {train_acc:.4f} ValAcc: {val_acc:.4f} TestAcc: {test_acc_cur:.4f}")

    # Final test accuracy corresponding to best validation
    print(f"Best validation accuracy: {best_val:.4f}, Corresponding test accuracy: {best_test:.4f}")
    with open("part_b/metrics.txt", "w") as f:
        f.write(f"best_val:{best_val}\nbest_test:{best_test}\n")

    # Plot loss & val acc
    fig, ax1 = plt.subplots(figsize=(8,5))
    ax1.plot(loss_hist, label='train loss')
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss')
    ax2 = ax1.twinx()
    ax2.plot(val_acc_hist, label='val acc', linestyle='--')
    ax2.set_ylabel('Val Accuracy')
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')
    plt.title('GCN Training')
    plt.tight_layout()
    plt.savefig("part_b/plots/loss_acc.png")
    plt.close()
        
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--use_cuda", action="store_true")
    args = parser.parse_args()

    train_and_eval(args)
#