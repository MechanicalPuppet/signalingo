# src/train_lstm_seq.py
import os
import glob
import argparse
import numpy as np
import joblib
import torch
import torch.nn as nn

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split


# ----------------------------
# Modelo LSTM con dropout
# ----------------------------
class LSTMNet(nn.Module):
    def __init__(self, in_dim=63, hid=256, layers=2, n_classes=10, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            in_dim,
            hid,
            num_layers=layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hid * 2, n_classes)

    def forward(self, x):
        # x: (B, T, 63)
        out, _ = self.lstm(x)
        out = out[:, -1]  # último paso temporal
        return self.fc(out)


# ----------------------------
# Utilidades
# ----------------------------
def load_npz(dirpath):
    X, y = [], []
    for p in glob.glob(os.path.join(dirpath, "*.npz")):
        z = np.load(p, allow_pickle=True)
        X.append(z["x"])     # (T, 63)
        y.append(str(z["y"]))
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    return X, y


def set_seed(seed=42):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def augment_batch(xb):
    """
    Augmentación temporal sencilla:
      - time-jitter (índices perturbados)
      - time-masking (segmento en ceros)
      - ruido gaussiano leve
    xb: (B, T, 63) -> se modifica in-place (haz copia antes si no quieres)
    """
    B, T, _ = xb.shape
    for b in range(B):
        # Jitter temporal (50% prob.)
        if np.random.rand() < 0.5:
            idx = np.linspace(0, T - 1, T) + np.random.normal(0, 0.5, T)
            idx = np.clip(idx, 0, T - 1).astype(int)
            xb[b] = xb[b, idx]

        # Time masking (30% prob.)
        if np.random.rand() < 0.3:
            L = np.random.randint(low=max(1, T // 12), high=max(2, T // 5))
            s = np.random.randint(0, max(1, T - L))
            xb[b, s : s + L, :] = 0

        # Ruido leve (50% prob.)
        if np.random.rand() < 0.5:
            xb[b] += np.random.normal(0, 0.01, xb[b].shape)

    return xb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="data/landmarks_npz", help="Carpeta con .npz")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="models/lsm_lstm.pt")
    args = ap.parse_args()

    os.makedirs("models", exist_ok=True)

    set_seed(args.seed)

    print("[i] Cargando dataset preprocesado (.npz)…")
    X, y = load_npz(args.in_dir)
    if len(X) == 0:
        print("[!] No hay .npz en", args.in_dir)
        return

    print(f"[i] Dataset: X={X.shape}, y={y.shape}, clases={len(np.unique(y))}")

    # Codificador de etiquetas
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    joblib.dump(le, "models/label_encoder.pkl")
    print(f"[✓] Guardado label_encoder en models/label_encoder.pkl")

    # Split (si tienes metadata de signantes, usa split por persona)
    Xtr, Xte, ytr, yte = train_test_split(
        X, y_enc, test_size=0.2, stratify=y_enc, random_state=args.seed
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_classes = len(le.classes_)

    net = LSTMNet(
        in_dim=63,
        hid=args.hidden,
        layers=args.layers,
        n_classes=n_classes,
        dropout=args.dropout,
    ).to(device)

    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
    # Label smoothing ayuda contra sobreajuste (requiere PyTorch 2.x)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    # Scheduler por métrica de validación (accuracy)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", factor=0.5, patience=3
    )

    # Helpers tensores
    def to_t(x): return torch.tensor(x, dtype=torch.float32, device=device)
    def to_y(y): return torch.tensor(y, dtype=torch.long, device=device)

    best_acc, patience, stale = 0.0, 8, 0
    best_state = None

    print("[i] Entrenando…")
    for epoch in range(1, args.epochs + 1):
        net.train()
        # mini-batching
        idx = np.random.permutation(len(Xtr))
        for i in range(0, len(Xtr), args.batch):
            sel = idx[i : i + args.batch]
            xb, yb = Xtr[sel], ytr[sel]
            # augment en copia
            xb = augment_batch(xb.copy())
            xb = to_t(xb)
            yb = to_y(yb)

            opt.zero_grad()
            logits = net(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()

        # Validación
        net.eval()
        with torch.no_grad():
            logits = net(to_t(Xte))
            preds = logits.argmax(1).cpu().numpy()
            acc = (preds == yte).mean()

        print(f"Epoch {epoch:02d} | val_acc={acc:.3f}")
        sched.step(acc)

        # Early-stopping por accuracy
        if acc > best_acc:
            best_acc = acc
            stale = 0
            best_state = net.state_dict()
        else:
            stale += 1
            if stale >= patience:
                print(f"[i] Early stopping (no mejora en {patience} epochs).")
                break

    # Guardar el mejor modelo
    if best_state is not None:
        net.load_state_dict(best_state)
    torch.save(net.state_dict(), args.out)
    print(f"[✓] Modelo guardado en {args.out}")
    print(f"[i] Mejor val_acc={best_acc:.3f}")


if __name__ == "__main__":
    main()
