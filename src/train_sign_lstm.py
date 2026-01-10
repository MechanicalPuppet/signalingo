import os, glob, argparse, numpy as np, joblib, torch, torch.nn as nn
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
import json

class LSTMNet(nn.Module):
    def __init__(self, in_dim=63, hid=256, layers=2, n_classes=10, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hid, num_layers=layers, batch_first=True,
                            bidirectional=True, dropout=dropout if layers>1 else 0.0)
        self.fc = nn.Linear(hid*2, n_classes)
    def forward(self, x):          # x (B,T,D)
        out,_ = self.lstm(x)
        out = out[:, -1]           # último paso temporal
        return self.fc(out)

def pad_or_trim(seq, T=64, D=63):
    import numpy as np
    seq = np.asarray(seq, dtype=np.float32)
    if seq.ndim == 1:
        # por si viene plano: (T*D,) -> (T,D)
        t = seq.shape[0] // D
        seq = seq.reshape(t, D)
    t, d = seq.shape
    if d != D:
        raise ValueError(f"Features D inesperadas: {d} (esperaba {D})")
    if t == T:
        return seq
    if t > T:
        idx = np.linspace(0, t-1, T).astype(int)
        return seq[idx]
    out = np.zeros((T, D), np.float32)
    out[:t] = seq
    return out

def infer_label_from_path(path):
    import os
    base = os.path.splitext(os.path.basename(path))[0]
    if "__" in base:
        return base.split("__", 1)[0]
    return os.path.basename(os.path.dirname(path))

def load_npz(dirpath, T=64, D=63):
    import glob, os, numpy as np
    X, y = [], []
    skipped = 0
    for p in glob.glob(os.path.join(dirpath, "*.npz")):
        try:
            z = np.load(p, allow_pickle=True)
            # acepta varias claves
            if "x" in z.files: arr = z["x"]
            elif "X" in z.files: arr = z["X"]
            elif "landmarks" in z.files: arr = z["landmarks"]
            elif "arr_0" in z.files: arr = z["arr_0"]
            else:
                skipped += 1
                continue

            x = pad_or_trim(arr, T=T, D=D)

            if "y" in z.files:
                label = str(z["y"])
            else:
                label = infer_label_from_path(p)

            X.append(x); y.append(label)
        except Exception:
            skipped += 1
            continue

    if not X:
        raise ValueError(f"No se cargaron ejemplos válidos desde {dirpath}. Revisa claves/shape.")
    X = np.asarray(X, np.float32)
    y = np.asarray(y)
    print(f"[i] Cargados {len(X)} ejemplos (saltados {skipped}). Shape={X.shape} (T={T}, D={D})")
    return X, y

def augment_batch(xb):
    B, T, D = xb.shape
    for b in range(B):
        # jitter temporal
        if np.random.rand() < 0.5:
            idx = np.linspace(0, T-1, T) + np.random.normal(0, 0.5, T)
            idx = np.clip(idx, 0, T-1).astype(int)
            xb[b] = xb[b, idx]
        # time mask
        if np.random.rand() < 0.3:
            L = np.random.randint(max(1,T//12), max(2,T//5))
            s = np.random.randint(0, max(1,T-L))
            xb[b, s:s+L, :] = 0
        # ruido leve
        if np.random.rand() < 0.5:
            xb[b] += np.random.normal(0,0.01, xb[b].shape)
    return xb

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="data/landmarks_npz")
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--model_out", default="models/sign_lstm.onnx")
    ap.add_argument("--pt_out", default="models/sign_lstm.pt")
    ap.add_argument("--labels_out", default="models/labels.json")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    os.makedirs("models", exist_ok=True)
    np.random.seed(args.seed); torch.manual_seed(args.seed)

    print("[i] Cargando .npz…")
    X, y = load_npz(args.in_dir, T=64, D=63)      # (N,64,63)
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    joblib.dump(le, "models/label_encoder.pkl")
    with open(args.labels_out, "w", encoding="utf-8") as f:
        json.dump(le.classes_.tolist(), f, ensure_ascii=False, indent=2)
    print(f"[✓] classes -> {args.labels_out}")

    Xtr, Xte, ytr, yte = train_test_split(X, y_enc, test_size=0.2, stratify=y_enc, random_state=args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n_classes = len(le.classes_)

    net = LSTMNet(in_dim=63, hid=args.hidden, layers=args.layers,
                  n_classes=n_classes, dropout=args.dropout).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=2e-5)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)

    def to_t(a): return torch.tensor(a, dtype=torch.float32, device=device)
    best_acc, best = 0.0, None

    print("[i] Entrenando…")
    for ep in range(1, args.epochs+1):
        net.train()
        idx = np.random.permutation(len(Xtr))
        for i in range(0, len(Xtr), args.batch):
            sel = idx[i:i+args.batch]
            xb = augment_batch(Xtr[sel].copy())
            yb = ytr[sel]
            xb, yb = to_t(xb), torch.tensor(yb, dtype=torch.long, device=device)
            opt.zero_grad(); logits = net(xb); loss = crit(logits, yb)
            loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
        # val
        net.eval()
        with torch.no_grad():
            logits = net(to_t(Xte))
            acc = (logits.argmax(1).cpu().numpy() == yte).mean()
        print(f"Epoch {ep:03d} | val_acc={acc:.4f}")
        if acc > best_acc:
            best_acc, best = acc, net.state_dict().copy()

    if best is not None:
        net.load_state_dict(best)
    torch.save(net.state_dict(), args.pt_out)
    print(f"[✓] Guardado .pt en {args.pt_out} (val_acc={best_acc:.4f})")

    # Export ONNX (1,64,63) -> (1,n_classes)
    dummy = torch.randn(1, 64, 63, device=device)
    net.eval()
    torch.onnx.export(net, dummy, args.model_out,
                      input_names=["input"], output_names=["logits"],
                      dynamic_axes=None, opset_version=13)
    print(f"[✓] Export ONNX -> {args.model_out}")

if __name__ == "__main__":
    main()
