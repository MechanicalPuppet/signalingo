# tools/export_onnx13.py
import os, json, torch
import torch.nn as nn

# ==== RUTAS (ajústalas si cambiaste nombres) ====
PT_PATH     = "models/sign_lstm.pt"      # tu checkpoint .pt
ONNX_PATH   = "models/sign_lstm.onnx"   # salida ONNX
LABELS_PATH = "models/labels.json"      # para inferir n_clases

# ==== SHAPES (deben coincidir con tu training) ====
T = 64         # frames por secuencia
D = 63         # 63 si usaste x,y,z (21*3). Si usaste pos+vel sería 126.

# ===== Modelo LSTM minimal =====
class LSTMNet(nn.Module):
    def __init__(self, in_dim=63, hid=256, layers=2, n_classes=10, dropout=0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            in_dim, hid, num_layers=layers, batch_first=True,
            bidirectional=True, dropout=dropout if layers > 1 else 0.0
        )
        self.fc = nn.Linear(hid * 2, n_classes)

    def forward(self, x):          # x: (B, T, D)
        out, _ = self.lstm(x)
        out = out[:, -1]           # último paso temporal
        return self.fc(out)

def main():
    if not os.path.exists(LABELS_PATH):
        raise SystemExit(f"No encontré {LABELS_PATH}.")
    with open(LABELS_PATH, "r", encoding="utf-8") as f:
        classes = json.load(f)
    n_classes = len(classes)
    print(f"[i] n_classes = {n_classes}")

    if not os.path.exists(PT_PATH):
        raise SystemExit(f"No encontré {PT_PATH}.")

    device = "cpu"
    net = LSTMNet(in_dim=D, hid=256, layers=2, n_classes=n_classes, dropout=0.3).to(device)
    state = torch.load(PT_PATH, map_location=device)
    net.load_state_dict(state)
    net.eval()

    dummy = torch.randn(1, T, D, device=device)

    print("[i] Exportando a ONNX (opset 13)…")
    torch.onnx.export(
        net, dummy, ONNX_PATH,
        input_names=["input"], output_names=["logits"],
        opset_version=13,
        do_constant_folding=True,
        dynamic_axes=None  # entrada fija [1, T, D] para Barracuda
    )
    print(f"[✓] Export ONNX -> {ONNX_PATH}")

if __name__ == "__main__":
    main()
