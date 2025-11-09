# src/inference_live.py
import cv2
import numpy as np
import mediapipe as mp
import torch
import joblib
from collections import deque
from train_lstm_seq import LSTMNet

# ---------- Parámetros de robustez ----------
CONF_THRESH = 0.65     # confianza mínima para aceptar candidata
MARGIN_THRESH = 0.15   # margen mínimo (top1 - top2)
T = 48                 # frames de la ventana temporal (≈ duración típica de la seña)
STABLE_FRAMES = 8      # frames consecutivos con la MISMA etiqueta para contar 1 repetición
REPEATS_REQUIRED = 2   # repeticiones de la MISMA seña necesarias antes de mostrar
GAP_FRAMES = 10        # frames "idle" entre repeticiones (silencio mínimo)


def vec_from_hand(hand):
    """Convierte los 21 landmarks en vector (63,) normalizado (traslación y escala)."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark], dtype=np.float32)
    wrist = pts[0].copy()
    pts -= wrist
    scale = np.linalg.norm(pts[9]) + 1e-6  # muñeca->MCP dedo medio
    pts /= scale
    return pts.flatten()


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    le = joblib.load("models/label_encoder.pkl")

    net = LSTMNet(
        in_dim=63,
        hid=256,
        layers=2,
        n_classes=len(le.classes_),
        dropout=0.3
    )
    net.load_state_dict(torch.load("models/lsm_lstm.pt", map_location=device))
    net.to(device).eval()

    mp_hands = mp.solutions.hands
    cap = cv2.VideoCapture(0)

    buffer = deque(maxlen=T)

    # Estado del "gate" robusto
    stable_label = None
    stable_count = 0
    repeats = 0
    gap = GAP_FRAMES
    final_display = ""   # lo que mostramos

    with mp_hands.Hands(model_complexity=0, max_num_hands=1) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            if res.multi_hand_landmarks:
                v = vec_from_hand(res.multi_hand_landmarks[0])
            else:
                v = np.zeros(63, dtype=np.float32)  # idle (sin mano / no válida)
            buffer.append(v)

            shown = final_display  # por defecto, mantener lo último aceptado
            if len(buffer) == T:
                x = np.stack(buffer, axis=0)[None, ...]  # (1,T,63)

                with torch.no_grad():
                    logits = net(torch.tensor(x, dtype=torch.float32, device=device))
                    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

                # Top-2 para margen
                top2 = probs.argsort()[-2:][::-1]
                p1, p2 = probs[top2[0]], probs[top2[1]]
                cand = le.inverse_transform([top2[0]])[0]

                # Criterios de aceptación
                confident = (p1 >= CONF_THRESH) and ((p1 - p2) >= MARGIN_THRESH)

                if not confident:
                    # estado "idle": reinicia estabilidad y aumenta "gap"
                    stable_label = None
                    stable_count = 0
                    gap = min(gap + 1, GAP_FRAMES)
                else:
                    if stable_label == cand:
                        stable_count += 1
                    else:
                        stable_label = cand
                        stable_count = 1

                    # ¿se alcanzó estabilidad para contar 1 repetición?
                    if stable_count >= STABLE_FRAMES:
                        # ¿hubo suficiente "silencio" entre repeticiones?
                        if gap >= GAP_FRAMES:
                            repeats += 1
                            gap = 0
                            # Reinicia el contador para forzar que suelte y repita
                            stable_count = 0

                # dinámica de gap: decrece si hay confianza, crece si no
                if confident:
                    gap = max(gap - 1, 0)

                # ¿ya mostrarnos el resultado?
                if repeats >= REPEATS_REQUIRED:
                    shown = stable_label or cand
                    # Reset tras mostrar (puedes omitir si quieres mantenerlo)
                    repeats = 0
                    gap = 0
                    stable_label = None
                    stable_count = 0

            # ---------------- UI ----------------
            # Título principal (resultado robusto)
            txt = shown if shown else ""
            cv2.putText(frame, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)

            cv2.imshow("LSM Live (Robust)", frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord('q')):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
