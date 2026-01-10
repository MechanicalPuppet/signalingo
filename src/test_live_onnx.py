import cv2
import numpy as np
import mediapipe as mp
import onnxruntime as ort
import json
from collections import deque

# ========== CONFIGURACIÓN ==========
# Deben coincidir con tu entrenamiento/export:
T = 64            # ventana temporal (frames)
INCLUDE_Z = True  # True => D=63 (x,y,z); False => D=42 (x,y)
D = 63 if INCLUDE_Z else 42

MODEL_PATH = "models/sign_lstm.onnx"
LABELS_PATH = "models/labels.json"
NONE_LABEL = "NONE"  # cambia si usaste otro nombre para la clase idle

# "Gate" para robustez (ajusta al gusto)
CONF_THRESH = 0.65     # confianza mínima
MARGIN_THRESH = 0.20   # p1 - p2 mínimo
STABLE_FRAMES = 10     # frames consecutivos estables para contar 1 repetición
REPEATS_REQUIRED = 2   # repeticiones para aceptar la seña
GAP_FRAMES = 12        # "silencio" entre repeticiones

# Índice de cámara (0 = cámara por defecto)
CAM_INDEX = 0


# ========== UTILIDADES ==========
def load_labels(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def softmax(x):
    x = np.array(x, dtype=np.float32)
    x = x - np.max(x)
    e = np.exp(x)
    return e / (np.sum(e) + 1e-6)

def put_text(frame, text, org, scale=0.7, color=(255, 255, 255)):
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)

def vec_from_hand(hand):
    """
    Convierte 21 landmarks (x,y,z) a vector normalizado:
    - Traslada al origen (resta la muñeca, índice 0)
    - Escala por la distancia |wrist -> MCP del dedo medio| (índice 9)
    Resultado:
      - INCLUDE_Z=True  -> (63,)  (21*3)
      - INCLUDE_Z=False -> (42,)  (21*2)
    """
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark], dtype=np.float32)
    wrist = pts[0].copy()
    pts -= wrist
    scale = np.linalg.norm(pts[9]) + 1e-6
    pts /= scale
    if INCLUDE_Z:
        return pts.flatten()
    return pts[:, :2].flatten()


# ========== MAIN ==========
def main():
    labels = load_labels(LABELS_PATH)
    sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])

    mp_hands = mp.solutions.hands
    cap = cv2.VideoCapture(CAM_INDEX)
    buffer = deque(maxlen=T)

    # Estado del "gate" robusto
    stable_label = None
    stable_count = 0
    repeats = 0
    gap = GAP_FRAMES
    final_display = ""   # lo último aceptado (para mostrar)
    show_idle = ""       # texto "IDLE" cuando NONE está activo

    with mp_hands.Hands(model_complexity=0, max_num_hands=1) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            # Vector de features por frame
            if res.multi_hand_landmarks:
                v = vec_from_hand(res.multi_hand_landmarks[0])
            else:
                v = np.zeros(D, dtype=np.float32)  # sin mano -> idle

            buffer.append(v)

            # Valores para HUD
            shown = final_display
            show_idle = ""
            cand = ""
            p1 = 0.0
            margin = 0.0
            # --- Inferencia cuando la ventana está llena ---
            if len(buffer) == T:
                x = np.stack(buffer, axis=0).astype(np.float32)  # (T,D)
                x = x[None, ...]  # (1,T,D)

                logits = sess.run(None, {"input": x})[0]  # (1, n_classes)
                probs = softmax(logits[0])
                top2 = np.argsort(probs)[-2:][::-1]
                p1, p2 = float(probs[top2[0]]), float(probs[top2[1]])
                cand = labels[top2[0]]
                margin = p1 - p2
                confident = (p1 >= CONF_THRESH) and (margin >= MARGIN_THRESH)

                # Política con clase NONE (idle)
                if confident and cand == NONE_LABEL:
                    # Forzar estado idle, reiniciar estabilidad/repeticiones
                    stable_label = None
                    stable_count = 0
                    repeats = 0
                    gap = min(gap + 1, GAP_FRAMES)
                    show_idle = "IDLE"
                else:
                    # Gate normal
                    if not confident:
                        stable_label = None
                        stable_count = 0
                        gap = min(gap + 1, GAP_FRAMES)
                    else:
                        if stable_label == cand:
                            stable_count += 1
                        else:
                            stable_label = cand
                            stable_count = 1

                        if stable_count >= STABLE_FRAMES and gap >= GAP_FRAMES:
                            repeats += 1
                            gap = 0
                            stable_count = 0

                    if confident:
                        gap = max(gap - 1, 0)

                    if repeats >= REPEATS_REQUIRED and stable_label and stable_label != NONE_LABEL:
                        shown = stable_label
                        repeats = 0
                        gap = 0
                        stable_label = None
                        stable_count = 0

                final_display = shown

            # --- UI ---
            if shown:
                put_text(frame, shown, (20, 50), scale=1.1)
            if show_idle:
                put_text(frame, show_idle, (20, 90), scale=0.9, color=(200, 255, 200))

            # HUD de depuración (derecha)
            h, w = frame.shape[:2]
            hud = [
                f"cand: {cand}",
                f"p1: {p1:.2f}  margin: {margin:.2f}",
                f"CONF:{CONF_THRESH:.2f}  MARG:{MARGIN_THRESH:.2f}",
                f"stable:{stable_count}/{STABLE_FRAMES}  rep:{repeats}/{REPEATS_REQUIRED}  gap:{gap}/{GAP_FRAMES}",
            ]
            y = 25
            for ln in hud:
                put_text(frame, ln, (w - 470, y), scale=0.55)
                y += 22

            cv2.imshow("Sign Live (ONNX + MediaPipe)", frame)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord('q')):  # ESC o q para salir
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
