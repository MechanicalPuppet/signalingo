# src/extract_landmarks.py
import os, cv2, glob, numpy as np, argparse
import mediapipe as mp

def vec_from_hand(hand):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark], dtype=np.float32) # (21,3)
    wrist = pts[0].copy()
    pts -= wrist
    scale = np.linalg.norm(pts[9]) + 1e-6  # muñeca→MCP dedo medio
    pts /= scale
    return pts.flatten()  # (63,)

def process_video(path, max_frames=None):
    cap = cv2.VideoCapture(path)
    seq = []
    with mp.solutions.hands.Hands(model_complexity=0, max_num_hands=1) as hands:
        while True:
            ok, frame = cap.read()
            if not ok: break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)
            if res.multi_hand_landmarks:
                seq.append(vec_from_hand(res.multi_hand_landmarks[0]))
            if max_frames and len(seq) >= max_frames: break
    cap.release()
    return np.array(seq, dtype=np.float32)  # (T,63)

def pad_or_trim(seq, T=48):
    if len(seq) == 0:
        return np.zeros((T,63), dtype=np.float32)
    if len(seq) >= T:
        # muestreo uniforme
        idx = np.linspace(0, len(seq)-1, T).astype(int)
        return seq[idx]
    # padding al final
    pad = np.zeros((T - len(seq), 63), dtype=np.float32)
    return np.vstack([seq, pad])

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="data/raw_videos")
    ap.add_argument("--out_dir", default="data/landmarks_npz")
    ap.add_argument("--frames", type=int, default=48)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    classes = sorted([d for d in glob.glob(os.path.join(args.in_dir, "*")) if os.path.isdir(d)])
    for cls_dir in classes:
        label = os.path.basename(cls_dir)
        for vid in glob.glob(os.path.join(cls_dir, "*.mp4")) + glob.glob(os.path.join(cls_dir, "*.avi")):
            seq = process_video(vid)
            arr = pad_or_trim(seq, T=args.frames)  # (T,63)
            out = os.path.join(args.out_dir, f"{label}__{os.path.splitext(os.path.basename(vid))[0]}.npz")
            np.savez_compressed(out, x=arr, y=label)
    print("[✓] Landmarks extraídos.")

if __name__ == "__main__":
    main()