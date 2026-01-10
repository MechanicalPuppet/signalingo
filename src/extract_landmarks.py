import os, glob, cv2, argparse, numpy as np, mediapipe as mp

def vec_from_hand(hand):
    pts = np.array([[lm.x, lm.y, lm.z] for lm in hand.landmark], dtype=np.float32)
    wrist = pts[0].copy()
    pts -= wrist
    scale = np.linalg.norm(pts[9]) + 1e-6   # muñeca→MCP dedo medio
    pts /= scale
    return pts.flatten()  # 21*3 = 63

def pad_or_trim(seq, T=64):
    t = len(seq)
    if t == 0:
        return np.zeros((T,63), np.float32)
    if t >= T:
        idx = np.linspace(0, t-1, T).astype(int)
        return np.array(seq, dtype=np.float32)[idx]
    out = np.zeros((T,63), np.float32)
    out[:t] = np.array(seq, np.float32)
    return out

def process_video(path, T):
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
            else:
                seq.append(np.zeros(63, np.float32))
    cap.release()
    return pad_or_trim(seq, T)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", default="data/raw_videos")
    ap.add_argument("--out_dir", default="data/landmarks_npz")
    ap.add_argument("--frames", type=int, default=64)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    classes = [d for d in glob.glob(os.path.join(args.in_dir,"*")) if os.path.isdir(d)]
    count = 0
    for cls in classes:
        label = os.path.basename(cls)
        vids = []
        for ext in ("*.mp4","*.avi","*.mov","*.mkv"):
            vids += glob.glob(os.path.join(cls, ext))
        for v in vids:
            base = os.path.splitext(os.path.basename(v))[0]
            out = os.path.join(args.out_dir, f"{label}__{base}.npz")
            x = process_video(v, args.frames)       # (64,63)
            np.savez_compressed(out, x=x, y=label)
            count += 1
            print("[+]", out)
    print(f"[✓] Generados {count} npz en {args.out_dir}")

if __name__ == "__main__":
    main()
