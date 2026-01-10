import os
import argparse
import numpy as np
import cv2

import mediapipe as mp

def extract_hand_landmarks(hand_landmarks, dims=3):
    # 21 landmarks, (x,y,z)
    if hand_landmarks is None:
        return np.zeros(21 * dims, dtype=np.float32)
    pts = []
    for lm in hand_landmarks.landmark:
        pts.extend([lm.x, lm.y, lm.z] if dims == 3 else [lm.x, lm.y])
    return np.array(pts, dtype=np.float32)

def extract_pose_landmarks(pose_landmarks, dims=4):
    # 33 landmarks, (x,y,z,visibility)
    if pose_landmarks is None:
        return np.zeros(33 * dims, dtype=np.float32)
    pts = []
    for lm in pose_landmarks.landmark:
        pts.extend([lm.x, lm.y, lm.z, lm.visibility])
    return np.array(pts, dtype=np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_none", help="Directorio de salida")
    ap.add_argument("--seq-len", type=int, default=30, help="Frames por secuencia")
    ap.add_argument("--samples", type=int, default=600, help="Número de secuencias a guardar")
    ap.add_argument("--with-pose", action="store_true", help="Incluye pose (33 puntos)")
    ap.add_argument("--cam", type=int, default=0, help="Índice de cámara")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    mp_holistic = mp.solutions.holistic
    cap = cv2.VideoCapture(args.cam)

    X = []
    y = []  # 0 = none
    seq = []

    with mp_holistic.Holistic(
        static_image_mode=False,
        model_complexity=1,
        smooth_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as holistic:

        saved = 0
        while saved < args.samples:
            ok, frame = cap.read()
            if not ok:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = holistic.process(frame_rgb)

            left = extract_hand_landmarks(res.left_hand_landmarks)
            right = extract_hand_landmarks(res.right_hand_landmarks)

            feats = [left, right]
            if args.with_pose:
                pose = extract_pose_landmarks(res.pose_landmarks)
                feats.append(pose)

            feats = np.concatenate(feats, axis=0)
            seq.append(feats)

            # UI
            cv2.putText(frame, f"Collecting NONE | seq {len(seq)}/{args.seq_len} | saved {saved}/{args.samples}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(frame, "Press Q to quit", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.imshow("NONE Collector", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

            if len(seq) == args.seq_len:
                X.append(np.stack(seq, axis=0))  # (seq_len, features)
                y.append(0)
                seq = []
                saved += 1

    cap.release()
    cv2.destroyAllWindows()

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.int64)

    out_file = os.path.join(args.out, f"none_seq{args.seq_len}_n{len(X)}.npz")
    np.savez_compressed(out_file, X=X, y=y)
    print(f"Saved: {out_file} | X={X.shape} y={y.shape}")

if __name__ == "__main__":
    main()
