# tools/check_npz_keys.py
import glob
import os
import numpy as np

def main():
    npz_pattern = os.path.join("data", "landmarks_npz", "*.npz")
    bad = []

    for f in glob.glob(npz_pattern):
        try:
            z = np.load(f, allow_pickle=True)
            keys = sorted(list(z.keys()))
            if "x" not in keys and "arr_0" not in keys and "landmarks" not in keys:
                bad.append((f, keys))
        except Exception as e:
            bad.append((f, [f"ERROR: {e}"]))

    if bad:
        for f, keys in bad[:50]:
            print(f"[BAD] {f} -> keys={keys}")
        if len(bad) > 50:
            print(f"... y {len(bad)-50} más")
    else:
        print("[OK] Todos los archivos tienen alguna clave de datos compatible (x/arr_0/landmarks).")

if __name__ == "__main__":
    main()
