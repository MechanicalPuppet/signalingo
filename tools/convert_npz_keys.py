# tools/convert_npz_keys.py
import os
import glob
import numpy as np

IN_DIR = os.path.join("data", "landmarks_npz")
OUT_DIR = IN_DIR  # sobrescribe en el mismo lugar; cambia si quieres backup

# Config (ajústalo si usas otro T/D)
T_TARGET = 64
D_TARGET = 63

def pad_or_trim(x, T=T_TARGET, D=D_TARGET):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        # por si viene plano: (T*D,) -> (T,D)
        t = x.shape[0] // D
        x = x.reshape(t, D)
    if x.shape[1] != D:
        raise ValueError(f"Features D inesperadas: {x.shape[1]} (esperaba {D})")
    t = x.shape[0]
    if t == T:
        return x
    if t > T:
        idx = np.linspace(0, t-1, T).astype(int)
        return x[idx]
    y = np.zeros((T, D), np.float32)
    y[:t] = x
    return y

def convert_file(path):
    try:
        z = np.load(path, allow_pickle=True)
        keys = set(z.keys())

        # Detecta la matriz de datos
        if "x" in keys:
            data = z["x"]
        elif "X" in keys:
            data = z["X"]
        elif "landmarks" in keys:
            data = z["landmarks"]
        elif "arr_0" in keys:
            data = z["arr_0"]
        else:
            print(f"[SKIP] {path} -> no hay clave de datos (x/X/landmarks/arr_0)")
            return

        # Etiqueta
        if "y" in keys:
            label = str(z["y"])
        else:
            # inferir del nombre: LABEL__*.npz o carpeta
            base = os.path.splitext(os.path.basename(path))[0]
            if "__" in base:
                label = base.split("__", 1)[0]
            else:
                label = os.path.basename(os.path.dirname(path))

        x = pad_or_trim(data, T_TARGET, D_TARGET)

        # Sobrescribe (o guarda en OUT_DIR) con claves estandarizadas
        out_path = os.path.join(OUT_DIR, os.path.basename(path))
        np.savez_compressed(out_path, x=x.astype(np.float32), y=label)
        print(f"[OK] {out_path}  -> x:{x.shape}, y:{label}")

    except Exception as e:
        print(f"[ERR] {path} -> {e}")

def main():
    pattern = os.path.join(IN_DIR, "*.npz")
    files = glob.glob(pattern)
    if not files:
        print(f"[!] No se encontraron .npz en {IN_DIR}")
        return
    for f in files:
        convert_file(f)

if __name__ == "__main__":
    main()
