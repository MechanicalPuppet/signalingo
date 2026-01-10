# tools/check_onnx_opset.py
import onnx

def main():
    model_path = "models/sign_lstm.onnx"  # cambia si tu ruta es distinta
    m = onnx.load(model_path)
    opsets = [(i.domain or "ai.onnx", i.version) for i in m.opset_import]
    print("opset:", opsets)

if __name__ == "__main__":
    main()