"""Baixa os modelos de rosto do repositório oficial do OpenCV (opencv_zoo) para models/.

  YuNet  acha os rostos na imagem (~230 KB)
  SFace  transforma um rosto em 128 números para comparar pessoas (~37 MB)

Cada arquivo é conferido pelo SHA-256 publicado no opencv_zoo; se não bater, é apagado.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        "face_detection_yunet/", "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4"),
    "face_recognition_sface_2021dec.onnx": (
        "face_recognition_sface/", "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    folder = Path(__file__).resolve().parent / "models"
    folder.mkdir(exist_ok=True)
    ok = True
    for name, (sub, expected) in MODELS.items():
        dest = folder / name
        if dest.exists() and sha256(dest) == expected:
            print(f"ok      {name} (já estava baixado)")
            continue
        print(f"baixando {name}...")
        urllib.request.urlretrieve(BASE + sub + name, dest)
        if sha256(dest) != expected:
            dest.unlink()
            print(f"ERRO    {name}: o arquivo baixado não confere com o oficial")
            ok = False
        else:
            print(f"ok      {name}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
