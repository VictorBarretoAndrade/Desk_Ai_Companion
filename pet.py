"""Bichinho de mesa.

Um robozinho de olhos de luz que procura você pela webcam, fica feliz quando
você "faz carinho" chegando a mão perto do ultrassônico da ESP8266, fica
tristinho quando você some e fica bravinho quando você pede um lembrete de
beber água ou de levantar.

Dois estilos (troca com a tecla v):
  robo   robozinho inteiro: cabeça branca, visor preto e corpinho
  visor  só o rostinho num visor preto oval ou redondo, para ir atrás de uma tela

Reconhecimento facial (precisa dos modelos: python baixar_modelos.py):
  aperte c e mexa um pouco a cabeça na frente da câmera. Ele decora seu rosto
  e passa a te cumprimentar, a seguir só você e a desconfiar de quem não conhece.
  O rosto fica só neste PC, em rosto_dono.npz (números, não foto). Sem esse
  arquivo, qualquer pessoa conta como você.

Teclas:  q / Esc  sai           v  troca robô / visor     d  mostra câmera e status
         p  simula carinho      c  cadastra seu rosto (de novo cancela)
         b  aviso de água agora (de novo cancela)    a  "bebi água"
         l  aviso de levantar agora (de novo cancela)
         t  liga/desliga o lembrete de água a cada --agua-min minutos
         s  liga/desliga o lembrete de levantar depois de --sentado-min minutos sentado
Nenhum lembrete começa ligado: ele só fica bravo quando você pede.
"""
import argparse
import math
import random
import threading
import time
from pathlib import Path

import cv2
import numpy as np

try:
    import serial
    from serial.tools import list_ports
except ImportError:  # roda sem sensor, só com a câmera
    serial = None

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:  # sem Pillow o balão usa o texto simples do OpenCV
    Image = None

# --- Ajustes -----------------------------------------------------------------
PET_ON_CM = 10.0       # mão mais perto que isso = carinho
PET_OFF_CM = 14.0      # histerese: só sai do carinho acima disso
CURIOUS_CM = 25.0      # mão chegando perto = curioso
PET_HOLD_S = 1.2       # fica feliz mais um pouquinho depois do carinho
SQUEEZE_S = 0.35       # começo do carinho: olhos "> <", depois "^ ^"
THANKS_S = 2.5         # alegria quando você obedece um lembrete
STAND_S = 30.0         # tempo fora da câmera que conta como "levantou"
LOST_GRACE_S = 0.6     # alguns quadros sem rosto não contam como "sumiu"
SEARCH_AFTER_S = 1.5   # sem rosto por isso tudo = começa a procurar
SAD_AFTER_S = 7.0      # procurou e não achou = fica tristinho
SLEEP_AFTER_S = 25.0   # sozinho por isso tudo = dorme
WAKE_S = 0.9           # duração do "opa, você voltou!"
SENSOR_STALE_S = 0.5   # leitura do sensor mais velha que isso é ignorada
SERIAL_VIDS = {0x10C4, 0x1A86}  # CP210x (NodeMCU Amica) e CH340 (LoLin V3)

# Reconhecimento facial: YuNet acha os rostos, SFace transforma cada um em 128
# números; dois rostos da mesma pessoa dão vetores parecidos (cosseno alto).
HERE = Path(__file__).resolve().parent
YUNET_MODEL = HERE / "models" / "face_detection_yunet_2023mar.onnx"
SFACE_MODEL = HERE / "models" / "face_recognition_sface_2021dec.onnx"
OWNER_FILE = HERE / "rosto_dono.npz"   # seu rosto decorado; fica fora do Git
MATCH_TH = 0.363       # cosseno a partir do qual o SFace diz "mesma pessoa" (valor do OpenCV)
REC_EVERY_S = 0.25     # de quanto em quanto tempo confere quem é cada rosto
STRANGER_AFTER = 3     # leituras abaixo do limite antes de chamar de estranho
TRACK_LOST_S = 0.5     # rosto sumido por isso tudo perde a identidade
ENROLL_N = 20          # amostras do cadastro
ENROLL_EVERY_S = 0.2   # intervalo entre amostras (dá tempo de mexer a cabeça)
GREET_AFTER_S = 10.0   # fora por mais que isso: ao voltar, ele te cumprimenta
GREET_S = 2.5          # duração do "Oi!"

# Rosto: tamanho da área desenhada, distância dos olhos ao centro e quanto eles
# andam ao olhar para os lados / cima-baixo. No visor redondo os olhos ficam
# mais juntos e andam menos, para não sair da borda.
FACES = {
    "robo": dict(size=(456, 290), eye_dx=108, gaze=(70, 40)),
    "oval": dict(size=(500, 330), eye_dx=108, gaze=(55, 28)),
    "redondo": dict(size=(400, 400), eye_dx=92, gaze=(45, 45)),
}
VISOR_ZOOM = 1.3       # o modo visor é ampliado na janela
MOUTH_Y = 70           # boquinha, abaixo do centro do rosto

# Robozinho (pixels da janela)
W, H = 800, 660
HEAD_W, HEAD_H, HEAD_R = 540, 370, 165
VISOR_R = 118          # cantos do visor do robô

# Cores em BGR (o OpenCV usa azul-verde-vermelho)
EYE = (255, 148, 28)        # azul elétrico
SAD_EYE = (225, 128, 30)    # azul mais apagadinho
TEAR = (255, 200, 130)
ANGRY = (120, 125, 255)     # vermelho-salmão do bravinho
BLUSH = (70, 50, 210)
INNER_HEART = (110, 70, 255)
FLOAT_HEART = (130, 90, 255)
BG_TOP = (238, 235, 232)
BG_BOTTOM = (206, 201, 197)
FLOOR = (186, 181, 177)
HEAD = (247, 246, 244)
HEAD_RIM = (212, 208, 204)
VISOR = (16, 13, 12)
VISOR_SHINE = (58, 52, 50)
SLOT = (60, 56, 54)
STATUS = (120, 116, 112)

# Nuvenzinha de bufo: (dx, dy, raio)
PUFF = ((0, 0, 9), (13, -6, 7), (12, 9, 6), (24, 1, 6), (-2, -12, 5))

AA = cv2.LINE_AA


def pt(x, y):
    return int(round(x)), int(round(y))


def rounded_rect(img, x1, y1, x2, y2, r, color):
    x1, y1, x2, y2 = (int(round(v)) for v in (x1, y1, x2, y2))
    r = int(max(0, min(r, (x2 - x1) // 2, (y2 - y1) // 2)))
    if r == 0:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
        return
    cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
    cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
    for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
        cv2.circle(img, (cx, cy), r, color, -1, AA)


def pill(img, cx, cy, w, h, color):
    """Barra de pontas redondas, centrada em (cx, cy)."""
    rounded_rect(img, cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2, min(w, h) / 2, color)


def draw_heart(img, x, y, s, color):
    r = int(round(s * 0.55))
    cv2.circle(img, pt(x - 0.5 * s, y - 0.25 * s), r, color, -1, AA)
    cv2.circle(img, pt(x + 0.5 * s, y - 0.25 * s), r, color, -1, AA)
    tri = np.array([pt(x - 1.03 * s, y), pt(x + 1.03 * s, y), pt(x, y + 1.1 * s)], np.int32)
    cv2.fillConvexPoly(img, tri, color, AA)


def draw_star(img, x, y, s, color):
    """Brilho de quatro pontas."""
    k = s * 0.22
    poly = np.array([pt(x, y - s), pt(x + k, y - k), pt(x + s, y), pt(x + k, y + k),
                     pt(x, y + s), pt(x - k, y + k), pt(x - s, y), pt(x - k, y - k)], np.int32)
    cv2.fillPoly(img, [poly], color, AA)


def draw_anger(img, x, y, s, color):
    """Símbolo de raiva de mangá: quatro arquinhos nos cantos, com a barriga para o centro."""
    r = int(s * 0.62)
    for dx, dy, a0 in ((-1, -1, 0), (1, -1, 90), (1, 1, 180), (-1, 1, 270)):
        cv2.ellipse(img, pt(x + dx * s, y + dy * s), (r, r), 0, a0, a0 + 90, color, max(3, int(s * 0.3)), AA)


def draw_drop(img, x, y, s, color):
    """Gota d'água: bolinha embaixo e ponta em cima. s = raio da bolinha."""
    cv2.circle(img, pt(x, y), int(s), color, -1, AA)
    tri = np.array([pt(x - s * 0.93, y - s * 0.3), pt(x + s * 0.93, y - s * 0.3), pt(x, y - s * 2.4)], np.int32)
    cv2.fillConvexPoly(img, tri, color, AA)


def draw_stretch(img, x, y, s, color):
    """Bonequinho se espreguiçando, de braços para cima."""
    lw = max(3, int(s * 0.22))
    cv2.circle(img, pt(x, y - s * 1.1), int(s * 0.35), color, -1, AA)
    cv2.line(img, pt(x, y - s * 0.7), pt(x, y + s * 0.5), color, lw, AA)
    arms = np.array([pt(x - s * 0.75, y - s * 1.3), pt(x, y - s * 0.4), pt(x + s * 0.75, y - s * 1.3)], np.int32)
    legs = np.array([pt(x - s * 0.55, y + s * 1.3), pt(x, y + s * 0.5), pt(x + s * 0.55, y + s * 1.3)], np.int32)
    cv2.polylines(img, [arms, legs], False, color, lw, AA)


def make_background():
    t = np.linspace(0, 1, H)[:, None, None]
    top, bottom = np.array(BG_TOP, float), np.array(BG_BOTTOM, float)
    bg = (top * (1 - t) + bottom * t).astype(np.uint8)
    return np.repeat(bg, W, axis=1)


# --- Balão de fala (estilo robô) ---------------------------------------------
# texto e ícone de cada balão; o "Oi, <nome>!" é montado na hora
BUBBLES = {"agua": ("Bebe água!", "agua"), "levantar": ("Levanta um pouco!", "levantar"),
           "quem": ("Quem é você?", None), "cadastro": ("Olha pra mim!", None),
           "varios": ("Só você na câmera!", None)}


def load_font(size):
    for name in ("segoeuib.ttf", "arialbd.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def make_bubble(text, icon=None):
    """Balão branco com ícone opcional ("agua", "levantar", "coracao") e texto.
    Desenhado em 3x e reduzido para ter bordas lisas.
    Devolve (rgb BGR float32, alpha float32) ou None sem Pillow."""
    if Image is None:
        return None
    s = 3
    font = load_font(30 * s)
    tw = int(ImageDraw.Draw(Image.new("RGBA", (1, 1))).textlength(text, font=font))
    tx = (84 if icon else 30) * s
    bw, bh, tail = tx + tw + 26 * s, 74 * s, 24 * s
    img = Image.new("RGBA", (bw + 6 * s, bh + tail + 6 * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for off, fill in ((5 * s, (0, 0, 0, 38)), (0, (255, 255, 255, 255))):
        d.rounded_rectangle((off, off, bw + off, bh + off), radius=34 * s, fill=fill)
        d.polygon([(44 * s + off, bh - 8 * s + off), (82 * s + off, bh - 8 * s + off),
                   (26 * s + off, bh + tail + off)], fill=fill)
    ix, iy = 46 * s, bh // 2
    if icon is None:
        pass
    elif icon == "coracao":
        pink = (255, 90, 130, 255)
        r = 9 * s
        d.ellipse((ix - 2 * r, iy - 14 * s, ix, iy - 14 * s + 2 * r), fill=pink)
        d.ellipse((ix, iy - 14 * s, ix + 2 * r, iy - 14 * s + 2 * r), fill=pink)
        d.polygon([(ix - 17 * s, iy - 1 * s), (ix + 17 * s, iy - 1 * s), (ix, iy + 19 * s)], fill=pink)
    elif icon == "agua":
        blue = (30, 140, 255, 255)
        d.ellipse((ix - 15 * s, iy - 6 * s, ix + 15 * s, iy + 24 * s), fill=blue)
        d.polygon([(ix - 14 * s, iy + 4 * s), (ix + 14 * s, iy + 4 * s), (ix, iy - 24 * s)], fill=blue)
        d.ellipse((ix - 8 * s, iy + 2 * s, ix - 2 * s, iy + 12 * s), fill=(255, 255, 255, 200))
    elif icon == "levantar":  # bonequinho se espreguiçando
        red = (255, 110, 100, 255)
        lw = 5 * s
        d.ellipse((ix - 7 * s, iy - 26 * s, ix + 7 * s, iy - 12 * s), fill=red)
        d.line((ix, iy - 10 * s, ix, iy + 9 * s), fill=red, width=lw)
        d.line((ix - 15 * s, iy - 22 * s, ix, iy - 5 * s, ix + 15 * s, iy - 22 * s), fill=red, width=lw, joint="curve")
        d.line((ix - 11 * s, iy + 25 * s, ix, iy + 8 * s, ix + 11 * s, iy + 25 * s), fill=red, width=lw, joint="curve")
    d.text((tx, iy), text, font=font, fill=(70, 58, 56, 255), anchor="lm")
    img = img.resize((img.width // s, img.height // s), Image.LANCZOS)
    arr = np.asarray(img).astype(np.float32)
    return arr[:, :, [2, 1, 0]], arr[:, :, 3:] / 255.0


def paste(img, rgb, alpha, x, y):
    x, y = int(round(x)), int(round(y))
    h, w = alpha.shape[:2]
    x1, y1, x2, y2 = max(0, x), max(0, y), min(img.shape[1], x + w), min(img.shape[0], y + h)
    if x1 >= x2 or y1 >= y2:
        return
    a = alpha[y1 - y:y2 - y, x1 - x:x2 - x]
    roi = img[y1:y2, x1:x2].astype(np.float32)
    img[y1:y2, x1:x2] = (roi * (1 - a) + rgb[y1 - y:y2 - y, x1 - x:x2 - x] * a).astype(np.uint8)


# --- Visão: acha e reconhece seu rosto na webcam -----------------------------
class Track:
    """Um rosto acompanhado de um quadro para o outro, com a identidade que já se sabe dele."""

    def __init__(self, cx, cy, w, now):
        self.cx, self.cy, self.w = cx, cy, w
        self.seen = now
        self.score = None     # semelhança com o dono, média das últimas leituras
        self.reads = 0
        self.label = "?"      # "dono", "estranho" ou "?" (ainda não sabe)


class FaceTracker(threading.Thread):
    def __init__(self, index, name=None):
        super().__init__(daemon=True)
        self.index = index
        self.lock = threading.Lock()
        self.face = None          # seu rosto: (cx, cy, largura), tudo de 0 a 1
        self.last_seen = 0.0
        self.stranger = None      # rosto de alguém que ele não conhece
        self.stranger_seen = 0.0
        self.frame = None
        self.people = []          # para o debug: (x, y, w, h, rótulo, semelhança) no quadro pequeno
        self.status = "abrindo camera"
        self.running = True
        self.tracks = []
        self.last_rec = 0.0
        # cadastro
        self.enrolling = False
        self.enroll_feats = []
        self.enroll_note = None   # None, "sem_rosto" ou "varios"
        self.last_enroll = 0.0
        self.enrolled_at = 0.0
        # detector e reconhecedor: YuNet + SFace se os modelos estiverem na pasta models/
        self.yunet = self.sface = None
        if YUNET_MODEL.exists():
            self.yunet = cv2.FaceDetectorYN.create(str(YUNET_MODEL), "", (320, 240), 0.8, 0.3, 20)
            if SFACE_MODEL.exists():
                self.sface = cv2.FaceRecognizerSF.create(str(SFACE_MODEL), "")
        else:
            cascade = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            self.haar = cv2.CascadeClassifier(cascade)
        self.owner, self.name = None, name
        if self.sface is not None and OWNER_FILE.exists():
            data = np.load(OWNER_FILE)
            self.owner = self.normalize(data["feats"])
            self.name = name or str(data["name"]) or None

    @property
    def recognizing(self):
        """Só separa você dos outros quando tem o reconhecedor e o seu rosto cadastrado."""
        return self.sface is not None and self.owner is not None

    @property
    def enroll_progress(self):
        return len(self.enroll_feats) / ENROLL_N

    @staticmethod
    def normalize(feats):
        feats = np.asarray(feats, np.float32).reshape(-1, 128)
        return feats / (np.linalg.norm(feats, axis=1, keepdims=True) + 1e-9)

    def toggle_enroll(self):
        """Tecla c: começa a decorar seu rosto, ou cancela se já estiver decorando."""
        if self.sface is None:
            print("Sem os modelos de reconhecimento. Rode: python baixar_modelos.py")
            return False
        with self.lock:
            self.enrolling = not self.enrolling
            self.enroll_feats = []
            self.enroll_note = None
        return self.enrolling

    def feature(self, frame, row):
        """Alinha o rosto (olhos na horizontal, 112x112) e tira os 128 números do SFace."""
        crop = self.sface.alignCrop(frame, row)
        return self.normalize(self.sface.feature(crop))[0]

    def similarity(self, feat):
        """Média das 3 amostras do cadastro mais parecidas: uma só poderia ser sorte."""
        scores = np.sort(self.owner @ feat)
        return float(scores[-3:].mean())

    def detect(self, frame, small):
        """Lista de rostos: (cx, cy, largura, caixa no quadro pequeno, linha do YuNet no quadro cheio)."""
        sh, sw = small.shape[:2]
        found = []
        if self.yunet is not None:
            self.yunet.setInputSize((sw, sh))
            _, dets = self.yunet.detect(small)
            scale = frame.shape[1] / sw
            for d in (dets if dets is not None else []):
                x, y, w, h = d[:4]
                full = d.copy()
                full[:14] *= scale    # caixa e os 5 pontos (olhos, nariz, boca) no quadro cheio
                found.append(((x + w / 2) / sw, (y + h / 2) / sh, w / sw, (int(x), int(y), int(w), int(h)), full))
        else:
            gray = cv2.equalizeHist(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY))
            for x, y, w, h in self.haar.detectMultiScale(gray, 1.1, 4, minSize=(28, 28)):
                found.append(((x + w / 2) / sw, (y + h / 2) / sh, w / sw, (int(x), int(y), int(w), int(h)), None))
        return found

    def follow(self, found, now):
        """Liga cada rosto deste quadro ao rosto mais próximo do quadro anterior, para
        não ter que reconhecer de novo a cada quadro."""
        free = list(self.tracks)
        matched = []
        for f in sorted(found, key=lambda f: -f[2]):
            cx, cy, w = f[:3]
            best = min(free, key=lambda t: math.hypot(t.cx - cx, t.cy - cy), default=None)
            if best is not None and math.hypot(best.cx - cx, best.cy - cy) < max(0.12, w * 0.8):
                free.remove(best)
                best.cx, best.cy, best.w, best.seen = cx, cy, w, now
            else:
                best = Track(cx, cy, w, now)
                self.tracks.append(best)
            matched.append((best, f))
        self.tracks = [t for t in self.tracks if now - t.seen < TRACK_LOST_S]
        return matched

    def enroll_step(self, frame, matched, now):
        if len(matched) != 1:
            self.enroll_note = "varios" if matched else "sem_rosto"
            return
        self.enroll_note = None
        track, f = matched[0]
        if now - self.last_enroll < ENROLL_EVERY_S or f[2] < 0.1:
            return
        self.last_enroll = now
        self.enroll_feats.append(self.feature(frame, f[4]))
        if len(self.enroll_feats) >= ENROLL_N:
            feats = np.array(self.enroll_feats, np.float32)
            np.savez(OWNER_FILE, feats=feats, name=np.array(self.name or ""))
            self.owner = self.normalize(feats)
            self.enrolling = False
            self.enroll_feats = []
            self.enrolled_at = now
            for t in self.tracks:
                t.label, t.score, t.reads = "?", None, 0

    def recognize(self, frame, matched):
        for track, f in matched:
            if track.label == "dono":     # já sabe que é você: a identidade vai junto com o rosto
                continue
            s = self.similarity(self.feature(frame, f[4]))
            track.score = s if track.score is None else 0.5 * track.score + 0.5 * s
            track.reads += 1
            if track.score >= MATCH_TH:
                track.label = "dono"
            elif track.reads >= STRANGER_AFTER:
                track.label = "estranho"

    def process(self, frame, small, now):
        matched = self.follow(self.detect(frame, small), now)
        if self.enrolling:
            self.enroll_step(frame, matched, now)
        elif self.recognizing and now - self.last_rec >= REC_EVERY_S:
            self.last_rec = now
            self.recognize(frame, matched)
        if not self.recognizing or self.enrolling:
            for t, _ in matched:            # sem cadastro, qualquer pessoa conta como você
                t.label = "pessoa"
        mine = [(t, f) for t, f in matched if t.label in ("dono", "pessoa")]
        others = [(t, f) for t, f in matched if t.label == "estranho"]
        with self.lock:
            self.frame = small
            self.people = [(*f[3], t.label, t.score) for t, f in matched]
            if mine:
                t, _ = max(mine, key=lambda m: m[0].w)
                self.face, self.last_seen = (t.cx, t.cy, t.w), now
            if others:
                t, _ = max(others, key=lambda m: m[0].w)
                self.stranger, self.stranger_seen = (t.cx, t.cy, t.w), now

    def run(self):
        cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            self.status = f"camera {self.index} nao abriu"
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.status = "camera ok"
        while self.running:
            got, frame = cap.read()
            if not got:
                self.status = "camera sem imagem"
                time.sleep(0.05)
                continue
            self.status = "camera ok"
            small = cv2.resize(frame, (320, int(320 * frame.shape[0] / frame.shape[1])))
            self.process(frame, small, time.time())
        cap.release()


# --- Tato: lê a distância que a ESP manda pela USB ---------------------------
class Sensor(threading.Thread):
    def __init__(self, port=None):
        super().__init__(daemon=True)
        self.port = port
        self.distance = None
        self.updated = 0.0
        self.status = "procurando ESP"
        self.running = True

    def find_port(self):
        if self.port:
            return self.port
        for p in list_ports.comports():
            desc = p.description or ""
            if p.vid in SERIAL_VIDS or any(k in desc for k in ("CP210", "CH340", "USB-SERIAL")):
                return p.device
        return None

    def run(self):
        if serial is None:
            self.status = "pyserial nao instalado"
            return
        while self.running:
            name = self.find_port()
            if not name:
                self.status = "ESP nao encontrada"
                time.sleep(1)
                continue
            try:
                with serial.Serial(name, 115200, timeout=1) as s:
                    self.status = name
                    while self.running:
                        line = s.readline().decode("ascii", "ignore").strip()
                        if not line.startswith("D:"):
                            continue
                        try:
                            value = float(line[2:])
                        except ValueError:
                            continue
                        self.distance = value if value > 0 else None
                        self.updated = time.time()
            except (serial.SerialException, OSError):
                self.status = f"{name} ocupada ou desconectada"
                time.sleep(1)


# --- O bichinho ---------------------------------------------------------------
class Pet:
    def __init__(self, style="robo", shape="oval", water_min=45, sit_min=50):
        now = time.time()
        self.style = style        # "robo" ou "visor"
        self.shape = shape        # formato do visor no modo visor: "oval" ou "redondo"
        self.gaze = np.zeros(2)
        self.target = np.zeros(2)
        self.mood = "procurando"
        self.face = "barras"      # expressão desenhada
        self.away = True
        self.left_at = now
        self.excused = False      # saiu porque o bichinho mandou levantar
        self.happy_until = 0.0
        self.wake_until = 0.0
        self.petting = False
        self.pet_start = 0.0
        self.near = False
        self.closeness = 0.0      # 0 longe da câmera, 1 bem perto
        self.eye_scale = 1.0
        self.next_blink = now + random.uniform(2, 5)
        self.blink_start = -1.0
        self.hearts = []          # [x, y, velocidade, tamanho, vida, fase]
        self.bubbles = []
        self.last_heart = 0.0
        self.last_bubble = 0.0
        # lembretes: todos desligados até você pedir
        self.water_limit, self.sit_limit = water_min * 60, sit_min * 60
        self.water_on = False
        self.sit_on = False
        self.manual = None        # aviso pedido na hora: None, "agua" ou "levantar"
        self.last_water = now
        self.sit_s = 0.0
        self.alert = None         # aviso ativo: None, "agua" ou "levantar"
        self.alert_since = 0.0
        # reconhecimento facial
        self.name = None          # seu nome, para o "Oi, <nome>!"
        self.greet_until = 0.0
        self.greet_text = None
        self.enrolling = False
        self.enroll_progress = 0.0
        self.enroll_note = None
        self.enrolled_at = 0.0
        self.stranger_here = False
        # imagens fixas
        self.background = make_background()
        self.balloons = {}        # cache: texto -> balão pronto
        fw, fh = FACES["robo"]["size"]
        mask = np.zeros((fh, fw), np.uint8)
        rounded_rect(mask, 0, 0, fw - 1, fh - 1, VISOR_R, 255)
        self.robot_alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
        self.visor_alpha = {}
        for name in ("oval", "redondo"):
            fw, fh = FACES[name]["size"]
            mask = np.zeros((fh, fw), np.uint8)
            cv2.ellipse(mask, (fw // 2, fh // 2), (fw // 2 - 3, fh // 2 - 3), 0, 0, 360, 255, -1, AA)
            self.visor_alpha[name] = (mask.astype(np.float32) / 255.0)[:, :, None]

    # ---- ações vindas do teclado ----
    def toggle_style(self):
        self.style = "visor" if self.style == "robo" else "robo"
        self.hearts = []          # os coraçõezinhos usam coordenadas diferentes em cada estilo

    def window_size(self):
        if self.style == "robo":
            return W, H
        fw, fh = FACES[self.shape]["size"]
        return int(fw * VISOR_ZOOM), int(fh * VISOR_ZOOM)

    def drank(self, now):
        if self.alert == "agua":
            self.happy_until = max(self.happy_until, now + THANKS_S)
        if self.manual == "agua":
            self.manual = None
        self.last_water = now

    def toggle_manual(self, kind):
        self.manual = None if self.manual == kind else kind

    def toggle_water_timer(self, now):
        self.water_on = not self.water_on
        self.last_water = now     # começa a contar a partir de agora

    def toggle_sit_timer(self):
        self.sit_on = not self.sit_on
        self.sit_s = 0.0

    def greet(self, now, text):
        """Fica feliz e, no robô, mostra o balão com o cumprimento."""
        self.happy_until = max(self.happy_until, now + GREET_S)
        self.greet_until = now + GREET_S
        self.greet_text = text

    def hello(self):
        return f"Oi, {self.name}!" if self.name else "Oi! Que bom te ver!"

    def bubble(self, now):
        """(texto, ícone) do balão de fala do robô agora, ou None."""
        if self.mood == "cadastrando":
            return BUBBLES["varios" if self.enroll_note == "varios" else "cadastro"]
        if self.mood == "bravo" and self.alert:
            return BUBBLES[self.alert]
        if self.mood == "desconfiado":
            return BUBBLES["quem"]
        if self.greet_text and now < self.greet_until:
            return self.greet_text, "coracao"
        return None

    # ---- estado ----
    def update(self, now, dt, face, last_seen, distance, stranger=None, stranger_seen=0.0,
               recognizing=False, enrolling=False, enroll_progress=0.0, enroll_note=None, enrolled_at=0.0):
        """face/last_seen: você (sem cadastro, qualquer pessoa). stranger: alguém que ele não conhece."""
        self.enrolling, self.enroll_progress, self.enroll_note = enrolling, enroll_progress, enroll_note
        if enrolled_at > self.enrolled_at:          # acabou de decorar seu rosto
            self.enrolled_at = enrolled_at
            self.greet(now, f"Prazer, {self.name}!" if self.name else "Decorei você!")
        self.stranger_here = stranger is not None and now - stranger_seen < LOST_GRACE_S

        # Carinho, com histerese para não ficar piscando entre feliz e normal
        was_petting = self.petting
        if distance is not None and distance < PET_ON_CM:
            self.petting = True
        elif distance is None or distance > PET_OFF_CM:
            self.petting = False
        if self.petting and not was_petting:
            self.pet_start = now
        if self.petting:
            self.happy_until = max(self.happy_until, now + PET_HOLD_S)
        self.near = distance is not None and distance < CURIOUS_CM

        away_for = now - last_seen
        present = face is not None and away_for < LOST_GRACE_S

        # Lembretes: só valem os que você pediu (tecla b/l) ou ligou (tecla t/s).
        # O tempo sentado só conta com você na frente da câmera.
        if present:
            self.sit_s += dt
        water_due = self.water_on and now - self.last_water > self.water_limit
        sit_due = self.sit_on and self.sit_s > self.sit_limit
        if self.manual == "agua" or water_due:
            alert = "agua"
        elif self.manual == "levantar" or sit_due:
            alert = "levantar"
        else:
            alert = None
        if alert and alert != self.alert:
            self.alert_since = now
        self.alert = alert

        speed = 8.0
        if present:
            if self.away:
                gone_for = now - self.left_at
                if self.excused and gone_for >= STAND_S:
                    self.happy_until = max(self.happy_until, now + THANKS_S)  # obedeceu!
                elif recognizing and gone_for >= GREET_AFTER_S:
                    self.greet(now, self.hello())                            # reconheceu você!
                else:
                    self.wake_until = now + WAKE_S
                self.away = False
                self.excused = False
            cx, cy, size = face
            # A câmera não é espelhada: você indo para a sua direita aparece à
            # esquerda da imagem, e o bichinho (olhando para você) vira o olho
            # para a direita da tela.
            self.target = np.clip([(0.5 - cx) * 2.6, (cy - 0.45) * 2.6], -1, 1)
            goal = float(np.clip((size - 0.2) / 0.25, 0, 1))
            self.closeness += (goal - self.closeness) * min(1.0, dt * 4)
        elif away_for > SEARCH_AFTER_S:
            if not self.away:
                self.away = True
                self.left_at = last_seen
                self.excused = self.alert == "levantar"
            if now - self.left_at > STAND_S:
                self.sit_s = 0.0
                if self.manual == "levantar":
                    self.manual = None
            if away_for > SAD_AFTER_S and not self.excused:
                # tristinho: olha para baixo, mexendo pouco
                self.target = np.array([math.sin(now * 0.4) * 0.25, 0.6])
                speed = 2.0
            else:
                self.target = np.array([math.sin(now * 1.3) * 0.9, 0.15 * math.sin(now * 2.1)])
                speed = 3.0
        if not present and self.stranger_here:
            # de olho no desconhecido
            sx, sy, _ = stranger
            self.target = np.clip([(0.5 - sx) * 2.6, (sy - 0.45) * 2.6], -1, 1)
            speed = 5.0
        self.gaze += (self.target - self.gaze) * min(1.0, dt * speed)

        if enrolling:
            self.mood = "cadastrando"
        elif now < self.happy_until:
            self.mood = "feliz"
        elif now < self.wake_until:
            self.mood = "surpreso"
        elif self.alert and not self.away:
            self.mood = "bravo"
        elif not present and self.stranger_here:
            self.mood = "desconfiado"
        elif self.away and away_for > SLEEP_AFTER_S:
            self.mood = "dormindo"
        elif self.away and away_for > SAD_AFTER_S and not self.excused:
            self.mood = "triste"
        elif self.away:
            self.mood = "procurando"
        elif self.near:
            self.mood = "curioso"
        else:
            self.mood = "olhando"

        # Qual desenho vai no visor
        if self.mood == "feliz":
            squeezing = self.petting and now - self.pet_start < SQUEEZE_S
            self.face = "apertado" if squeezing else "sorrindo"   # > <  depois  ^ ^
        else:
            self.face = {"surpreso": "brilho", "dormindo": "dormindo", "procurando": "procurando",
                         "curioso": "bolinhas", "bravo": "bravo", "triste": "triste",
                         "desconfiado": "desconfiado", "cadastrando": "cadastrando"}.get(self.mood, "barras")

        goal = {"surpreso": 1.2, "curioso": 1.12, "cadastrando": 1.12}.get(self.mood, 1.0)
        self.eye_scale += (goal - self.eye_scale) * min(1.0, dt * 10)

        if now >= self.next_blink and self.mood in ("olhando", "curioso", "procurando", "bravo", "triste",
                                                    "desconfiado", "cadastrando"):
            self.blink_start = now
            self.next_blink = now + (0.25 if random.random() < 0.2 else random.uniform(2.5, 6))

        # coraçõezinhos enquanto está feliz: em volta da cabeça no robô, dentro do visor no visor
        if self.mood == "feliz" and now - self.last_heart > 0.2:
            self.last_heart = now
            side = random.choice((-1, 1))
            if self.style == "robo":
                self.hearts.append([W / 2 + side * random.uniform(200, 300), H / 2 - 40 + random.uniform(-40, 60),
                                    random.uniform(70, 120), random.uniform(11, 20), 1.8, random.uniform(0, 6)])
            else:
                fw, fh = FACES[self.shape]["size"]
                edx = FACES[self.shape]["eye_dx"]
                self.hearts.append([fw / 2 + side * random.uniform(edx + 30, edx + 62), fh / 2 + 34,
                                    random.uniform(55, 85), random.uniform(7, 12), 1.5, random.uniform(0, 6)])
        for h in self.hearts:
            h[1] -= h[2] * dt
            h[4] -= dt
        self.hearts = [h for h in self.hearts if h[4] > 0]

        if self.mood == "dormindo" and now - self.last_bubble > 1.1:
            self.last_bubble = now
            self.bubbles.append([0.0])
        for b in self.bubbles:
            b[0] += dt
        self.bubbles = [b for b in self.bubbles if b[0] < 2.2]

    def openness(self, now):
        phase = (now - self.blink_start) / 0.16
        if 0 <= phase <= 1:
            return abs(2 * phase - 1)
        return 1.0

    # ---- desenho ----
    def body_motion(self, now):
        """Quanto o rosto (ou a cabeça, no robô) sobe/desce e chacoalha conforme o humor."""
        mood = self.mood
        if mood == "feliz":
            bob = -abs(math.sin(now * 8)) * 12
        elif mood == "dormindo":
            bob = math.sin(now * 1.2) * 4 + 6
        elif mood == "triste":
            bob = 13 + math.sin(now * 1.5) * 2
        elif mood == "surpreso":
            bob = -9
        else:
            bob = math.sin(now * 2) * 2.5
        shake = 0.0
        if mood == "bravo" and (now - self.alert_since) % 3.0 < 0.45:
            shake = math.sin(now * 50) * 5    # "hmpf!"
        return bob, shake

    @staticmethod
    def draw_slanted_eye(img, ex, ey, side, w, h, color, angry):
        """Olho cortado em diagonal: bravo (canto de dentro baixo) ou triste (canto de fora baixo)."""
        if h < 12:
            pill(img, ex, ey, w, 12, color)
            return
        rounded_rect(img, ex - w / 2, ey - h / 2, ex + w / 2, ey + h / 2, 28, color)
        inner, outer = ex - side * w / 2, ex + side * w / 2
        top = ey - h / 2
        y_in, y_out = (top + h * 0.55, top + h * 0.02) if angry else (top + h * 0.02, top + h * 0.5)
        k = (y_out - y_in) / (outer - inner)
        xa, xb = inner - side * 20, outer + side * 20
        ya, yb = y_in + k * (xa - inner), y_out + k * (xb - outer)
        cut = np.array([pt(xa, ya), pt(xb, yb), pt(xb, top - 60), pt(xa, top - 60)], np.int32)
        cv2.fillPoly(img, [cut], (0, 0, 0), AA)

    def draw_face(self, now, cfg, bob, shake, inside_extras):
        """Olhos de luz sobre fundo preto. inside_extras desenha dentro do rosto o que no
        robô fica fora dele: os coraçõezinhos e o ícone do motivo do aviso."""
        fw, fh = cfg["size"]
        edx = cfg["eye_dx"]
        gaze_x, gaze_y = cfg["gaze"]
        sharp = np.zeros((fh, fw, 3), np.uint8)   # formas nítidas
        soft = np.zeros_like(sharp)               # só brilho difuso (bochechas)
        gx, gy = self.gaze
        f = self.face
        cx, cy = fw / 2 + shake, fh / 2 + bob
        if f in ("barras", "bolinhas", "procurando", "bravo", "triste", "desconfiado", "cadastrando"):
            ox, oy = cx + gx * gaze_x, cy + gy * gaze_y
        else:
            ox, oy = cx, cy
        if f in ("bravo", "triste", "desconfiado", "cadastrando"):
            oy -= 14   # sobra espaço para a boquinha (ou para a barrinha do cadastro)
        opn = self.openness(now)
        mx, my = cx + gx * gaze_x * 0.5, cy + MOUTH_Y

        for side in (-1, 1):
            ex, ey = ox + side * edx, oy
            # o olho do lado para onde ele olha fica um pouco maior (perspectiva)
            persp = 1 + 0.12 * gx * side
            if f == "barras":
                h = 104 * self.eye_scale * persp * (1 + 0.15 * self.closeness) * opn
                if h < 12:
                    pill(sharp, ex, ey, 64, 12, EYE)
                else:
                    pill(sharp, ex, ey, 44 * persp, h, EYE)
            elif f == "desconfiado":
                # olhos apertados de "hmm...", um mais fechado que o outro
                h = (22 if side == -1 else 34) * opn
                pill(sharp, ex, ey + 8, 84, max(10, h), EYE)
            elif f in ("bolinhas", "cadastrando"):
                r = 40 * self.eye_scale * persp
                cv2.ellipse(sharp, pt(ex, ey), (int(r), max(4, int(r * opn))), 0, 0, 360, EYE, -1, AA)
            elif f == "procurando":
                pill(sharp, ex, ey + 6, 82, max(10, 18 * opn), EYE)
            elif f == "brilho":
                draw_star(sharp, ex, ey, 48 * (1 + 0.08 * math.sin(now * 18)), EYE)
            elif f == "sorrindo":
                pts = np.array([pt(ex - 40, ey + 16), pt(ex, ey - 24), pt(ex + 40, ey + 16)], np.int32)
                cv2.polylines(sharp, [pts], False, EYE, 15, AA)
                cv2.ellipse(soft, pt(ex + side * 18, ey + 62), (36, 17), 0, 0, 360, BLUSH, -1, AA)
            elif f == "apertado":
                tip, back = ex - side * 22, ex + side * 30   # > no olho esquerdo, < no direito
                pts = np.array([pt(back, ey - 30), pt(tip, ey), pt(back, ey + 30)], np.int32)
                cv2.polylines(sharp, [pts], False, EYE, 15, AA)
            elif f == "dormindo":
                cv2.ellipse(sharp, pt(ex, ey - 4), (40, 20), 0, 15, 165, EYE, 11, AA)
            elif f == "bravo":
                self.draw_slanted_eye(sharp, ex, ey, side, 84, 66 * opn, ANGRY, angry=True)
            elif f == "triste":
                self.draw_slanted_eye(sharp, ex, ey, side, 72, 58 * opn, SAD_EYE, angry=False)
                if side == 1:   # uma lagriminha escorrendo do olho direito
                    phase = (now * 0.6) % 1.0
                    draw_drop(sharp, ex + 26, ey + 40 + phase * 46, 7, TEAR if phase < 0.8 else SAD_EYE)

        if f == "bravo":
            # boquinha emburrada, bufos dos lados e o 💢 pulsando
            pts = np.array([pt(mx - 16, my + 7), pt(mx, my - 7), pt(mx + 16, my + 7)], np.int32)
            cv2.polylines(sharp, [pts], False, ANGRY, 6, AA)
            phase = (now * 1.4) % 1.0
            k, fade = 0.7 + 0.7 * phase, 1 - phase * 0.6
            col = tuple(int(c * fade) for c in ANGRY)
            for side in (-1, 1):
                bx, by = mx + side * 74, my + 4
                for dx, dy, r in PUFF:
                    cv2.circle(sharp, pt(bx + side * dx * k, by + dy * k), max(2, int(r * k)), col, 3, AA)
            draw_anger(sharp, cx + edx + 30, cy - min(92, fh / 2 - 50), 15 * (1 + 0.15 * abs(math.sin(now * 7))), ANGRY)
            if inside_extras:   # no robô o motivo vai no balão de fala
                pulse = 1 + 0.12 * abs(math.sin(now * 4))
                if self.alert == "agua":
                    draw_drop(sharp, cx, cy - 84, 13 * pulse, EYE)
                elif self.alert == "levantar":
                    draw_stretch(sharp, cx, cy - 92, 22 * pulse, ANGRY)
        elif f == "triste":
            cv2.ellipse(sharp, pt(mx, my + 10), (20, 11), 0, 200, 340, SAD_EYE, 6, AA)
        elif f == "desconfiado":
            # boquinha reta de lado e reticências aparecendo uma a uma
            pill(sharp, mx + 10, my, 34, 7, EYE)
            for i in range(int(now * 2.5) % 4):
                cv2.circle(sharp, pt(cx + edx + 22 + i * 16, cy - min(88, fh / 2 - 46)), 5, EYE, -1, AA)
        elif f == "cadastrando":
            # barrinha de progresso: uma bolinha acende a cada 2 amostras
            n = ENROLL_N // 2
            lit = int(self.enroll_progress * n + 1e-6)
            x0 = cx - (n - 1) * 11
            for i in range(n):
                on = i < lit or (i == lit and int(now * 4) % 2 == 0)
                cv2.circle(sharp, pt(x0 + i * 22, my), 6, EYE if on else (70, 40, 10), -1, AA)

        if f == "procurando" and int(now * 1.2) % 2 == 0:
            cv2.putText(sharp, "?", pt(ox + edx + 12, oy - 34), cv2.FONT_HERSHEY_SIMPLEX, 1.2, EYE, 4, AA)
        if f == "dormindo":
            for (age,) in self.bubbles:
                cv2.circle(sharp, pt(cx + edx + 40 + age * 14, cy - 20 - age * 30), int(5 + age * 4), EYE, 3, AA)
        if inside_extras:
            for x, y, _, s, life, ph in self.hearts:
                draw_heart(sharp, x + math.sin(now * 3 + ph) * 6, y + bob, s * min(1.0, life / 0.4), INNER_HEART)

        # Brilho: borra as formas e reforça, mas sem deixar nenhum canal estourar,
        # senão o azul vira ciano. Escalar o pixel inteiro preserva o tom.
        glow = cv2.GaussianBlur(sharp, (0, 0), 11).astype(np.float32) * 2.2
        peak = glow.max(axis=2, keepdims=True) + 1e-3
        glow *= np.minimum(1.0, 255.0 / peak)
        lit = np.maximum(sharp, (glow * 0.75).astype(np.uint8))
        return cv2.add(lit, cv2.GaussianBlur(soft, (0, 0), 16))

    def render(self, now):
        """Desenha o quadro inteiro no estilo atual e devolve a imagem da janela."""
        bob, shake = self.body_motion(now)
        if self.style == "visor":
            cfg = FACES[self.shape]
            lit = self.draw_face(now, cfg, bob, shake, inside_extras=True)
            lit = (lit.astype(np.float32) * self.visor_alpha[self.shape]).astype(np.uint8)   # fora = preto
            fw, fh = cfg["size"]
            return cv2.resize(lit, (int(fw * VISOR_ZOOM), int(fh * VISOR_ZOOM)), interpolation=cv2.INTER_LINEAR)
        return self.render_robot(now, bob, shake)

    def render_robot(self, now, bob, shake):
        img = self.background.copy()
        cfg = FACES["robo"]
        vw, vh = cfg["size"]
        cx = W / 2 + self.gaze[0] * 10 + shake   # a cabeça acompanha um pouquinho o olhar
        cy = H / 2 - 30 + bob

        # sombra no chão
        cv2.ellipse(img, pt(W / 2, H - 58), (210, 22), 0, 0, 360, FLOOR, -1, AA)

        # corpinho (aparece embaixo da cabeça)
        body_top = H / 2 + HEAD_H / 2 - 70
        rounded_rect(img, W / 2 - 150, body_top + 4, W / 2 + 150, H - 50, 90, HEAD_RIM)
        rounded_rect(img, W / 2 - 150, body_top, W / 2 + 150, H - 56, 90, HEAD)
        rounded_rect(img, W / 2 - 34, H - 118, W / 2 + 34, H - 104, 7, SLOT)

        # cabeça: borda mais escura embaixo dá a sensação de volume
        x1, y1 = cx - HEAD_W / 2, cy - HEAD_H / 2
        rounded_rect(img, x1, y1 + 8, x1 + HEAD_W, y1 + HEAD_H + 8, HEAD_R, HEAD_RIM)
        rounded_rect(img, x1, y1, x1 + HEAD_W, y1 + HEAD_H, HEAD_R, HEAD)

        # visor com o rosto, encaixado com borda suave
        visor = cv2.add(np.full((vh, vw, 3), VISOR, np.uint8), self.draw_face(now, cfg, 0, 0, inside_extras=False))
        cv2.ellipse(visor, (VISOR_R + 6, VISOR_R + 4), (VISOR_R - 26, VISOR_R - 26), 0, 200, 250, VISOR_SHINE, 4, AA)
        vx, vy = int(round(cx - vw / 2)), int(round(cy - vh / 2 - 4))
        roi = img[vy:vy + vh, vx:vx + vw].astype(np.float32)
        a = self.robot_alpha
        img[vy:vy + vh, vx:vx + vw] = (roi * (1 - a) + visor.astype(np.float32) * a).astype(np.uint8)

        if self.hearts:
            overlay = img.copy()
            for x, y, _, s, life, ph in self.hearts:
                k = min(1.0, life / 0.5)
                draw_heart(overlay, x + math.sin(now * 3 + ph) * 10, y, s * k, FLOAT_HEART)
            cv2.addWeighted(overlay, 0.9, img, 0.1, 0, img)

        speech = self.bubble(now)
        if speech:
            text, icon = speech
            if text not in self.balloons:
                self.balloons[text] = make_bubble(text, icon)
            balloon = self.balloons[text]
            by = 14 + math.sin(now * 3) * 3
            if balloon is not None:
                rgb, alpha = balloon
                paste(img, rgb, alpha, W - alpha.shape[1] - 14, by)
            else:   # sem Pillow: texto simples, sem acento
                plain = text.upper().translate(str.maketrans("ÁÉÍÓÚÂÊÔÃÕÇ", "AEIOUAEOAOC"))
                cv2.putText(img, plain, pt(W - 360, by + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (60, 60, 200), 2, AA)
        return img


def fmt(seconds):
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--estilo", choices=("robo", "visor"), default="robo", help="estilo inicial (padrão robo)")
    ap.add_argument("--forma", choices=("oval", "redondo"), default="oval", help="formato do visor no estilo visor")
    ap.add_argument("--agua-min", type=float, default=45, help="minutos do lembrete de água (tecla t liga)")
    ap.add_argument("--sentado-min", type=float, default=50, help="minutos sentado até o lembrete (tecla s liga)")
    ap.add_argument("--cam", type=int, default=0, help="índice da webcam (padrão 0)")
    ap.add_argument("--port", help="porta da ESP, ex. COM3 (padrão: acha sozinho)")
    ap.add_argument("--nome", help="seu nome, para ele te cumprimentar (fica salvo junto com o rosto)")
    args = ap.parse_args()

    tracker = FaceTracker(args.cam, args.nome)
    if tracker.sface is None:
        print("Reconhecimento facial desligado: faltam os modelos. Rode: python baixar_modelos.py")
    elif not tracker.recognizing:
        print("Nenhum rosto cadastrado: aperte c na janela para ele decorar o seu.")
    tracker.start()
    sensor = Sensor(args.port)
    sensor.start()
    pet = Pet(args.estilo, args.forma, args.agua_min, args.sentado_min)
    pet.name = tracker.name

    win = "bichinho"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, *pet.window_size())
    fake_pet_until = 0.0
    debug = False
    prev = time.time()

    while True:
        now = time.time()
        dt = min(0.1, now - prev)
        prev = now
        with tracker.lock:
            face, last_seen = tracker.face, tracker.last_seen
            stranger, stranger_seen = tracker.stranger, tracker.stranger_seen
            frame, people = tracker.frame, list(tracker.people)
            vision = dict(recognizing=tracker.recognizing, enrolling=tracker.enrolling,
                          enroll_progress=tracker.enroll_progress, enroll_note=tracker.enroll_note,
                          enrolled_at=tracker.enrolled_at)
        distance = sensor.distance if now - sensor.updated < SENSOR_STALE_S else None
        if now < fake_pet_until:
            distance = 5.0

        pet.update(now, dt, face, last_seen, distance, stranger, stranger_seen, **vision)
        img = pet.render(now)

        if debug:   # status, câmera e contorno do visor só aparecem com a tecla d
            hgt, wid = img.shape[:2]
            if pet.style == "visor":
                cv2.ellipse(img, (wid // 2, hgt // 2), (wid // 2 - 4, hgt // 2 - 4), 0, 0, 360, (60, 60, 60), 1, AA)
            dist_txt = f"{distance:.0f} cm" if distance is not None else "--"
            water = f"{fmt(now - pet.last_water)} de {fmt(pet.water_limit)}" if pet.water_on else "desligado"
            sit = f"{fmt(pet.sit_s)} de {fmt(pet.sit_limit)}" if pet.sit_on else "desligado"
            if tracker.sface is None:
                rec = "reconhecimento: sem modelos"
            elif tracker.enrolling:
                rec = f"cadastrando {len(tracker.enroll_feats)}/{ENROLL_N}"
            else:
                rec = "reconhecimento: " + (f"ligado ({tracker.name or 'sem nome'})" if tracker.recognizing
                                            else "sem rosto cadastrado (c)")
            lines = [f"{tracker.status} | sensor: {sensor.status} {dist_txt} | {pet.mood}",
                     f"{rec} | agua (t): {water} | sentado (s): {sit}",
                     "q sai  v robo/visor  c cadastra  p carinho  b agua  a bebi  l levantar"]
            for i, line in enumerate(reversed(lines)):
                cv2.putText(img, line, (12, hgt - 12 - 18 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.42, STATUS, 1, AA)
            if frame is not None:
                view = frame.copy()
                colors = {"dono": (0, 220, 0), "pessoa": (0, 220, 0), "estranho": (0, 0, 255), "?": (0, 220, 255)}
                for x, y, w, h, label, score in people:
                    cv2.rectangle(view, (x, y), (x + w, y + h), colors[label], 2)
                    tag = label if score is None else f"{label} {score:.2f}"
                    cv2.putText(view, tag, (x, max(10, y - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, colors[label], 1, AA)
                # a miniatura não é espelhada, para o texto das caixas ficar legível
                view = cv2.resize(view, (240, int(240 * view.shape[0] / view.shape[1])))
                img[8:8 + view.shape[0], 8:248] = view

        cv2.imshow(win, img)
        key = cv2.waitKey(15) & 0xFF
        if key in (27, ord("q")):
            break
        if key == ord("v"):
            pet.toggle_style()
            cv2.resizeWindow(win, *pet.window_size())
        if key == ord("p"):
            fake_pet_until = now + 2.5
        if key == ord("d"):
            debug = not debug
        if key == ord("c"):
            tracker.toggle_enroll()
        if key == ord("a"):
            pet.drank(now)
        if key == ord("b"):
            pet.toggle_manual("agua")
        if key == ord("l"):
            pet.toggle_manual("levantar")
        if key == ord("t"):
            pet.toggle_water_timer(now)
        if key == ord("s"):
            pet.toggle_sit_timer()
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    tracker.running = False
    sensor.running = False
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
