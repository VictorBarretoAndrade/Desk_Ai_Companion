# Desk AI Companion

Um bichinho de mesa com olhos de luz. Ele procura você pela webcam e segue você
com o olhar. Fica feliz quando você chega a mão perto do sensor ultrassônico,
como se fosse fazer carinho. Fica tristinho quando você some, e bravinho quando
você pede um lembrete de beber água ou de levantar.

Com o seu rosto cadastrado, ele sabe que você é você: te cumprimenta pelo nome
quando você volta e desconfia de quem ele não conhece.

- **Cérebro (PC):** `pet.py` lê a webcam, acha e reconhece seu rosto (OpenCV) e desenha o bichinho.
- **Corpo (ESP8266):** `firmware/` lê o HC-SR04 e manda a distância pela USB (`D:<cm>`).

## Reconhecimento facial

Tudo roda no seu PC, com dois modelos do repositório oficial do OpenCV
([opencv_zoo](https://github.com/opencv/opencv_zoo)):

- **YuNet** acha os rostos na imagem e marca olhos, nariz e boca.
- **SFace** alinha o rosto e o transforma em 128 números. Rostos da mesma pessoa dão
  números parecidos: a partir de 0,363 de semelhança (cosseno), é a mesma pessoa.

Para cadastrar, abra o bichinho e aperte `c`. Fique sozinho na frente da câmera e mexa
um pouco a cabeça por uns 4 segundos, enquanto as bolinhas embaixo dos olhos acendem.
Ele guarda 20 amostras em `rosto_dono.npz`. São só os números, não fotos, e o arquivo
está no `.gitignore`. Apertar `c` de novo refaz o cadastro, e apagar o arquivo desliga
o reconhecimento.

| Quem está na câmera | O que ele faz |
|---|---|
| você | segue você; se você ficou fora mais de 10 s, fica feliz e diz "Oi, <nome>!" |
| só alguém que ele não conhece | olhos apertados, de olho na pessoa: "Quem é você?" |
| você e outra pessoa | olha para você |

Sem cadastro (ou sem os modelos), qualquer pessoa conta como você, como antes.
Limitação: uma foto sua no celular engana o bichinho. Ele serve para te reconhecer,
não para trancar nada.

## Estilos

| Estilo | Como é |
|---|---|
| `robo` (padrão) | robozinho inteiro: cabeça branca, visor preto e corpinho; os avisos aparecem num balão de fala |
| `visor` | só o rostinho num visor preto oval ou redondo, para ir atrás de uma tela; os avisos viram ícones dentro do visor |

Troque com a tecla `v`, ou escolha ao abrir com `--estilo visor` e `--forma redondo`.

## Ligação do HC-SR04 na NodeMCU

| HC-SR04 | NodeMCU |
|---|---|
| VCC | VIN (5 V do USB) |
| GND | G |
| Trig | D5 |
| Echo | D6, **através de divisor de tensão** |

Divisor com três resistores iguais: Echo → R → (ponto ligado no D6) → R → R → GND.
Isso baixa os 5 V do Echo para ~3,3 V, que é o máximo da ESP8266.

## Instalar

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe baixar_modelos.py
```

O `baixar_modelos.py` baixa os dois modelos (cerca de 38 MB) para `models/` e confere
cada um pelo SHA-256 publicado no opencv_zoo.

No Windows, a NodeMCU Amica precisa do driver CP210x da Silicon Labs e a LoLin V3 do driver CH340.

## Rodar

Gravar o firmware (com a ESP plugada):

```powershell
.\.venv\Scripts\pio.exe run -d firmware -t upload
```

Ver o que a ESP está mandando (Ctrl+C sai):

```powershell
.\.venv\Scripts\pio.exe device monitor -d firmware
```

Abrir o bichinho (feche o monitor antes, os dois não podem usar a porta ao mesmo tempo):

```powershell
.\.venv\Scripts\python.exe pet.py --nome SeuNome
```

O `--nome` só precisa ir na primeira vez: ele fica salvo junto com o rosto quando você cadastra.

| Tecla | O que faz |
|---|---|
| `q` / `Esc` | sai |
| `v` | troca entre robô e visor |
| `c` | cadastra seu rosto (aperte de novo para cancelar) |
| `p` | simula 2,5 s de carinho |
| `b` | aviso de água agora (aperte de novo para cancelar) |
| `a` | "bebi água": resolve o aviso de água, e ele agradece |
| `l` | aviso de levantar agora (aperte de novo para cancelar) |
| `t` | liga/desliga o lembrete automático de água (padrão: a cada 45 min) |
| `s` | liga/desliga o lembrete automático de levantar (padrão: 50 min sentado) |
| `d` | mostra a câmera (com quem ele reconheceu e a semelhança), o status e os cronômetros |

Nenhum lembrete começa ligado: ele só fica bravo quando você pede.
Os tempos dos lembretes automáticos mudam com `--agua-min` e `--sentado-min`.
Para resolver o aviso de levantar, saia da frente da câmera por 30 s: ele comemora quando você volta.

Se a webcam certa não for a 0, use `--cam 1`. Se a porta não for achada sozinha, use `--port COM3`.

## Humores

| Humor | Rosto | Quando |
|---|---|---|
| olhando | barrinhas azuis | vê seu rosto; os olhos seguem você e piscam |
| surpreso | brilhos ✦ | você voltou depois de sumir (com cadastro, depois de mais de 10 s ele te cumprimenta) |
| desconfiado | olhos apertados, boquinha reta e reticências | só tem alguém que ele não conhece na câmera |
| cadastrando | bolinhas e uma barrinha de progresso | decorando seu rosto (tecla `c`) |
| curioso | bolinhas | mão a menos de 25 cm do sensor |
| feliz | `> <`, depois `^ ^` com bochechas e coraçõezinhos | carinho (mão a menos de 10 cm), ou quando você obedece um aviso |
| procurando | tracinhos e `?` | sem rosto há 1,5 s |
| triste | olhos caídos, lágrima | sem rosto há 7 s |
| dormindo | arquinhos e bolhas | sem rosto há 25 s |
| bravo | olhos vermelhos, 💢 e bufos | um aviso de água ou de levantar está ativo |

Os limites ficam no topo de `pet.py`.
