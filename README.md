# Desk AI Companion

Um bichinho de mesa com olhos de luz. Ele procura você pela webcam e segue você
com o olhar. Fica feliz quando você chega a mão perto do sensor ultrassônico,
como se fosse fazer carinho. Fica tristinho quando você some, e bravinho quando
você pede um lembrete de beber água ou de levantar.

- **Cérebro (PC):** `pet.py` lê a webcam, acha seu rosto (OpenCV) e desenha o bichinho.
- **Corpo (ESP8266):** `firmware/` lê o HC-SR04 e manda a distância pela USB (`D:<cm>`).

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
```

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
.\.venv\Scripts\python.exe pet.py
```

| Tecla | O que faz |
|---|---|
| `q` / `Esc` | sai |
| `v` | troca entre robô e visor |
| `p` | simula 2,5 s de carinho |
| `b` | aviso de água agora (aperte de novo para cancelar) |
| `a` | "bebi água": resolve o aviso de água, e ele agradece |
| `l` | aviso de levantar agora (aperte de novo para cancelar) |
| `t` | liga/desliga o lembrete automático de água (padrão: a cada 45 min) |
| `s` | liga/desliga o lembrete automático de levantar (padrão: 50 min sentado) |
| `d` | mostra a câmera, o status e os cronômetros |

Nenhum lembrete começa ligado: ele só fica bravo quando você pede.
Os tempos dos lembretes automáticos mudam com `--agua-min` e `--sentado-min`.
Para resolver o aviso de levantar, saia da frente da câmera por 30 s: ele comemora quando você volta.

Se a webcam certa não for a 0, use `--cam 1`. Se a porta não for achada sozinha, use `--port COM3`.

## Humores

| Humor | Rosto | Quando |
|---|---|---|
| olhando | barrinhas azuis | vê seu rosto; os olhos seguem você e piscam |
| surpreso | brilhos ✦ | você voltou depois de sumir |
| curioso | bolinhas | mão a menos de 25 cm do sensor |
| feliz | `> <`, depois `^ ^` com bochechas e coraçõezinhos | carinho (mão a menos de 10 cm), ou quando você obedece um aviso |
| procurando | tracinhos e `?` | sem rosto há 1,5 s |
| triste | olhos caídos, lágrima | sem rosto há 7 s |
| dormindo | arquinhos e bolhas | sem rosto há 25 s |
| bravo | olhos vermelhos, 💢 e bufos | um aviso de água ou de levantar está ativo |

Os limites ficam no topo de `pet.py`.
