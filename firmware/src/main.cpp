// Sentidos do bichinho: lê o HC-SR04 e manda a distância para o PC pela USB.
//
// Ligação:
//   HC-SR04 VCC  -> VIN (5 V do USB)
//   HC-SR04 GND  -> G
//   HC-SR04 Trig -> D5 (GPIO14)
//   HC-SR04 Echo -> divisor de tensão -> D6 (GPIO12)
//                   (Echo -R- ponto D6 -R-R- GND, três resistores iguais: ~3,3 V)
//
// Protocolo (uma linha a cada ~60 ms, 115200 baud):
//   D:<cm>   distância em centímetros, ou D:-1 quando não há eco
#include <Arduino.h>

static const uint8_t PIN_TRIG = D5;
static const uint8_t PIN_ECHO = D6;
static const float NEAR_CM = 10.0f;            // perto o bastante para "carinho": acende o LED
static const unsigned long ECHO_TIMEOUT_US = 25000;  // ~4 m; além disso conta como sem eco
static const unsigned long PERIOD_MS = 60;     // o HC-SR04 pede >= 60 ms entre medições

static float history[3] = {-1, -1, -1};
static uint8_t historyIndex = 0;

static float readOnceCm() {
  digitalWrite(PIN_TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(PIN_TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(PIN_TRIG, LOW);
  unsigned long us = pulseIn(PIN_ECHO, HIGH, ECHO_TIMEOUT_US);
  if (us == 0) return -1;
  return us / 58.0f;
}

// Mediana das 3 últimas leituras: tira os picos falsos que o sensor dá de vez em quando.
static float median3(float a, float b, float c) {
  if (a > b) { float t = a; a = b; b = t; }
  if (b > c) { float t = b; b = c; c = t; }
  if (a > b) { float t = a; a = b; b = t; }
  return b;
}

void setup() {
  pinMode(PIN_TRIG, OUTPUT);
  pinMode(PIN_ECHO, INPUT);
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, HIGH);  // o LED da placa acende em LOW
  Serial.begin(115200);
  delay(100);
  Serial.println();
  Serial.println("HELLO bichinho");
}

void loop() {
  static unsigned long last = 0;
  unsigned long now = millis();
  if (now - last < PERIOD_MS) return;
  last = now;

  history[historyIndex] = readOnceCm();
  historyIndex = (historyIndex + 1) % 3;
  float cm = median3(history[0], history[1], history[2]);

  bool near = cm > 0 && cm < NEAR_CM;
  digitalWrite(LED_BUILTIN, near ? LOW : HIGH);

  Serial.print("D:");
  Serial.println(cm, 1);
}
