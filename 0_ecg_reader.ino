#include "Arduino_LED_Matrix.h"

ArduinoLEDMatrix matrix;

#define ECG_PIN            A0
#define SAMPLE_INTERVAL_US 5000   // 200 Hz

#define COLS  12
#define ROWS   8

#define ADC_MIN  300
#define ADC_MAX  700

uint8_t frame[ROWS][COLS];

void setup() {
  Serial.begin(115200);
  matrix.begin();
  memset(frame, 0, sizeof(frame));
}

void loop() {
  static unsigned long lastSample = 0;
  unsigned long now = micros();
  if (now - lastSample < SAMPLE_INTERVAL_US) return;
  lastSample = now;

  int raw = analogRead(ECG_PIN);
  Serial.println(raw);

  // Mappa ADC → riga (0 = top, ROWS-1 = bottom, invertito)
  int y = map(constrain(raw, ADC_MIN, ADC_MAX),
              ADC_MIN, ADC_MAX, ROWS - 1, 0);

  // Scroll a sinistra
  for (int c = 0; c < COLS - 1; c++)
    for (int r = 0; r < ROWS; r++)
      frame[r][c] = frame[r][c + 1];

  // Nuova colonna a destra
  for (int r = 0; r < ROWS; r++)
    frame[r][COLS - 1] = (r == y) ? 1 : 0;

  matrix.renderBitmap(frame, ROWS, COLS);
}