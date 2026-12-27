#pragma once

#include <cstdint>

#include "esp_err.h"

esp_err_t status_led_init();
void status_led_set_color(uint8_t red, uint8_t green, uint8_t blue);
void status_led_show_wifi_result(bool connected);
void status_led_set_prediction(int class_index);
