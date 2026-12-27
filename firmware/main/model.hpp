#pragma once

#include "esp_err.h"

constexpr int ACTION_WINDOW_SAMPLES = 200;
constexpr int ACTION_FEATURE_COUNT = 4;
constexpr int ACTION_CLASS_COUNT = 4;

esp_err_t action_model_init();
esp_err_t action_model_predict(const float window[ACTION_WINDOW_SAMPLES][ACTION_FEATURE_COUNT],
                               int *class_index);
const char *action_class_label(int class_index);
