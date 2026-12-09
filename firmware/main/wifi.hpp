#pragma once

#include "esp_err.h"

// Connects WiFi in station mode using the menuconfig credentials and blocks
// until an IP is acquired, the retry limit is hit, or the timeout expires.
esp_err_t wifi_connect(void);
