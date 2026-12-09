idf_component_register(SRCS "firmware.cpp" "mpu6050.cpp" "wifi.cpp"
                    INCLUDE_DIRS "."
                    REQUIRES esp_driver_i2c esp_wifi esp_netif esp_event nvs_flash lwip esp_timer)
