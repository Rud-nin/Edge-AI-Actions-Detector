idf_component_register(SRCS "firmware.cpp" "mpu6050.cpp" "wifi.cpp" "model.cpp" "status_led.cpp"
                    INCLUDE_DIRS "."
                    REQUIRES esp_driver_i2c esp_wifi esp_netif esp_event nvs_flash lwip esp_timer
                             esp-dl led_strip)

set(model_file "${PROJECT_DIR}/../artifacts/exports/prototype.espdl")
if(NOT EXISTS "${model_file}")
    message(FATAL_ERROR "Missing ESP-DL model: ${model_file}")
endif()
esptool_py_flash_to_partition(flash "model" "${model_file}")
