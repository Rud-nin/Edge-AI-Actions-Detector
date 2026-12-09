#include "mpu6050.hpp"

#include "esp_check.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

namespace {

constexpr char TAG[] = "mpu6050";

constexpr uint8_t REG_SMPLRT_DIV = 0x19;
constexpr uint8_t REG_CONFIG = 0x1A;
constexpr uint8_t REG_GYRO_CONFIG = 0x1B;
constexpr uint8_t REG_ACCEL_CONFIG = 0x1C;
constexpr uint8_t REG_ACCEL_XOUT_H = 0x3B;
constexpr uint8_t REG_PWR_MGMT_1 = 0x6B;
constexpr uint8_t REG_WHO_AM_I = 0x75;

constexpr uint8_t WHO_AM_I_VALUE = 0x68;
constexpr int I2C_TIMEOUT_MS = 50;

esp_err_t write_register(i2c_master_dev_handle_t device, uint8_t reg, uint8_t value)
{
    const uint8_t buffer[2] = {reg, value};
    return i2c_master_transmit(device, buffer, sizeof(buffer), I2C_TIMEOUT_MS);
}

esp_err_t read_register(i2c_master_dev_handle_t device, uint8_t reg, uint8_t *value)
{
    return i2c_master_transmit_receive(device, &reg, 1, value, 1, I2C_TIMEOUT_MS);
}

int16_t to_int16_be(const uint8_t *bytes)
{
    return static_cast<int16_t>((static_cast<uint16_t>(bytes[0]) << 8) | bytes[1]);
}

esp_err_t configure(i2c_master_dev_handle_t device)
{
    ESP_RETURN_ON_ERROR(write_register(device, REG_PWR_MGMT_1, 0x80), TAG, "reset");
    vTaskDelay(pdMS_TO_TICKS(100));

    // Wake up and use the X-axis gyro PLL as the clock source.
    ESP_RETURN_ON_ERROR(write_register(device, REG_PWR_MGMT_1, 0x01), TAG, "wake");
    // DLPF_CFG=4, 21 Hz accel / 20 Hz gyro bandwidth, 1 kHz internal rate.
    ESP_RETURN_ON_ERROR(write_register(device, REG_CONFIG, 0x04), TAG, "dlpf");
    // 1 kHz / (1 + 19) = 50 Hz.
    ESP_RETURN_ON_ERROR(write_register(device, REG_SMPLRT_DIV, 19), TAG, "sample rate");
    ESP_RETURN_ON_ERROR(write_register(device, REG_GYRO_CONFIG, 0x00), TAG, "gyro range");
    ESP_RETURN_ON_ERROR(write_register(device, REG_ACCEL_CONFIG, 0x00), TAG, "accel range");
    return ESP_OK;
}

}  // namespace

esp_err_t mpu6050_init(Mpu6050 *sensor, i2c_master_bus_handle_t bus, uint8_t address)
{
    ESP_RETURN_ON_FALSE(sensor != nullptr && bus != nullptr, ESP_ERR_INVALID_ARG, TAG,
                        "null handle");
    sensor->device = nullptr;

    i2c_device_config_t config = {};
    config.dev_addr_length = I2C_ADDR_BIT_LEN_7;
    config.device_address = address;
    config.scl_speed_hz = 400000;
    ESP_RETURN_ON_ERROR(i2c_master_bus_add_device(bus, &config, &sensor->device), TAG,
                        "add I2C device");

    uint8_t who_am_i = 0;
    esp_err_t err = read_register(sensor->device, REG_WHO_AM_I, &who_am_i);
    if (err == ESP_OK && who_am_i != WHO_AM_I_VALUE) {
        ESP_LOGE(TAG, "unexpected WHO_AM_I 0x%02X", who_am_i);
        err = ESP_ERR_NOT_FOUND;
    }
    if (err == ESP_OK) {
        err = configure(sensor->device);
    }
    if (err != ESP_OK) {
        const esp_err_t cleanup_err = i2c_master_bus_rm_device(sensor->device);
        if (cleanup_err != ESP_OK) {
            ESP_LOGW(TAG, "remove I2C device failed: %s", esp_err_to_name(cleanup_err));
        }
        sensor->device = nullptr;
        return err;
    }

    ESP_LOGI(TAG, "initialized at 0x%02X", address);
    return ESP_OK;
}

esp_err_t mpu6050_read(Mpu6050 *sensor, Mpu6050Sample *sample)
{
    ESP_RETURN_ON_FALSE(sensor != nullptr && sensor->device != nullptr && sample != nullptr,
                        ESP_ERR_INVALID_ARG, TAG, "null handle");

    const uint8_t reg = REG_ACCEL_XOUT_H;
    uint8_t data[14] = {};
    ESP_RETURN_ON_ERROR(
        i2c_master_transmit_receive(sensor->device, &reg, 1, data, sizeof(data), I2C_TIMEOUT_MS),
        TAG, "read burst");

    sample->accel_x = to_int16_be(&data[0]);
    sample->accel_y = to_int16_be(&data[2]);
    sample->accel_z = to_int16_be(&data[4]);
    sample->temperature = to_int16_be(&data[6]);
    sample->gyro_x = to_int16_be(&data[8]);
    sample->gyro_y = to_int16_be(&data[10]);
    sample->gyro_z = to_int16_be(&data[12]);
    return ESP_OK;
}
