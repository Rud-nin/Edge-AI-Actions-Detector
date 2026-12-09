#pragma once

#include <cstdint>

#include "driver/i2c_master.h"
#include "esp_err.h"

// Raw MPU6050 output at the configured +-2 g and +-250 deg/s ranges.
struct Mpu6050Sample {
    int16_t accel_x;
    int16_t accel_y;
    int16_t accel_z;
    int16_t temperature;
    int16_t gyro_x;
    int16_t gyro_y;
    int16_t gyro_z;
};

struct Mpu6050 {
    i2c_master_dev_handle_t device;
};

// Adds the sensor to an existing I2C master bus and configures it for
// 50 Hz sampling, 21 Hz DLPF, +-2 g and +-250 deg/s.
esp_err_t mpu6050_init(Mpu6050 *sensor, i2c_master_bus_handle_t bus, uint8_t address);

// Burst-reads the 14 raw data registers.
esp_err_t mpu6050_read(Mpu6050 *sensor, Mpu6050Sample *sample);
