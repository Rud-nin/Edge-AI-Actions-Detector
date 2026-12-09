#include <cerrno>
#include <cinttypes>
#include <cstdio>

#include "driver/i2c_master.h"
#include "esp_check.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "lwip/inet.h"
#include "lwip/sockets.h"
#include "mpu6050.hpp"
#include "sdkconfig.h"
#include "wifi.hpp"

namespace {

constexpr char TAG[] = "stream";
constexpr int SAMPLE_PERIOD_MS = 20;
// 10 Hz raw log; per-sample UART logging at 50 Hz would block the stream.
constexpr uint32_t SAMPLE_LOG_DIVIDER = 5;

esp_err_t open_udp_socket(int *sock, sockaddr_in *destination)
{
    *sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    ESP_RETURN_ON_FALSE(*sock >= 0, ESP_FAIL, TAG, "socket: errno %d", errno);

    int broadcast = 1;
    if (setsockopt(*sock, SOL_SOCKET, SO_BROADCAST, &broadcast, sizeof(broadcast)) != 0) {
        ESP_LOGE(TAG, "setsockopt: errno %d", errno);
        close(*sock);
        return ESP_FAIL;
    }

    ip4_addr_t host_address = {};
    if (!ip4addr_aton(CONFIG_APP_UDP_HOST, &host_address)) {
        ESP_LOGE(TAG, "invalid UDP host %s", CONFIG_APP_UDP_HOST);
        close(*sock);
        return ESP_ERR_INVALID_ARG;
    }

    destination->sin_family = AF_INET;
    destination->sin_port = htons(CONFIG_APP_UDP_PORT);
    destination->sin_addr.s_addr = host_address.addr;
    return ESP_OK;
}

}  // namespace

extern "C" void app_main(void)
{
    ESP_LOGI(TAG, "MPU6050 UDP stream");

    i2c_master_bus_config_t bus_config = {};
    bus_config.i2c_port = I2C_NUM_0;
    bus_config.sda_io_num = static_cast<gpio_num_t>(CONFIG_APP_MPU6050_SDA_GPIO);
    bus_config.scl_io_num = static_cast<gpio_num_t>(CONFIG_APP_MPU6050_SCL_GPIO);
    bus_config.clk_source = I2C_CLK_SRC_DEFAULT;
    bus_config.glitch_ignore_cnt = 7;
    bus_config.flags.enable_internal_pullup = true;

    i2c_master_bus_handle_t i2c_bus = nullptr;
    ESP_ERROR_CHECK(i2c_new_master_bus(&bus_config, &i2c_bus));

    Mpu6050 sensor = {};
    ESP_ERROR_CHECK(mpu6050_init(&sensor, i2c_bus, CONFIG_APP_MPU6050_I2C_ADDRESS));
    ESP_ERROR_CHECK(wifi_connect());

    int udp_socket = -1;
    sockaddr_in destination = {};
    ESP_ERROR_CHECK(open_udp_socket(&udp_socket, &destination));
    ESP_LOGI(TAG, "streaming to %s:%d", CONFIG_APP_UDP_HOST, CONFIG_APP_UDP_PORT);

    uint32_t sequence = 0;
    TickType_t next_wake = xTaskGetTickCount();
    for (;;) {
        Mpu6050Sample sample = {};
        const esp_err_t err = mpu6050_read(&sensor, &sample);
        if (err != ESP_OK) {
            ESP_LOGW(TAG, "read failed: %s", esp_err_to_name(err));
        } else {
            const int64_t timestamp_us = esp_timer_get_time();
            if (sequence % SAMPLE_LOG_DIVIDER == 0) {
                ESP_LOGI(TAG,
                         "raw t_us=%" PRId64 " seq=%" PRIu32
                         " ax=%d ay=%d az=%d gx=%d gy=%d gz=%d temp=%d",
                         timestamp_us, sequence, sample.accel_x, sample.accel_y,
                         sample.accel_z, sample.gyro_x, sample.gyro_y, sample.gyro_z,
                         sample.temperature);
            }
            char packet[160];
            const int length = snprintf(
                packet, sizeof(packet), "%" PRId64 ",%" PRIu32 ",%d,%d,%d,%d,%d,%d,%d",
                timestamp_us, sequence, sample.accel_x, sample.accel_y, sample.accel_z,
                sample.gyro_x, sample.gyro_y, sample.gyro_z, sample.temperature);
            if (length <= 0 || static_cast<size_t>(length) >= sizeof(packet)) {
                ESP_LOGW(TAG, "packet formatting failed");
            } else {
                const ssize_t sent =
                    sendto(udp_socket, packet, static_cast<size_t>(length), 0,
                           reinterpret_cast<const sockaddr *>(&destination), sizeof(destination));
                if (sent < 0 && sequence % 100 == 0) {
                    ESP_LOGW(TAG, "sendto failed: errno %d", errno);
                }
            }
        }
        ++sequence;
        vTaskDelayUntil(&next_wake, pdMS_TO_TICKS(SAMPLE_PERIOD_MS));
    }
}
