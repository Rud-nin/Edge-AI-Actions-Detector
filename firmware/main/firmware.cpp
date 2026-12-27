#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>

#include "driver/i2c_master.h"
#include "esp_check.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"
#include "freertos/task.h"
#include "lwip/inet.h"
#include "lwip/sockets.h"
#include "mpu6050.hpp"
#include "model.hpp"
#include "sdkconfig.h"
#include "status_led.hpp"
#include "wifi.hpp"

namespace {

constexpr char TAG[] = "action";
constexpr int SAMPLE_PERIOD_MS = 20;
constexpr size_t WINDOW_SAMPLES = 200;
constexpr size_t WINDOW_STRIDE = 100;
constexpr size_t FEATURE_COUNT = 4;
constexpr UBaseType_t SAMPLE_QUEUE_LENGTH = 256;

struct FeatureRow {
    float values[FEATURE_COUNT];
    bool reset_window;
};

QueueHandle_t sample_queue = nullptr;
Mpu6050 sensor = {};
int udp_socket = -1;
sockaddr_in udp_destination = {};
bool udp_enabled = false;

esp_err_t open_udp_socket()
{
    udp_socket = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    ESP_RETURN_ON_FALSE(udp_socket >= 0, ESP_FAIL, TAG, "socket: errno %d", errno);

    ip4_addr_t host_address = {};
    ESP_RETURN_ON_FALSE(ip4addr_aton(CONFIG_APP_UDP_HOST, &host_address), ESP_ERR_INVALID_ARG,
                        TAG, "invalid UDP host %s", CONFIG_APP_UDP_HOST);
    udp_destination.sin_family = AF_INET;
    udp_destination.sin_port = htons(CONFIG_APP_UDP_PORT);
    udp_destination.sin_addr.s_addr = host_address.addr;
    return ESP_OK;
}

void sensor_task(void *)
{
    uint32_t sequence = 0;
    TickType_t next_wake = xTaskGetTickCount();
    for (;;) {
        Mpu6050Sample sample = {};
        const esp_err_t err = mpu6050_read(&sensor, &sample);
        FeatureRow row = {};
        row.reset_window = err != ESP_OK;
        if (err == ESP_OK) {
            const double ax = sample.accel_x;
            const double ay = sample.accel_y;
            const double az = sample.accel_z;
            row.values[0] = static_cast<float>(ax);
            row.values[1] = static_cast<float>(ay);
            row.values[2] = static_cast<float>(az);
            row.values[3] = static_cast<float>(std::sqrt(ax * ax + ay * ay + az * az));

            if (udp_enabled) {
                char packet[160];
                const int length = snprintf(
                    packet, sizeof(packet), "%" PRId64 ",%" PRIu32 ",%d,%d,%d,%d,%d,%d,%d",
                    esp_timer_get_time(), sequence, sample.accel_x, sample.accel_y,
                    sample.accel_z, sample.gyro_x, sample.gyro_y, sample.gyro_z,
                    sample.temperature);
                if (length > 0 && static_cast<size_t>(length) < sizeof(packet)) {
                    (void)sendto(udp_socket, packet, static_cast<size_t>(length), 0,
                                 reinterpret_cast<const sockaddr *>(&udp_destination),
                                 sizeof(udp_destination));
                }
            }
        } else {
            ESP_LOGW(TAG, "sensor read failed: %s", esp_err_to_name(err));
        }

        if (xQueueSend(sample_queue, &row, 0) != pdTRUE) {
            // Drop stale queued samples and restart inference at this sample.
            xQueueReset(sample_queue);
            row.reset_window = true;
            (void)xQueueSend(sample_queue, &row, 0);
        }
        ++sequence;
        vTaskDelayUntil(&next_wake, pdMS_TO_TICKS(SAMPLE_PERIOD_MS));
    }
}

void inference_task(void *)
{
    float window[WINDOW_SAMPLES][FEATURE_COUNT] = {};
    size_t count = 0;
    size_t since_prediction = 0;
    FeatureRow row = {};
    for (;;) {
        if (xQueueReceive(sample_queue, &row, portMAX_DELAY) != pdTRUE) {
            continue;
        }
        if (row.reset_window) {
            count = 0;
            since_prediction = 0;
            continue;
        }

        if (count < WINDOW_SAMPLES) {
            std::copy(std::begin(row.values), std::end(row.values), window[count]);
            ++count;
        } else {
            std::memmove(window[0], window[1], (WINDOW_SAMPLES - 1) * sizeof(window[0]));
            std::copy(std::begin(row.values), std::end(row.values), window[WINDOW_SAMPLES - 1]);
            ++since_prediction;
        }
        if (count == WINDOW_SAMPLES && (since_prediction == 0 || since_prediction >= WINDOW_STRIDE)) {
            int class_index = 0;
            const esp_err_t err = action_model_predict(window, &class_index);
            if (err != ESP_OK) {
                ESP_LOGE(TAG, "inference failed: %s", esp_err_to_name(err));
            } else {
                status_led_set_prediction(class_index);
                ESP_LOGI(TAG, "prediction label=%s class=%d", action_class_label(class_index),
                         class_index);
            }
            since_prediction = 0;
        }
    }
}

}  // namespace

extern "C" void app_main(void)
{
    ESP_ERROR_CHECK(status_led_init());
    ESP_ERROR_CHECK(action_model_init());

    const esp_err_t wifi_err = wifi_connect();
    status_led_show_wifi_result(wifi_err == ESP_OK);
    udp_enabled = wifi_err == ESP_OK;
    if (udp_enabled) {
        const esp_err_t socket_err = open_udp_socket();
        if (socket_err != ESP_OK) {
            ESP_LOGE(TAG, "UDP disabled: %s", esp_err_to_name(socket_err));
            udp_enabled = false;
        }
    }

    i2c_master_bus_config_t bus_config = {};
    bus_config.i2c_port = I2C_NUM_0;
    bus_config.sda_io_num = static_cast<gpio_num_t>(CONFIG_APP_MPU6050_SDA_GPIO);
    bus_config.scl_io_num = static_cast<gpio_num_t>(CONFIG_APP_MPU6050_SCL_GPIO);
    bus_config.clk_source = I2C_CLK_SRC_DEFAULT;
    bus_config.glitch_ignore_cnt = 7;
    bus_config.flags.enable_internal_pullup = true;
    i2c_master_bus_handle_t i2c_bus = nullptr;
    ESP_ERROR_CHECK(i2c_new_master_bus(&bus_config, &i2c_bus));
    ESP_ERROR_CHECK(mpu6050_init(&sensor, i2c_bus, CONFIG_APP_MPU6050_I2C_ADDRESS));

    sample_queue = xQueueCreate(SAMPLE_QUEUE_LENGTH, sizeof(FeatureRow));
    ESP_ERROR_CHECK(sample_queue != nullptr ? ESP_OK : ESP_ERR_NO_MEM);
    ESP_ERROR_CHECK(xTaskCreate(inference_task, "inference", 8192, nullptr, 5, nullptr) == pdPASS
                        ? ESP_OK
                        : ESP_ERR_NO_MEM);
    ESP_ERROR_CHECK(xTaskCreate(sensor_task, "sensor", 4096, nullptr, 6, nullptr) == pdPASS
                        ? ESP_OK
                        : ESP_ERR_NO_MEM);
}
