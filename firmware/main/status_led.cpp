#include "status_led.hpp"

#include "driver/rmt_tx.h"
#include "esp_check.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "led_strip.h"
#include "model.hpp"

namespace {

constexpr char TAG[] = "status_led";
constexpr int LED_GPIO = 48;
led_strip_handle_t strip = nullptr;

}  // namespace

esp_err_t status_led_init()
{
    led_strip_config_t strip_config = {};
    strip_config.strip_gpio_num = LED_GPIO;
    strip_config.max_leds = 1;
    strip_config.led_model = LED_MODEL_WS2812;
    strip_config.color_component_format = LED_STRIP_COLOR_COMPONENT_FMT_GRB;
    led_strip_rmt_config_t rmt_config = {};
    rmt_config.clk_src = RMT_CLK_SRC_DEFAULT;
    rmt_config.resolution_hz = 10 * 1000 * 1000;
    rmt_config.mem_block_symbols = 64;
    ESP_RETURN_ON_ERROR(led_strip_new_rmt_device(&strip_config, &rmt_config, &strip), TAG,
                        "create RGB LED driver");
    return led_strip_clear(strip);
}

void status_led_set_color(uint8_t red, uint8_t green, uint8_t blue)
{
    if (strip == nullptr) {
        return;
    }
    if (led_strip_set_pixel(strip, 0, red, green, blue) == ESP_OK) {
        (void)led_strip_refresh(strip);
    }
}

void status_led_show_wifi_result(bool connected)
{
    const uint8_t red = connected ? 0 : 255;
    const uint8_t green = connected ? 255 : 0;
    for (int pulse = 0; pulse < 3; ++pulse) {
        status_led_set_color(red, green, 0);
        vTaskDelay(pdMS_TO_TICKS(150));
        status_led_set_color(0, 0, 0);
        vTaskDelay(pdMS_TO_TICKS(150));
    }
}

void status_led_set_prediction(int class_index)
{
    // Stable, distinct colors follow the checkpoint's class order 0 through 3.
    constexpr uint8_t colors[ACTION_CLASS_COUNT][3] = {
        {255, 0, 0}, {0, 255, 0}, {0, 0, 255}, {255, 96, 0}};
    if (class_index >= 0 && class_index < ACTION_CLASS_COUNT) {
        status_led_set_color(colors[class_index][0], colors[class_index][1],
                             colors[class_index][2]);
    }
}
