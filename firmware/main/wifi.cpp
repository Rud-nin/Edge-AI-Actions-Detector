#include "wifi.hpp"

#include <cstdio>

#include "esp_check.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "nvs_flash.h"
#include "sdkconfig.h"

namespace {

constexpr char TAG[] = "wifi";

constexpr EventBits_t WIFI_CONNECTED_BIT = BIT0;
constexpr EventBits_t WIFI_FAILED_BIT = BIT1;
constexpr int WIFI_MAX_RETRIES = 5;
constexpr int WIFI_CONNECT_TIMEOUT_MS = 30000;

EventGroupHandle_t wifi_events = nullptr;
int wifi_retry_count = 0;

void wifi_event_handler(void *arg, esp_event_base_t event_base, int32_t event_id,
                        void *event_data)
{
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        const esp_err_t err = esp_wifi_connect();
        if (err != ESP_OK) {
            ESP_LOGE(TAG, "connect failed: %s", esp_err_to_name(err));
            xEventGroupSetBits(wifi_events, WIFI_FAILED_BIT);
        }
    } else if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_DISCONNECTED) {
        if (wifi_retry_count < WIFI_MAX_RETRIES) {
            ++wifi_retry_count;
            ESP_LOGW(TAG, "disconnected, retry %d/%d", wifi_retry_count, WIFI_MAX_RETRIES);
            const esp_err_t err = esp_wifi_connect();
            if (err != ESP_OK) {
                ESP_LOGE(TAG, "reconnect failed: %s", esp_err_to_name(err));
                xEventGroupSetBits(wifi_events, WIFI_FAILED_BIT);
            }
        } else {
            xEventGroupSetBits(wifi_events, WIFI_FAILED_BIT);
        }
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        const auto *event = static_cast<const ip_event_got_ip_t *>(event_data);
        ESP_LOGI(TAG, "got IP " IPSTR, IP2STR(&event->ip_info.ip));
        wifi_retry_count = 0;
        xEventGroupSetBits(wifi_events, WIFI_CONNECTED_BIT);
    }
}

}  // namespace

esp_err_t wifi_connect(void)
{
    ESP_RETURN_ON_FALSE(CONFIG_APP_WIFI_SSID[0] != '\0', ESP_ERR_INVALID_STATE, TAG,
                        "set the WiFi SSID in menuconfig");

    esp_err_t err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES || err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_RETURN_ON_ERROR(nvs_flash_erase(), TAG, "NVS erase");
        err = nvs_flash_init();
    }
    ESP_RETURN_ON_ERROR(err, TAG, "NVS init");
    ESP_RETURN_ON_ERROR(esp_netif_init(), TAG, "netif init");
    ESP_RETURN_ON_ERROR(esp_event_loop_create_default(), TAG, "event loop");

    wifi_events = xEventGroupCreate();
    ESP_RETURN_ON_FALSE(wifi_events != nullptr, ESP_ERR_NO_MEM, TAG, "event group");

    ESP_RETURN_ON_FALSE(esp_netif_create_default_wifi_sta() != nullptr, ESP_ERR_NO_MEM, TAG,
                        "default STA netif");

    const wifi_init_config_t init_config = WIFI_INIT_CONFIG_DEFAULT();
    ESP_RETURN_ON_ERROR(esp_wifi_init(&init_config), TAG, "WiFi init");
    ESP_RETURN_ON_ERROR(
        esp_event_handler_instance_register(WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler,
                                            nullptr, nullptr),
        TAG, "register WiFi handler");
    ESP_RETURN_ON_ERROR(
        esp_event_handler_instance_register(IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler,
                                            nullptr, nullptr),
        TAG, "register IP handler");

    wifi_config_t station_config = {};
    snprintf(reinterpret_cast<char *>(station_config.sta.ssid), sizeof(station_config.sta.ssid),
             "%s", CONFIG_APP_WIFI_SSID);
    snprintf(reinterpret_cast<char *>(station_config.sta.password),
             sizeof(station_config.sta.password), "%s", CONFIG_APP_WIFI_PASSWORD);

    ESP_RETURN_ON_ERROR(esp_wifi_set_mode(WIFI_MODE_STA), TAG, "set STA mode");
    ESP_RETURN_ON_ERROR(esp_wifi_set_config(WIFI_IF_STA, &station_config), TAG, "set config");
    ESP_RETURN_ON_ERROR(esp_wifi_start(), TAG, "start");
    ESP_RETURN_ON_ERROR(esp_wifi_set_ps(WIFI_PS_NONE), TAG, "disable power save");

    const EventBits_t bits =
        xEventGroupWaitBits(wifi_events, WIFI_CONNECTED_BIT | WIFI_FAILED_BIT, pdFALSE, pdFALSE,
                            pdMS_TO_TICKS(WIFI_CONNECT_TIMEOUT_MS));
    if (bits & WIFI_CONNECTED_BIT) {
        return ESP_OK;
    }
    if (bits & WIFI_FAILED_BIT) {
        ESP_LOGE(TAG, "could not connect to %s", CONFIG_APP_WIFI_SSID);
        return ESP_FAIL;
    }
    ESP_LOGE(TAG, "WiFi connection timed out");
    return ESP_ERR_TIMEOUT;
}
