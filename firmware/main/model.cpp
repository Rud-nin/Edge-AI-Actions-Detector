#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <new>
#include <vector>

#include "dl_model_base.hpp"
#include "esp_log.h"
#include "esp_partition.h"

namespace {

constexpr char TAG[] = "model";
constexpr float MEAN[ACTION_FEATURE_COUNT] = {
    223.0165791885362f, -375.3161709572607f, 18218.65075397817f, 18724.173414926885f};
constexpr float STD[ACTION_FEATURE_COUNT] = {
    3559.7822668005856f, 2406.4283556901764f, 3542.1455412098558f, 3539.0544074888394f};
constexpr const char *CLASS_MAP[ACTION_CLASS_COUNT] = {"0", "1", "2", "3"};
dl::Model *model = nullptr;
dl::TensorBase *input_tensor = nullptr;
dl::TensorBase *output_tensor = nullptr;

}  // namespace

esp_err_t action_model_init()
{
    const esp_partition_t *partition = esp_partition_find_first(
        ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_DATA_SPIFFS, "model");
    if (partition == nullptr) {
        ESP_LOGE(TAG, "model partition not found");
        return ESP_ERR_NOT_FOUND;
    }
    model = new (std::nothrow) dl::Model("model", fbs::MODEL_LOCATION_IN_FLASH_PARTITION);
    if (model == nullptr) {
        return ESP_ERR_NO_MEM;
    }
    if (model->test() != ESP_OK) {
        ESP_LOGE(TAG, "embedded ESP-DL model test failed");
        return ESP_FAIL;
    }

    const auto inputs = model->get_inputs();
    const auto outputs = model->get_outputs();
    if (inputs.size() != 1 || outputs.size() != 1) {
        ESP_LOGE(TAG, "expected one model input and one output");
        return ESP_ERR_INVALID_SIZE;
    }
    input_tensor = inputs.begin()->second;
    output_tensor = outputs.begin()->second;
    if (input_tensor->get_dtype() != dl::DATA_TYPE_INT8 ||
        input_tensor->get_exponent() != -4 ||
        input_tensor->get_shape() != std::vector<int>({1, ACTION_WINDOW_SAMPLES,
                                                        ACTION_FEATURE_COUNT}) ||
        output_tensor->get_dtype() != dl::DATA_TYPE_INT8 || output_tensor->get_size() != ACTION_CLASS_COUNT) {
        ESP_LOGE(TAG, "model tensor contract does not match firmware metadata");
        return ESP_ERR_INVALID_SIZE;
    }
    ESP_LOGI(TAG, "loaded prototype ESP-DL model with %d classes", ACTION_CLASS_COUNT);
    return ESP_OK;
}

esp_err_t action_model_predict(const float window[ACTION_WINDOW_SAMPLES][ACTION_FEATURE_COUNT],
                               int *class_index)
{
    if (model == nullptr || input_tensor == nullptr || output_tensor == nullptr ||
        window == nullptr || class_index == nullptr) {
        return ESP_ERR_INVALID_STATE;
    }
    int8_t *input = input_tensor->get_element_ptr<int8_t>();
    for (int sample = 0; sample < ACTION_WINDOW_SAMPLES; ++sample) {
        for (int feature = 0; feature < ACTION_FEATURE_COUNT; ++feature) {
            const float normalized = (window[sample][feature] - MEAN[feature]) / STD[feature];
            input[sample * ACTION_FEATURE_COUNT + feature] = static_cast<int8_t>(
                std::clamp(std::lround(normalized * 16.0f), -128L, 127L));
        }
    }
    model->run();
    const int8_t *output = output_tensor->get_element_ptr<int8_t>();
    *class_index = 0;
    for (int i = 1; i < ACTION_CLASS_COUNT; ++i) {
        if (output[i] > output[*class_index]) {
            *class_index = i;
        }
    }
    return ESP_OK;
}

const char *action_class_label(int class_index)
{
    return class_index >= 0 && class_index < ACTION_CLASS_COUNT ? CLASS_MAP[class_index] : "unknown";
}
