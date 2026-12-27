# Wearable action detection on ESP32-S3

This repository contains the data, training, and firmware tools for a wearable IMU action detector. The intended target is an ESP32-S3-N16R8 DevKitC-1 with an MPU6050. Python tools train a CNN-LSTM from recorded accelerometer samples; ESP-PPQ exports an INT8 ESP-DL model for on-device inference.

The workflow is in progress. The firmware source expects a specifically named `prototype.espdl` artifact, and hardware behavior still needs a clean build and replay validation. Do not treat a successful Python run as evidence of deployment.

## Prototype product demo

The demo below shows the model running on the ESP32-S3 and producing live predictions:

![ESP32-S3 prototype running live action predictions](assets/demo.gif)

## Example dataset

To train from scratch without first collecting your own recordings, download the example dataset and split JSON manifest from [the shared Google Drive folder](https://drive.google.com/drive/folders/1XbAXwmKF7Lclmd9hPWujpoQ05mFSYujS?usp=sharing). These example files are not committed to GitHub. Place the dataset and manifest in the expected local artifact paths, then follow the training steps below.

## Repository layout

- `tools/`: Python data capture, dataset splitting, preprocessing, training, quantization, UDP prediction, and visualization tools.
- `tests/`: Python tests corresponding to the tools.
- `firmware/`: ESP-IDF application, MPU6050 driver, ESP-DL model runner, and RGB LED status output.
- `artifacts/`: local datasets, checkpoints, reports, and exports. Generated contents are ignored by Git.

## Requirements and setup

- Python 3.12 for data and model tools.
- ESP-IDF 6.1 for firmware, in its own environment. Do not use the ESP-IDF Python environment for model tooling.
- ESP32-S3-N16R8 DevKitC-1 and MPU6050 for hardware use.

Create the project Python environment and install the pinned project dependencies:

```bash
python3.12 -m venv tools/.venv
tools/.venv/bin/python -m pip install -r tools/requirements.txt
```

Run the Python test suite with:

```bash
tools/.venv/bin/python -m pytest
```

## Data capture and dataset preparation

The firmware sends one UDP datagram per sample to the configured host and port. The CSV format is:

```text
t_us,seq,ax,ay,az,gx,gy,gz,temp_raw
```

The MPU6050 is configured for 50 Hz, ±2 g accelerometer range, and DLPF_CFG=4 (21 Hz accelerometer bandwidth). Timestamps are device elapsed microseconds; `seq` is the sample sequence number. The action tools validate timestamp cadence, sequence gaps, and values before preparing data. Features are accelerometer X/Y/Z plus RMS, segmented into 200-sample windows with a 100-sample stride.

Record one action per recording. Use stable action labels as directory names and give each independent capture a unique session ID:

```bash
tools/.venv/bin/python -m tools.log_udp walk --duration 60 --session-id participant01-session01
```

By default, recordings are written under `artifacts/datasets/raw/<label>/<recording-id>.csv`. Start the receiver before the firmware. The default listener is `0.0.0.0:5005`; change the firmware UDP settings in `idf.py menuconfig` if needed. Keep original captures and record enough provenance to identify the participant/session and action performed.

Create a group-isolated split manifest:

```bash
tools/.venv/bin/python -m tools.split_dataset --split-id study-v1 --group-map artifacts/datasets/group-map.csv
```

The group map is UTF-8 CSV with exactly these columns, and must include every discovered recording. Assign recordings from the same participant or capture session to the same group so windows from related recordings cannot cross train, validation, and test sets.

```csv
path,group_id
walk/participant01-session01.csv,participant01
sit/participant01-session02.csv,participant01
walk/participant02-session01.csv,participant02
```

Without `--group-map`, each recording is its own group. That prevents one recording from crossing splits, but does not isolate participants or sessions. The default split proportions are 70% train, 15% validation, and 15% test; the seed defaults to 3943. The manifest records file hashes and split assignments. Raw recordings are never rewritten by splitting or training.

## Train and export

Train using the manifest and its corresponding raw recordings:

```bash
tools/.venv/bin/python -m tools.train --split artifacts/datasets/splits/study-v1.json
```

Training writes a checkpoint under `artifacts/checkpoints/` and an evaluation report under `artifacts/reports/`. Checkpoints retain normalization statistics and ordered class labels. The model uses accelerometer XYZ plus RMS; output width follows the labels in the dataset. The reference parameter count of 21,434 applies only to two classes.

Quantize a checkpoint for ESP32-S3. Use the same split manifest and raw data used for training:

```bash
tools/.venv/bin/python -m tools.quantize \
  --checkpoint artifacts/checkpoints/<run-id>.pt \
  --split artifacts/datasets/splits/study-v1.json \
  --output artifacts/exports/prototype.espdl
```

The firmware build requires `artifacts/exports/prototype.espdl` at configure time. Quantization also emits ESP-PPQ metadata files alongside its export; keep all these generated files local. The firmware currently expects four classes and fixed normalization metadata in `firmware/main/model.cpp`, so confirm those values match the checkpoint before using the firmware with another dataset or model.

`tools.quantize_probe` is available to run an ESP-PPQ export and compare its test outputs against the checkpoint:

```bash
tools/.venv/bin/python -m tools.quantize_probe \
  --checkpoint artifacts/checkpoints/<run-id>.pt \
  --split artifacts/datasets/splits/study-v1.json
```

## Firmware build and board use

Configure firmware WiFi credentials, UDP receiver address/port, and MPU6050 I2C pins through ESP-IDF `menuconfig`. Credentials are stored in the ignored `firmware/sdkconfig`; do not commit that file.

With ESP-IDF 6.1 installed and `IDF_PATH` set, activate it and build:

```fish
source $IDF_PATH/export.fish
idf.py -C firmware build
```

The firmware uses GPIO 8/9 for MPU6050 SDA/SCL by default and address `0x68`. It samples independently from inference, sends UDP packets only after connecting to WiFi, and continues local inference if WiFi startup fails. The onboard RGB LED on GPIO 48 shows the WiFi result and then the predicted class color.

Before flashing, identify the connected ESP32-S3 serial port explicitly. Then use that port in the command:

```fish
idf.py -C firmware -p <PORT> flash monitor
```

The project configures a custom 16 MB partition table with an 8 MB application partition and a 2 MB model partition. Reflash after changing firmware configuration or model. Validate the embedded model against golden vectors and measure inference latency and memory use before claiming deployment readiness.

## Other tools

- `tools.predict_udp`: run a trained checkpoint as a host-side UDP predictor.
- `tools.space_visual`: visualize UDP IMU samples or use its synthetic `--demo` input.
- `tools.log_udp`: capture the firmware's raw UDP protocol into labelled CSV recordings.

Use `--help` with any module for all options. Never commit raw recordings, checkpoints, quantized exports, credentials, or firmware build output.
