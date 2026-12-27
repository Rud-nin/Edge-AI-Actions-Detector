# Repository Guidelines

## Project Structure & Module Organization

This repository develops a wearable action-detection CNN-LSTM for ESP32-S3 using self-recorded data. The current source of truth is `docs/plan.md`.

The firmware target board is an ESP32-S3-N16R8 (16 MB flash, 8 MB PSRAM).

Keep the planned implementation organized by responsibility:

- `src/`: Python 3.12 data preparation, model, training, evaluation, and export tools.
- `tests/`: fast Python unit and integration tests mirroring `src/` paths.
- `firmware/`: ESP-IDF application, ESP-DL component configuration, and replay harness.
- `artifacts/` (ignored): generated data and model outputs, organized by purpose:
  - `artifacts/datasets/raw/<label>/<recording-id>.csv`: immutable self-recorded raw captures.
  - `artifacts/datasets/splits/<split-id>.json`: reproducible train/validation/test manifests; split by recording session or participant, never by windows from the same recording group.
  - `artifacts/checkpoints/`: trained weights and normalization/class metadata.
  - `artifacts/reports/`: evaluation metrics and reports.
  - `artifacts/exports/`: ONNX, `.espdl`, and quantization outputs.
  - `artifacts/firmware-build/`: generated firmware build output when not using `firmware/build/`.

The MPU6050 capture is configured for 50 Hz with DLPF_CFG=4 (21 Hz accelerometer bandwidth). Preserve raw timestamps and sequence numbers; validate the observed cadence and packet gaps before preprocessing rather than assuming every UDP sample arrived.

Do not commit recorded datasets, trained weights, quantized binaries, or `firmware/build/`.

## Build, Test, and Development Commands

Use the repository's Python 3.12 ML environment at `tools/.venv/`; install or update its dependencies from `tools/requirements.txt`. Keep it separate from ESP-IDF's Python environment. Run commands from the repository root:

```bash
tools/.venv/bin/python -m pytest
tools/.venv/bin/python -m tools.train --split artifacts/datasets/splits/<split-id>.json
tools/.venv/bin/python -m tools.quantize --checkpoint artifacts/checkpoints/<run-id>.pt --split artifacts/datasets/splits/<split-id>.json
tools/.venv/bin/python -m tools.quantize_probe --checkpoint artifacts/checkpoints/<run-id>.pt --split artifacts/datasets/splits/<split-id>.json
source /home/ninh/.espressif/python_env/idf6.1_py3.14_env/bin/activate.fish
idf.py -C firmware build
```

Run `idf.py flash monitor -p <PORT>` only after explicitly identifying the connected ESP32-S3 port.

## Coding Style & Naming Conventions

Use Python 3.12, four-space indentation, type hints for public functions, `snake_case` modules/functions, and `PascalCase` classes. Keep preprocessing deterministic: expose a seed, persist normalization values, and avoid hidden dataset-global state. Keep the CNN-LSTM layer sequence and dimensions in `docs/plan.md`; derive the output count from the recorded action labels.

Use ESP-IDF C/C++ conventions in `firmware/`: clear `snake_case` functions, fixed-width integer types at hardware boundaries, and error checks for every ESP-IDF call. Keep model dimensions and the class-dependent parameter count in one tested source of truth.

## Testing Guidelines

Name Python tests `test_<behavior>.py`. Cover RMS computation, timestamp/sample-rate and packet-gap validation, 200x4 windows, recording-group-isolated splits, model output size and parameter count for the chosen action labels, and PyTorch-to-ONNX parity. Add a firmware golden-vector test: board logits/class must match the ESP-PPQ export within its declared tolerance. Do not claim deployment without a clean `idf.py build` and replay evidence.

## Commit & Pull Request Guidelines

There is no existing Git history to infer conventions from. Use short imperative Conventional Commit-style subjects, for example `feat: add action windowing`. Keep commits narrow. PRs must describe the change, commands run, metric/export impact, and hardware evidence. Link relevant plan sections and never include credentials, device ports, datasets, or generated model binaries.

## Agent Workflow

Read `docs/plan.md` before changing architecture, preprocessing, or deployment behavior. Keep work scoped to one subsystem; update the plan only when an agreed contract changes. Keep the CNN-LSTM architecture unchanged; flag quantization regressions for review rather than silently changing the model.
