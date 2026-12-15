#!/bin/bash
set -e

ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"

echo "=== DataPrep Studio v0.4.0: сборка macOS ==="

VENV="$ROOT/.venv_macos_build"
PYTHON="${DATAPREP_BUILD_PYTHON:-$VENV/bin/python}"

if [[ ! -x "$PYTHON" ]]; then
    PYTHON="${DATAPREP_BUILD_PYTHON:-/opt/homebrew/bin/python3}"
fi

if [[ ! -x "$PYTHON" ]]; then
    echo "Не найден Python. Укажите DATAPREP_BUILD_PYTHON."
    exit 1
fi

"$PYTHON" - <<'PY'
import platform, sys
print("Python:", sys.version.split()[0], "| архитектура:", platform.machine())
if platform.machine() != "arm64":
    raise SystemExit("Ошибка: требуется Python arm64.")
if sys.version_info < (3, 10):
    raise SystemExit("Требуется Python 3.10 или новее.")
PY

if [[ ! -x "$VENV/bin/python" ]]; then
    "$PYTHON" -m venv "$VENV"
fi

if [[ "$("$VENV/bin/python" -c 'import platform; print(platform.machine())')" != "arm64" ]]; then
    echo "Ошибка: виртуальное окружение не arm64."
    exit 1
fi

echo "[1/4] Проверка зависимостей..."

if ! "$VENV/bin/python" -c "import PyQt6, torch, torchvision, ultralytics, PyInstaller" 2>/dev/null; then
    "$VENV/bin/python" -m pip install -r requirements.txt
    "$VENV/bin/python" -m pip install "ultralytics>=8.3" "pyinstaller>=6.10"
fi

echo "[2/4] Проверка Torch и NMS..."

"$VENV/bin/python" - <<'PY'
import torch, torchvision
print("Torch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NMS:", torchvision.ops.nms(
    torch.tensor([[0., 0., 10., 10.]]),
    torch.tensor([0.9]),
    0.5
))
PY

echo "[3/4] Подготовка модели YOLO11n..."

mkdir -p models

if [[ ! -s models/yolo11n.pt ]]; then
    if [[ -s yolo11n.pt ]]; then
        cp yolo11n.pt models/yolo11n.pt
    else
        "$VENV/bin/python" - <<'PY'
from ultralytics import YOLO
YOLO("yolo11n.pt")
PY
        cp yolo11n.pt models/yolo11n.pt
    fi
fi

"$VENV/bin/python" - <<'PY'
from ultralytics import YOLO
YOLO("models/yolo11n.pt")
print("Модель YOLO11n проверена.")
PY

echo "[4/4] Сборка приложения..."

ICON_FLAGS=()
if [[ -f "$ROOT/build/dataprep.icns" ]]; then
    ICON_FLAGS=(--icon "$ROOT/build/dataprep.icns")
fi

"$VENV/bin/python" -m PyInstaller \
    "${ICON_FLAGS[@]}" \
    --noconfirm \
    --clean \
    --onedir \
    --windowed \
    --name "DataPrep Studio" \
    --osx-bundle-identifier "studio.dataprep.app" \
    --collect-all ultralytics \
    --collect-all torch \
    --collect-all torchvision \
    --hidden-import torch \
    --hidden-import torchvision \
    --hidden-import torchvision._C \
    --hidden-import ultralytics \
    --add-data "models/yolo11n.pt:models" \
    main.py

APP="$ROOT/dist/DataPrep Studio.app"

if [[ ! -d "$APP" ]]; then
    echo "Ошибка: приложение не найдено после сборки."
    exit 1
fi

if [[ ! -f "$APP/Contents/Resources/models/yolo11n.pt" ]]; then
    echo "Ошибка: модель YOLO11n не найдена внутри приложения."
    exit 1
fi

echo "Сборка завершена: $APP"
open -R "$APP"
