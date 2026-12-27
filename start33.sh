#!/usr/bin/env bash
# Run the standalone camera worker from an extracted copy, without changing the live service.
set -euo pipefail
umask 077

root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd "$root"
installed="$HOME/work/Brainengine/Brain-Core-Autonomous-0.1"
env33="$root/.venv33"

usage() { echo 'Запуск — bash start33.sh [--setup] [индекс камеры, по умолчанию 0] или bash start33.sh --status'; }
fail() { echo "$*" >&2; exit 1; }
device=
setup=0
status=0
for arg in "$@"; do
    case "$arg" in
        --setup) setup=1 ;;
        --status) status=1 ;;
        -h|--help) usage; exit 0 ;;
        *)
            [[ -z $device && $arg =~ ^[0-9]+$ ]] || { usage >&2; exit 2; }
            device=$arg ;;
    esac
done
device=${device:-0}
[[ -f vision.py ]] || fail 'Распакуйте весь архив рядом со start33.sh, включая vision.py и каталог src.'

# Loading the detector checks the OpenCV data files without opening a camera.
probe='import sys, httpx, pydantic, cv2
if not pydantic.VERSION.startswith("2."): sys.exit(1)
sys.path.insert(0, "src")
from kristina_brain.autonomous.camera33 import _detector
_detector(cv2)'
python=
bootstrap=
for candidate in "$env33/bin/python" "$root/.venv/bin/python" "$installed/.venv/bin/python" \
                 "$(command -v python3 || true)" /usr/bin/python3; do
    [[ -x $candidate ]] || continue
    "$candidate" -B -c 'import sys; sys.exit(sys.version_info < (3, 11))' 2>/dev/null || continue
    if "$candidate" -B -c "$probe" >/dev/null 2>&1; then
        python=$candidate
        break
    fi
    if [[ -z $bootstrap ]]; then bootstrap=$candidate; fi
done

if [[ -z $python ]]; then
    (( setup )) || fail "Нужны Python 3.11+, httpx, pydantic 2, FastAPI и OpenCV с каскадом лиц. Для установки в .venv33 выполните bash start33.sh --setup $device"
    [[ -n $bootstrap ]] || fail 'Не найден Python версии 3.11 или новее.'
    python="$env33/bin/python"
    [[ ! -L $env33 ]] || fail 'Для установки нужен отдельный каталог .venv33 без символической ссылки.'
    if [[ ! -x $python || ! -f $env33/pyvenv.cfg ]]; then
        "$bootstrap" -m venv "$env33" || fail 'Проверьте наличие модуля venv для используемого Python.'
    fi
    "$python" -m pip --require-virtualenv install 'httpx>=0.27' 'pydantic>=2,<3' fastapi 'opencv-python-headless>=4.8,<5'
    "$python" -B -c "$probe" || fail 'Не удалось загрузить зависимости камеры из .venv33.'
fi

if (( status )); then exec "$python" -B vision.py status; fi
args=(camera --device "$device")
if [[ -f $installed/runtime/world.db ]]; then
    args+=(--world "$installed/runtime/world.db")
fi
exec "$python" -B vision.py "${args[@]}"
