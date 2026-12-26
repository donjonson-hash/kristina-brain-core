#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
probe='import sys, httpx, fastapi, pydantic; assert sys.version_info >= (3,11) and pydantic.VERSION.startswith("2.")'
case "${1:-}" in
    --study|--study-continuity|--study-adaptive|--gaps|--distance-report|--stability-report|--status|--reset-views|--forget|-h|--help) ;;
    *) probe="$probe; import cv2,numpy; assert hasattr(cv2,'CascadeClassifier')" ;;
esac
for py in .venv33/bin/python .venv/bin/python "$(command -v python3 || true)"; do
    if [[ -x $py ]] && "$py" -B -c "$probe" 2>/dev/null; then
        exec "$py" -B people.py "$@"
    fi
done
echo "Нужны Python 3.11+, httpx, pydantic 2, FastAPI и OpenCV 4.x. Подробности в docs/brain-core-people.md" >&2
exit 1
