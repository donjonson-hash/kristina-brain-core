#!/usr/bin/env bash
# Activate the updated runtime and the independent local study timer on the installed computer.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd "$root"
unit=brain-core-autonomous.service
systemctl --user show --property=Version >/dev/null ||
    { echo 'Нужна пользовательская сессия systemd. Запустите в терминале Linux Mint без sudo.' >&2; exit 1; }
service_path=$(systemctl --user show "$unit" --property=FragmentPath --value)
[[ -f $service_path ]] && grep -Fxq -- "# Source: $root" "$service_path" ||
    { echo 'Запустите команду из каталога установленной службы Brain Core.' >&2; exit 1; }
bash study-service.sh install
systemctl --user restart "$unit"
systemctl --user is-active "$unit" brain-core-study.timer
printf 'Панель Кристины — %s/runtime/panel.html\nУчебная серия — %s/runtime/studies/index.html\n' "$root" "$root"
