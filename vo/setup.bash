# Usage: source setup.bash
# Creates .venv on first use, reinstalls when requirements.txt changes, then activates it.
# This file is sourced, so it must never call `exit` or `set -e`.

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    echo "Source this file instead of running it: source setup.bash" >&2
    exit 1
fi

_vo_setup() {
    local root venv stamp
    root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)" || return 1
    venv="$root/.venv"
    stamp="$venv/.requirements.installed"

    if [[ ! -x "$venv/bin/pip" ]]; then
        echo "Creating $venv"
        python3 -m venv "$venv" || return 1
    fi

    if ! cmp -s "$root/requirements.txt" "$stamp"; then
        echo "Installing requirements"
        "$venv/bin/python" -m pip install -r "$root/requirements.txt" || return 1
        cp "$root/requirements.txt" "$stamp" || return 1
    fi

    source "$venv/bin/activate"
}

_vo_setup
_vo_status=$?
unset -f _vo_setup
if (( _vo_status != 0 )); then
    echo "Setup failed" >&2
    unset _vo_status
    return 1
fi
unset _vo_status
