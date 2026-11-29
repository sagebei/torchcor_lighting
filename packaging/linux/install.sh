#!/bin/sh
# Add TorchCor Lightning to the application menu of the current user.
#
#   ./install.sh            run from the extracted release folder
#   ./install.sh --remove   take the menu entry away again
#
# Nothing is copied: the menu entry points at this folder, so keep the folder where
# it is (or run the script again after moving it). No root access needed.
set -eu

HERE=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
ENTRY="$APPS/torchcor-lightning.desktop"
FORMER="$APPS/torchcor-lighting.desktop"  # the entry from before the rename to Lightning

if [ "${1:-}" = "--remove" ]; then
    rm -f "$ENTRY" "$FORMER"
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS" || true
    echo "Removed $ENTRY"
    exit 0
fi

if [ ! -x "$HERE/torchcor-lightning" ]; then
    echo "error: $HERE/torchcor-lightning not found; run this script from the extracted folder" >&2
    exit 1
fi

# Escape the folder for a sed replacement (|, & and \) and quote it for Exec=.
esc=$(printf '%s' "$HERE" | sed -e 's/[|&\\]/\\&/g')
mkdir -p "$APPS"
rm -f "$FORMER"
sed -e "s|^Exec=.*|Exec=\"$esc/torchcor-lightning\"|" \
    -e "s|^TryExec=.*|TryExec=$esc/torchcor-lightning|" \
    -e "s|^Icon=.*|Icon=$esc/torchcor-lightning.png|" \
    "$HERE/torchcor-lightning.desktop" > "$ENTRY"
chmod 644 "$ENTRY"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APPS" || true

echo "Installed $ENTRY"
echo "TorchCor Lightning now appears in your application menu (log out and back in if it does not)."
