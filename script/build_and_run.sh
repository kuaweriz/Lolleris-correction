#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODE="${1:-run}"
APP="${LOLLERIS_APP_PATH:-$HOME/Desktop/Lolleris.app}"
APP_PROJECT="$APP/Contents/Resources/project"
APP_EXEC="$APP/Contents/MacOS/Lolleris"
LOG_DIR="${LOLLERIS_LOG_DIR:-$HOME/Library/Logs/Lolleris}"
SUPPORT_DIR="${LOLLERIS_SUPPORT_DIR:-$HOME/Library/Application Support/Lolleris}"
IDENTITY="${LOLLERIS_SIGN_IDENTITY:-}"
if [ -z "$IDENTITY" ]; then
  IDENTITY="$(/usr/bin/security find-identity -v -p codesigning 2>/dev/null \
    | /usr/bin/awk -F '"' '/Lolleris Local Code Signing Trusted/ {print $2; exit}')"
fi
if [ -z "$IDENTITY" ]; then
  IDENTITY="$(/usr/bin/security find-identity -v -p codesigning 2>/dev/null \
    | /usr/bin/awk -F '"' '/Local Code Signing Trusted/ {print $2; exit}')"
fi
PY_PROCESS_PATTERN="$APP_PROJECT/bin_single_window.py"

mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$APP_PROJECT" "$LOG_DIR" "$SUPPORT_DIR"

pkill -f "$APP_EXEC" 2>/dev/null || true
pkill -f "bin_single_window.py" 2>/dev/null || true
sleep 0.5

rsync -aL --delete \
  --exclude '.git' \
  --exclude '.codex' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude 'user_settings.db' \
  --exclude '.venv' \
  "$ROOT_DIR/" "$APP_PROJECT/"

/usr/bin/clang -fobjc-arc -framework Cocoa -framework AVFoundation \
  "$ROOT_DIR/scripts/lolleris_launcher.m" \
  -o "$APP_EXEC"

cat > "$APP/Contents/Info.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key>
  <string>ru</string>
  <key>CFBundleExecutable</key>
  <string>Lolleris</string>
  <key>CFBundleIdentifier</key>
  <string>ai.lolleris.correction</string>
  <key>CFBundleName</key>
  <string>Lolleris</string>
  <key>CFBundleDisplayName</key>
  <string>Lolleris</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>0.3.0</string>
  <key>CFBundleVersion</key>
  <string>3</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>NSCameraUsageDescription</key>
  <string>Lolleris uses the camera locally to stabilize eye contact while reading.</string>
  <key>NSMicrophoneUsageDescription</key>
  <string>Lolleris does not record audio.</string>
  <key>NSHighResolutionCapable</key>
  <true/>
</dict>
</plist>
PLIST

if [ -n "$IDENTITY" ] && /usr/bin/security find-identity -v -p codesigning | grep -Fq "$IDENTITY"; then
  /usr/bin/codesign --force --deep --sign "$IDENTITY" "$APP"
else
  /usr/bin/codesign --force --deep --sign - "$APP"
fi

: > "$LOG_DIR/Lolleris.log"

open_app() {
  /usr/bin/open -n "$APP"
}

case "$MODE" in
  --build-only|build-only)
    ;;
  run)
    open_app
    ;;
  --debug|debug)
    /usr/bin/lldb -- "$APP_EXEC"
    ;;
  --logs|logs)
    open_app
    tail -f "$LOG_DIR/Lolleris.log"
    ;;
  --telemetry|telemetry)
    open_app
    /usr/bin/log stream --info --style compact --predicate 'process == "Lolleris" OR process == "Python"'
    ;;
  --verify|verify)
    open_app
    for _ in $(seq 1 24); do
      if pgrep -f "$PY_PROCESS_PATTERN" >/dev/null; then
        exit 0
      fi
      sleep 0.5
    done
    echo "Lolleris launcher started, but Python engine did not become ready." >&2
    echo "Recent log:" >&2
    tail -n 80 "$LOG_DIR/Lolleris.log" >&2 || true
    exit 1
    ;;
  *)
    echo "usage: $0 [run|--build-only|--debug|--logs|--telemetry|--verify]" >&2
    exit 2
    ;;
esac
