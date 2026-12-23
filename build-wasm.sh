#!/usr/bin/env bash
# Build the WASM core and embed it (base64) into a single-file browser app.
set -euo pipefail
cd "$(dirname "$0")"
export PATH="$HOME/.cargo/bin:$PATH"
cargo rustc --release --lib --crate-type cdylib --target wasm32-unknown-unknown
mkdir -p web
cp target/wasm32-unknown-unknown/release/mri.wasm web/mri.wasm
python3 - <<'PY'
import base64, pathlib
wasm = pathlib.Path("web/mri.wasm").read_bytes()
html = pathlib.Path("src/ui.html").read_text()
assert "__WASM_B64__" in html
out = html.replace("__WASM_B64__", base64.b64encode(wasm).decode())
pathlib.Path("web/index.html").write_text(out)
pathlib.Path("index.html").write_text(out)  # the copy GitHub Pages / a double-click opens
print(f"web/index.html written ({len(out)//1024} KB, wasm {len(wasm)//1024} KB)")
PY
