@echo off
rem Build the Windows executables from source (needs Rust: https://rustup.rs)
cargo build --release --bin mri --bin mri-gui
echo Built target\release\mri.exe and target\release\mri-gui.exe
