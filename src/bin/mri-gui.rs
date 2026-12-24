//! Desktop GUI: serves the embedded interactive UI on 127.0.0.1 and answers
//! /api/sim with the native Rust core. Fully offline, zero crates.
//! Closing this console window stops the simulator.

use mri::{flatten, simulate, Input};
use std::io::{Read, Write};
use std::net::TcpListener;

const UI: &str = include_str!("../ui.html");

fn query_param(query: &str, key: &str) -> Option<f64> {
    for pair in query.split('&') {
        let mut it = pair.splitn(2, '=');
        if it.next() == Some(key) {
            return it.next().and_then(|v| v.parse().ok());
        }
    }
    None
}

fn handle(mut stream: std::net::TcpStream) {
    let mut buf = [0u8; 8192];
    let n = match stream.read(&mut buf) {
        Ok(n) => n,
        Err(_) => return,
    };
    let req = String::from_utf8_lossy(&buf[..n]);
    let path = req
        .lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .unwrap_or("/")
        .to_string();
    let (status, content_type, body) = if let Some(q) = path.strip_prefix("/api/sim?") {
        let g = |k: &str, d: f64| query_param(q, k).unwrap_or(d);
        let d = Input::default();
        let input = Input {
            seq: g("seq", d.seq as f64) as usize,
            tr_ms: g("tr", d.tr_ms),
            te_ms: g("te", d.te_ms),
            ti_ms: g("ti", d.ti_ms),
            flip_deg: g("flip", d.flip_deg),
            b0: g("b0", d.b0),
            bvalue: g("b", d.bvalue),
            matrix: g("matrix", d.matrix as f64) as usize,
            undersample: g("r", d.undersample),
            motion: g("motion", d.motion),
            noise_pct: g("noise", d.noise_pct),
            chem: g("chem", d.chem),
            metal: g("metal", d.metal),
            flow: g("flow", d.flow),
            gd: g("gd", d.gd),
            partial_fourier: g("pf", d.partial_fourier),
            fat_sat: g("fatsat", d.fat_sat),
            bandwidth: g("bw", d.bandwidth),
            phantom: g("phantom", d.phantom as f64) as usize,
            venc: g("venc", d.venc),
            nex: g("nex", d.nex),
            fov_mm: g("fov", d.fov_mm),
            shim: g("shim", d.shim),
            kkeep: g("kkeep", d.kkeep),
            acq: g("acq", d.acq),
            probe: g("probe", d.probe as f64) as usize,
            traj: g("traj", 0.0) as usize,
            recon: g("recon", 0.0) as usize,
            dti_angle: g("dti", 0.0),
            epi: g("epi", 0.0),
            dixon: g("dixon", 0.0),
            map_mode: g("map", 0.0) as usize,
            tracts: g("tracts", 0.0),
            slice_mode: g("slicemode", 0.0) as usize,
            slices: g("slices", 1.0),
            gap_pct: g("gap", 20.0),
            mrf: g("mrf", 0.0),
            mrs: g("mrs", 0.0),
            crossing: g("crossing", 0.0),
            perf: g("perf", 0.0) as usize,
            fmri: g("fmri", 0.0),
            qsm: g("qsm", 0.0),
            cardiac_phase: g("cardiac", -1.0),
            cest: g("cest", 0.0),
            c13: g("c13", 0.0),
            fus: g("fus", 0.0),
            mrf_model: g("mrfmodel", 1.0),
            cest_model: g("cestmodel", 1.0),
            etl: g("etl", d.etl),
            esp_ms: g("esp", d.esp_ms),
            refoc_deg: g("refoc", d.refoc_deg),
            plane: g("plane", if g("phantom", 0.0) == 1.0 { 1.0 } else { 0.0 }) as usize,
            slice_pos_mm: g("pos", d.slice_pos_mm),
            slice_mm: g("thk", d.slice_mm),
            slice_z: 0.0,
            in_volume: false,
        };
        // raw little-endian f64: exact values, and far smaller and faster
        // than printing ~250k numbers as JSON on every slider move
        let body = flatten(&simulate(&input)).iter().flat_map(|v| v.to_le_bytes()).collect();
        ("200 OK", "application/octet-stream", body)
    } else if path == "/" || path.starts_with("/index") || path.starts_with("/?") {
        ("200 OK", "text/html; charset=utf-8", UI.as_bytes().to_vec())
    } else {
        ("404 Not Found", "text/plain", b"not found".to_vec())
    };
    let head = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        status, content_type, body.len(),
    );
    let _ = stream.write_all(head.as_bytes());
    let _ = stream.write_all(&body);
}

fn main() {
    // Port 8471; fall back to any free port if taken.
    let listener = TcpListener::bind("127.0.0.1:8471")
        .or_else(|_| TcpListener::bind("127.0.0.1:0"))
        .expect("bind local port");
    let addr = listener.local_addr().unwrap();
    let url = format!("http://{}/", addr);
    println!("MRI simulator running at {}", url);
    println!("Close this window to stop it.");
    #[cfg(target_os = "windows")]
    {
        let _ = std::process::Command::new("cmd")
            .args(["/C", "start", "", &url])
            .spawn();
    }
    #[cfg(target_os = "linux")]
    {
        let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
    }
    for s in listener.incoming().flatten() {
        std::thread::spawn(move || handle(s));
    }
}
