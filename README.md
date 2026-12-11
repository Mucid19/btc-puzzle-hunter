# SiriuS — Bitcoin Puzzle Hunter (WebGPU + WASM + Multi-Core)

Zero-dependency, browser-native **Bitcoin Puzzle Transaction** scanner powered by **WebGPU**, **WebAssembly / Multi-Thread CPU Workers**, **Montgomery Batch Inversion**, **Pollard's Kangaroo / BSGS / GLV-6x**, and a **0%-Collision Bayesian Space Tracker**.

> Runs 100% offline in any modern Chromium/Edge/Firefox browser (Desktop & Mobile PWA). No compiler, CUDA SDK, or native build required.

---

## Key Features

### 1. High-Throughput WebGPU Engine (`webgpu_engine.js`)
- **Symmetric `P ± iG` Batching:** 129 keys per thread (`HALF_STEPS = 64`) with **2-level shared-SRAM Montgomery Batch Inversion** (zero register spill, single modular inversion per 129 keys).
- **Unrolled WGSL `SHA-256` & `RIPEMD-160`:** Compile-time constant folding for SHA-256 rounds 16–22 (`w9..w14 = 0`, `w15 = 264`) and specialized 2-multiply `mul32_977` secp256k1 field reduction.
- **Bloom Overlap Auto-Prune & RIPEMD-160 Early-Abort:** Automatically skips 2 MB VRAM Bloom lookups when scanning a disjoint single target (e.g. Puzzle `#71`), activating single-target RIPEMD-160 Early-Abort on >99.999999% of keys.
- **GLV-6x Endomorphism (`±k, ±λk, ±λ²k`):** Automatically engages for custom multi-address / wide-space scans.
- **Live GPU Auto-Tuner:** Built-in 4-level benchmark (`LOW / MEDIUM / HIGH / ULTRA`) to measure and lock the fastest stable thread intensity on your GPU.

### 2. Zero-Collision Bayesian & Space-Filling Engine (`feistel_bayesian_engine.js`)
- **Mathematically Verified Bijections (0% Collision across `b = 8, 10, 12, 14`):**
  - **Steinhaus Golden-Ratio Prime Stride (`PRIME_WEYL`):** Minimizes maximum unscanned gap via the Three-Distance Theorem.
  - **2-Adic Hilbert Space-Filling Curve (`HILBERT_2ADIC`):** 2D fractal homogeneous coverage.
  - **2-Adic + 4-Round Balanced Feistel (`HYBRID_2ADIC_FEISTEL`)**, **Pure Feistel**, and **Van der Corput (`VDC2`)**.
- **Interactive Space Heatmap:** Live block coverage map with **54 solved puzzle position overlays (`#30–#70`, `#75–#135`)**, Anti-Herding edge deferral, one-click external pool range exclusion, and multi-tab `localStorage` merge protection.
- **Window-Preserving Auto-Slider (`🧩`):** Jumps cleanly across blocks while preserving your chosen slider window width.

### 3. Curated High-Speed Standard Algorithms (`index.html`)
Only fast, mathematically sound, 511-key Montgomery / zero-collision engines are included (all slow/repetitive/pseudoscientific modes removed):
- **Steinhaus Golden-Prime + 2-Adic Hilbert (`STEINHAUS_PRIME_HILBERT`)** — `2.0+ M/s` per thread, 0% repeat, minimum blind-spot gap.
- **Sequential Slice (`SEQUENTIAL`)** & **Block-Jump Sequential (`SEQ_BLOCK_JUMP`)**
- **Sequential Hash160 `P±iG` (`SEQ_HASH160_PM`)** & **GLV-6x Bidirectional (`GLV_6X_BIDIR`)**
- **Aligned Permutation (`ALIGNED_PERM`)**, **Plastic Ratio (`ROBERTS_R_SEQUENCE`)**, **Hull-Dobell Full-Period (`HULL_DOBELL_LCG`)**

### 4. Exposed Public-Key Solvers (`kangaroo_engine.js`, `alt_engines.js`)
- **Pollard's Kangaroo (`O(√N)`)** with Distinguished Points (DP), `(x, ±y)` symmetry, and `#140–#160` DP/RAM Planner.
- **Deterministic BSGS + 2-Layer Bloom** (with 0 ms shared Baby-Table cache across slider jumps) & **Multi-Target Pollard's Rho + GLV-6x**.

### 5. Offline Anti-Bot Safe Sweep (`safe_sweep.html`)
- **Zero-Dependency Single HTML File:** Double-click `safe_sweep.html` directly in your browser (works 100% offline / Air-Gap; no Python or `.bat` launcher required).
- **Streamlined 3-Step Flow:** Paste discovered private key (Hex/WIF) → enter your own Bitcoin address (`bc1q...` P2WPKH/P2WSH, `bc1p...` Taproot, `1...`, `3...`) → sign locally with **RFC 6979 deterministic ECDSA + BIP-62/146 Low-S + strict BIP-66 DER** and submit directly to **MARA Slipstream** private mempool (with PowerShell/`curl` & portal fallback).

---

## Quick Start

1. **Windows (Recommended):** Double-click `BASLAT.bat` to launch a local HTTP server and open `index.html` in your browser.
2. **Any OS (Local Server):**
   ```bash
   python -m http.server 8000
   ```
   Open `http://localhost:8000/index.html` in Chrome/Edge (with WebGPU enabled).
3. **Recommended Solo `#71` Setup:**
   - Target: **`#71`** (`1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU`, range `0x400000000000000000`–`0x7fffffffffffffffff`).
   - Algorithm: **`Steinhaus Altın Asal + 2-Adik Hilbert`** or **`Ardışık Dilim`**.
   - Open **`🗺️` Bayesian Map** → click **`🏆 #71 Optimal Strateji`** and run **`⚡ GPU Oto-Tuner`**.
   - Keep **Prefix/Suffix OFF** and **Slider Jump ≥ 30s** for maximum sustained Key/s.

---

## Security Notice (Mempool Front-Running)
If you ever discover a private key for an active Bitcoin Puzzle, **do not broadcast a standard transaction to the public mempool** — automated RBF bots monitor public mempools and attempt to sweep puzzle outputs within seconds. Open the included standalone **`safe_sweep.html`** (no server required) to sign the sweep offline on your device and submit it directly to a **private mining pool** (such as MARA Slipstream).

---

## Files Overview

| File | Purpose |
|---|---|
| `index.html` | Main responsive UI (Desktop & Mobile PWA) + multi-core CPU Worker pool |
| `webgpu_engine.js` | WGSL compute shaders (secp256k1 `P±iG`, SHA-256, RIPEMD-160, Kangaroo) |
| `feistel_bayesian_engine.js` | 0%-collision distributors (`PRIME_WEYL`, `HILBERT_2ADIC`, `FEISTEL`), heatmap & DP planner |
| `kangaroo_engine.js` | Pollard's Kangaroo `O(√N)` solver engine |
| `alt_engines.js` | BSGS + Bloom (cached Baby-Table), Multi-Target Rho, and GLV-6x engines |
| `safe_sweep.html` | Standalone offline Anti-Bot Safe Sweep tool (RFC 6979 / BIP-66 DER → MARA Slipstream) |
| `all_160_puzzles.json` | All 160 Bitcoin Puzzle addresses, bit ranges, and 2026 solved status (`#1–#70`, `#75–#135`) |
| `solved_puzzles_data.json` | Verified private keys & positions for 54 solved puzzles |
| `sw.js` / `manifest.json` | Offline PWA Service Worker (`btc-puzzle-v132`, `no-store` network-first) |
| `BASLAT.bat` | One-click Windows local server launcher |

---

## ☕ Support

If this project helps your research or workflow, you can buy me a coffee with Bitcoin (click copy icon):

```text
bc1qxf5cfrxasshlkt79x0q805l9t3feer868en68nhlxmwetlr6sv4qdfda5s
```

## License

See [LICENSE](LICENSE).
