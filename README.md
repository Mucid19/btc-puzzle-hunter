# 🛸 SiriuS — Bitcoin Puzzle Hunter (`v235` · Case File `#X-3333M`)

> **"The Truth Is Out There — buried somewhere between `2^70` and `2^160` on secp256k1 since January 15, 2015 (Block 339,175)."**

Zero-dependency **Bitcoin Puzzle Transaction** cryptanalysis & search suite powered by a **Native 64-Bit OpenCL Polaris GPU Bridge**, **WebGPU WGSL Compute Shaders**, **Custom `v128` SIMD WebAssembly (`NOVA-V2`)**, **Pollard's Kangaroo / Dual-Bank Mega-BSGS / GLV-6x Rho**, and a **0%-Collision Bayesian Space Tracker**.

> Runs **100% offline / loopback-only** on Windows, Linux, macOS, or mobile PWA. No CUDA SDK, npm toolchain, or pip packages required.

---

> [!NOTE]
> **Mulder & Scully Scientific Honesty Notice**  
> *Mulder's hunch:* What if the 2015 creator left a subtle structural footprint? That is why SiriuS includes Las Vegas algebraic subspace sweeps (`SPARSE_NAF`, Farey fractions, constants, `≤509` smooth lifts) alongside zero-collision space-filling bijections.  
> *Scully's proof:* Standard address search is a **Hash160 preimage problem (`O(N)`)** — there is no sub-linear shortcut, and statistical bit biases (like `MSB-9`, `z = -3.255`) do **not** survive Bonferroni correction (`|z| = 3.568`). For `#71` ($2^{70}$) or `#140` Kangaroo ($\approx 2^{69.5}$ steps), no single desktop rig can finish solo; SiriuS maximizes real silicon efficiency and supports external `.dpbin` Distinguished-Point pool merging. See [KONTROL_LISTESI.md](./KONTROL_LISTESI.md) for the full X-Files verification dossier and SHA-256 manifest.

---

## Key Capabilities (`v235`)

### 1. Native 64-Bit OpenCL Polaris Bridge (`sirius_opencl_bridge.py`)
- **Zero-Dependency `ctypes` + `OpenCL.dll` Engine:** Instant loopback HTTP server (`127.0.0.1:8000`) with background OpenCL compilation, strict `Host`/`Origin`/`Sec-Fetch-Site` validation, static extension allowlist, and `64 MB` POST cap.
- **Polaris 4-Stage Zero-Spill Streaming (`v233–v235`):** Hand-tuned for AMD GCN 4.0 (RX 580, 36 CU, Wave64) with peeled symmetric 36-MUL squaring (`0B` register spill, `POLARIS_HALF_MAX = 192` → 385 keys/thread) and **CU-Resonant Anti-Aliasing Geometry** aligning every pipeline stage to exact CU wave multiples.
- **Dual-Bank 536M GPU Mega-BSGS (`v228, v234–v235`):** 100% GPU split-buffer baby table up to **`M = 536M`** (`4,608 MB` Dual-Bank GDDR5, `S = 1.074B` keys/giant-step, false-positive rate `2.6e-15`) + **4-Stage Las Vegas Structural Subspace Sweep** (`SPARSE_NAF`, mathematical constants & Farey fractions, primes `≤509` smooth-factor lifts, Monte Carlo).
- **`POLARIS-SOTA-160` Kangaroo & Shared SOTA Multi-Rho (`v229–v235`):** `J256` Golden-Sidon equivalence classes (`±J`, `P ~ -P`, 160-bit signed `Δd`, `K ≈ 1.47`), dual-constraint optimal `dp_bits`, **Neumann Reflecting PDE Wall** (`d/dx ρ_T(W/2) = 0`), 64-bin adaptive hyperuniform clone respawn, and CU-resonant 3-stage geometry (`MAX = 9,216 × 64 = 589,824` walkers).
- **Stratified QMC-Chain & Koopman EV-Weighted Virtual Lanes (`v234`):** `PUZZLE_CHAIN_QMC` / `STRATIFIED_QMC_SINGLE` (up to 55,296 stratified regions, 0.00% block bleed, Golden-Ratio Weyl macro-windows) dynamically weighting multi-puzzle lanes by `reward / 2^Δbits`.
- **Unified CPU + GPU Coordination & Persistent DP Cache:** 0%-collision slice sharing (`/api/ocl/claim_cpu_slice`), live trap injection (`/api/ocl/inject_traps`), persistent disk `dp_cache/*.dpbin` checkpoints, and external DP pool export/import (`/api/ocl/dp_export`, `/api/ocl/dp_import`).
- **GPU Hex-Mask Scanner (`MASK_SCAN_GPU`):** High-speed fixed-pattern / wildcard hex mask scanning (`4a???????????????3`).

### 2. High-Throughput WebGPU Engine (`webgpu_engine.js`)
- **Symmetric `P ± iG` Batching (`HALF_STEPS = 32`):** 65 keys/thread with **64-thread 2-level checkpoint cooperative shared-SRAM Montgomery Batch Inversion** (single `fe_inv` per 4,160 keys) and lazy pipeline compilation.
- **6 Real-Parser-Verified WGSL Compute Kernels:** `WGSL_KERNEL`, `WGSL_KERNEL_FAST`, `WGSL_KERNEL_UNCOMPRESSED`, `WGSL_ANCHOR_INIT`, `WGSL_KANGAROO_KERNEL`, and `WGSL_BSGS_KERNEL` — all **6/6** verified via real WGSL AST parsing (`wgsl_reflect`).
- **GLV-6x Endomorphism (`±k, ±λk, ±λ²k`), RIPEMD-160 Early-Abort & Live GPU Auto-Tuner.**

### 3. `NOVA-V2` Custom WebAssembly `v128` SIMD Engine (`nova_wasm_engine.js`)
- **4-Anchor SoA `10×26` Comba Arithmetic:** Zero `i64x2.mul`, zero-wasted-lane `(B + 1)` Montgomery batch inversion, zero-move register-rotated SHA-256, and 7-round pruned RIPEMD-160.
- **Bijective Feistel 4-Anchor, Linear SIMD & `KANGAROO_NOVA_SIMD`:** Precomputed `2^i · G` Jacobian `scalarMul` (`< 1 ms` setup even on 160-bit ranges) and 3-herd D2 symmetric SIMD Kangaroo.

### 4. Zero-Collision Bayesian & Space-Filling Engine (`feistel_bayesian_engine.js`)
- **Mathematically Verified Bijections (0% Collision — 20/20 across `b = 8, 10, 12, 14` + 48/48 OpenCL):**
  - **Steinhaus Golden-Ratio Prime Stride (`PRIME_WEYL`)**, **2-Adic Hilbert Curve (`HILBERT_2ADIC`)**, **Hybrid 2-Adic + 4-Round Feistel (`HYBRID_2ADIC_FEISTEL`)**, **Pure Feistel**, and **Van der Corput (`VDC2`)**.
- **Interactive Space Heatmap:** Live block coverage map with **54 solved puzzle position overlays (`#30–#70`, `#75–#135`)**, Anti-Herding edge deferral, external pool range exclusion, and multi-tab `localStorage` merge protection.

### 5. Offline Anti-Bot Safe Sweep (`safe_sweep.html`)
- **Zero-Dependency Standalone Air-Gap HTML:** Double-click `safe_sweep.html` directly in your browser (no server needed).
- **Streamlined 3-Step Flow:** Paste discovered private key (Hex/WIF) → enter your destination Bitcoin address (`bc1q...`, `bc1p...`, `1...`, `3...`) → sign locally with **RFC 6979 deterministic ECDSA + BIP-62/146 Low-S + strict BIP-66 DER** (with mandatory manual `ONAYLA` guard if fee > 10%) and submit directly to **MARA Slipstream** private mempool (use manual UTXO JSON paste for true air-gap OpSec).

---

## Quick Start

1. **Windows — Native OpenCL GPU + WebGPU/WASM (Recommended):**
   Double-click **`BASLAT.bat`**. It launches the zero-dependency local OpenCL GPU bridge (`python -B sirius_opencl_bridge.py 8000`) on `127.0.0.1:8000` and opens `http://localhost:8000/` in your browser.
2. **Pure Browser / Any OS (WebGPU + WASM SIMD only):**
   ```bash
   python -m http.server 8000
   ```
   Open `http://localhost:8000/index.html` in Chrome/Edge/Firefox.
3. **Recommended Solo `#71` / Multi-Puzzle Setup:**
   - **Standard (`#71`):** `1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU` (`0x400000000000000000`–`0x7fffffffffffffffff`) with `STRATIFIED_QMC_SINGLE`, `PUZZLE_CHAIN_QMC`, or `STEINHAUS_PRIME_HILBERT`.
   - **Exposed PubKey (`#140–#160`):** `KANGAROO_SOTA_PLUS`, `RHO_SOTA_SHARED`, or `BSGS_BLOOM` (Dual-Bank Mega-BSGS) — use `/api/ocl/dp_export` & `/api/ocl/dp_import` to merge `.dpbin` Distinguished-Point pools.

---

## Security Notice (Mempool Front-Running)
If you ever discover a private key for an active Bitcoin Puzzle, **never broadcast a standard transaction to the public mempool** — automated RBF bots monitor public mempools and sweep puzzle outputs within seconds. Open the included standalone **`safe_sweep.html`** offline to sign locally and submit directly to a **private mining pool** (such as MARA Slipstream).

---

## Files Overview

| File | Purpose |
| :--- | :--- |
| `sirius_opencl_bridge.py` | Zero-dependency Native 64-Bit OpenCL Polaris engine (`v235`) + hardened `127.0.0.1` HTTP bridge |
| `index.html` | Main responsive UI (Desktop & Mobile PWA, `BTC puzzle v235`) + multi-core CPU Worker pool |
| `nova_wasm_engine.js` | Custom WASM `v128` SIMD Pubkey-Free engine (4-Anchor Comba, SHA-256/RIPEMD-160, Kangaroo SIMD) |
| `webgpu_engine.js` | 6 real-parser-verified WGSL compute shaders (`P±iG`, Uncompressed, Kangaroo, BSGS) |
| `feistel_bayesian_engine.js` | 0%-collision distributors (`PRIME_WEYL`, `HILBERT_2ADIC`, `FEISTEL`, `VDC2`), heatmap & DP planner |
| `kangaroo_engine.js` | Pollard's Kangaroo `O(√N)` browser/worker solver engine |
| `alt_engines.js` | Browser BSGS + Bloom (cached Baby-Table), Multi-Target Rho, and GLV-6x engines |
| `safe_sweep.html` | Standalone offline Anti-Bot Safe Sweep tool (RFC 6979 / BIP-66 DER → MARA Slipstream) |
| `all_160_puzzles.json` | All 160 Bitcoin Puzzle addresses, bit ranges, and status (`83 SOLVED` / `77 UNSOLVED`) |
| `solved_puzzles_data.json` | Verified private keys & normalized positions for 54 solved puzzles (`#30–#70`, `#75–#135`) |
| `sw.js` / `manifest.json` | Offline PWA Service Worker (`btc-puzzle-v235`, `no-store` network-first, `/api/` bypassed) |
| `BASLAT.bat` | One-click Windows launcher (`python -B sirius_opencl_bridge.py 8000`) |
| `KONTROL_LISTESI.md` | **X-Files Verification Dossier (`#X-3333M`)** — live test matrix, limits & SHA-256 manifest |
| `CHANGELOG.md` | Complete release history through `v235` |

---

## ☕ Support

If this project helps your research or workflow, you can buy me a coffee with Bitcoin:

```text
bc1qxf5cfrxasshlkt79x0q805l9t3feer868en68nhlxmwetlr6sv4qdfda5s
```

## License

See [LICENSE](LICENSE).

---

*Case File `#X-3333M` remains open. **I Want to Believe.***
