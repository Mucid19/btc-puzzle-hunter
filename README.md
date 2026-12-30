# 🛸 SiriuS — Bitcoin Puzzle Hunter (`v254` · Case File `#X-3333M`)

> **"The Truth Is Out There — buried somewhere between `2^70` and `2^160` on secp256k1 since January 15, 2015 (Block 339,175)."**

Zero-dependency **Bitcoin Puzzle Transaction** cryptanalysis & search suite powered by a **Native 64-Bit OpenCL Polaris GPU Bridge**, **WebGPU WGSL Compute Shaders**, **Custom `v128` SIMD WebAssembly (`NOVA-V2`)**, **Pollard's Kangaroo / Dual-Bank Mega-BSGS / GLV-6x Rho**, and a **0%-Collision Bayesian Space Tracker**.

> Search engines run locally in the browser or on a loopback-only (`127.0.0.1`) OpenCL bridge — Windows, Linux, macOS, or mobile PWA. No CUDA SDK, npm toolchain, or pip packages required. Optional network features: balance lookups (`index.html`: blockchain.info, blockstream.info, mempool.space) and UTXO lookup + broadcast in `safe_sweep.html` (private keys never leave the device; only public addresses and the signed `rawHex` are sent).

---

> [!NOTE]
> **Mulder & Scully Scientific Honesty Notice**  
> *Mulder's hunch:* What if the 2015 creator left a subtle structural footprint? That is why SiriuS includes Las Vegas algebraic subspace sweeps (`SPARSE_NAF`, Farey fractions, constants, `≤509` smooth lifts) alongside zero-collision space-filling bijections.  
> *Scully's proof:* Standard address search is a **Hash160 preimage problem (`O(N)`)** — there is no sub-linear shortcut, and statistical bit biases (like `MSB-9`, `z = -3.255`) do **not** survive Bonferroni correction (`|z| = 3.568`). For `#71` ($2^{70}$) or `#140` Kangaroo ($\approx 2^{69.5}$ steps), no single desktop rig can finish solo; SiriuS maximizes real silicon efficiency and supports external `.dpbin` Distinguished-Point pool merging. See [KONTROL_LISTESI.md](./KONTROL_LISTESI.md) for the full X-Files verification dossier and SHA-256 manifest.

---

## Key Capabilities (`v254`)

### 1. Native 64-Bit OpenCL Polaris Bridge (`sirius_opencl_bridge.py`)
- **Zero-Dependency `ctypes` + `OpenCL.dll` Engine:** Instant loopback HTTP server (`127.0.0.1:8000`) with background OpenCL compilation, strict `Host`/`Origin`/`Sec-Fetch-Site` validation, static extension allowlist, and `64 MB` POST cap.
- **Polaris-5S 14-Bit `mad24`, Zero-Call `40-VGPR` S4 & `24 w/CU` Wave-Resonance (`v233–v238, v252`):** Hand-tuned for AMD GCN 4.0 (RX 580, 36 CU, Wave64) with **1-cycle 14-bit `mad24` field multiplication/squaring (`fe_mul_m14s` `+28.4%`, `190`-`mad24` `fe_sqr_m14s`, overflow-safe `fe_reduce_512_m24_safe`)**, zero-extra-VRAM **5-stage EC split** (`polaris_s1_prefix` → `s2_inv` → `s3a_invdx` → `s3b_ec`/`s3b_xonly` → `s3c_adv`, **`+7.03%` faster EC**, `gVGPR = 84`, `Occ = 3 w/SIMD`), **Exact Truncated Parity Multiplication (`fe_mul_addsub_parity_u64` + Sentinel-4)**, **Zero-Call `40-VGPR` `Polaris-S4`** (`polaris_s4_single`/`chain`/`bloom_lean`: **`97.4 → 18.6 KB` (`-81%`), `92 → 40 VGPR`, `2 → 6 w/SIMD` (`3×`)**, rare Sentinel-4 & Round-76 `out2` candidates offloaded via 22.5 KB `candOut` to C-speed CPU `hashlib`, **9/9 kernels `LDS = 0 B`, `PrivSpill = 0 B`**), and **`24 w/CU` (`55,296` threads, `LCM(12, 24)`) exact wave-resonance** (`-25%` VRAM `3.54 → 2.66 GB`, `0.01 ms` S4 jitter, zero tail waves) delivering **`490.4 Mkey/s` hardware / `484.8 avg` (`488.9 peak`) live wall** on Puzzle `#71` (`+3.58%` A/B/B/A over `v251`'s `473.4 Mkey/s`), **`488.3 Mkey/s`** (`+3.68%`) on `#71–#74` `PUZZLE_CHAIN_QMC`, and **`483.1 Mkey/s`** (`+3.64%`) on `Bloom-Lean`.
- **Dual-Bank 536M GPU Mega-BSGS + 4D / 7D / 19D / 26D Twin-Code (`v228, v234–v235, v240, v242, v253–v254`):** 100% GPU split-buffer baby table up to **`M = 536M`** (`4,608 MB` Dual-Bank GDDR5, `S = 1.074B` keys/giant-step, false-positive rate `2.6e-15`) + **4D Tensor-CRT (`TENSOR_4D`: `5×5×5×3` `H = 187`, `887.9 Pkey/s` live)** + **7D Fano-Star (`FANO_7D`: `25×15 = 375` `H = 187`, `97.4%` fill)** + **19D Lee-Lattice (`LEE_19D`: `9×39 = 351` `H = 175`)** + **26D Twin-Code (`TWIN_26D`: `7×53 = 371` `H = 185`, `96.4%` fill, CRT-133 macro-blocks)** + **4-Stage Las Vegas Structural Subspace Sweep**.
- **`POLARIS-SOTA-160`, `KANGAROO_SIDON_B2`, `Polaris-8W`, `v245` 4-Cycle Escape & Lattice-Free Sidon Jumps (`v229–v245, v253–v254`):** Exact **Zero-4-Cycle SplitMix64 $B_2$ Sidon Jump Set** (`0` sum/diff 4-cycles at `#140` scale `2^94`) + **Zero-VRAM / Zero-Spill Local 2+4-Cycle Escape (`prev1`/`prev2`/`hist` bit-packed in `kangHerd[kid]`)** & **Lattice-Free 128-bit Sidon Micro-Jitter** across `EXP15`/`LEVY_PARETO`/`SOTA_UNIFORM`/`RHO_SOTA_SHARED` (**`100.0%` DP-rate retention over 40,000 steps/kang on RX 580, `100%` `_sidon115` `.dpbin` compatible**) + **Pure `50T/50W1`** anti-mirror herd (`c_diff = 2.2`) + **`Polaris-8W` 4–8 Wave/SIMD & 2×CU Montgomery Amortization (`v237`)** unlocking **`4,718,592` walkers (`434–437 Mstep/s` live on RX 580)** + **4D (`16T+8W`), 7D (`14T+7W`), 19D (`19T+8W`), & 26D Twin-Code (`TWIN_26D`, `19T+7W` / `19T+7W1+7W2`, $\gcd(19,7)=1$ coprime cross-lock)** low-discrepancy herd placement & clone respawn.
- **Multidimensional Lattice Suite — 4D (`v239–v241`), 7D (`v253`), 19D (`v242`), & 26D Twin-Code (`v254`):** All multidimensional engines coexist untouched alongside 1D search at full zero-spill Polaris-5S throughput (`~471–489 Mkey/s` live RX 580 parity, `0` kernel changes):
  - **`HYPERCUBE_4D_TENSOR` / `TENSOR_4D`:** 3-tier 4D hyper-tile (`9×7×5×3 = 945`, `H = 472`) + `16×16×16×18` 4D hyper-grid + CRT × Roberts-$R_4$ torus (`0%` overlap, `100.000%` tail completeness) + Standard/BSGS/Kangaroo/CPU/WebGPU strategy.
  - **`FANO_7D_STAR` (`7B Fano-Yıldız`) & `FANO_7D_TENSOR` (`7B Fano-Tensör`) + `FANO_7D` Seed (`v253`):** Direct-sum 7D Fano Cross-Polytope Star ($\mathbb{Z} = \Lambda_{15} \oplus \mathcal{S}_{7,1}$, **`67 × 15 = 1,005` keys/thread, `H = 502 ≤ 512`, `98.1%` K-cache fill**, exact `10` bits/axis on `#71`) available as both **Option A (`FANO_7D_STAR`)** and **Option C (`FANO_7D_TENSOR` — fused with exact `4×4×4×4×6×6×6 = 55,296` RX 580 `24 w/CU` 7D thread hyper-grid + invertible Fano $\mathrm{PG}(2,2)$ cyclic `{1,3}` shear (`det = 1`) × per-axis coprime Roberts-$R_7$ macro-torus + `100.000%` complete $\Lambda_{15}$ tail sweep)**; plus `FANO_7D` (`ratio = -12.0`) across all engines.
  - **`LEE_19D_LATTICE` / `LEE_19D`:** Direct-sum 19D Lee Cross-Polytope Lattice ($\mathbb{Z} = \Lambda_{39} \oplus \mathcal{S}_{19,1}$, **`25 × 39 = 975`**, `H = 487 ≤ 512`) with **0% overlap** + `LEE_19D` (`ratio = -11.0`) across Standard/BSGS/Kangaroo/WebGPU/CPU WASM.
  - **`TWIN_26D_CODE` (`26B İkizkod`) + `TWIN_26D` Seed (`v254`):** Fuses `7` macro + `19` fine/meso scales into a 26-dimensional prime-modulus cross-polytope ($\mathbb{Z} = \Lambda_{53} \oplus \mathcal{S}_{26,1}$, $B_k \equiv k \pmod{53}$): **`19 × 53 = 1,007` keys/thread (`H = 503 ≤ 512`, `98.24%` K-cache record — highest of all dimensions!)** in Standard (`488.8 Mkey/s` live RX 580) and **`7 × 53 = 371` (`H = 185`, `96.4%`)** in Mega-BSGS, paired with an exact 0%-overlap **Dual-Modulus `(7, 19)` CRT (`Z/133Z ≅ Z/7Z × Z/19Z`) + 4-Round Feistel** macro-block bijection and **`19T + 7W` ($\gcd(19,7)=1$)** Kangaroo/Universal Tame-DP stratification.
- **Universal Tame-DP Pool, Fused Ping-Pong SOTA-160 & AM-GM Bang-Singular Control (`v249–v251` — `🌐 Evrensel Tame-DP`, `UNIVERSAL_TAME_POOL`, EUROCRYPT 2018 $S \cdot T^2 = W$):** Target-, slider-, and intensity-independent **Universal Tame Distinguished-Point Pool** (`utame_b{B}_sidon115_dp{dp}.dpbin`, canonical 256-jump zero-4-cycle Sidon-$B_2$ table, bidirectional WDDM TDR-guarded `POLARIS-SOTA-160` & `UTAME_RHO`) powered by **Fused 2-Stage In-Place Ping-Pong SOTA-160** OpenCL kernels (`polaris_kang2s_pp_desc_sota160` + `pp_asc_sota160`, **`LDS = 0 B`, `PrivSpill = 0 B`, `0 B` extra VRAM, `-33%` kernel launches**, up to **`409.4 Mstep/s` ULTRA / `444.2 Mstep/s` MAX** live on RX 580) + **`64/batch` clone/wall respawn** + **out-of-bounds (`|d| >= H_B`) Tame filter** (`OOB = 0`) + **Pontryagin / AM-GM Optimal Bang-Singular Herd Control (`v251`)**: keeps cold starts at exact `50T/50W` global optimum while automatically focusing `100%` of GPU throughput (`0T/100W` or `100T/0W`) whenever preloaded Tame/Wild pools are imbalanced (`-26.4%` fewer steps on warm 50-bit pools vs fixed `50T/50W`), then seamlessly transitions in GPU VRAM (`~10 ms`, zero lost DPs) into the balanced `50T/50W` singular arc across single-target (`START_0`/`TENSOR_4D`/`LEE_19D`) and multi-target `UTAME_RHO`. Supports offline `TAME` precomputation (no `pubHex` needed), `100% WILD` (`W/16` band, `96.9%` inside `[-H_B, +H_B]`) online lookup across arbitrary targets and cropped sliders (`≥6.25%` auto-snaps to puzzle bit-width), `DUAL` grow-while-hunting mode, shared single↔multi-target `UTAME_RHO`, and automatic read-only inheritance of existing `#140` `SIDON_B2` Tame DPs (`utame_*.dpbin` is **never deleted on solve**).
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

### 5. Anti-Bot Safe Sweep (`safe_sweep.html`)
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
   - **Standard (`#71`):** `1PWo3JeB9jrGwfHDNpdGK54CRas7fsVzXU` (`0x400000000000000000`–`0x7fffffffffffffffff`) with `TWIN_26D_CODE`, `FANO_7D_TENSOR`, `FANO_7D_STAR`, `LEE_19D_LATTICE`, `HYPERCUBE_4D_TENSOR`, `STRATIFIED_QMC_SINGLE`, `PUZZLE_CHAIN_QMC`, or `STEINHAUS_PRIME_HILBERT`.
   - **Exposed PubKey (`#140–#160`):** `UNIVERSAL_TAME_POOL` (`🌐 Evrensel Tame-DP` — EUROCRYPT 2018 $S \cdot T^2 = W$ reusable cross-target/cross-slider Tame-DP pool with `TAME` offline build, `100% WILD`, `DUAL` + AM-GM Bang-Singular auto-balance & `UTAME_RHO`), `KANGAROO_SIDON_B2` (0-4-cycle $B_2$ Sidon + `50T/50W1`), `KANGAROO_SOTA_PLUS`, `RHO_SOTA_SHARED`, or `BSGS_BLOOM` (Dual-Bank Mega-BSGS) — use `/api/ocl/dp_export` & `/api/ocl/dp_import` to merge `.dpbin` / `utame_*.dpbin` Distinguished-Point pools.

---

## Security Notice (Mempool Front-Running)
If you ever discover a private key for an active Bitcoin Puzzle, **never broadcast a standard transaction to the public mempool** — automated RBF bots monitor public mempools and sweep puzzle outputs within seconds. Open the included standalone **`safe_sweep.html`** offline to sign locally and submit directly to a **private mining pool** (such as MARA Slipstream).

---

## Files Overview

| File | Purpose |
| :--- | :--- |
| `sirius_opencl_bridge.py` | Zero-dependency Native 64-Bit OpenCL Polaris engine (`v254`, **26D Twin-Code (`7+19`, `19×53 = 1,007`, `H=503`, `98.24%` K-cache, CRT-133, `19T+7W`)** + **7D Fano-Star + 7D Fano-Tensor (`4^4×6^3` + $\mathrm{PG}(2,2)$ shear) + 7D Fano seed** + **Polaris-5S 14-bit `mad24` + Zero-Call `40-VGPR` S4 + `24 w/CU` Wave-Resonance `490.4 Mkey/s`** + **AM-GM Bang-Singular Herd Control** + **Fused 2-Stage Ping-Pong SOTA-160** + EUROCRYPT 2018 **Universal Tame-DP Pool** `UTAME_POOL`/`UTAME_RHO` + bidirectional WDDM TDR shield, `±J` 2+4-cycle escape + lattice-free Sidon jumps + `HTTP/1.1` Keep-Alive, `19D Lee-Lattice` + `4D Tensor-CRT`, `Polaris-8W` + `SIDON_B2`) + hardened `127.0.0.1` HTTP bridge |
| `index.html` | Main responsive UI (Desktop & Mobile PWA, `BTC puzzle v254`, `4B` / `7B` / `19B` / `26B İkizkod` suite, `🌐 Evrensel Tame-DP` live AM-GM phase / pool badge & implicit-point telemetry + `_pollInFlight` guard) + multi-core CPU Worker pool |
| `nova_wasm_engine.js` | Custom WASM `v128` SIMD Pubkey-Free engine (4-Anchor Comba, SHA-256/RIPEMD-160, Kangaroo SIMD) |
| `webgpu_engine.js` | 6 real-parser-verified WGSL compute shaders (`P±iG`, Uncompressed, Kangaroo `±J` 2+4/6-cycle escape, BSGS) |
| `feistel_bayesian_engine.js` | 0%-collision distributors (`PRIME_WEYL`, `HILBERT_2ADIC`, `FEISTEL`, `VDC2`), heatmap & DP planner |
| `kangaroo_engine.js` | Pollard's Kangaroo `O(√N)` browser/worker solver engine |
| `alt_engines.js` | Browser BSGS + Bloom (cached Baby-Table), Multi-Target Rho, and GLV-6x engines |
| `safe_sweep.html` | Standalone Anti-Bot Safe Sweep tool (local RFC 6979 / BIP-66 DER signing → MARA Slipstream broadcast; needs network for UTXO lookup and broadcast) |
| `all_160_puzzles.json` | All 160 Bitcoin Puzzle addresses, bit ranges, and status (`83 SOLVED` / `77 UNSOLVED`) |
| `solved_puzzles_data.json` | Verified private keys & normalized positions for 54 solved puzzles (`#30–#70`, `#75–#135`) |
| `sw.js` / `manifest.json` | Offline PWA Service Worker (`btc-puzzle-v254`, `no-store` network-first, `/api/` bypassed) |
| `BASLAT.bat` | One-click Windows launcher (`python -B sirius_opencl_bridge.py 8000`) |
| `KONTROL_LISTESI.md` | **X-Files Verification Dossier (`#X-3333M`)** — live test matrix, limits & SHA-256 manifest |
| `CHANGELOG.md` | Complete release history through `v254` |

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
