/**
 * alt_engines.js — SiriuS Kangaroo Dışı Alternatif Secp256k1 Motorları
 *
 * 1. SiriusBSGSEngine:
 *    %100 Deterministik Baby-Step Giant-Step (BSGS) + 2-Katmanlı Bloom + Negasyon (±P)
 *    - Her Baby-Step girişi x koordinatı üzerinden hem +j hem -j değerini kapsar (2x aralık).
 *    - 64-Way Montgomery Toplu Ters Alma ile Giant-Step süpürme (sıfır verimsiz döngü, sıfır DP kaybı).
 *    - Çoklu worker desteği: her iş parçacığı kendi örtüşmesiz Giant-Step alt dilimini tarar.
 *
 * 2. SiriusMultiTargetRhoEngine:
 *    Çoklu-Hedef (Multi-Target) Paralel Pollard's Rho + GLV-6x Quotient Graph + Fruitless 2-Cycle Escape
 *    - Birden fazla PubKey hedefini (ör. #135, #140, #145...) tek yürüyüş havuzunda eşzamanlı arar.
 *    - Teske r=32 toplamalı yürüyüş + 64-Way Montgomery Toplu Ters Alma + GLV 6-yönlü simetri.
 *    - 2-döngü (fruitless cycle) kaçış koruması ile çarpışma verimini maksimize eder.
 *
 * 3. SiriusGlv6xScanner:
 *    GLV 6x + P±iG Çift Yönlü Afin Batch Tarayıcı (Hash160 / Adres & Ek Havuz)
 *    - Geniş uzay / Ek Havuz modunda 1 EC toplamasından 6 farklı geçerli açık anahtar (±k, ±λk, ±λ²k) üretir.
 *    - Dar bulmaca aralığında P±iG çift yönlü afin adımlama ile tek modüler terslemeden 2 aralık-içi anahtar üretir.
 *    - WASM sha256_rmd160_33 çekirdeğini (varsa) doğrudan kullanır; yoksa saf JS SHA256+RIPEMD160 yedeğine düşer.
 */
(function _siriusAltEnginesFactory(global) {
    'use strict';

    const P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2Fn;
    const N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141n;
    const GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798n;
    const GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8n;
    const BETA = 0x7ae96a2b657c07106e64479eac3434e99cf0497512f58995c1396c28719501een;
    const BETA2 = (BETA * BETA) % P;
    const LAMBDA = 0x5363ad4cc05c30e0a5261c028812645a122e22ea20816678df02967c1b23bd72n;
    const LAMBDA2 = (LAMBDA * LAMBDA) % N;
    const MASK64 = 0xFFFFFFFFFFFFFFFFn;

    function modP(a) {
        const r = a % P;
        return r < 0n ? r + P : r;
    }

    function modN(a) {
        const r = a % N;
        return r < 0n ? r + N : r;
    }

    function modInv(a, m = P) {
        let u = ((a % m) + m) % m;
        if (u === 0n) return 0n;
        let v = m;
        let x1 = 1n, x2 = 0n;
        while (u !== 1n && u !== 0n) {
            const q = v / u;
            const r = v - q * u;
            const x = x2 - q * x1;
            v = u; u = r;
            x2 = x1; x1 = x;
        }
        if (u === 0n) return 0n;
        return x1 < 0n ? x1 + m : x1;
    }

    function modPow(base, exp, mod) {
        let res = 1n;
        let b = ((base % mod) + mod) % mod;
        let e = exp;
        while (e > 0n) {
            if (e & 1n) res = (res * b) % mod;
            b = (b * b) % mod;
            e >>= 1n;
        }
        return res;
    }

    function pointAdd(x1, y1, x2, y2) {
        if (x1 === 0n && y1 === 0n) return [x2, y2];
        if (x2 === 0n && y2 === 0n) return [x1, y1];
        if (x1 === x2) {
            if (y1 !== y2 || y1 === 0n) return [0n, 0n];
            const lam = modP(3n * x1 * x1 * modInv(2n * y1, P));
            const x3 = modP(lam * lam - 2n * x1);
            const y3 = modP(lam * (x1 - x3) - y1);
            return [x3, y3];
        }
        const lam = modP((y2 - y1) * modInv(x2 - x1, P));
        const x3 = modP(lam * lam - x1 - x2);
        const y3 = modP(lam * (x1 - x3) - y1);
        return [x3, y3];
    }

    function scalarMul(k, px = GX, py = GY) {
        let e = modN(k);
        if (e === 0n) return [0n, 0n];
        let rx = 0n, ry = 0n;
        let qx = px, qy = py;
        while (e > 0n) {
            if (e & 1n) {
                [rx, ry] = pointAdd(rx, ry, qx, qy);
            }
            [qx, qy] = pointAdd(qx, qy, qx, qy);
            e >>= 1n;
        }
        return [rx, ry];
    }

    function parsePubKeyHex(hex) {
        if (!hex || typeof hex !== 'string') return null;
        const clean = hex.trim().replace(/^0x/i, '').toLowerCase();
        if (clean.length === 130 && clean.startsWith('04')) {
            return [BigInt('0x' + clean.slice(2, 66)), BigInt('0x' + clean.slice(66, 130))];
        }
        if (clean.length === 66 && (clean.startsWith('02') || clean.startsWith('03'))) {
            const x = BigInt('0x' + clean.slice(2));
            const y2 = modP(x * x * x + 7n);
            let y = modPow(y2, (P + 1n) >> 2n, P);
            if (modP(y * y) !== y2) return null;
            const isOdd = (y & 1n) === 1n;
            const wantOdd = clean.startsWith('03');
            if (isOdd !== wantOdd) y = P - y;
            return [x, y];
        }
        return null;
    }

    function isqrtBigInt(v) {
        if (v <= 0n) return 0n;
        if (v < 4n) return 1n;
        let x0 = 1n << (BigInt(v.toString(2).length + 1) >> 1n);
        let x1 = (x0 + v / x0) >> 1n;
        while (x1 < x0) {
            x0 = x1;
            x1 = (x0 + v / x0) >> 1n;
        }
        return x0;
    }

    // Helper: create a dedicated WASM Kangaroo core instance (64-bit i64 secp256k1 arithmetic)
    function createWasmKangarooCore() {
        try {
            const getMod = (typeof getSiriuSWasmModule === 'function')
                ? getSiriuSWasmModule
                : (global && typeof global.getSiriuSWasmModule === 'function' ? global.getSiriuSWasmModule : null);
            if (!getMod) return null;
            const mod = getMod(false);
            if (!mod) return null;
            const inst = new WebAssembly.Instance(mod);
            const ex = inst.exports;
            if (!ex || typeof ex.kang_prepare_step !== 'function' || typeof ex.kang_finish_step !== 'function' || typeof ex.fe_inv !== 'function') {
                return null;
            }
            const m64 = new BigUint64Array(ex.memory.buffer);
            const m32 = new Uint32Array(ex.memory.buffer);
            const m8  = new Uint8Array(ex.memory.buffer);
            writeWasmFe(m64, 0x0020, BETA);
            writeWasmFe(m64, 0x0040, BETA2);
            m64[0x0060 >> 3] = 0x6A09E667F3BCC908n;
            writeWasmFe(m64, 0x0160, 1n);
            return { ex, m64, m32, m8 };
        } catch (_) {
            return null;
        }
    }

    function writeWasmFe(m64, byteOff, val) {
        const idx = byteOff >> 3;
        const v = val || 0n;
        m64[idx]     = v & MASK64;
        m64[idx + 1] = (v >> 64n) & MASK64;
        m64[idx + 2] = (v >> 128n) & MASK64;
        m64[idx + 3] = (v >> 192n) & MASK64;
    }

    function readWasmFe(m64, byteOff) {
        const idx = byteOff >> 3;
        return m64[idx] | (m64[idx + 1] << 64n) | (m64[idx + 2] << 128n) | (m64[idx + 3] << 192n);
    }

    // Optional shared WASM fe_inv acceleration for JS fallback paths
    let _altWasmEx = null, _altWasm64 = null;
    try {
        const _shared = createWasmKangarooCore();
        if (_shared) {
            _altWasmEx = _shared.ex;
            _altWasm64 = _shared.m64;
        }
    } catch (_) { _altWasmEx = null; }

    function modInvP(a) {
        let u = a % P;
        if (u < 0n) u += P;
        if (u === 0n) return 0n;
        if (_altWasmEx && _altWasm64) {
            const m64 = _altWasm64;
            m64[16] = u & MASK64;
            m64[17] = (u >> 64n) & MASK64;
            m64[18] = (u >> 128n) & MASK64;
            m64[19] = (u >> 192n) & MASK64;
            _altWasmEx.fe_inv(0x0080, 0x0080);
            return m64[16] | (m64[17] << 64n) | (m64[18] << 128n) | (m64[19] << 192n);
        }
        return modInv(u, P);
    }

    // Montgomery Simultaneous Inversion: inverts arr[0..len-1] mod P (0 entries remain 0)
    function batchModInv(arr, len, prodBuf, invBuf) {
        let acc = 1n;
        for (let i = 0; i < len; i++) {
            const v = arr[i];
            if (v !== 0n) {
                acc = (acc * v) % P;
                prodBuf[i] = acc;
            } else {
                prodBuf[i] = acc;
            }
        }
        let invAcc = modInvP(acc);
        for (let i = len - 1; i >= 0; i--) {
            const v = arr[i];
            if (v !== 0n) {
                const prev = i > 0 ? prodBuf[i - 1] : 1n;
                invBuf[i] = (invAcc * prev) % P;
                invAcc = (invAcc * v) % P;
            } else {
                invBuf[i] = 0n;
            }
        }
    }

    // Minimal pure-JS SHA-256 + RIPEMD-160 fallback (used only if WASM module is unavailable)
    const SHA_K = new Uint32Array([
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
    ]);
    const RMD_RL = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8,3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12,1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2,4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13];
    const RMD_RR = [5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12,6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2,15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13,8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14,12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11];
    const RMD_SL = [11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8,7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12,11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5,11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12,9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6];
    const RMD_SR = [8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6,9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11,9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5,15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8,8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11];
    const _shaW = new Uint32Array(64);
    const _rmdX = new Uint32Array(16);

    function jsHash160Compressed33(prefixByte, xBig, out20) {
        // Build 64-byte SHA-256 block for 33-byte input
        _shaW[0] = ((prefixByte & 0xFF) << 24) | Number((xBig >> 232n) & 0xFFFFFFn);
        _shaW[1] = Number((xBig >> 200n) & 0xFFFFFFFFn);
        _shaW[2] = Number((xBig >> 168n) & 0xFFFFFFFFn);
        _shaW[3] = Number((xBig >> 136n) & 0xFFFFFFFFn);
        _shaW[4] = Number((xBig >> 104n) & 0xFFFFFFFFn);
        _shaW[5] = Number((xBig >> 72n) & 0xFFFFFFFFn);
        _shaW[6] = Number((xBig >> 40n) & 0xFFFFFFFFn);
        _shaW[7] = Number((xBig >> 8n) & 0xFFFFFFFFn);
        _shaW[8] = (Number(xBig & 0xFFn) << 24) | 0x00800000;
        _shaW[9] = 0; _shaW[10] = 0; _shaW[11] = 0; _shaW[12] = 0; _shaW[13] = 0; _shaW[14] = 0;
        _shaW[15] = 264; // 33 * 8 bits
        for (let i = 16; i < 64; i++) {
            const w15 = _shaW[i - 15], w2 = _shaW[i - 2];
            const s0 = ((w15 >>> 7) | (w15 << 25)) ^ ((w15 >>> 18) | (w15 << 14)) ^ (w15 >>> 3);
            const s1 = ((w2 >>> 17) | (w2 << 15)) ^ ((w2 >>> 19) | (w2 << 13)) ^ (w2 >>> 10);
            _shaW[i] = (_shaW[i - 16] + s0 + _shaW[i - 7] + s1) >>> 0;
        }
        let a = 0x6a09e667, b = 0xbb67ae85, c = 0x3c6ef372, d = 0xa54ff53a;
        let e = 0x510e527f, f = 0x9b05688c, g = 0x1f83d9ab, h = 0x5be0cd19;
        for (let i = 0; i < 64; i++) {
            const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
            const ch = (e & f) ^ ((~e) & g);
            const t1 = (h + S1 + ch + SHA_K[i] + _shaW[i]) >>> 0;
            const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
            const maj = (a & b) ^ (a & c) ^ (b & c);
            const t2 = (S0 + maj) >>> 0;
            h = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = b; b = a; a = (t1 + t2) >>> 0;
        }
        const sh = [
            (0x6a09e667 + a) >>> 0, (0xbb67ae85 + b) >>> 0, (0x3c6ef372 + c) >>> 0, (0xa54ff53a + d) >>> 0,
            (0x510e527f + e) >>> 0, (0x9b05688c + f) >>> 0, (0x1f83d9ab + g) >>> 0, (0x5be0cd19 + h) >>> 0
        ];
        // RIPEMD-160 of 32-byte SHA-256 digest (little-endian words)
        for (let i = 0; i < 8; i++) {
            const v = sh[i];
            _rmdX[i] = ((v & 0xFF) << 24) | ((v & 0xFF00) << 8) | ((v >>> 8) & 0xFF00) | (v >>> 24);
        }
        _rmdX[8] = 0x00000080;
        _rmdX[9] = 0; _rmdX[10] = 0; _rmdX[11] = 0; _rmdX[12] = 0; _rmdX[13] = 0;
        _rmdX[14] = 256; _rmdX[15] = 0;

        let al = 0x67452301, bl = 0xefcdab89, cl = 0x98badcfe, dl = 0x10325476, el = 0xc3d2e1f0;
        let ar = al, br = bl, cr = cl, dr = dl, er = el;
        for (let j = 0; j < 80; j++) {
            let fl, kl, fr, kr;
            if (j < 16) { fl = bl ^ cl ^ dl; kl = 0x00000000; fr = br ^ (cr | (~dr)); kr = 0x50a28be6; }
            else if (j < 32) { fl = (bl & cl) | ((~bl) & dl); kl = 0x5a827999; fr = (br & dr) | (cr & (~dr)); kr = 0x5c4dd124; }
            else if (j < 48) { fl = (bl | (~cl)) ^ dl; kl = 0x6ed9eba1; fr = (br | (~cr)) ^ dr; kr = 0x6d703ef3; }
            else if (j < 64) { fl = (bl & dl) | (cl & (~dl)); kl = 0x8f1bbcdc; fr = (br & cr) | ((~br) & dr); kr = 0x7a6d76e9; }
            else { fl = bl ^ (cl | (~dl)); kl = 0xa953fd4e; fr = br ^ cr ^ dr; kr = 0x00000000; }
            let tl = (al + fl + _rmdX[RMD_RL[j]] + kl) >>> 0;
            tl = (((tl << RMD_SL[j]) | (tl >>> (32 - RMD_SL[j]))) + el) >>> 0;
            al = el; el = dl; dl = ((cl << 10) | (cl >>> 22)) >>> 0; cl = bl; bl = tl;

            let tr = (ar + fr + _rmdX[RMD_RR[j]] + kr) >>> 0;
            tr = (((tr << RMD_SR[j]) | (tr >>> (32 - RMD_SR[j]))) + er) >>> 0;
            ar = er; er = dr; dr = ((cr << 10) | (cr >>> 22)) >>> 0; cr = br; br = tr;
        }
        const h0 = (0x67452301 + 0); // placeholders for clarity
        const t = (0xefcdab89 + cl + dr) >>> 0;
        const r1 = (0x98badcfe + dl + er) >>> 0;
        const r2 = (0x10325476 + el + ar) >>> 0;
        const r3 = (0xc3d2e1f0 + al + br) >>> 0;
        const r4 = (h0 + bl + cr) >>> 0;
        const words = [t, r1, r2, r3, r4];
        for (let i = 0; i < 5; i++) {
            const w = words[i];
            out20[i * 4]     = w & 0xFF;
            out20[i * 4 + 1] = (w >>> 8) & 0xFF;
            out20[i * 4 + 2] = (w >>> 16) & 0xFF;
            out20[i * 4 + 3] = (w >>> 24) & 0xFF;
        }
    }

    function bytes20ToHex(b) {
        let s = '';
        for (let i = 0; i < 20; i++) s += b[i].toString(16).padStart(2, '0');
        return s;
    }

    // =========================================================================
    // 1. DETERMINISTIC BSGS + 2-TIER BLOOM + NEGATION (±P) ENGINE
    // =========================================================================
    const _BSGS_BABY_CACHE = new Map();

    class SiriusBSGSEngine {
        constructor(targetPubHex, rangeMin, rangeMax, options = {}) {
            this.targetPubHex = targetPubHex;
            this.targetPoint = parsePubKeyHex(targetPubHex);
            this.rangeMin = BigInt(rangeMin);
            this.rangeMax = BigInt(rangeMax);
            this.span = this.rangeMax >= this.rangeMin ? (this.rangeMax - this.rangeMin + 1n) : 1n;
            this.workerId = Number(options.workerId || 0);
            this.totalWorkers = Math.max(1, Number(options.totalWorkers || 1));
            this.forWebGpu = Boolean(options.forWebGpu);
            this.maxTableSize = Math.min(1048576, Math.max(256, Number(options.maxTableSize || 65536)));
            this.isInitialized = false;
            this.isSolved = false;
            this.solvedKey = null;
            this.totalSteps = 0;
            this.exhausted = false;

            if (!this.targetPoint) return;

            // Optimal Baby-Step size M: negation symmetry covers [-M, +M], so stride S = 2*M
            const idealM = Number(isqrtBigInt((this.span >> 1n) + 1n) + 1n);
            this.M = Math.max(64, Math.min(this.maxTableSize, idealM));
            this.S = BigInt(this.M) * 2n;

            this._jsCheckedCur = false;
            this._novaApi = (!this.forWebGpu && typeof global !== 'undefined' && global.NovaWasmEngine) ? global.NovaWasmEngine : null;
            this._novaBsgs = null;
            if (this._novaApi && typeof this._novaApi.compileNovaBsgsModule === 'function' && typeof this._novaApi.jacBatchToAffine === 'function') {
                try {
                    const totalGiantsEst = (this.span + this.S - 1n) / this.S + 1n;
                    const ng = totalGiantsEst < 4096n ? 64 : 128;
                    const compiled = this._novaApi.compileNovaBsgsModule(ng);
                    const inst = new WebAssembly.Instance(compiled.module);
                    this._novaBsgs = {
                        numGroups: ng,
                        M: compiled.mem.M,
                        mem: compiled.mem,
                        ex: inst.exports,
                        m32: new Uint32Array(inst.exports.memory.buffer),
                    };
                } catch (_) {
                    this._novaBsgs = null;
                }
            }
            this._wasm = this._novaBsgs ? null : createWasmKangarooCore();

            // L1 Bloom + L2 exact 64-bit x -> j Map (j*G yalnızca M'e bağlıdır -> zıplamalarda 0 ms önbellek!)
            // GPU 1M modu: 2 MB Register-Blocked 4-Bit Bloom (tek u32 okuma, %99.76 VRAM atlama, %0 yanlış negatif!)
            const wantGpuBloom4 = Boolean(this.forWebGpu || this.M > 65536);
            const cacheKey = this.M + (wantGpuBloom4 ? ':G4' : '');
            const cachedBaby = _BSGS_BABY_CACHE.get(cacheKey);
            if (cachedBaby) {
                this.bloom = cachedBaby.bloom;
                this.gpuBloom4 = cachedBaby.gpuBloom4 || null;
                this.babyMap = cachedBaby.babyMap;
            } else {
                this.bloom = new Uint32Array(1 << 16);
                this.gpuBloom4 = wantGpuBloom4 ? new Uint32Array(524288) : null; // 2 MB (524.288 u32, mask 0x7FFFF)
                this.babyMap = new Map();
                this._buildBabyTable();
                if (_BSGS_BABY_CACHE.size >= 4) {
                    const oldestKey = _BSGS_BABY_CACHE.keys().next().value;
                    _BSGS_BABY_CACHE.delete(oldestKey);
                }
                _BSGS_BABY_CACHE.set(cacheKey, { bloom: this.bloom, gpuBloom4: this.gpuBloom4, babyMap: this.babyMap });
            }
            if (this._novaBsgs) {
                this._novaBsgs.m32.set(this.bloom, this._novaBsgs.mem.BLOOM_BUF >> 2);
            }
            this._initGiantWalk();
            this.isInitialized = true;
        }

        _insertBaby32(lo32, hi32, j) {
            const h1 = lo32 & 0x1FFFFF;
            const h2 = ((lo32 >>> 11) ^ (hi32 << 5)) & 0x1FFFFF;
            const h3 = (Math.imul(lo32 ^ hi32, 0x9E3779B1) >>> 11) & 0x1FFFFF;
            this.bloom[h1 >>> 5] |= (1 << (h1 & 31));
            this.bloom[h2 >>> 5] |= (1 << (h2 & 31));
            this.bloom[h3 >>> 5] |= (1 << (h3 & 31));
            if (this.gpuBloom4) {
                const g1 = (lo32 ^ Math.imul(hi32, 0x9E3779B1)) >>> 0;
                const g2 = (hi32 ^ Math.imul(lo32, 0x85EBCA6B)) >>> 0;
                const bmask = (1 << (g1 >>> 27)) | (1 << (g2 >>> 27)) | (1 << ((g2 >>> 22) & 31)) | (1 << ((g1 >>> 22) & 31));
                this.gpuBloom4[g1 & 0x7FFFF] |= bmask;
            }
            const x64 = BigInt(lo32 >>> 0) | (BigInt(hi32 >>> 0) << 32n);
            if (!this.babyMap.has(x64)) {
                this.babyMap.set(x64, j);
            }
        }

        _insertBaby(xBig, j) {
            this._insertBaby32(Number(xBig & 0xFFFFFFFFn) >>> 0, Number((xBig >> 32n) & 0xFFFFFFFFn) >>> 0, j);
        }

        _buildBabyTable() {
            // j = 0 -> point at infinity handled directly in giant check
            this.babyMap.set(0n, 0);

            if (this._wasm && this.M > 128) {
                const { ex: wEx, m64, m32 } = this._wasm;
                let cx = GX, cy = GY;
                let step64X = 0n, step64Y = 0n;
                for (let j = 1; j <= 128; j++) {
                    this._insertBaby(cx, j);
                    if (j === 64) {
                        step64X = cx;
                        step64Y = cy;
                    } else if (j >= 65) {
                        const laneOff = (j - 65) << 5;
                        writeWasmFe(m64, 0x0800 + laneOff, cx);
                        writeWasmFe(m64, 0x1000 + laneOff, cy);
                    }
                    if (j < 128) [cx, cy] = pointAdd(cx, cy, GX, GY);
                }
                for (let k = 0; k < 64; k++) {
                    const jOff = k << 5;
                    writeWasmFe(m64, 0x1800 + jOff, step64X);
                    writeWasmFe(m64, 0x2000 + jOff, step64Y);
                }
                for (let jBase = 128; jBase < this.M; jBase += 64) {
                    wEx.kang_prepare_step(64, 0, 0, -1n);
                    wEx.fe_inv(0x0080, 0x0080);
                    wEx.kang_finish_step(64);
                    const cnt = Math.min(64, this.M - jBase);
                    for (let i = 0; i < cnt; i++) {
                        const b32 = (0x0800 + (i << 5)) >> 2;
                        this._insertBaby32(m32[b32] >>> 0, m32[b32 + 1] >>> 0, jBase + i + 1);
                    }
                }
                return;
            }

            const B = 64;
            const stepX = new Array(B);
            const stepY = new Array(B);
            let cx = GX, cy = GY;
            for (let i = 0; i < B; i++) {
                stepX[i] = cx;
                stepY[i] = cy;
                [cx, cy] = pointAdd(cx, cy, GX, GY);
            }
            const dxBuf = new Array(B);
            const prodBuf = new Array(B);
            const invBuf = new Array(B);

            let bx = 0n, by = 0n;
            let jBase = 0;
            const bStepX = stepX[B - 1], bStepY = stepY[B - 1];

            while (jBase < this.M) {
                const count = Math.min(B, this.M - jBase);
                if (jBase === 0) {
                    for (let i = 0; i < count; i++) {
                        this._insertBaby(stepX[i], i + 1);
                    }
                    bx = bStepX;
                    by = bStepY;
                } else {
                    for (let i = 0; i < count; i++) {
                        let dx = stepX[i] - bx;
                        if (dx < 0n) dx += P;
                        dxBuf[i] = dx;
                    }
                    batchModInv(dxBuf, count, prodBuf, invBuf);
                    for (let i = 0; i < count; i++) {
                        const j = jBase + i + 1;
                        let nx;
                        if (dxBuf[i] === 0n) {
                            const pt = pointAdd(bx, by, stepX[i], stepY[i]);
                            nx = pt[0];
                        } else {
                            let dy = stepY[i] - by;
                            if (dy < 0n) dy += P;
                            const lam = (dy * invBuf[i]) % P;
                            nx = (lam * lam - bx - stepX[i]) % P;
                            if (nx < 0n) nx += P;
                        }
                        this._insertBaby(nx, j);
                    }
                    [bx, by] = pointAdd(bx, by, bStepX, bStepY);
                }
                jBase += count;
            }
        }

        _initGiantWalk() {
            const totalGiants = (this.span + this.S - 1n) / this.S + 1n;
            const perWorker = (totalGiants + BigInt(this.totalWorkers) - 1n) / BigInt(this.totalWorkers);
            this.giantStartIdx = BigInt(this.workerId) * perWorker;
            this.giantEndIdx = this.giantStartIdx + perWorker;
            if (this.giantEndIdx > totalGiants) this.giantEndIdx = totalGiants;
            const workerSlice = this.giantEndIdx > this.giantStartIdx ? (this.giantEndIdx - this.giantStartIdx) : 0n;
            // Yalnızca #81-#160 gibi dev uzaylarda (span > 2^80) 2^k sınırındaki fff/000 yığılmasını önlemek için iç noktadan başla;
            // tüm test ve orta bulmacalarda (#1-#80) %100 deterministik baştan süpür (hiçbir anahtar atlanmaz).
            if (this.span > (1n << 80n) && workerSlice > 1048576n) {
                let r160 = 0n;
                if (typeof crypto !== 'undefined' && crypto.getRandomValues) {
                    const u32 = new Uint32Array(5);
                    crypto.getRandomValues(u32);
                    for (let ri = 0; ri < 5; ri++) r160 = (r160 << 32n) | BigInt(u32[ri]);
                } else {
                    for (let ri = 0; ri < 5; ri++) r160 = (r160 << 32n) | BigInt(Math.floor(Math.random() * 0x100000000));
                }
                const maxOff = workerSlice > 1024n ? (workerSlice - 1024n) : 1n;
                this.giantIdx = this.giantStartIdx + ((r160 * maxOff) >> 160n);
            } else {
                this.giantIdx = this.giantStartIdx;
            }
            // Rastgele başlangıç kullanıldıysa dilimin başı (başlangıçtan önceki kısım) 2. aşamada taranır: hiçbir anahtar atlanmaz.
            this._sliceStartIdx = this.giantStartIdx;
            this._sliceEndIdx = this.giantEndIdx;
            this._randStartIdx = (this.giantIdx > this.giantStartIdx) ? this.giantIdx : null;
            this._wrapEnd = this._randStartIdx;
            this._initLanes();
        }

        _progressPct() {
            const s = this._sliceStartIdx, e = this._sliceEndIdx;
            if (e <= s) return 100;
            const total = e - s;
            let done;
            if (this._randStartIdx === null) done = this.giantIdx - s;
            else if (this._wrapEnd !== null) done = this.giantIdx - this._randStartIdx;
            else done = (e - this._randStartIdx) + (this.giantIdx - s);
            if (done < 0n) done = 0n;
            if (done > total) done = total;
            return Number(done * 10000n / total) / 100;
        }

        _initLanes() {
            this.batchSize = 64;
            this._jsCheckedCur = false;

            if (this._novaBsgs && this._novaApi) {
                const { M, mem, m32 } = this._novaBsgs;
                const novaApi = this._novaApi;
                const [s1X, s1Y] = novaApi.scalarMul(this.S);
                const negS1Y = s1Y === 0n ? 0n : P - s1Y;
                const [sMX, sMY] = novaApi.scalarMul(BigInt(M) * this.S);
                const negSMY = sMY === 0n ? 0n : P - sMY;

                novaApi.write10x26Splat(m32, mem.STEP_X, sMX);
                novaApi.write10x26Splat(m32, mem.STEP_Y, negSMY);

                const sc0 = this.rangeMin + BigInt(this.M) + this.giantIdx * this.S;
                const b0Jac = novaApi.scalarMulJacBase(sc0);
                const b0NegY = b0Jac[1] === 0n ? 0n : (P - b0Jac[1]);
                let gJac = novaApi.jacAddMixed(b0Jac[0], b0NegY, b0Jac[2], this.targetPoint[0], this.targetPoint[1]);
                const jacPts = new Array(M);
                for (let i = 0; i < M; i++) {
                    jacPts[i] = gJac;
                    if (i + 1 < M) {
                        gJac = novaApi.jacAddMixed(gJac[0], gJac[1], gJac[2], s1X, negS1Y);
                    }
                }
                const affPts = novaApi.jacBatchToAffine(jacPts);
                for (let k = 0; k < M; k++) {
                    const grp = k >> 2;
                    const lane = k & 3;
                    novaApi.write10x26Lane(m32, mem.KX + grp * 160, lane, affPts[k][0]);
                    novaApi.write10x26Lane(m32, mem.KY + grp * 160, lane, affPts[k][1]);
                }
                this._novaSc0 = sc0;
                this.curScalar = sc0;
                return;
            }

            if (this._wasm) {
                const { m64 } = this._wasm;
                this.laneScalar = new Array(64);
                const [s1X, s1Y] = scalarMul(this.S);
                const negS1Y = s1Y === 0n ? 0n : P - s1Y;
                const [s64X, s64Y] = scalarMul(64n * this.S);
                this._negStep64X = s64X;
                this._negStep64Y = s64Y === 0n ? 0n : P - s64Y;

                for (let k = 0; k < 64; k++) {
                    const jOff = k << 5;
                    writeWasmFe(m64, 0x1800 + jOff, this._negStep64X);
                    writeWasmFe(m64, 0x2000 + jOff, this._negStep64Y);
                }

                const sc0 = this.rangeMin + BigInt(this.M) + this.giantIdx * this.S;
                const [b0x, b0y] = scalarMul(sc0);
                let [gx, gy] = pointAdd(this.targetPoint[0], this.targetPoint[1], b0x, b0y === 0n ? 0n : P - b0y);
                for (let i = 0; i < 64; i++) {
                    this.laneScalar[i] = sc0 + BigInt(i) * this.S;
                    const off = i << 5;
                    writeWasmFe(m64, 0x0800 + off, gx);
                    writeWasmFe(m64, 0x1000 + off, gy);
                    if (i < 63) [gx, gy] = pointAdd(gx, gy, s1X, negS1Y);
                }
                this.curScalar = sc0;
                return;
            }

            // JS fallback state
            this.curScalar = this.rangeMin + BigInt(this.M) + this.giantIdx * this.S;
            const [baseX, baseY] = scalarMul(this.curScalar);
            const [gx, gy] = pointAdd(this.targetPoint[0], this.targetPoint[1], baseX, baseY === 0n ? 0n : P - baseY);
            this.curX = gx;
            this.curY = gy;

            const [sX, sY] = scalarMul(this.S);
            const negSY = sY === 0n ? 0n : P - sY;
            this.gStepX = new Array(this.batchSize);
            this.gStepY = new Array(this.batchSize);
            let ax = sX, ay = negSY;
            for (let i = 0; i < this.batchSize; i++) {
                this.gStepX[i] = ax;
                this.gStepY[i] = ay;
                [ax, ay] = pointAdd(ax, ay, sX, negSY);
            }
            this._dxBuf = new Array(this.batchSize);
            this._prodBuf = new Array(this.batchSize);
            this._invBuf = new Array(this.batchSize);
        }

        _verifyCandidate(cand) {
            if (cand < this.rangeMin || cand > this.rangeMax) return false;
            const [px, py] = scalarMul(cand);
            if (px === this.targetPoint[0] && py === this.targetPoint[1]) {
                this.isSolved = true;
                this.solvedKey = cand;
                return true;
            }
            return false;
        }

        _checkPoint(xBig, centerScalar) {
            if (xBig === 0n) {
                return this._verifyCandidate(centerScalar);
            }
            const lo32 = Number(xBig & 0xFFFFFFFFn) >>> 0;
            const hi32 = Number((xBig >> 32n) & 0xFFFFFFFFn) >>> 0;
            const h1 = lo32 & 0x1FFFFF;
            if ((this.bloom[h1 >>> 5] & (1 << (h1 & 31))) === 0) return false;
            const h2 = ((lo32 >>> 11) ^ (hi32 << 5)) & 0x1FFFFF;
            if ((this.bloom[h2 >>> 5] & (1 << (h2 & 31))) === 0) return false;
            const h3 = (Math.imul(lo32 ^ hi32, 0x9E3779B1) >>> 11) & 0x1FFFFF;
            if ((this.bloom[h3 >>> 5] & (1 << (h3 & 31))) === 0) return false;
            const j = this.babyMap.get(xBig & MASK64);
            if (j === undefined) return false;
            const jBig = BigInt(j);
            if (this._verifyCandidate(centerScalar + jBig)) return true;
            if (this._verifyCandidate(centerScalar - jBig)) return true;
            return false;
        }

        step(giantStepsBudget = 1024) {
            if (!this.isInitialized || this.isSolved) {
                return { status: this.isSolved ? 'WIN' : 'ERROR', solvedKey: this.solvedKey, steps: this.totalSteps, stepsDelta: 0 };
            }
            if (this.giantIdx >= this.giantEndIdx && this._wrapEnd !== null && this._wrapEnd > this._sliceStartIdx) {
                // 2. aşama: rastgele başlangıç noktasından önceki kalan dilim
                this.giantIdx = this._sliceStartIdx;
                this.giantEndIdx = this._wrapEnd;
                this._wrapEnd = null;
                this._initLanes();
            }
            if (this.giantIdx >= this.giantEndIdx) {
                this.exhausted = true;
                return { status: 'EXHAUSTED', steps: this.totalSteps, stepsDelta: 0 };
            }

            let done = 0;

            if (this._novaBsgs) {
                const { M, mem, ex, m32 } = this._novaBsgs;
                const MBig = BigInt(M);
                const batchStep = MBig * this.S;

                while (done < giantStepsBudget && this.giantIdx < this.giantEndIdx) {
                    const rem = this.giantEndIdx - this.giantIdx;
                    const remCyclesTotal = Number((rem + MBig - 1n) / MBig);
                    const maxByBudget = Math.max(1, Math.floor((giantStepsBudget - done) / M));
                    const runC = Math.max(1, Math.min(32, remCyclesTotal, maxByBudget));
                    const hitCount = ex.bsgs_step_cycles(runC);
                    const cycDone = m32[mem.CYC_DONE >> 2] >>> 0;

                    for (let h = 0; h < hitCount; h++) {
                        const hb = (mem.HIT_BUF >> 2) + (h << 2);
                        const rawCyc = m32[hb] >>> 0;
                        const kIdx = m32[hb + 1] >>> 0;
                        const lo32 = m32[hb + 2] >>> 0;
                        const hi32 = m32[hb + 3] >>> 0;
                        const isStepXHit = (rawCyc & 0x80000000) !== 0;
                        const cyc = rawCyc & 0x7FFFFFFF;
                        const laneGlobalIdx = BigInt(cyc) * MBig + BigInt(kIdx);
                        if (laneGlobalIdx >= rem) continue;
                        const sc = this._novaSc0 + laneGlobalIdx * this.S;
                        if (isStepXHit) {
                            if (this._verifyCandidate(sc) || this._verifyCandidate(sc + batchStep) || this._verifyCandidate(sc - batchStep)) {
                                const hitSteps = done + Number(laneGlobalIdx) + 1;
                                this.totalSteps += hitSteps;
                                return { status: 'WIN', solvedKey: this.solvedKey, steps: this.totalSteps, stepsDelta: hitSteps };
                            }
                        } else if (lo32 === 0 && hi32 === 0) {
                            if (this._verifyCandidate(sc)) {
                                const hitSteps = done + Number(laneGlobalIdx) + 1;
                                this.totalSteps += hitSteps;
                                return { status: 'WIN', solvedKey: this.solvedKey, steps: this.totalSteps, stepsDelta: hitSteps };
                            }
                        } else {
                            const x64 = BigInt(lo32) | (BigInt(hi32) << 32n);
                            const j = this.babyMap.get(x64);
                            if (j !== undefined) {
                                const jBig = BigInt(j);
                                if (this._verifyCandidate(sc + jBig) || this._verifyCandidate(sc - jBig)) {
                                    const hitSteps = done + Number(laneGlobalIdx) + 1;
                                    this.totalSteps += hitSteps;
                                    return { status: 'WIN', solvedKey: this.solvedKey, steps: this.totalSteps, stepsDelta: hitSteps };
                                }
                            }
                        }
                    }

                    if (cycDone < runC) {
                        const safeAdv = BigInt(cycDone) * MBig + 1n;
                        const checked = safeAdv <= rem ? safeAdv : rem;
                        this.giantIdx += checked;
                        done += Number(checked);
                        this.curScalar = this._novaSc0 + checked * this.S;
                        if (this.giantIdx < this.giantEndIdx) {
                            this._initLanes();
                        }
                        continue;
                    }

                    const advanced = BigInt(cycDone) * MBig;
                    const checked = advanced <= rem ? advanced : rem;
                    this._novaSc0 += advanced * this.S;
                    this.giantIdx += checked;
                    done += Number(checked);
                    this.curScalar = this._novaSc0 > this.S ? (this._novaSc0 - this.S) : this._novaSc0;
                }

                this.totalSteps += done;
                return {
                    status: 'RUNNING',
                    wasm: true,
                    novaSimd: true,
                    steps: this.totalSteps,
                    stepsDelta: done,
                    effectiveKeysDelta: done * Number(this.S),
                    lastKeyHex: this.curScalar.toString(16).padStart(64, '0'),
                    progressPct: this._progressPct()
                };
            }

            if (this._wasm) {
                const { ex: wEx, m64, m32 } = this._wasm;
                const bloom = this.bloom;
                const babyMap = this.babyMap;
                const laneScalar = this.laneScalar;
                const stride64 = 64n * this.S;

                while (done < giantStepsBudget && this.giantIdx < this.giantEndIdx) {
                    const rem = this.giantEndIdx - this.giantIdx;
                    const activeCount = rem >= 64n ? 64 : Number(rem);
                    let hasInfinityLane = false;

                    for (let i = 0; i < activeCount; i++) {
                        const off = i << 5;
                        const b64 = (0x0800 + off) >> 3;
                        const b32 = (0x0800 + off) >> 2;
                        const lo32 = m32[b32] >>> 0;
                        const hi32 = m32[b32 + 1] >>> 0;
                        // Tam 256-bit sonsuz nokta (0, 0) kontrolü (lo64==0 gerçek noktaları atlamaz)
                        if (lo32 === 0 && hi32 === 0 && (m64[b64] | m64[b64 + 1] | m64[b64 + 2] | m64[b64 + 3]) === 0n) {
                            hasInfinityLane = true;
                            if (this._verifyCandidate(laneScalar[i])) {
                                this.totalSteps += done + i + 1;
                                return { status: 'WIN', solvedKey: this.solvedKey, steps: this.totalSteps, stepsDelta: done + i + 1 };
                            }
                            continue;
                        }
                        const h1 = lo32 & 0x1FFFFF;
                        if ((bloom[h1 >>> 5] & (1 << (h1 & 31))) !== 0) {
                            const h2 = ((lo32 >>> 11) ^ (hi32 << 5)) & 0x1FFFFF;
                            if ((bloom[h2 >>> 5] & (1 << (h2 & 31))) !== 0) {
                                const h3 = (Math.imul(lo32 ^ hi32, 0x9E3779B1) >>> 11) & 0x1FFFFF;
                                if ((bloom[h3 >>> 5] & (1 << (h3 & 31))) !== 0) {
                                    const x64 = BigInt(lo32) | (BigInt(hi32) << 32n);
                                    const j = babyMap.get(x64);
                                    if (j !== undefined) {
                                        const jBig = BigInt(j);
                                        const sc = laneScalar[i];
                                        if (this._verifyCandidate(sc + jBig) || this._verifyCandidate(sc - jBig)) {
                                            this.totalSteps += done + i + 1;
                                            return { status: 'WIN', solvedKey: this.solvedKey, steps: this.totalSteps, stepsDelta: done + i + 1 };
                                        }
                                    }
                                }
                            }
                        }
                    }

                    this.curScalar = laneScalar[activeCount - 1];
                    this.giantIdx += BigInt(activeCount);
                    done += activeCount;
                    if (this.giantIdx >= this.giantEndIdx) break;

                    if (hasInfinityLane) {
                        for (let i = 0; i < 64; i++) {
                            const off = i << 5;
                            const [nx, ny] = pointAdd(readWasmFe(m64, 0x0800 + off), readWasmFe(m64, 0x1000 + off), this._negStep64X, this._negStep64Y);
                            writeWasmFe(m64, 0x0800 + off, nx);
                            writeWasmFe(m64, 0x1000 + off, ny);
                        }
                    } else {
                        wEx.kang_prepare_step(64, 0, 0, -1n);
                        if ((m64[16] | m64[17] | m64[18] | m64[19]) === 0n) {
                            for (let i = 0; i < 64; i++) {
                                const off = i << 5;
                                const [nx, ny] = pointAdd(readWasmFe(m64, 0x0800 + off), readWasmFe(m64, 0x1000 + off), this._negStep64X, this._negStep64Y);
                                writeWasmFe(m64, 0x0800 + off, nx);
                                writeWasmFe(m64, 0x1000 + off, ny);
                            }
                        } else {
                            wEx.fe_inv(0x0080, 0x0080);
                            wEx.kang_finish_step(64);
                        }
                    }
                    for (let i = 0; i < 64; i++) {
                        laneScalar[i] += stride64;
                    }
                }

                this.totalSteps += done;
                return {
                    status: 'RUNNING',
                    wasm: Boolean(this._wasm),
                    steps: this.totalSteps,
                    stepsDelta: done,
                    effectiveKeysDelta: done * Number(this.S),
                    lastKeyHex: this.curScalar.toString(16).padStart(64, '0'),
                    progressPct: this._progressPct()
                };
            }

            const B = this.batchSize;
            while (done < giantStepsBudget && this.giantIdx < this.giantEndIdx) {
                if (!this._jsCheckedCur) {
                    this._jsCheckedCur = true;
                    if (this._checkPoint(this.curX, this.curScalar)) {
                        this.totalSteps += done + 1;
                        return { status: 'WIN', solvedKey: this.solvedKey, steps: this.totalSteps, stepsDelta: done + 1 };
                    }
                }

                const rem = Number(this.giantEndIdx - this.giantIdx - 1n);
                const count = Math.min(B, rem, giantStepsBudget - done);
                if (count <= 0) {
                    this.giantIdx += 1n;
                    done += 1;
                    break;
                }

                const bx = this.curX, by = this.curY;
                for (let i = 0; i < count; i++) {
                    let dx = this.gStepX[i] - bx;
                    if (dx < 0n) dx += P;
                    this._dxBuf[i] = dx;
                }
                batchModInv(this._dxBuf, count, this._prodBuf, this._invBuf);

                let lastX = bx, lastY = by;
                for (let i = 0; i < count; i++) {
                    const stepScalar = this.curScalar + BigInt(i + 1) * this.S;
                    let nx, ny;
                    if (this._dxBuf[i] === 0n || (bx === 0n && by === 0n)) {
                        [nx, ny] = pointAdd(bx, by, this.gStepX[i], this.gStepY[i]);
                    } else {
                        let dy = this.gStepY[i] - by;
                        if (dy < 0n) dy += P;
                        const lam = (dy * this._invBuf[i]) % P;
                        nx = (lam * lam - bx - this.gStepX[i]) % P;
                        if (nx < 0n) nx += P;
                        ny = (lam * (bx - nx) - by) % P;
                        if (ny < 0n) ny += P;
                    }
                    if (this._checkPoint(nx, stepScalar)) {
                        this.totalSteps += done + i + 1;
                        return { status: 'WIN', solvedKey: this.solvedKey, steps: this.totalSteps, stepsDelta: done + i + 1 };
                    }
                    if (i === count - 1) {
                        lastX = nx; lastY = ny;
                    }
                }
                this.curX = lastX;
                this.curY = lastY;
                this.curScalar += BigInt(count) * this.S;
                this.giantIdx += BigInt(count);
                done += count;
            }
            this.totalSteps += done;
            return {
                status: 'RUNNING',
                wasm: Boolean(this._wasm),
                steps: this.totalSteps,
                stepsDelta: done,
                effectiveKeysDelta: done * Number(this.S),
                lastKeyHex: this.curScalar.toString(16).padStart(64, '0'),
                progressPct: this._progressPct()
            };
        }
    }

    // =========================================================================
    // 2. MULTI-TARGET PARALLEL POLLARD'S RHO + GLV-6x + FRUITLESS CYCLE ESCAPE
    // =========================================================================
    class SiriusMultiTargetRhoEngine {
        constructor(targets, options = {}) {
            // targets: Array of { id, addr, pubHex, start?, end? }
            this.targets = [];
            for (const t of (targets || [])) {
                const pt = parsePubKeyHex(t.pubHex || t.pub);
                if (pt) {
                    this.targets.push({
                        id: t.id,
                        addr: t.addr || '',
                        pubHex: t.pubHex || t.pub,
                        x: pt[0],
                        y: pt[1],
                        min: typeof t.start === 'bigint' ? t.start : (t.start ? BigInt('0x' + String(t.start).replace(/^0x/i, '')) : 1n),
                        max: typeof t.end === 'bigint' ? t.end : (t.end ? BigInt('0x' + String(t.end).replace(/^0x/i, '')) : N - 1n)
                    });
                }
            }
            this.isInitialized = false;
            this.isSolved = false;
            this.solvedKey = null;
            this.solvedTarget = null;
            this.totalSteps = 0;
            this.workerId = Number(options.workerId || 0);
            this.walkersCount = 64;
            this.dpBits = Math.max(4, Math.min(28, Number(options.dpBits || 8)));
            this.dpMask = (1n << BigInt(this.dpBits)) - 1n;
            this.traps = new Map();
            this.maxTraps = 250000;
            this.newTrapsToBroadcast = [];

            if (this.targets.length === 0) return;

            this._novaApi = (typeof global !== 'undefined' && global.NovaWasmEngine) ? global.NovaWasmEngine : null;
            this._novaRho = null;
            const useNovaRho = Boolean(
                this._novaApi &&
                typeof this._novaApi.compileNovaKangarooModule === 'function' &&
                typeof this._novaApi.jacBatchToAffine === 'function'
            );

            // Teske r=32 (NOVA-V2) veya r=64 (SIRIUS_WASM) r-adding walk steps
            this.R = useNovaRho ? 32 : 64;
            this.stepA = new Array(this.R);
            this.stepX = new Array(this.R);
            this.stepY = new Array(this.R);
            // Calibrate average step size to smallest target span if bounded (capped < 2^108 so 256-cycle WASM deltas never overflow 128 bits)
            let minSpan = N;
            for (const t of this.targets) {
                const sp = t.max > t.min ? (t.max - t.min) : 1n;
                if (sp < minSpan) minSpan = sp;
            }
            const sqrtSpan = isqrtBigInt(minSpan) || 1n;
            const maxScale = 1n << 108n;
            let scale = (sqrtSpan >> 2n) > 64n ? (sqrtSpan >> 2n) : 64n;
            if (scale > maxScale) scale = maxScale;

            let seed = 0x9E3779B97F4A7C15n;
            for (let i = 0; i < this.R; i++) {
                seed = (seed * 6364136223846793005n + 1442695040888963407n) & MASK64;
                const rVal = ((seed << 44n) | (seed >> 20n)) & ((1n << 108n) - 1n);
                let a = (rVal % scale) + 1n;
                this.stepA[i] = a;
            }
            if (useNovaRho) {
                const sJac = this.stepA.map(a => this._novaApi.scalarMulJacBase(a));
                const sAff = this._novaApi.jacBatchToAffine(sJac);
                for (let i = 0; i < this.R; i++) {
                    this.stepX[i] = sAff[i][0];
                    this.stepY[i] = sAff[i][1];
                }
            } else {
                for (let i = 0; i < this.R; i++) {
                    const [sx, sy] = scalarMul(this.stepA[i]);
                    this.stepX[i] = sx;
                    this.stepY[i] = sy;
                }
            }

            // Auto-calibrate DP bits if not explicitly forced (min 10 bit for >=36-bit spans prevents IPC flood)
            if (!options.dpBits) {
                const spanBits = minSpan.toString(2).length;
                const minAutoDp = spanBits >= 36 ? 10 : 4;
                const autoDp = Math.max(minAutoDp, Math.min(24, Math.floor(spanBits / 2) - 8));
                this.dpBits = autoDp;
                this.dpMask = (1n << BigInt(this.dpBits)) - 1n;
            }

            if (useNovaRho) {
                const ng = minSpan.toString(2).length <= 42 ? 64 : 128;
                this.walkersCount = ng * 4;
                this._novaDpBits = Math.max(4, Math.min(24, this.dpBits));
                this._novaDpMask32 = ((1 << this._novaDpBits) - 1) >>> 0;
                this._novaChunkCycles = Math.max(8, Math.min(256, Math.floor((1024 * (1 << this._novaDpBits)) / this.walkersCount)));
                try {
                    const compiled = this._novaApi.compileNovaKangarooModule(ng);
                    const inst = new WebAssembly.Instance(compiled.module);
                    this._novaRho = {
                        numGroups: ng,
                        M: compiled.mem.M,
                        mem: compiled.mem,
                        ex: inst.exports,
                        m32: new Uint32Array(inst.exports.memory.buffer),
                        m64: new BigUint64Array(inst.exports.memory.buffer),
                    };
                } catch (_) {
                    this._novaRho = null;
                    this.walkersCount = 64;
                }
            }

            // Initialize walkers distributed across all targets (half Tame-style b=0, half Wild-style b=1)
            this.wx = new Array(this.walkersCount);
            this.wy = new Array(this.walkersCount);
            this.wa = new Array(this.walkersCount);
            this.wb = new Array(this.walkersCount); // 0 or 1
            this.wt = new Array(this.walkersCount); // target index
            this.wPrevX = new Array(this.walkersCount).fill(0n);

            // Oturum bazlı kriptografik tohum: her yeniden başlatmada aynı yürüyüşün tekrarlanmasını önler
            // (Teske adım tablosu ortak/deterministik kalır ki worker/sekme çarpışmaları çalışsın)
            let sessionSalt = 0n;
            if (options && options.sessionSeedHex) {
                try {
                    const cleanHex = String(options.sessionSeedHex).replace(/[^0-9a-f]/gi, '').slice(-16);
                    if (cleanHex) sessionSalt = BigInt('0x' + cleanHex);
                } catch (_) {}
            }
            if (sessionSalt === 0n) {
                if (typeof crypto !== 'undefined' && typeof crypto.getRandomValues === 'function') {
                    const u32 = new Uint32Array(2);
                    crypto.getRandomValues(u32);
                    sessionSalt = (BigInt(u32[0]) << 32n) | BigInt(u32[1]);
                } else {
                    const hi = BigInt(Math.floor(Math.random() * 0x100000000));
                    const lo = BigInt((Date.now() ^ Math.floor(Math.random() * 0x100000000)) >>> 0);
                    sessionSalt = (hi << 32n) | lo;
                }
            }
            this.sessionSalt = sessionSalt & MASK64;

            let wSeed = (this.sessionSalt ^ (BigInt(this.workerId + 1) * 0x517CC1B727220A95n + 0xA5A5A5A5n)) & MASK64;
            const initJac = this._novaRho ? new Array(this.walkersCount) : null;
            for (let w = 0; w < this.walkersCount; w++) {
                const pairIdx = (w >> 1) + (this.workerId * (this.walkersCount >> 1));
                const tIdx = pairIdx % this.targets.length;
                const tgt = this.targets[tIdx];
                const span = tgt.max > tgt.min ? (tgt.max - tgt.min) : 1n;
                wSeed = (wSeed * 6364136223846793005n + 1442695040888963407n) & MASK64;
                const isWild = (w & 1) === 1;
                this.wt[w] = tIdx;
                if (!isWild) {
                    const off = (wSeed * span) >> 64n;
                    const a = modN(tgt.min + off);
                    this.wa[w] = a; this.wb[w] = 0n;
                    if (initJac) {
                        initJac[w] = this._novaApi.scalarMulJacBase(a);
                    } else {
                        const [px, py] = scalarMul(a);
                        this.wx[w] = px; this.wy[w] = py;
                    }
                } else {
                    const off = ((wSeed * (span >> 2n)) >> 64n) + 1n;
                    this.wa[w] = off; this.wb[w] = 1n;
                    if (initJac) {
                        const oJac = this._novaApi.scalarMulJacBase(off);
                        initJac[w] = this._novaApi.jacAddMixed(oJac[0], oJac[1], oJac[2], tgt.x, tgt.y);
                    } else {
                        const [ox, oy] = scalarMul(off);
                        const [px, py] = pointAdd(tgt.x, tgt.y, ox, oy);
                        this.wx[w] = px; this.wy[w] = py;
                    }
                }
            }
            if (initJac) {
                const affW = this._novaApi.jacBatchToAffine(initJac);
                for (let w = 0; w < this.walkersCount; w++) {
                    this.wx[w] = affW[w][0];
                    this.wy[w] = affW[w][1];
                }
            }

            this._dxBuf = new Array(this.walkersCount);
            this._prodBuf = new Array(this.walkersCount);
            this._invBuf = new Array(this.walkersCount);
            this._jIdx = new Int32Array(this.walkersCount);

            this._wasm = null;
            if (this._novaRho) {
                const { mem, m32, m64 } = this._novaRho;
                for (let j = 0; j < this.R; j++) {
                    const lx = this._novaApi.bigIntTo10x26(this.stepX[j]);
                    const ly = this._novaApi.bigIntTo10x26(this.stepY[j]);
                    const bx = (mem.JX_TBL + j * 40) >> 2;
                    const by = (mem.JY_TBL + j * 40) >> 2;
                    for (let l = 0; l < 10; l++) {
                        m32[bx + l] = lx[l];
                        m32[by + l] = ly[l];
                    }
                    m64[(mem.JD_LO >> 3) + j] = this.stepA[j] & MASK64;
                    m64[(mem.JD_HI >> 3) + j] = (this.stepA[j] >> 64n) & MASK64;
                }
                for (let w = 0; w < this.walkersCount; w++) {
                    const g = w >> 2, lane = w & 3;
                    this._novaApi.write10x26Lane(m32, mem.KX + g * 160, lane, this.wx[w]);
                    this._novaApi.write10x26Lane(m32, mem.KY + g * 160, lane, this.wy[w]);
                    m64[(mem.KD_LO >> 3) + w] = 0n;
                    m64[(mem.KD_HI >> 3) + w] = 0n;
                }
            } else {
                const wCore = createWasmKangarooCore();
                if (wCore && typeof wCore.ex.kang_run_batch === 'function' && typeof wCore.ex.kang_finish_cycle === 'function') {
                    const { m64 } = wCore;
                    for (let j = 0; j < 64; j++) {
                        const jOff = j << 5;
                        writeWasmFe(m64, 0x1800 + jOff, this.stepX[j]);
                        writeWasmFe(m64, 0x2000 + jOff, this.stepY[j]);
                        const jMem = (0x4900 >> 3) + (j << 1);
                        m64[jMem] = this.stepA[j] & MASK64;
                        m64[jMem + 1] = (this.stepA[j] >> 64n) & MASK64;
                    }
                    for (let w = 0; w < 64; w++) {
                        const wOff = w << 5;
                        writeWasmFe(m64, 0x0800 + wOff, this.wx[w]);
                        writeWasmFe(m64, 0x1000 + wOff, this.wy[w]);
                    }
                    m64.fill(0n, 0x4D00 >> 3, (0x4D00 >> 3) + 128);
                    this._wasm = wCore;
                }
            }
            this.isInitialized = true;
        }

        _canonGLV(x) {
            const x2 = (x * BETA) % P;
            const x3 = (x * BETA2) % P;
            let minX = x, br = 0;
            if (x2 < minX) { minX = x2; br = 1; }
            if (x3 < minX) { minX = x3; br = 2; }
            return [minX, br];
        }

        _trySolveCollision(t1, t2) {
            // t1: { a, b, tIdx, br }, t2: { a, b, tIdx, br }
            if (t1.b === 0n && t2.b === 0n) return false;
            if (t1.b !== 0n && t2.b !== 0n && t1.tIdx !== t2.tIdx) return false;
            const tgtIdx = t1.b !== 0n ? t1.tIdx : t2.tIdx;
            const tgt = this.targets[tgtIdx];
            const lambdas = [1n, LAMBDA, LAMBDA2];
            const l1 = lambdas[t1.br];
            const l2 = lambdas[t2.br];
            // P1 = ± λ^(br2 - br1) P2 => (a1 + b1*k)*l1 ≡ ± (a2 + b2*k)*l2 (mod N)
            for (const sign of [1n, N - 1n]) {
                const rhsL = modN(sign * l2);
                const coeffK = modN(t1.b * l1 - t2.b * rhsL);
                if (coeffK === 0n) continue;
                const rhsConst = modN(t2.a * rhsL - t1.a * l1);
                const kCand = modN(rhsConst * modInv(coeffK, N));
                if (kCand === 0n || kCand < tgt.min || kCand > tgt.max) continue;
                const [px, py] = scalarMul(kCand);
                if (px === tgt.x && py === tgt.y) {
                    this.isSolved = true;
                    this.solvedKey = kCand;
                    this.solvedTarget = tgt;
                    return true;
                }
            }
            return false;
        }

        _insertOrCollideTrap(dpKey, curTrap, isRemote = false) {
            const existing = this.traps.get(dpKey);
            if (existing) {
                if (Array.isArray(existing)) {
                    for (let i = 0; i < existing.length; i++) {
                        if (this._trySolveCollision(existing[i], curTrap)) return true;
                    }
                    // Farklı hedef/sürü tuzağını sessizce atmak yerine (en fazla 4 kayıt) sakla
                    const dup = existing.some(t => t.b === curTrap.b && t.tIdx === curTrap.tIdx);
                    if (!dup && existing.length < 4) {
                        existing.push(curTrap);
                    }
                } else {
                    if (this._trySolveCollision(existing, curTrap)) return true;
                    if (existing.b !== curTrap.b || existing.tIdx !== curTrap.tIdx) {
                        this.traps.set(dpKey, [existing, curTrap]);
                    }
                }
            } else {
                if (this.traps.size >= this.maxTraps) {
                    let rm = Math.floor(this.maxTraps * 0.1);
                    for (const k of this.traps.keys()) {
                        this.traps.delete(k);
                        if (--rm <= 0) break;
                    }
                }
                this.traps.set(dpKey, curTrap);
            }
            if (!isRemote) {
                if (this.newTrapsToBroadcast.length >= 20000) this.newTrapsToBroadcast.splice(0, 2000);
                this.newTrapsToBroadcast.push({
                    dpKeyHex: dpKey.toString(16),
                    aHex: curTrap.a.toString(16),
                    b: curTrap.b !== 0n ? 1 : 0,
                    tIdx: curTrap.tIdx,
                    br: curTrap.br
                });
            }
            return false;
        }

        addRemoteTrap(dpKeyHexOrBig, trapObj) {
            if (!trapObj) return false;
            let dpKey;
            try {
                dpKey = (typeof dpKeyHexOrBig === 'bigint')
                    ? dpKeyHexOrBig
                    : BigInt('0x' + String(dpKeyHexOrBig).replace(/^0x/i, ''));
            } catch (_) { return false; }
            let aBig;
            try {
                aBig = (typeof trapObj.a === 'bigint')
                    ? trapObj.a
                    : BigInt('0x' + String(trapObj.aHex || trapObj.a || '0').replace(/^0x/i, ''));
            } catch (_) { return false; }
            const bBig = (trapObj.b && trapObj.b !== 0n && trapObj.b !== '0') ? 1n : 0n;
            return this._insertOrCollideTrap(dpKey, {
                a: aBig,
                b: bBig,
                tIdx: Number(trapObj.tIdx) || 0,
                br: Number(trapObj.br) || 0
            }, true);
        }

        _resetOvershootWalker(w, writeWasm) {
            const tgt = this.targets[this.wt[w]];
            if (!tgt) return;
            this._rhoResetCounter = (this._rhoResetCounter || 0n) + 1n;
            const span = tgt.max > tgt.min ? (tgt.max - tgt.min) : 1n;
            const off = ((((this._rhoResetCounter * 0x9E3779B97F4A7C15n) ^ (this.sessionSalt || 0n) ^ BigInt(this.workerId * 67 + w)) & MASK64) * span) >> 64n;
            if (this.wb[w] === 0n) {
                const a0 = modN(tgt.min + off);
                const [px, py] = scalarMul(a0);
                this.wa[w] = a0;
                this.wx[w] = px;
                this.wy[w] = py;
            } else {
                const a0 = modN(off);
                const [ox, oy] = scalarMul(a0);
                const [px, py] = pointAdd(tgt.x, tgt.y, ox, oy);
                this.wa[w] = a0;
                this.wx[w] = px;
                this.wy[w] = py;
            }
            if (writeWasm && this._novaRho && this._novaApi) {
                const { mem, m32, m64 } = this._novaRho;
                const g = w >> 2, lane = w & 3;
                this._novaApi.write10x26Lane(m32, mem.KX + g * 160, lane, this.wx[w]);
                this._novaApi.write10x26Lane(m32, mem.KY + g * 160, lane, this.wy[w]);
                m64[(mem.KD_LO >> 3) + w] = 0n;
                m64[(mem.KD_HI >> 3) + w] = 0n;
            } else if (writeWasm && this._wasm) {
                const { m64 } = this._wasm;
                writeWasmFe(m64, 0x0800 + (w << 5), this.wx[w]);
                writeWasmFe(m64, 0x1000 + (w << 5), this.wy[w]);
            }
        }

        step(stepsBudget = 2048) {
            if (!this.isInitialized || this.isSolved) {
                return { status: this.isSolved ? 'WIN' : 'ERROR', solvedKey: this.solvedKey, solvedTarget: this.solvedTarget, steps: this.totalSteps, stepsDelta: 0 };
            }
            const W = this.walkersCount;
            const cycles = Math.max(1, Math.round(stepsBudget / W));
            let stepsDone = 0;

            if (this._novaRho && this._novaApi) {
                const { M, mem, ex, m32, m64 } = this._novaRho;
                let remCycles = cycles;
                const hiThresh = 1n << 60n;

                while (remCycles > 0) {
                    const runC = Math.min(remCycles, this._novaChunkCycles);
                    const dpCount = ex.kang_step_cycles(runC, this._novaDpMask32);
                    const batchSteps = runC * M;
                    stepsDone += batchSteps;
                    remCycles -= runC;

                    for (let i = 0; i < dpCount; i++) {
                        const baseByte = mem.DP_BUF + i * 64;
                        const b32 = baseByte >> 2;
                        const b64 = baseByte >> 3;
                        const kIdx = m32[b32] >>> 0;
                        const walked = m64[b64 + 1] | (m64[b64 + 2] << 64n);
                        let x = 0n;
                        for (let l = 9; l >= 0; l--) {
                            x = (x << (l === 9 ? 0n : 26n)) + BigInt(m32[b32 + 6 + l] >>> 0);
                        }
                        if (x >= P) x -= P;
                        const dpKey = x & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFn;
                        const aVal = modN(this.wa[kIdx] + walked);
                        const curTrap = { a: aVal, b: this.wb[kIdx], tIdx: this.wt[kIdx], br: 0 };
                        if (this._insertOrCollideTrap(dpKey, curTrap)) {
                            this.totalSteps += stepsDone;
                            return { status: 'WIN', solvedKey: this.solvedKey, solvedTarget: this.solvedTarget, steps: this.totalSteps, stepsDelta: stepsDone };
                        }
                        const tgt = this.targets[this.wt[kIdx]];
                        if (tgt) {
                            const span = tgt.max > tgt.min ? (tgt.max - tgt.min) : 1n;
                            const maxA = this.wb[kIdx] === 0n ? (tgt.max + (span << 1n)) : (span << 2n);
                            if (aVal > maxA) this._resetOvershootWalker(kIdx, true);
                        }
                    }
                }

                for (let w = 0; w < M; w++) {
                    const hi = m64[(mem.KD_HI >> 3) + w];
                    if (hi >= hiThresh) {
                        const walked = m64[(mem.KD_LO >> 3) + w] | (hi << 64n);
                        this.wa[w] = modN(this.wa[w] + walked);
                        m64[(mem.KD_LO >> 3) + w] = 0n;
                        m64[(mem.KD_HI >> 3) + w] = 0n;
                    }
                }

                const w0Walk = m64[mem.KD_LO >> 3] | (m64[mem.KD_HI >> 3] << 64n);
                const w0CurA = modN(this.wa[0] + w0Walk);
                this.totalSteps += stepsDone;
                return {
                    status: 'RUNNING',
                    wasm: true,
                    novaSimd: true,
                    steps: this.totalSteps,
                    stepsDelta: stepsDone,
                    lastKeyHex: w0CurA.toString(16).padStart(64, '0'),
                    trapCount: this.traps.size,
                    targetCount: this.targets.length
                };
            }

            if (this._wasm) {
                const { ex: wEx, m64, m32, m8 } = this._wasm;
                const dpMaskLo = BigInt.asIntN(64, this.dpMask);
                const flushOne = (idx) => {
                    const b = (0x4D00 >> 3) + (idx << 1);
                    const dLo = m64[b];
                    const dHi = m64[b + 1];
                    if (dLo !== 0n || dHi !== 0n) {
                        const dVal = (dHi === 0n) ? dLo : (dLo | (dHi << 64n));
                        this.wa[idx] = modN(this.wa[idx] + dVal);
                        m64[b] = 0n;
                        m64[b + 1] = 0n;
                    }
                };
                const flushAll = () => {
                    const base = 0x4D00 >> 3;
                    for (let idx = 0; idx < 64; idx++) {
                        const b = base + (idx << 1);
                        const dLo = m64[b];
                        const dHi = m64[b + 1];
                        if (dLo !== 0n || dHi !== 0n) {
                            const dVal = (dHi === 0n) ? dLo : (dLo | (dHi << 64n));
                            this.wa[idx] = modN(this.wa[idx] + dVal);
                            m64[b] = 0n;
                            m64[b + 1] = 0n;
                        }
                    }
                };

                let c = 0;
                while (c < cycles) {
                    const chunkCycles = Math.min(256, cycles - c);
                    const rawHitMask = wEx.kang_run_batch(64, 1, 0, dpMaskLo, chunkCycles);
                    const doneBeforeHit = m32[0x4080 >> 2];
                    c += doneBeforeHit;
                    stepsDone += doneBeforeHit * 64;

                    let hitMask = BigInt.asUintN(64, rawHitMask);
                    if (hitMask !== 0n) {
                        let maskLo = Number(hitMask & 0xFFFFFFFFn) >>> 0;
                        let maskHi = Number((hitMask >> 32n) & 0xFFFFFFFFn) >>> 0;
                        while (maskLo !== 0 || maskHi !== 0) {
                            let i;
                            if (maskLo !== 0) {
                                const lb = (maskLo & -maskLo) >>> 0;
                                i = 31 - Math.clz32(lb);
                                maskLo = (maskLo ^ lb) >>> 0;
                            } else {
                                const lb = (maskHi & -maskHi) >>> 0;
                                i = 32 + (31 - Math.clz32(lb));
                                maskHi = (maskHi ^ lb) >>> 0;
                            }

                            flushOne(i);
                            const canonX = readWasmFe(m64, 0x4100 + (i << 5));
                            const br = m8[0x4040 + i];
                            const dpKey = canonX & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFn;
                            const curTrap = { a: this.wa[i], b: this.wb[i], tIdx: this.wt[i], br };
                            if (this._insertOrCollideTrap(dpKey, curTrap)) {
                                flushAll();
                                this.totalSteps += stepsDone;
                                return { status: 'WIN', solvedKey: this.solvedKey, solvedTarget: this.solvedTarget, steps: this.totalSteps, stepsDelta: stepsDone };
                            }
                            const tgt = this.targets[this.wt[i]];
                            if (tgt) {
                                const span = tgt.max > tgt.min ? (tgt.max - tgt.min) : 1n;
                                const maxA = this.wb[i] === 0n ? (tgt.max + (span << 1n)) : (span << 2n);
                                if (this.wa[i] > maxA) this._resetOvershootWalker(i, true);
                            }
                        }
                        wEx.kang_finish_cycle(64);
                        c++;
                        stepsDone += 64;
                    }
                }
                flushAll();
                this.totalSteps += stepsDone;
                return {
                    status: 'RUNNING',
                    wasm: Boolean(this._wasm),
                    steps: this.totalSteps,
                    stepsDelta: stepsDone,
                    lastKeyHex: (this.wa && this.wa.length > 0 ? this.wa[0] : 0n).toString(16).padStart(64, '0'),
                    trapCount: this.traps.size,
                    targetCount: this.targets.length
                };
            }

            for (let c = 0; c < cycles; c++) {
                for (let w = 0; w < W; w++) {
                    const cx = this.wx[w];
                    // GLV-6x Quotient-Graph tutarlılığı: sıçrama indeksi kanonik X üzerinden seçilir
                    const [cCanonX] = this._canonGLV(cx);
                    let j = Number(cCanonX & 63n);
                    this._jIdx[w] = j;
                    let dx = this.stepX[j] - cx;
                    if (dx < 0n) dx += P;
                    this._dxBuf[w] = dx;
                }
                batchModInv(this._dxBuf, W, this._prodBuf, this._invBuf);

                for (let w = 0; w < W; w++) {
                    let j = this._jIdx[w];
                    const cx = this.wx[w], cy = this.wy[w];
                    let nx, ny;
                    if (this._dxBuf[w] === 0n) {
                        [nx, ny] = pointAdd(cx, cy, this.stepX[j], this.stepY[j]);
                    } else {
                        let dy = this.stepY[j] - cy;
                        if (dy < 0n) dy += P;
                        const lam = (dy * this._invBuf[w]) % P;
                        nx = (lam * lam - cx - this.stepX[j]) % P;
                        if (nx < 0n) nx += P;
                        ny = (lam * (cx - nx) - cy) % P;
                        if (ny < 0n) ny += P;
                    }
                    if (nx === this.wPrevX[w]) {
                        j = (j + 1) & 63;
                        [nx, ny] = pointAdd(cx, cy, this.stepX[j], this.stepY[j]);
                    }
                    this.wPrevX[w] = cx;
                    this.wx[w] = nx;
                    this.wy[w] = ny;
                    this.wa[w] = modN(this.wa[w] + this.stepA[j]);

                    const [canonX, br] = this._canonGLV(nx);
                    if (((canonX >> 6n) & this.dpMask) === 0n) {
                        const dpKey = canonX & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFn;
                        const curTrap = { a: this.wa[w], b: this.wb[w], tIdx: this.wt[w], br };
                        if (this._insertOrCollideTrap(dpKey, curTrap)) {
                            stepsDone += W;
                            this.totalSteps += stepsDone;
                            return { status: 'WIN', solvedKey: this.solvedKey, solvedTarget: this.solvedTarget, steps: this.totalSteps, stepsDelta: stepsDone };
                        }
                        const tgt = this.targets[this.wt[w]];
                        if (tgt) {
                            const span = tgt.max > tgt.min ? (tgt.max - tgt.min) : 1n;
                            const maxA = this.wb[w] === 0n ? (tgt.max + (span << 1n)) : (span << 2n);
                            if (this.wa[w] > maxA) this._resetOvershootWalker(w, false);
                        }
                    }
                }
                stepsDone += W;
            }
            this.totalSteps += stepsDone;
            return {
                status: 'RUNNING',
                wasm: Boolean(this._wasm),
                steps: this.totalSteps,
                stepsDelta: stepsDone,
                lastKeyHex: (this.wa && this.wa.length > 0 ? this.wa[0] : 0n).toString(16).padStart(64, '0'),
                trapCount: this.traps.size,
                targetCount: this.targets.length
            };
        }
    }

    // Helper: create a dedicated WASM SIMD batch scanner core (255-way Montgomery + 511x Hash160 + L1 Bloom)
    function createWasmSimdScannerCore() {
        try {
            const getMod = (typeof getSiriuSWasmModule === 'function')
                ? getSiriuSWasmModule
                : (global && typeof global.getSiriuSWasmModule === 'function' ? global.getSiriuSWasmModule : null);
            if (!getMod) {
                if (!createWasmSimdScannerCore._warned) {
                    createWasmSimdScannerCore._warned = true;
                    try { console.warn('[SiriusGlv6x] SIMD çekirdeği yok: kangaroo_engine.js (getSiriuSWasmModule), alt_engines.js\'ten ÖNCE yüklenmeli. Yavaş JS yoluna düşülüyor.'); } catch (_) {}
                }
                return null;
            }
            const mod = getMod(true);
            if (!mod) return null;
            const inst = new WebAssembly.Instance(mod);
            const ex = inst.exports;
            if (!ex || typeof ex.normal_prepare_inv !== 'function' || typeof ex.normal_sweep_511 !== 'function' || typeof ex.fe_inv !== 'function') {
                return null;
            }
            const m64 = new BigUint64Array(ex.memory.buffer);
            const m32 = new Uint32Array(ex.memory.buffer);
            const m8  = new Uint8Array(ex.memory.buffer);
            writeWasmFe(m64, 0x0020, BETA);
            writeWasmFe(m64, 0x0040, BETA2);
            m64[0x0060 >> 3] = 0x6A09E667F3BCC908n;
            writeWasmFe(m64, 0x0160, 1n);
            new Int32Array(ex.memory.buffer, 0x0200, 64).set(SHA_K);
            m32[(0x0300 + 60) >> 2] = 264;
            m8.set(RMD_RL, 0x0400);
            m8.set(RMD_RR, 0x0450);
            m8.set(RMD_SL, 0x04A0);
            m8.set(RMD_SR, 0x04F0);
            m32[(0x0540 + 32) >> 2] = 0x80;
            m32[(0x0540 + 56) >> 2] = 256;
            m8.fill(0, 0x13000, 0x13000 + 8192);
            return { ex, m64, m32, m8 };
        } catch (_) {
            return null;
        }
    }

    // =========================================================================
    // 3. GLV 6x + P±iG BIDIRECTIONAL AFFINE BATCH SCANNER (HASH160 / EK HAVUZ)
    // =========================================================================
    class SiriusGlv6xScanner {
        constructor(options = {}) {
            this.batchSize = 64;
            this.simdHalfStride = 255;
            this.enableGlv6x = options.enableGlv6x !== false;
            this.totalKeysChecked = 0;

            // Precompute 1G .. 64G and 129G (for O(1) incremental block stepping!)
            this.stepX = new Array(this.batchSize);
            this.stepY = new Array(this.batchSize);
            let cx = GX, cy = GY;
            for (let i = 0; i < this.batchSize; i++) {
                this.stepX[i] = cx;
                this.stepY[i] = cy;
                [cx, cy] = pointAdd(cx, cy, GX, GY);
            }
            const [s129x, s129y] = scalarMul(BigInt(2 * this.batchSize + 1));
            this.strideX = s129x;
            this.strideY = s129y;
            this._cachedKey = null;
            this._cachedBx = 0n;
            this._cachedBy = 0n;
            this._simdCachedKey = null;
            this._simdCachedBx = 0n;
            this._simdCachedBy = 0n;
            this._dxBuf = new Array(this.batchSize);
            this._prodBuf = new Array(this.batchSize);
            this._invBuf = new Array(this.batchSize);
            this._out20 = new Uint8Array(20);

            // L1 WASM Bloom (8 KB = 64 Kbit at 0x13000) + L2 JS 524-Kbit w0 bitset + exact Set/Map
            this._targetBloomLoaded = false;
            this._targetSet = new Set();
            this._targetMetaMap = new Map();
            this._targetW0Bits = new Uint32Array(1 << 14);
            this._targetSig = '';

            this._simdWasm = createWasmSimdScannerCore();
            if (this._simdWasm) {
                const { m64 } = this._simdWasm;
                let tx = GX, ty = GY;
                for (let i = 0; i < 255; i++) {
                    if (i < this.batchSize) {
                        tx = this.stepX[i];
                        ty = this.stepY[i];
                    } else {
                        [tx, ty] = this._fastPointAdd(tx, ty, GX, GY);
                    }
                    writeWasmFe(m64, 0x5000 + (i << 5), tx);
                    writeWasmFe(m64, 0x7000 + (i << 5), ty);
                    writeWasmFe(m64, 0x9000 + (i << 5), P - ty);
                }
                const [s511x, s511y] = scalarMul(511n);
                this.stride511X = s511x;
                this.stride511Y = s511y;
                this._wasm = this._simdWasm;
            } else {
                this.stride511X = 0n;
                this.stride511Y = 0n;
                this._wasm = createWasmKangarooCore();
                if (this._wasm && typeof this._wasm.ex.sha256_rmd160_33 === 'function') {
                    const { ex, m32, m8 } = this._wasm;
                    new Int32Array(ex.memory.buffer, 0x0200, 64).set(SHA_K);
                    m32[(0x0300 + 60) >> 2] = 264;
                    m8.set(RMD_RL, 0x0400);
                    m8.set(RMD_RR, 0x0450);
                    m8.set(RMD_SL, 0x04A0);
                    m8.set(RMD_SR, 0x04F0);
                    m32[(0x0540 + 32) >> 2] = 0x80;
                    m32[(0x0540 + 56) >> 2] = 256;
                } else {
                    this._wasm = null;
                }
            }
        }

        _fastModInvP(a) {
            let u = a % P;
            if (u < 0n) u += P;
            if (u === 0n) return 0n;
            const core = this._simdWasm || this._wasm;
            if (core && core.ex && typeof core.ex.fe_inv === 'function') {
                const m64 = core.m64;
                m64[16] = u & MASK64;
                m64[17] = (u >> 64n) & MASK64;
                m64[18] = (u >> 128n) & MASK64;
                m64[19] = (u >> 192n) & MASK64;
                core.ex.fe_inv(0x0080, 0x0080);
                return m64[16] | (m64[17] << 64n) | (m64[18] << 128n) | (m64[19] << 192n);
            }
            return modInvP(u);
        }

        _fastPointAdd(x1, y1, x2, y2) {
            if (x1 === 0n && y1 === 0n) return [x2, y2];
            if (x2 === 0n && y2 === 0n) return [x1, y1];
            if (x1 === x2) {
                if (y1 !== y2 || y1 === 0n) return [0n, 0n];
                const lam = modP(3n * x1 * x1 * this._fastModInvP(2n * y1));
                const x3 = modP(lam * lam - 2n * x1);
                const y3 = modP(lam * (x1 - x3) - y1);
                return [x3, y3];
            }
            const lam = modP((y2 - y1) * this._fastModInvP(x2 - x1));
            const x3 = modP(lam * lam - x1 - x2);
            const y3 = modP(lam * (x1 - x3) - y1);
            return [x3, y3];
        }

        _hasW0L2(w0) {
            const u = w0 >>> 0;
            const bA = u & 0x7FFFF;
            if ((this._targetW0Bits[bA >>> 5] & (1 << (bA & 31))) === 0) return false;
            const bB = (Math.imul(u, 0x9E3779B1) >>> 13) & 0x7FFFF;
            return (this._targetW0Bits[bB >>> 5] & (1 << (bB & 31))) !== 0;
        }

        /**
         * Loads Hash160 targets directly into WASM L1 Bloom (0x13000) and JS L2 w0 bitset
         * so WASM sweep runs with zero JS callbacks unless a Bloom hit occurs.
         */
        setTargets(targetsInput, sig = '') {
            if (sig && sig === this._targetSig && this._targetBloomLoaded) return this._targetSet.size;
            this._targetSet.clear();
            this._targetMetaMap.clear();
            this._targetW0Bits.fill(0);
            if (this._simdWasm) {
                this._simdWasm.m8.fill(0, 0x13000, 0x13000 + 8192);
            }
            const w8 = this._simdWasm ? this._simdWasm.m8 : null;
            const w0Bits = this._targetW0Bits;

            const addOne = (rawHex, meta = null) => {
                if (typeof rawHex !== 'string') return;
                const clean = rawHex.trim().toLowerCase().replace(/^0x/i, '');
                if (clean.length !== 40) return;
                if (!this._targetSet.has(clean)) {
                    this._targetSet.add(clean);
                    const w0 = parseInt(clean.slice(0, 8), 16) >>> 0;
                    if (w8) {
                        const b1 = w0 & 0xFFFF;
                        const b2 = (w0 >>> 16) & 0xFFFF;
                        w8[0x13000 + (b1 >> 3)] |= (1 << (b1 & 7));
                        w8[0x13000 + (b2 >> 3)] |= (1 << (b2 & 7));
                    }
                    const bA = w0 & 0x7FFFF;
                    const bB = (Math.imul(w0, 0x9E3779B1) >>> 13) & 0x7FFFF;
                    w0Bits[bA >>> 5] |= (1 << (bA & 31));
                    w0Bits[bB >>> 5] |= (1 << (bB & 31));
                }
                if (meta && !this._targetMetaMap.has(clean)) {
                    this._targetMetaMap.set(clean, meta);
                }
            };

            const ingest = (col) => {
                if (!col) return;
                if (col instanceof Map) {
                    col.forEach((val, key) => {
                        if (typeof key === 'string' && key.length >= 40) addOne(key, val);
                        else if (val && typeof val.targetHash160 === 'string') addOne(val.targetHash160, val);
                    });
                } else if (col instanceof Set || Array.isArray(col)) {
                    col.forEach((item) => {
                        if (typeof item === 'string') addOne(item, null);
                        else if (item && typeof item.targetHash160 === 'string') addOne(item.targetHash160, item);
                        else if (item && typeof item.h160 === 'string') addOne(item.h160, item);
                    });
                }
            };

            if (Array.isArray(targetsInput) && targetsInput.length > 0 && typeof targetsInput[0] !== 'string' && !(targetsInput[0] && (targetsInput[0].targetHash160 || targetsInput[0].h160))) {
                for (let i = 0; i < targetsInput.length; i++) ingest(targetsInput[i]);
            } else {
                ingest(targetsInput);
            }

            this._targetBloomLoaded = this._targetSet.size > 0;
            this._targetSig = sig || ('N:' + this._targetSet.size);
            return this._targetSet.size;
        }

        _sweepSimdBranch(px, py, baseK, maxPos, maxNeg, minKey, maxKey, enforceBounds, checkFn, fastBloom) {
            const { ex, m64, m32 } = this._simdWasm;
            writeWasmFe(m64, 0x00A0, px);
            writeWasmFe(m64, 0x00C0, py);
            if (ex.normal_prepare_inv(255) !== 1) return { status: -1, checked: 0 };
            const packed = ex.normal_sweep_511(255, maxPos, maxNeg);
            const checked = (packed >>> 16) & 0xFFFF;
            const matchCount = packed & 0xFFFF;
            if (matchCount === 0) return { status: 1, hit: false, checked };

            for (let m = 0; m < matchCount; m++) {
                const base32 = (0x15000 + m * 28) >> 2;
                const w0 = m32[base32 + 2] >>> 0;
                if (!this._hasW0L2(w0)) continue;
                const w1 = m32[base32 + 3] >>> 0;
                const w2 = m32[base32 + 4] >>> 0;
                const w3 = m32[base32 + 5] >>> 0;
                const w4 = m32[base32 + 6] >>> 0;
                if (fastBloom && typeof fastBloom.hasWords5 === 'function' && !fastBloom.hasWords5(w0, w1, w2, w3, w4)) {
                    continue;
                }
                const sOff = m32[base32];
                const dir  = m32[base32 + 1];
                const rawK = (sOff === 0) ? baseK : (dir === 0 ? (baseK + BigInt(sOff)) : (baseK - BigInt(sOff)));
                const hitKey = modN(rawK);
                if (hitKey === 0n) continue;
                if (enforceBounds && (hitKey < minKey || hitKey > maxKey)) continue;
                const hHex =
                    w0.toString(16).padStart(8, '0') +
                    w1.toString(16).padStart(8, '0') +
                    w2.toString(16).padStart(8, '0') +
                    w3.toString(16).padStart(8, '0') +
                    w4.toString(16).padStart(8, '0');
                if (this._targetSet.has(hHex)) {
                    if (typeof checkFn === 'function') {
                        const out20 = this._out20;
                        const ws = [w0, w1, w2, w3, w4];
                        for (let wi = 0; wi < 5; wi++) {
                            const wv = ws[wi];
                            const o = wi << 2;
                            out20[o]     = (wv >>> 24) & 0xFF;
                            out20[o + 1] = (wv >>> 16) & 0xFF;
                            out20[o + 2] = (wv >>> 8) & 0xFF;
                            out20[o + 3] = wv & 0xFF;
                        }
                        if (!checkFn(out20, hitKey, w0, hHex)) continue;
                    }
                    return {
                        status: 1,
                        hit: true,
                        solvedKey: hitKey,
                        matchedH160: hHex,
                        matchedTarget: this._targetMetaMap.get(hHex) || null,
                        checked
                    };
                }
            }
            return { status: 1, hit: false, checked };
        }

        _hash160(prefixByte, xBig) {
            if (this._wasm) {
                const { ex, m64, m32 } = this._wasm;
                writeWasmFe(m64, 0x0100, xBig);
                ex.sha256_rmd160_33(0x0100, prefixByte & 1);
                const out = this._out20;
                const base = 0x0580 >> 2;
                for (let i = 0; i < 5; i++) {
                    const w = m32[base + i];
                    const o = i << 2;
                    out[o] = (w >>> 24) & 0xFF;
                    out[o + 1] = (w >>> 16) & 0xFF;
                    out[o + 2] = (w >>> 8) & 0xFF;
                    out[o + 3] = w & 0xFF;
                }
                return out;
            }
            jsHash160Compressed33(prefixByte, xBig, this._out20);
            return this._out20;
        }

        /**
         * Scans a bidirectional block around `baseKey` (covers [baseKey - 64, baseKey + 64] via P ± iG).
         * Uses O(1) incremental point stepping across consecutive blocks (eliminates scalarMul overhead!).
         * `checkFn(h20Bytes, privKeyBigInt, w0Uint32)` should return true on a HIT.
         */
        scanBlock(baseKey, checkFn, options = {}) {
            const k0 = modN(baseKey);
            if (k0 === 0n) return { hit: false, keysChecked: 0 };
            const useGlv6x = options.enableGlv6x !== undefined ? options.enableGlv6x : this.enableGlv6x;
            const minKey = options.minKey !== undefined ? BigInt(options.minKey) : 1n;
            const maxKey = options.maxKey !== undefined ? BigInt(options.maxKey) : N - 1n;
            const b0Min = options.branch0Min !== undefined ? BigInt(options.branch0Min) : minKey;
            const b0Max = options.branch0Max !== undefined ? BigInt(options.branch0Max) : maxKey;

            if (this._simdWasm && this._targetBloomLoaded && !options.forceJsFallback) {
                let bx, by;
                if (this._simdCachedKey === k0) {
                    bx = this._simdCachedBx;
                    by = this._simdCachedBy;
                } else {
                    [bx, by] = scalarMul(k0);
                }
                const maxPos0 = b0Max >= k0 ? Math.min(255, Number(b0Max - k0)) : 0;
                const maxNeg0 = k0 >= b0Min ? Math.min(255, Number(k0 - b0Min)) : 0;
                const fastBloom = options.fastBloom || null;
                let checked = 0;

                const r0 = this._sweepSimdBranch(bx, by, k0, maxPos0, maxNeg0, b0Min, b0Max, true, checkFn, fastBloom);
                if (r0.status === 1) {
                    checked += r0.checked;
                    if (r0.hit) {
                        this.totalKeysChecked += checked;
                        return {
                            hit: true,
                            solvedKey: r0.solvedKey,
                            matchedH160: r0.matchedH160,
                            matchedTarget: r0.matchedTarget,
                            keysChecked: checked,
                            wasmBloom: true
                        };
                    }
                    if (useGlv6x) {
                        const negY = P - by;
                        const bx1 = (bx * BETA) % P;
                        const bx2 = (bx * BETA2) % P;
                        const kNeg = N - k0;
                        const kL1 = (LAMBDA * k0) % N;
                        const kL1Neg = N - kL1;
                        const kL2 = (LAMBDA2 * k0) % N;
                        const kL2Neg = N - kL2;
                        const enforceGlvBounds = Boolean(minKey > 1n || maxKey < (N - 1n));
                        const branches = [
                            [bx, negY, kNeg],
                            [bx1, by, kL1],
                            [bx1, negY, kL1Neg],
                            [bx2, by, kL2],
                            [bx2, negY, kL2Neg]
                        ];
                        for (let bi = 0; bi < 5; bi++) {
                            const [rx, ry, rk] = branches[bi];
                            const rb = this._sweepSimdBranch(rx, ry, rk, 255, 255, minKey, maxKey, enforceGlvBounds, checkFn, fastBloom);
                            if (rb.status !== 1) {
                                // Rare dx==0 edge case on a reflected branch: let JS path handle remaining check safely
                                checked = 0;
                                break;
                            }
                            checked += rb.checked;
                            if (rb.hit) {
                                this.totalKeysChecked += checked;
                                return {
                                    hit: true,
                                    solvedKey: rb.solvedKey,
                                    matchedH160: rb.matchedH160,
                                    matchedTarget: rb.matchedTarget,
                                    keysChecked: checked,
                                    wasmBloom: true
                                };
                            }
                        }
                    }
                    if (checked > 0) {
                        const nextK = modN(k0 + 511n);
                        const [nbx, nby] = this._fastPointAdd(bx, by, this.stride511X, this.stride511Y);
                        this._simdCachedKey = nextK;
                        this._simdCachedBx = nbx;
                        this._simdCachedBy = nby;
                        this.totalKeysChecked += checked;
                        return { hit: false, keysChecked: checked, nextBaseKey: nextK, wasmBloom: true };
                    }
                }
            }

            if (typeof checkFn !== 'function') {
                if (!SiriusGlv6xScanner._warnedNoCheckFn) {
                    SiriusGlv6xScanner._warnedNoCheckFn = true;
                    try { console.error('[SiriusGlv6x] SIMD çekirdeği yok ve checkFn verilmedi: hiçbir anahtar kontrol edilmedi.'); } catch (_) {}
                }
                return { hit: false, keysChecked: 0, error: 'NO_SIMD_NO_CHECKFN' };
            }

            let bx, by;
            if (this._cachedKey === k0) {
                bx = this._cachedBx;
                by = this._cachedBy;
            } else {
                [bx, by] = scalarMul(k0);
            }
            const B = this.batchSize;

            // Compute dx_i = stepX[i] - bx for i = 0..B-1 -> 1 modInv computes BOTH P + iG AND P - iG!
            for (let i = 0; i < B; i++) {
                let dx = this.stepX[i] - bx;
                if (dx < 0n) dx += P;
                this._dxBuf[i] = dx;
            }
            batchModInv(this._dxBuf, B, this._prodBuf, this._invBuf);

            let checked = 0;

            const testHash = (par, px, kVal) => {
                const h = this._hash160(par, px);
                checked++;
                const w0 = ((h[0] << 24) | (h[1] << 16) | (h[2] << 8) | h[3]) >>> 0;
                return checkFn(h, kVal, w0) ? kVal : null;
            };

            const testPoint = (px, py, kVal) => {
                const par = (py & 1n) === 0n ? 0x02 : 0x03;
                const oppPar = par === 0x02 ? 0x03 : 0x02;

                // 1) +P (kVal)
                if (kVal >= minKey && kVal <= maxKey) {
                    const r = testHash(par, px, kVal);
                    if (r !== null) return r;
                }
                if (useGlv6x) {
                    // 2) -P (N - kVal)
                    const negK = modN(N - kVal);
                    if (negK >= minKey && negK <= maxKey) {
                        const r = testHash(oppPar, px, negK);
                        if (r !== null) return r;
                    }
                    // 3) +λP & -λP (just 1 mul: x1 = β*x)
                    const x1 = (px * BETA) % P;
                    const k1 = modN(kVal * LAMBDA);
                    if (k1 >= minKey && k1 <= maxKey) {
                        const r = testHash(par, x1, k1);
                        if (r !== null) return r;
                    }
                    const nk1 = modN(N - k1);
                    if (nk1 >= minKey && nk1 <= maxKey) {
                        const r = testHash(oppPar, x1, nk1);
                        if (r !== null) return r;
                    }
                    // 4) +λ²P & -λ²P (just 1 mul: x2 = β²*x)
                    const x2 = (px * BETA2) % P;
                    const k2 = modN(kVal * LAMBDA2);
                    if (k2 >= minKey && k2 <= maxKey) {
                        const r = testHash(par, x2, k2);
                        if (r !== null) return r;
                    }
                    const nk2 = modN(N - k2);
                    if (nk2 >= minKey && nk2 <= maxKey) {
                        const r = testHash(oppPar, x2, nk2);
                        if (r !== null) return r;
                    }
                }
                return null;
            };

            // Test center point P = k0*G
            let hitKey = testPoint(bx, by, k0);
            if (hitKey !== null) { this.totalKeysChecked += checked; return { hit: true, solvedKey: hitKey, keysChecked: checked }; }

            // Test P + iG AND P - iG from the SAME invDx!
            for (let i = 0; i < B; i++) {
                const offset = BigInt(i + 1);
                const sx = this.stepX[i], sy = this.stepY[i];
                const invDx = this._invBuf[i];
                if (invDx === 0n) {
                    const [pxP, pyP] = pointAdd(bx, by, sx, sy);
                    if (pxP !== 0n || pyP !== 0n) {
                        hitKey = testPoint(pxP, pyP, modN(k0 + offset));
                        if (hitKey !== null) { this.totalKeysChecked += checked; return { hit: true, solvedKey: hitKey, keysChecked: checked }; }
                    }
                    const [pxM, pyM] = pointAdd(bx, by, sx, P - sy);
                    if (pxM !== 0n || pyM !== 0n) {
                        hitKey = testPoint(pxM, pyM, modN(k0 - offset));
                        if (hitKey !== null) { this.totalKeysChecked += checked; return { hit: true, solvedKey: hitKey, keysChecked: checked }; }
                    }
                    continue;
                }

                // P + (i+1)G
                let dyPlus = sy - by;
                if (dyPlus < 0n) dyPlus += P;
                const lamP = (dyPlus * invDx) % P;
                let nxP = (lamP * lamP - bx - sx) % P;
                if (nxP < 0n) nxP += P;
                let nyP = (lamP * (bx - nxP) - by) % P;
                if (nyP < 0n) nyP += P;
                hitKey = testPoint(nxP, nyP, modN(k0 + offset));
                if (hitKey !== null) { this.totalKeysChecked += checked; return { hit: true, solvedKey: hitKey, keysChecked: checked }; }

                // P - (i+1)G = P + (sx, P - sy) -> same dx = sx - bx, so SAME invDx!
                let dyMinus = (P - sy) - by;
                if (dyMinus < 0n) dyMinus += P;
                const lamM = (dyMinus * invDx) % P;
                let nxM = (lamM * lamM - bx - sx) % P;
                if (nxM < 0n) nxM += P;
                let nyM = (lamM * (bx - nxM) - by) % P;
                if (nyM < 0n) nyM += P;
                hitKey = testPoint(nxM, nyM, modN(k0 - offset));
                if (hitKey !== null) { this.totalKeysChecked += checked; return { hit: true, solvedKey: hitKey, keysChecked: checked }; }
            }

            const nextK = modN(k0 + BigInt(2 * B + 1));
            const [nbx, nby] = pointAdd(bx, by, this.strideX, this.strideY);
            this._cachedKey = nextK;
            this._cachedBx = nbx;
            this._cachedBy = nby;

            this.totalKeysChecked += checked;
            return { hit: false, keysChecked: checked, nextBaseKey: nextK };
        }
    }

    global.SiriusBSGSEngine = SiriusBSGSEngine;
    global.SiriusMultiTargetRhoEngine = SiriusMultiTargetRhoEngine;
    global.SiriusGlv6xScanner = SiriusGlv6xScanner;
    global.SiriusAltMath = { P, N, GX, GY, BETA, BETA2, LAMBDA, LAMBDA2, pointAdd, scalarMul, parsePubKeyHex, bytes20ToHex };
    global._SIRIUS_ALT_ENGINES_FACTORY = _siriusAltEnginesFactory;
})(typeof self !== 'undefined' ? self : (typeof window !== 'undefined' ? window : globalThis));
