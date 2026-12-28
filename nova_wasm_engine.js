(function _novaWasmEngineFactory(global) {
    'use strict';

    /**
     * NOVA-V2 Custom WebAssembly v128 SIMD Engine (Browser + Web Worker + Node)
     *
     * Pubkey-Free (HASH160-only) high-speed secp256k1 search engine:
     *  1. 4-Anchor SoA 10x26 Comba v128 SIMD field arithmetic (zero 19-diag spills, zero i64x2.mul).
     *  2. Zero-wasted-lane (B + 1) Montgomery batch inversion + WASM-resident anchor stepping.
     *  3. Zero-transpose in-register W[0..8] packing + zero-move register-rotated SHA-256.
     *  4. Sequential 7-round out2-pruned zero-folded RIPEMD-160 (<= 15 live XMM registers).
     */

    function ensure(cond, msg) {
        if (!cond) throw new Error(msg || 'NovaWasmEngine assertion failed');
    }

    const SECP_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2Fn;
    const SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141n;
    const GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798n;
    const GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8n;
    const SECP_BETA = 0x7ae96a2b657c07106e64479eac3434e99cf0497512f58995c1396c28719501een;
    const SECP_BETA2 = (SECP_BETA * SECP_BETA) % SECP_P;
    const SECP_LAMBDA = 0x5363ad4cc05c30e0a5261c028812645a122e22ea20816678df02967c1b23bd72n;
    const SECP_LAMBDA2 = (SECP_LAMBDA * SECP_LAMBDA) % SECP_N;

    const M26 = 0x3FFFFFF;
    const M22 = 0x03FFFFF;
    const TWO_P_LIMBS = [
        0x3FFFC2F * 2, 0x3FFFFBF * 2, 0x3FFFFFF * 2, 0x3FFFFFF * 2, 0x3FFFFFF * 2,
        0x3FFFFFF * 2, 0x3FFFFFF * 2, 0x3FFFFFF * 2, 0x3FFFFFF * 2, 0x03FFFFF * 2,
    ];
    const M29 = 0x1FFFFFFF;
    const M24 = 0x00FFFFFF;
    const TWO_P9 = [
        0x3FFFF85E, 0x3FFFFFEE, 0x3FFFFFFE, 0x3FFFFFFE, 0x3FFFFFFE,
        0x3FFFFFFE, 0x3FFFFFFE, 0x3FFFFFFE, 0x01FFFFFE,
    ];

    const SHA256_K = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    const SHA256_H0 = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];

    const RMD_ZL = [
        0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,
        7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8,
        3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12,
        1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2,
        4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13,
    ];
    const RMD_ZR = [
        5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12,
        6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2,
        15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13,
        8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14,
        12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11,
    ];
    const RMD_SL = [
        11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8,
        7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12,
        11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5,
        11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12,
        9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6,
    ];
    const RMD_SR = [
        8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6,
        9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11,
        9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5,
        15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8,
        8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11,
    ];
    const RMD_KL = [0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E];
    const RMD_KR = [0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0x00000000];
    const RMD_H0 = [0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0];

    // ======================= WASM Binary Encoding Helpers =======================
    const VALTYPE = { i32: 0x7F, i64: 0x7E, v128: 0x7B };

    function uleb(val) {
        const out = [];
        let v = val >>> 0;
        do {
            let b = v & 0x7F;
            v >>>= 7;
            if (v !== 0) b |= 0x80;
            out.push(b);
        } while (v !== 0);
        return out;
    }

    function sleb32(val) {
        const out = [];
        let v = val | 0;
        let more = true;
        while (more) {
            let b = v & 0x7F;
            v >>= 7;
            if ((v === 0 && (b & 0x40) === 0) || (v === -1 && (b & 0x40) !== 0)) {
                more = false;
            } else {
                b |= 0x80;
            }
            out.push(b);
        }
        return out;
    }

    function u32leBytes(val) {
        const u = val >>> 0;
        return [u & 0xFF, (u >>> 8) & 0xFF, (u >>> 16) & 0xFF, (u >>> 24) & 0xFF];
    }

    function u64leBytes(val) {
        const lo = Number(val & 0xFFFFFFFFn) >>> 0;
        const hi = Number((val >> 32n) & 0xFFFFFFFFn) >>> 0;
        return [...u32leBytes(lo), ...u32leBytes(hi)];
    }

    function sec(id, payload) {
        return [id, ...uleb(payload.length), ...payload];
    }

    function strBytes(s) {
        const out = [];
        for (let i = 0; i < s.length; i++) out.push(s.charCodeAt(i) & 0xFF);
        return [...uleb(out.length), ...out];
    }

    class WasmFuncBuilder {
        constructor(paramCount) {
            this.paramCount = paramCount;
            this.nextLocal = paramCount;
            this.localGroups = [];
            this.code = [];
        }

        allocLocal(type, count = 1) {
            const base = this.nextLocal;
            this.nextLocal += count;
            const last = this.localGroups[this.localGroups.length - 1];
            if (last && last.type === type) {
                last.count += count;
            } else {
                this.localGroups.push({ count, type });
            }
            return count === 1 ? base : Array.from({ length: count }, (_, i) => base + i);
        }

        simd(subOp, ...args) {
            this.code.push(0xFD, ...uleb(subOp), ...args);
        }

        localGet(idx) { this.code.push(0x20, ...uleb(idx)); }
        localSet(idx) { this.code.push(0x21, ...uleb(idx)); }
        localTee(idx) { this.code.push(0x22, ...uleb(idx)); }
        i32Const(val) { this.code.push(0x41, ...sleb32(val | 0)); }
        i32Load(off = 0, align = 2) { this.code.push(0x28, align, ...uleb(off)); }
        i64Load(off = 0, align = 3) { this.code.push(0x29, align, ...uleb(off)); }
        i32Store(off = 0, align = 2) { this.code.push(0x36, align, ...uleb(off)); }
        i64Store(off = 0, align = 3) { this.code.push(0x37, align, ...uleb(off)); }
        i32Eqz() { this.code.push(0x45); }
        i32Eq() { this.code.push(0x46); }
        i32Ne() { this.code.push(0x47); }
        i32LtU() { this.code.push(0x49); }
        i32GeS() { this.code.push(0x4E); }
        i64LtU() { this.code.push(0x54); }
        i32Add() { this.code.push(0x6A); }
        i32Sub() { this.code.push(0x6B); }
        i32Mul() { this.code.push(0x6C); }
        i32And() { this.code.push(0x71); }
        i32Or() { this.code.push(0x72); }
        i32Xor() { this.code.push(0x73); }
        i32Shl() { this.code.push(0x74); }
        i32ShrU() { this.code.push(0x76); }
        i64Add() { this.code.push(0x7C); }
        i64Sub() { this.code.push(0x7D); }
        i32GeU() { this.code.push(0x4F); }
        i64ExtendI32U() { this.code.push(0xAD); }
        call(fnIdx) { this.code.push(0x10, ...uleb(fnIdx)); }
        ifVoid() { this.code.push(0x04, 0x40); }
        elseOp() { this.code.push(0x05); }
        blockVoid() { this.code.push(0x02, 0x40); }
        loopVoid() { this.code.push(0x03, 0x40); }
        brIf(depth) { this.code.push(0x0D, ...uleb(depth)); }
        end() { this.code.push(0x0B); }
        br(depth) { this.code.push(0x0C, ...uleb(depth)); }

        vLoad(off = 0, align = 4) { this.simd(0x00, align, ...uleb(off)); }
        vStore(off = 0, align = 4) { this.simd(0x0B, align, ...uleb(off)); }
        vSplat32(val) { this.i32Const(val); this.simd(0x11); }
        vSplat32Dynamic() { this.simd(0x11); }
        vSplat64(valBig) {
            this.simd(0x0C, ...u64leBytes(valBig), ...u64leBytes(valBig));
        }
        vShuffle(lanes16) { this.simd(0x0D, ...lanes16); }
        vNot() { this.simd(0x4D); }
        vAnd() { this.simd(0x4E); }
        vOr() { this.simd(0x50); }
        vXor() { this.simd(0x51); }
        vBitselect() { this.simd(0x52); }
        i32x4Eq() { this.simd(0x37); }
        i32x4ExtractLane(lane) { this.simd(0x1B, lane & 3); }
        i32x4Bitmask() { this.simd(0xA4); }
        i32x4ShlImm(s) { this.i32Const(s); this.simd(0xAB); }
        i32x4ShrUImm(s) { this.i32Const(s); this.simd(0xAD); }
        i32x4Add() { this.simd(0xAE); }
        i32x4Sub() { this.simd(0xB1); }
        i64x2ShlImm(s) { this.i32Const(s); this.simd(0xCB); }
        i64x2ShrUImm(s) { this.i32Const(s); this.simd(0xCD); }
        i64x2Add() { this.simd(0xCE); }
        i64x2Sub() { this.simd(0xD1); }
        i64x2ExtMulLowU() { this.simd(0xDC); }
        i64x2ExtMulHighU() { this.simd(0xDD); }

        buildBody() {
            const localHeader = [
                ...uleb(this.localGroups.length),
                ...this.localGroups.flatMap((g) => [...uleb(g.count), g.type]),
            ];
            return [...localHeader, ...this.code, 0x0B];
        }
    }

    const PACK_LO_HI_SHUFFLE = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19, 24, 25, 26, 27];
    const BSWAP32_SHUFFLE = [3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12];

    function getMemoryLayout(batchB, multiTarget = false, orbitD6 = false) {
        ensure(batchB >= 16 && batchB <= 1024 && (batchB & (batchB - 1)) === 0, 'batchB must be power of 2 in [16..1024]');
        const FE4 = 160;
        const FE4_9 = 144;
        let off = 0;
        const alloc = (bytes) => {
            const cur = (off + 15) & ~15;
            off = cur + bytes;
            return cur;
        };

        const ANCHOR_X = alloc(FE4_9);
        const ANCHOR_Y = alloc(FE4_9);
        const ADV_X = alloc(FE4_9);
        const ADV_Y = alloc(FE4_9);

        const SCR_DY = alloc(FE4_9);
        const SCR_LAM = alloc(FE4_9);
        const SCR_NX = alloc(FE4_9);
        const SCR_NY = alloc(FE4_9);
        const SCR_DX_ADV = alloc(FE4_9);
        const SCR_ACC_INV = alloc(FE4_9);
        const SCR_INV_DX = alloc(FE4_9);
        const SCR_ADV_INV = alloc(FE4_9);
        const SCR_DY_M = alloc(FE4_9);
        const SCR_LAM_M = alloc(FE4_9);
        const SCR_NX_M = alloc(FE4_9);
        const SCR_NY_M = alloc(FE4_9);
        const SCR_TMP0 = alloc(FE4_9);
        const SCR_TMP1 = alloc(FE4_9);

        const INV_X2 = alloc(FE4);
        const INV_X3 = alloc(FE4);
        const INV_X6 = alloc(FE4);
        const INV_X9 = alloc(FE4);
        const INV_X11 = alloc(FE4);
        const INV_X22 = alloc(FE4);
        const INV_X44 = alloc(FE4);
        const INV_X88 = alloc(FE4);
        const INV_X176 = alloc(FE4);
        const INV_X220 = alloc(FE4);
        const INV_X223 = alloc(FE4);
        const INV_ACC = alloc(FE4);

        const UT_A = alloc(FE4);
        const UT_B = alloc(FE4);
        const UT_OUT = alloc(FE4);
        const UT_PFX = alloc(16);

        const MAX_MATCHES = multiTarget ? 4096 : 256;
        const MATCH_BUF = alloc(MAX_MATCHES * 16);
        const BLOOM_BYTES = multiTarget ? 524288 : 0;
        const BLOOM_BUF = multiTarget ? alloc(BLOOM_BYTES) : 0;
        const GX_TABLE = alloc(batchB * 36);
        const GY_TABLE = alloc(batchB * 36);
        const DX_BUF = alloc((batchB + 1) * FE4_9);
        const PROD_BUF = alloc((batchB + 1) * FE4_9);
        const SCR_NX_B1 = orbitD6 ? alloc(FE4_9) : 0;
        const SCR_NX_B2 = orbitD6 ? alloc(FE4_9) : 0;
        const CONST_BETA = orbitD6 ? alloc(FE4_9) : 0;
        const CONST_BETA2 = orbitD6 ? alloc(FE4_9) : 0;
        const TOTAL_BYTES = off;

        return {
            batchB, FE4, FE4_9, multiTarget: Boolean(multiTarget), orbitD6: Boolean(orbitD6),
            MAX_MATCHES, BLOOM_BUF, BLOOM_BYTES,
            ANCHOR_X, ANCHOR_Y, ADV_X, ADV_Y,
            SCR_DY, SCR_LAM, SCR_NX, SCR_NY, SCR_DX_ADV, SCR_ACC_INV,
            SCR_INV_DX, SCR_ADV_INV, SCR_DY_M, SCR_LAM_M, SCR_NX_M, SCR_NY_M,
            SCR_TMP0, SCR_TMP1, SCR_NX_B1, SCR_NX_B2, CONST_BETA, CONST_BETA2,
            INV_X2, INV_X3, INV_X6, INV_X9, INV_X11, INV_X22, INV_X44,
            INV_X88, INV_X176, INV_X220, INV_X223, INV_ACC,
            UT_A, UT_B, UT_OUT, UT_PFX,
            MATCH_BUF, GX_TABLE, GY_TABLE, DX_BUF, PROD_BUF, TOTAL_BYTES,
        };
    }

    function emitFold10Limbs(fb, limbs, cLocal, tmp1, tmp2) {
        const m26 = fb.allocLocal(VALTYPE.v128);
        const m22 = fb.allocLocal(VALTYPE.v128);
        fb.vSplat32(M26); fb.localSet(m26);
        fb.vSplat32(M22); fb.localSet(m22);

        fb.localGet(limbs[0]); fb.localGet(m26); fb.vAnd();
        fb.localGet(limbs[0]); fb.i32x4ShrUImm(26); fb.localSet(cLocal);
        fb.localSet(limbs[0]);

        for (let i = 1; i < 9; i++) {
            fb.localGet(limbs[i]); fb.localGet(cLocal); fb.i32x4Add();
            fb.localTee(tmp1); fb.localGet(m26); fb.vAnd(); fb.localSet(limbs[i]);
            fb.localGet(tmp1); fb.i32x4ShrUImm(26); fb.localSet(cLocal);
        }

        fb.localGet(limbs[9]); fb.localGet(cLocal); fb.i32x4Add();
        fb.localTee(tmp1); fb.localGet(m22); fb.vAnd(); fb.localSet(limbs[9]);
        fb.localGet(tmp1); fb.i32x4ShrUImm(22); fb.localSet(cLocal);

        fb.localGet(limbs[0]); fb.localGet(cLocal); fb.vSplat32(977); fb.simd(0xB5); fb.i32x4Add();
        fb.localTee(tmp1); fb.localGet(m26); fb.vAnd(); fb.localSet(limbs[0]);

        fb.localGet(limbs[1]); fb.localGet(cLocal); fb.i32x4ShlImm(6); fb.i32x4Add();
        fb.localGet(tmp1); fb.i32x4ShrUImm(26); fb.i32x4Add();
        fb.localTee(tmp1); fb.localGet(m26); fb.vAnd(); fb.localSet(limbs[1]);
        fb.localGet(tmp1); fb.i32x4ShrUImm(26); fb.localSet(cLocal);

        for (let i = 2; i < 9; i++) {
            fb.localGet(limbs[i]); fb.localGet(cLocal); fb.i32x4Add();
            fb.localTee(tmp1); fb.localGet(m26); fb.vAnd(); fb.localSet(limbs[i]);
            fb.localGet(tmp1); fb.i32x4ShrUImm(26); fb.localSet(cLocal);
        }

        fb.localGet(limbs[9]); fb.localGet(cLocal); fb.i32x4Add();
        fb.localTee(tmp1); fb.localGet(m22); fb.vAnd(); fb.localSet(limbs[9]);
        fb.localGet(tmp1); fb.i32x4ShrUImm(22); fb.localSet(cLocal);

        fb.localGet(limbs[0]); fb.localGet(cLocal); fb.vSplat32(977); fb.simd(0xB5); fb.i32x4Add();
        fb.localTee(tmp1); fb.localGet(m26); fb.vAnd(); fb.localSet(limbs[0]);

        fb.localGet(limbs[1]); fb.localGet(cLocal); fb.i32x4ShlImm(6); fb.i32x4Add();
        fb.localGet(tmp1); fb.i32x4ShrUImm(26); fb.i32x4Add();
        fb.localTee(tmp2); fb.localGet(m26); fb.vAnd(); fb.localSet(limbs[1]);

        fb.localGet(limbs[2]); fb.localGet(tmp2); fb.i32x4ShrUImm(26); fb.i32x4Add(); fb.localSet(limbs[2]);
    }

    function buildFeAddSub(isSub) {
        const fb = new WasmFuncBuilder(3);
        const limbs = fb.allocLocal(VALTYPE.v128, 10);
        const c = fb.allocLocal(VALTYPE.v128);
        const t1 = fb.allocLocal(VALTYPE.v128);
        const t2 = fb.allocLocal(VALTYPE.v128);

        for (let i = 0; i < 10; i++) {
            if (isSub) {
                fb.vSplat32(TWO_P_LIMBS[i]);
                fb.localGet(0); fb.vLoad(i * 16); fb.i32x4Add();
                fb.localGet(1); fb.vLoad(i * 16); fb.i32x4Sub();
                fb.localSet(limbs[i]);
            } else {
                fb.localGet(0); fb.vLoad(i * 16);
                fb.localGet(1); fb.vLoad(i * 16);
                fb.i32x4Add();
                fb.localSet(limbs[i]);
            }
        }
        emitFold10Limbs(fb, limbs, c, t1, t2);
        for (let i = 0; i < 10; i++) {
            fb.localGet(2); fb.localGet(limbs[i]); fb.vStore(i * 16);
        }
        return fb.buildBody();
    }

    function buildFeNorm() {
        const fb = new WasmFuncBuilder(2);
        const a = fb.allocLocal(VALTYPE.v128, 10);
        const t = fb.allocLocal(VALTYPE.v128, 10);
        const m26 = fb.allocLocal(VALTYPE.v128);
        const c = fb.allocLocal(VALTYPE.v128);
        const mask = fb.allocLocal(VALTYPE.v128);

        fb.vSplat32(M26); fb.localSet(m26);
        for (let i = 0; i < 10; i++) {
            fb.localGet(0); fb.vLoad(i * 16); fb.localSet(a[i]);
        }

        fb.localGet(a[0]); fb.vSplat32(977); fb.i32x4Add();
        fb.localTee(c); fb.localGet(m26); fb.vAnd(); fb.localSet(t[0]);

        fb.localGet(a[1]); fb.vSplat32(64); fb.i32x4Add();
        fb.localGet(c); fb.i32x4ShrUImm(26); fb.i32x4Add();
        fb.localTee(c); fb.localGet(m26); fb.vAnd(); fb.localSet(t[1]);

        for (let i = 2; i < 9; i++) {
            fb.localGet(a[i]); fb.localGet(c); fb.i32x4ShrUImm(26); fb.i32x4Add();
            fb.localTee(c); fb.localGet(m26); fb.vAnd(); fb.localSet(t[i]);
        }

        fb.localGet(a[9]); fb.localGet(c); fb.i32x4ShrUImm(26); fb.i32x4Add();
        fb.localTee(t[9]);
        fb.i32x4ShrUImm(22); fb.localSet(c);
        fb.vSplat32(0); fb.localGet(c); fb.i32x4Sub(); fb.localSet(mask);

        fb.localGet(t[9]); fb.vSplat32(M22); fb.vAnd(); fb.localSet(t[9]);

        for (let i = 0; i < 10; i++) {
            fb.localGet(1); fb.localGet(t[i]); fb.localGet(a[i]); fb.localGet(mask);
            fb.vBitselect(); fb.vStore(i * 16);
        }
        return fb.buildBody();
    }

    function emitMul15632(fb, xLocal) {
        fb.localGet(xLocal); fb.i64x2ShlImm(14);
        fb.localGet(xLocal); fb.i64x2ShlImm(4);
        fb.i64x2Add();
        fb.localGet(xLocal); fb.i64x2ShlImm(9);
        fb.localGet(xLocal); fb.i64x2ShlImm(8);
        fb.i64x2Add();
        fb.i64x2Sub();
    }

    function emitMul977(fb, cLocal) {
        fb.localGet(cLocal); fb.i64x2ShlImm(10);
        fb.localGet(cLocal); fb.i64x2ShlImm(4);
        fb.i64x2Add();
        fb.localGet(cLocal);
        fb.i64x2Add();
        fb.localGet(cLocal); fb.i64x2ShlImm(6);
        fb.i64x2Sub();
    }

    function emitCombaTopCarry(fb, res, c, t, m26, m22) {
        for (let pass = 0; pass < 2; pass++) {
            fb.localGet(res[0]); emitMul977(fb, c); fb.i64x2Add();
            fb.localTee(t); fb.localGet(m26); fb.vAnd(); fb.localSet(res[0]);

            fb.localGet(res[1]); fb.localGet(c); fb.i64x2ShlImm(6); fb.i64x2Add();
            fb.localGet(t); fb.i64x2ShrUImm(26); fb.i64x2Add();
            fb.localTee(t); fb.localGet(m26); fb.vAnd(); fb.localSet(res[1]);

            if (pass === 0) {
                fb.localGet(t); fb.i64x2ShrUImm(26); fb.localSet(c);
                for (let i = 2; i < 9; i++) {
                    fb.localGet(res[i]); fb.localGet(c); fb.i64x2Add();
                    fb.localTee(t); fb.localGet(m26); fb.vAnd(); fb.localSet(res[i]);
                    fb.localGet(t); fb.i64x2ShrUImm(26); fb.localSet(c);
                }
                fb.localGet(res[9]); fb.localGet(c); fb.i64x2Add();
                fb.localTee(t); fb.localGet(m22); fb.vAnd(); fb.localSet(res[9]);
                fb.localGet(t); fb.i64x2ShrUImm(22); fb.localSet(c);
            } else {
                fb.localGet(res[2]); fb.localGet(t); fb.i64x2ShrUImm(26); fb.i64x2Add(); fb.localSet(res[2]);
            }
        }
    }

    function buildFeMul() {
        const fb = new WasmFuncBuilder(3);
        const a = fb.allocLocal(VALTYPE.v128, 10);
        const b = fb.allocLocal(VALTYPE.v128, 10);
        const h = fb.allocLocal(VALTYPE.v128, 10);
        const resLo = fb.allocLocal(VALTYPE.v128, 10);
        const resHi = fb.allocLocal(VALTYPE.v128, 10);
        const acc = fb.allocLocal(VALTYPE.v128);
        const c = fb.allocLocal(VALTYPE.v128);
        const t = fb.allocLocal(VALTYPE.v128);
        const m26 = fb.allocLocal(VALTYPE.v128);
        const m22 = fb.allocLocal(VALTYPE.v128);

        fb.vSplat64(BigInt(M26)); fb.localSet(m26);
        fb.vSplat64(BigInt(M22)); fb.localSet(m22);

        for (let i = 0; i < 10; i++) {
            fb.localGet(0); fb.vLoad(i * 16); fb.localSet(a[i]);
            fb.localGet(1); fb.vLoad(i * 16); fb.localSet(b[i]);
        }

        for (let pass = 0; pass < 2; pass++) {
            const extMul = () => {
                if (pass === 0) fb.i64x2ExtMulLowU();
                else fb.i64x2ExtMulHighU();
            };
            const outRes = pass === 0 ? resLo : resHi;

            for (let m = 0; m < 9; m++) {
                const k = 10 + m;
                let hasAcc = false;
                if (m > 0) { fb.localGet(c); hasAcc = true; }
                for (let i = k - 9; i < 10; i++) {
                    fb.localGet(a[i]); fb.localGet(b[k - i]); extMul();
                    if (hasAcc) fb.i64x2Add();
                    else hasAcc = true;
                }
                fb.localTee(acc); fb.localGet(m26); fb.vAnd(); fb.localSet(h[m]);
                fb.localGet(acc); fb.i64x2ShrUImm(26); fb.localSet(c);
            }
            fb.localGet(c); fb.localSet(h[9]);

            for (let k = 0; k < 10; k++) {
                let hasAcc = false;
                if (k > 0) { fb.localGet(c); hasAcc = true; }
                for (let i = 0; i <= k; i++) {
                    fb.localGet(a[i]); fb.localGet(b[k - i]); extMul();
                    if (hasAcc) fb.i64x2Add();
                    else hasAcc = true;
                }
                if (k === 0) {
                    emitMul15632(fb, h[0]); fb.i64x2Add();
                    emitMul15632(fb, h[9]); fb.i64x2ShlImm(10); fb.i64x2Add();
                } else if (k < 9) {
                    emitMul15632(fb, h[k]); fb.i64x2Add();
                    fb.localGet(h[k - 1]); fb.i64x2ShlImm(10); fb.i64x2Add();
                    if (k === 1) { fb.localGet(h[9]); fb.i64x2ShlImm(20); fb.i64x2Add(); }
                } else {
                    emitMul15632(fb, h[9]); fb.i64x2Add();
                    fb.localGet(h[8]); fb.i64x2ShlImm(10); fb.i64x2Add();
                }
                fb.localTee(acc); fb.localGet(k < 9 ? m26 : m22); fb.vAnd(); fb.localSet(outRes[k]);
                fb.localGet(acc); fb.i64x2ShrUImm(k < 9 ? 26 : 22); fb.localSet(c);
            }
            emitCombaTopCarry(fb, outRes, c, t, m26, m22);
        }

        for (let k = 0; k < 10; k++) {
            fb.localGet(2); fb.localGet(resLo[k]); fb.localGet(resHi[k]);
            fb.vShuffle(PACK_LO_HI_SHUFFLE); fb.vStore(k * 16);
        }
        return fb.buildBody();
    }

    function buildFeSqr() {
        const fb = new WasmFuncBuilder(2);
        const a = fb.allocLocal(VALTYPE.v128, 10);
        const h = fb.allocLocal(VALTYPE.v128, 10);
        const resLo = fb.allocLocal(VALTYPE.v128, 10);
        const resHi = fb.allocLocal(VALTYPE.v128, 10);
        const acc = fb.allocLocal(VALTYPE.v128);
        const c = fb.allocLocal(VALTYPE.v128);
        const t = fb.allocLocal(VALTYPE.v128);
        const m26 = fb.allocLocal(VALTYPE.v128);
        const m22 = fb.allocLocal(VALTYPE.v128);

        fb.vSplat64(BigInt(M26)); fb.localSet(m26);
        fb.vSplat64(BigInt(M22)); fb.localSet(m22);

        for (let i = 0; i < 10; i++) {
            fb.localGet(0); fb.vLoad(i * 16); fb.localSet(a[i]);
        }

        for (let pass = 0; pass < 2; pass++) {
            const extMul = () => {
                if (pass === 0) fb.i64x2ExtMulLowU();
                else fb.i64x2ExtMulHighU();
            };
            const outRes = pass === 0 ? resLo : resHi;

            const emitDiagSqr = (k, iStart) => {
                const iEnd = (k - 1) >> 1;
                let hasAcc = false;
                for (let i = iStart; i <= iEnd; i++) {
                    fb.localGet(a[i]); fb.localGet(a[k - i]); extMul();
                    if (hasAcc) fb.i64x2Add();
                    else hasAcc = true;
                }
                if (hasAcc) fb.i64x2ShlImm(1);
                if ((k & 1) === 0) {
                    const mid = k >> 1;
                    fb.localGet(a[mid]); fb.localGet(a[mid]); extMul();
                    if (hasAcc) fb.i64x2Add();
                }
            };

            for (let m = 0; m < 9; m++) {
                const k = 10 + m;
                emitDiagSqr(k, k - 9);
                if (m > 0) { fb.localGet(c); fb.i64x2Add(); }
                fb.localTee(acc); fb.localGet(m26); fb.vAnd(); fb.localSet(h[m]);
                fb.localGet(acc); fb.i64x2ShrUImm(26); fb.localSet(c);
            }
            fb.localGet(c); fb.localSet(h[9]);

            for (let k = 0; k < 10; k++) {
                emitDiagSqr(k, 0);
                if (k > 0) { fb.localGet(c); fb.i64x2Add(); }
                if (k === 0) {
                    emitMul15632(fb, h[0]); fb.i64x2Add();
                    emitMul15632(fb, h[9]); fb.i64x2ShlImm(10); fb.i64x2Add();
                } else if (k < 9) {
                    emitMul15632(fb, h[k]); fb.i64x2Add();
                    fb.localGet(h[k - 1]); fb.i64x2ShlImm(10); fb.i64x2Add();
                    if (k === 1) { fb.localGet(h[9]); fb.i64x2ShlImm(20); fb.i64x2Add(); }
                } else {
                    emitMul15632(fb, h[9]); fb.i64x2Add();
                    fb.localGet(h[8]); fb.i64x2ShlImm(10); fb.i64x2Add();
                }
                fb.localTee(acc); fb.localGet(k < 9 ? m26 : m22); fb.vAnd(); fb.localSet(outRes[k]);
                fb.localGet(acc); fb.i64x2ShrUImm(k < 9 ? 26 : 22); fb.localSet(c);
            }
            emitCombaTopCarry(fb, outRes, c, t, m26, m22);
        }

        for (let k = 0; k < 10; k++) {
            fb.localGet(1); fb.localGet(resLo[k]); fb.localGet(resHi[k]);
            fb.vShuffle(PACK_LO_HI_SHUFFLE); fb.vStore(k * 16);
        }
        return fb.buildBody();
    }

    function buildFeInv(mem, fnIdx) {
        const fb = new WasmFuncBuilder(2);
        const loopI = fb.allocLocal(VALTYPE.i32);

        const sqrN = (srcPtr, n, dstPtr) => {
            if (n === 1) { fb.i32Const(srcPtr); fb.i32Const(dstPtr); fb.call(fnIdx.fe_sqr4); return; }
            fb.i32Const(srcPtr); fb.i32Const(dstPtr); fb.call(fnIdx.fe_sqr4);
            if (n === 2) { fb.i32Const(dstPtr); fb.i32Const(dstPtr); fb.call(fnIdx.fe_sqr4); return; }
            fb.i32Const(n - 1); fb.localSet(loopI);
            fb.loopVoid();
            fb.i32Const(dstPtr); fb.i32Const(dstPtr); fb.call(fnIdx.fe_sqr4);
            fb.localGet(loopI); fb.i32Const(1); fb.i32Sub(); fb.localTee(loopI);
            fb.brIf(0);
            fb.end();
        };

        const mul = (aPtr, bPtr, dstPtr) => {
            fb.i32Const(aPtr); fb.i32Const(bPtr); fb.i32Const(dstPtr); fb.call(fnIdx.fe_mul4);
        };

        fb.localGet(0); fb.i32Const(mem.INV_ACC); fb.call(fnIdx.fe_sqr4);
        fb.i32Const(mem.INV_ACC); fb.localGet(0); fb.i32Const(mem.INV_X2); fb.call(fnIdx.fe_mul4);
        sqrN(mem.INV_X2, 1, mem.INV_ACC);
        fb.i32Const(mem.INV_ACC); fb.localGet(0); fb.i32Const(mem.INV_X3); fb.call(fnIdx.fe_mul4);
        sqrN(mem.INV_X3, 3, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X3, mem.INV_X6);
        sqrN(mem.INV_X6, 3, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X3, mem.INV_X9);
        sqrN(mem.INV_X9, 2, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X2, mem.INV_X11);
        sqrN(mem.INV_X11, 11, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X11, mem.INV_X22);
        sqrN(mem.INV_X22, 22, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X22, mem.INV_X44);
        sqrN(mem.INV_X44, 44, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X44, mem.INV_X88);
        sqrN(mem.INV_X88, 88, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X88, mem.INV_X176);
        sqrN(mem.INV_X176, 44, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X44, mem.INV_X220);
        sqrN(mem.INV_X220, 3, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X3, mem.INV_X223);
        sqrN(mem.INV_X223, 23, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X22, mem.INV_ACC);
        sqrN(mem.INV_ACC, 5, mem.INV_ACC);
        fb.i32Const(mem.INV_ACC); fb.localGet(0); fb.i32Const(mem.INV_ACC); fb.call(fnIdx.fe_mul4);
        sqrN(mem.INV_ACC, 3, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X2, mem.INV_ACC);
        sqrN(mem.INV_ACC, 2, mem.INV_ACC);
        fb.i32Const(mem.INV_ACC); fb.localGet(0); fb.localGet(1); fb.call(fnIdx.fe_mul4);

        return fb.buildBody();
    }

    function emitPackPubToW(fb, xPtrLocal, pfxVecLocal, W, tHi, tLo) {
        fb.localGet(xPtrLocal); fb.vLoad(9 * 16); fb.localSet(tHi);
        fb.localGet(xPtrLocal); fb.vLoad(8 * 16); fb.localSet(tLo);
        fb.localGet(pfxVecLocal); fb.i32x4ShlImm(24);
        fb.localGet(tHi); fb.i32x4ShlImm(2); fb.vOr();
        fb.localGet(tLo); fb.i32x4ShrUImm(24); fb.vOr();
        fb.localSet(W[0]);

        fb.localGet(tLo); fb.i32x4ShlImm(8);
        fb.localGet(xPtrLocal); fb.vLoad(7 * 16); fb.localTee(tHi);
        fb.i32x4ShrUImm(18); fb.vOr(); fb.localSet(W[1]);

        fb.localGet(tHi); fb.i32x4ShlImm(14);
        fb.localGet(xPtrLocal); fb.vLoad(6 * 16); fb.localTee(tLo);
        fb.i32x4ShrUImm(12); fb.vOr(); fb.localSet(W[2]);

        fb.localGet(tLo); fb.i32x4ShlImm(20);
        fb.localGet(xPtrLocal); fb.vLoad(5 * 16); fb.localTee(tHi);
        fb.i32x4ShrUImm(6); fb.vOr(); fb.localSet(W[3]);

        fb.localGet(tHi); fb.i32x4ShlImm(26);
        fb.localGet(xPtrLocal); fb.vLoad(4 * 16); fb.vOr(); fb.localSet(W[4]);

        fb.localGet(xPtrLocal); fb.vLoad(3 * 16); fb.i32x4ShlImm(6);
        fb.localGet(xPtrLocal); fb.vLoad(2 * 16); fb.localTee(tLo);
        fb.i32x4ShrUImm(20); fb.vOr(); fb.localSet(W[5]);

        fb.localGet(tLo); fb.i32x4ShlImm(12);
        fb.localGet(xPtrLocal); fb.vLoad(1 * 16); fb.localTee(tHi);
        fb.i32x4ShrUImm(14); fb.vOr(); fb.localSet(W[6]);

        fb.localGet(tHi); fb.i32x4ShlImm(18);
        fb.localGet(xPtrLocal); fb.vLoad(0 * 16); fb.localTee(tLo);
        fb.i32x4ShrUImm(8); fb.vOr(); fb.localSet(W[7]);

        fb.localGet(tLo); fb.i32x4ShlImm(24);
        fb.vSplat32(0x00800000); fb.vOr(); fb.localSet(W[8]);
    }

    function emitRor32Vec(fb, localIdx, r) {
        fb.localGet(localIdx); fb.i32x4ShrUImm(r);
        fb.localGet(localIdx); fb.i32x4ShlImm(32 - r);
        fb.vOr();
    }

    function emitRol32Vec(fb, localIdx, s) {
        fb.localGet(localIdx); fb.i32x4ShlImm(s);
        fb.localGet(localIdx); fb.i32x4ShrUImm(32 - s);
        fb.vOr();
    }

    function createHashStream(fb, W, st, targetW2AdjLocal, temps, mem = null) {
        const wMeta = new Array(16).fill(null);
        for (let i = 9; i <= 14; i++) wMeta[i] = 0;
        wMeta[15] = 264;

        const { tmp1, tmp2, t1, t2 } = temps;
        const X = W.slice(0, 8);
        const X_CONST = { 8: 0x80, 9: 0, 10: 0, 11: 0, 12: 0, 13: 0, 14: 256, 15: 0 };

        let shaSt = [...st];
        let rmdRegs = st.slice(0, 5);
        const eLeftSave = st[5];

        const initSha = () => {
            shaSt = [...st];
            for (let i = 0; i < 8; i++) {
                fb.vSplat32(SHA256_H0[i] | 0);
                fb.localSet(shaSt[i]);
            }
        };

        const shaRound = (t) => {
            const slot = t & 15;
            let wConst = wMeta[slot];
            if (t >= 16) {
                const m2 = wMeta[(t - 2) & 15];
                const m7 = wMeta[(t - 7) & 15];
                const m15 = wMeta[(t - 15) & 15];
                const m16 = wMeta[(t - 16) & 15];

                if (m2 !== null && m7 !== null && m15 !== null && m16 !== null) {
                    const ror = (x, n) => ((x >>> n) | (x << (32 - n))) >>> 0;
                    const s0v = ror(m15, 7) ^ ror(m15, 18) ^ (m15 >>> 3);
                    const s1v = ror(m2, 17) ^ ror(m2, 19) ^ (m2 >>> 10);
                    wConst = (s1v + m7 + s0v + m16) | 0;
                    wMeta[slot] = wConst;
                } else {
                    wConst = null;
                    wMeta[slot] = null;
                    let hasAcc = false;
                    const accAdd = () => { if (hasAcc) fb.i32x4Add(); else hasAcc = true; };
                    if (m16 !== 0) {
                        if (m16 !== null) fb.vSplat32(m16);
                        else fb.localGet(W[(t - 16) & 15]);
                        accAdd();
                    }
                    if (m15 !== 0) {
                        if (m15 !== null) {
                            const ror = (x, n) => ((x >>> n) | (x << (32 - n))) >>> 0;
                            fb.vSplat32((ror(m15, 7) ^ ror(m15, 18) ^ (m15 >>> 3)) | 0);
                        } else {
                            const idx15 = W[(t - 15) & 15];
                            emitRor32Vec(fb, idx15, 7);
                            emitRor32Vec(fb, idx15, 18);
                            fb.vXor();
                            fb.localGet(idx15); fb.i32x4ShrUImm(3);
                            fb.vXor();
                        }
                        accAdd();
                    }
                    if (m7 !== 0) {
                        if (m7 !== null) fb.vSplat32(m7);
                        else fb.localGet(W[(t - 7) & 15]);
                        accAdd();
                    }
                    if (m2 !== 0) {
                        if (m2 !== null) {
                            const ror = (x, n) => ((x >>> n) | (x << (32 - n))) >>> 0;
                            fb.vSplat32((ror(m2, 17) ^ ror(m2, 19) ^ (m2 >>> 10)) | 0);
                        } else {
                            const idx2 = W[(t - 2) & 15];
                            emitRor32Vec(fb, idx2, 17);
                            emitRor32Vec(fb, idx2, 19);
                            fb.vXor();
                            fb.localGet(idx2); fb.i32x4ShrUImm(10);
                            fb.vXor();
                        }
                        accAdd();
                    }
                    if (!hasAcc) fb.vSplat32(0);
                    fb.localSet(W[slot]);
                }
            }

            const [a, b, c, d, e, f, g, h] = shaSt;
            emitRor32Vec(fb, e, 6);
            emitRor32Vec(fb, e, 11);
            fb.vXor();
            emitRor32Vec(fb, e, 25);
            fb.vXor();
            fb.localGet(f); fb.localGet(g); fb.localGet(e); fb.vBitselect();
            fb.i32x4Add();
            fb.localGet(h);
            fb.i32x4Add();
            if (wConst !== null) {
                fb.vSplat32((SHA256_K[t] + wConst) | 0);
                fb.i32x4Add();
            } else {
                fb.vSplat32(SHA256_K[t] | 0);
                fb.i32x4Add();
                fb.localGet(W[slot]);
                fb.i32x4Add();
            }
            fb.localSet(t1);

            emitRor32Vec(fb, a, 2);
            emitRor32Vec(fb, a, 13);
            fb.vXor();
            emitRor32Vec(fb, a, 22);
            fb.vXor();
            fb.localGet(c); fb.localGet(b);
            fb.localGet(a); fb.localGet(b); fb.vXor();
            fb.vBitselect();
            fb.i32x4Add();
            fb.localSet(t2);

            fb.localGet(d); fb.localGet(t1); fb.i32x4Add(); fb.localSet(d);
            fb.localGet(t1); fb.localGet(t2); fb.i32x4Add(); fb.localSet(h);
            shaSt = [h, a, b, c, d, e, f, g];
        };

        const finishShaToX = () => {
            for (let i = 0; i < 8; i++) {
                fb.vSplat32(SHA256_H0[i] | 0);
                fb.localGet(shaSt[i]);
                fb.i32x4Add();
                fb.localTee(tmp1);
                fb.localGet(tmp1);
                fb.vShuffle(BSWAP32_SHUFFLE);
                fb.localSet(X[i]);
            }
        };

        const emitRmdFn = (fnId, x, y, z) => {
            if (fnId === 0) {
                fb.localGet(x); fb.localGet(y); fb.vXor(); fb.localGet(z); fb.vXor();
            } else if (fnId === 1) {
                fb.localGet(y); fb.localGet(z); fb.localGet(x); fb.vBitselect();
            } else if (fnId === 2) {
                fb.localGet(x); fb.localGet(y); fb.vNot(); fb.vOr(); fb.localGet(z); fb.vXor();
            } else if (fnId === 3) {
                fb.localGet(x); fb.localGet(y); fb.localGet(z); fb.vBitselect();
            } else {
                fb.localGet(x); fb.localGet(y); fb.localGet(z); fb.vNot(); fb.vOr(); fb.vXor();
            }
        };

        const initRmdSide = () => {
            rmdRegs = st.slice(0, 5);
            for (let i = 0; i < 5; i++) {
                fb.vSplat32(RMD_H0[i] | 0);
                fb.localSet(rmdRegs[i]);
            }
        };

        const emitRmdOneSide = (j, isRight, hoistedPhase = -1) => {
            const [a, b, c, d, e] = rmdRegs;
            const phase = Math.floor(j / 16);
            const fnId = isRight ? (4 - phase) : phase;
            const zIdx = isRight ? RMD_ZR[j] : RMD_ZL[j];
            const s = isRight ? RMD_SR[j] : RMD_SL[j];
            const kVal = isRight ? RMD_KR[phase] : RMD_KL[phase];
            const xConst = X_CONST[zIdx];

            fb.localGet(a);
            emitRmdFn(fnId, b, c, d);
            fb.i32x4Add();

            if (xConst !== undefined) {
                const folded = (xConst + kVal) | 0;
                if (folded !== 0) {
                    fb.vSplat32(folded);
                    fb.i32x4Add();
                }
            } else {
                fb.localGet(X[zIdx]);
                fb.i32x4Add();
                if (kVal !== 0) {
                    if (hoistedPhase === phase) fb.localGet(tmp1);
                    else fb.vSplat32(kVal | 0);
                    fb.i32x4Add();
                }
            }

            fb.localSet(tmp2);
            emitRol32Vec(fb, tmp2, s);
            fb.localGet(e);
            fb.i32x4Add();
            fb.localSet(a);

            emitRol32Vec(fb, c, 10);
            fb.localSet(c);

            rmdRegs = [e, a, b, c, d];
        };

        const saveLeftAndRunRightAndFinish = () => {
            initRmdSide();
            let curPhaseL = -1;
            for (let j = 0; j < 77; j++) {
                const ph = j >> 4;
                if (ph !== curPhaseL) {
                    curPhaseL = ph;
                    if (RMD_KL[ph] !== 0) {
                        fb.vSplat32(RMD_KL[ph] | 0);
                        fb.localSet(tmp1);
                    }
                }
                emitRmdOneSide(j, false, RMD_KL[ph] !== 0 ? ph : -1);
            }
            emitRol32Vec(fb, rmdRegs[1], 10);
            fb.localSet(eLeftSave);

            initRmdSide();
            let curPhaseR = -1;
            for (let j = 0; j < 76; j++) {
                const ph = j >> 4;
                if (ph !== curPhaseR) {
                    curPhaseR = ph;
                    if (RMD_KR[ph] !== 0) {
                        fb.vSplat32(RMD_KR[ph] | 0);
                        fb.localSet(tmp1);
                    }
                }
                emitRmdOneSide(j, true, RMD_KR[ph] !== 0 ? ph : -1);
            }

            fb.localGet(eLeftSave);
            emitRol32Vec(fb, rmdRegs[1], 10);
            fb.i32x4Add();
            if (mem && mem.multiTarget) {
                const outMask = fb.allocLocal(VALTYPE.i32);
                const wLoc = fb.allocLocal(VALTYPE.i32);
                const idxLoc = fb.allocLocal(VALTYPE.i32);
                fb.localSet(temps.tmp1);
                fb.i32Const(0); fb.localSet(outMask);
                for (let ln = 0; ln < 4; ln++) {
                    fb.localGet(temps.tmp1);
                    fb.i32x4ExtractLane(ln);
                    fb.localTee(wLoc);
                    fb.i32Const(0x3FFFFF);
                    fb.i32And();
                    fb.localTee(idxLoc);
                    fb.i32Const(5); fb.i32ShrU();
                    fb.i32Const(2); fb.i32Shl();
                    fb.i32Const(mem.BLOOM_BUF); fb.i32Add();
                    fb.i32Load(0);
                    fb.i32Const(1);
                    fb.localGet(idxLoc); fb.i32Const(31); fb.i32And();
                    fb.i32Shl();
                    fb.i32And();
                    fb.ifVoid();
                    fb.localGet(wLoc); fb.i32Const(10); fb.i32ShrU();
                    fb.localGet(wLoc); fb.i32Const(0x9E3779B1 | 0); fb.i32Mul();
                    fb.i32Xor();
                    fb.i32Const(0x3FFFFF); fb.i32And();
                    fb.localTee(idxLoc);
                    fb.i32Const(5); fb.i32ShrU();
                    fb.i32Const(2); fb.i32Shl();
                    fb.i32Const(mem.BLOOM_BUF); fb.i32Add();
                    fb.i32Load(0);
                    fb.i32Const(1);
                    fb.localGet(idxLoc); fb.i32Const(31); fb.i32And();
                    fb.i32Shl();
                    fb.i32And();
                    fb.ifVoid();
                    fb.localGet(wLoc); fb.i32Const(7); fb.i32ShrU();
                    fb.localGet(wLoc); fb.i32Const(0x85EBCA6B | 0); fb.i32Mul();
                    fb.i32Xor();
                    fb.i32Const(0x3FFFFF); fb.i32And();
                    fb.localTee(idxLoc);
                    fb.i32Const(5); fb.i32ShrU();
                    fb.i32Const(2); fb.i32Shl();
                    fb.i32Const(mem.BLOOM_BUF); fb.i32Add();
                    fb.i32Load(0);
                    fb.i32Const(1);
                    fb.localGet(idxLoc); fb.i32Const(31); fb.i32And();
                    fb.i32Shl();
                    fb.i32And();
                    fb.ifVoid();
                    fb.localGet(outMask); fb.i32Const(1 << ln); fb.i32Or(); fb.localSet(outMask);
                    fb.end();
                    fb.end();
                    fb.end();
                }
                fb.localGet(outMask);
            } else {
                fb.localGet(targetW2AdjLocal);
                fb.i32x4Eq();
                fb.i32x4Bitmask();
            }
        };

        return { initSha, shaRound, finishShaToX, saveLeftAndRunRightAndFinish };
    }

    function buildHashCheck4(mem = null) {
        const fb = new WasmFuncBuilder(3);
        const W = fb.allocLocal(VALTYPE.v128, 16);
        const st = fb.allocLocal(VALTYPE.v128, 8);
        const temps = {
            tmp1: fb.allocLocal(VALTYPE.v128),
            tmp2: fb.allocLocal(VALTYPE.v128),
            t1: fb.allocLocal(VALTYPE.v128),
            t2: fb.allocLocal(VALTYPE.v128),
        };
        const tgtVec = fb.allocLocal(VALTYPE.v128);

        fb.localGet(2); fb.vSplat32Dynamic(); fb.localSet(tgtVec);
        emitPackPubToW(fb, 0, 1, W, temps.t1, temps.t2);
        const stream = createHashStream(fb, W, st, tgtVec, temps, mem);
        stream.initSha();
        for (let t = 0; t < 64; t++) stream.shaRound(t);
        stream.finishShaToX();
        stream.saveLeftAndRunRightAndFinish();
        return fb.buildBody();
    }

    function buildHashCheck8(mem = null) {
        const fb = new WasmFuncBuilder(5);
        const maskA = fb.allocLocal(VALTYPE.i32);
        const runOne = (xIdx, pfxIdx) => {
            const W = fb.allocLocal(VALTYPE.v128, 16);
            const st = fb.allocLocal(VALTYPE.v128, 8);
            const temps = {
                tmp1: fb.allocLocal(VALTYPE.v128),
                tmp2: fb.allocLocal(VALTYPE.v128),
                t1: fb.allocLocal(VALTYPE.v128),
                t2: fb.allocLocal(VALTYPE.v128),
            };
            const tgtVec = fb.allocLocal(VALTYPE.v128);
            fb.localGet(4); fb.vSplat32Dynamic(); fb.localSet(tgtVec);
            emitPackPubToW(fb, xIdx, pfxIdx, W, temps.t1, temps.t2);
            const s = createHashStream(fb, W, st, tgtVec, temps, mem);
            s.initSha();
            for (let t = 0; t < 64; t++) s.shaRound(t);
            s.finishShaToX();
            s.saveLeftAndRunRightAndFinish();
        };
        runOne(0, 1);
        fb.localSet(maskA);
        runOne(2, 3);
        fb.i32Const(4); fb.i32Shl();
        fb.localGet(maskA); fb.i32Or();
        return fb.buildBody();
    }

    function buildSweepBatches(mem, fnIdx, dualStream) {
        const B = mem.batchB;
        const FE4 = mem.FE4;
        const fb = new WasmFuncBuilder(2);

        const batch = fb.allocLocal(VALTYPE.i32);
        const i = fb.allocLocal(VALTYPE.i32);
        const k = fb.allocLocal(VALTYPE.i32);
        const mCount = fb.allocLocal(VALTYPE.i32);
        const gxPtr = fb.allocLocal(VALTYPE.i32);
        const gyPtr = fb.allocLocal(VALTYPE.i32);
        const dxPtr = fb.allocLocal(VALTYPE.i32);
        const prodPtr = fb.allocLocal(VALTYPE.i32);
        const prevProdPtr = fb.allocLocal(VALTYPE.i32);
        const mask = fb.allocLocal(VALTYPE.i32);
        const lane = fb.allocLocal(VALTYPE.i32);

        const pfxV = fb.allocLocal(VALTYPE.v128);
        const pfxMV = fb.allocLocal(VALTYPE.v128);
        const zeroV = fb.allocLocal(VALTYPE.v128);
        const oneV = fb.allocLocal(VALTYPE.v128);
        const orV = fb.allocLocal(VALTYPE.v128);

        const emitRecordMatch = (stepValLocal, isConstStep, signCode) => {
            for (let ln = 0; ln < 4; ln++) {
                fb.localGet(mask); fb.i32Const(1 << ln); fb.i32And();
                fb.ifVoid();
                fb.localGet(mCount); fb.i32Const(mem.MAX_MATCHES); fb.i32LtU();
                fb.ifVoid();
                fb.localGet(mCount); fb.i32Const(4); fb.i32Shl(); fb.i32Const(mem.MATCH_BUF); fb.i32Add();
                fb.localTee(lane);
                fb.localGet(batch); fb.i32Store(0);
                fb.localGet(lane);
                if (isConstStep) fb.i32Const(stepValLocal);
                else fb.localGet(stepValLocal);
                fb.i32Store(4);
                fb.localGet(lane); fb.i32Const(ln); fb.i32Store(8);
                fb.localGet(lane); fb.i32Const(signCode); fb.i32Store(12);
                fb.localGet(mCount); fb.i32Const(1); fb.i32Add(); fb.localSet(mCount);
                fb.end();
                fb.end();
            }
        };

        const emitRecordMask8 = (stepExpr) => {
            fb.localGet(mask);
            fb.ifVoid();
            for (let b = 0; b < 8; b++) {
                const signCode = b < 4 ? 1 : 2;
                const ln = b & 3;
                fb.localGet(mask); fb.i32Const(1 << b); fb.i32And();
                fb.ifVoid();
                fb.localGet(mCount); fb.i32Const(mem.MAX_MATCHES); fb.i32LtU();
                fb.ifVoid();
                fb.localGet(mCount); fb.i32Const(4); fb.i32Shl(); fb.i32Const(mem.MATCH_BUF); fb.i32Add();
                fb.localTee(lane);
                fb.localGet(batch); fb.i32Store(0);
                fb.localGet(lane); fb.localGet(stepExpr); fb.i32Store(4);
                fb.localGet(lane); fb.i32Const(ln); fb.i32Store(8);
                fb.localGet(lane); fb.i32Const(signCode); fb.i32Store(12);
                fb.localGet(mCount); fb.i32Const(1); fb.i32Add(); fb.localSet(mCount);
                fb.end();
                fb.end();
            }
            fb.end();
        };

        fb.vSplat32(0); fb.localSet(zeroV);
        fb.vSplat32(1); fb.localSet(oneV);
        fb.i32Const(0); fb.localSet(mCount);
        fb.i32Const(0); fb.localSet(batch);

        fb.blockVoid();
        fb.localGet(0); fb.i32Const(0); fb.i32GeS(); fb.i32Eqz(); fb.brIf(0);
        fb.localGet(0); fb.i32Eqz(); fb.brIf(0);

        fb.loopVoid();
        fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.ANCHOR_X); fb.call(fnIdx.fe_norm4);
        fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.ANCHOR_Y); fb.call(fnIdx.fe_norm4);

        fb.i32Const(mem.ANCHOR_X);
        fb.vSplat32(2);
        fb.i32Const(mem.ANCHOR_Y); fb.vLoad(0);
        fb.localGet(oneV); fb.vAnd();
        fb.i32x4Add();
        fb.localGet(1);
        fb.call(fnIdx.hash_check4);
        fb.localTee(mask);
        fb.ifVoid();
        emitRecordMatch(0, true, 0);
        fb.end();

        fb.i32Const(0); fb.localSet(i);
        fb.i32Const(mem.GX_TABLE); fb.localSet(gxPtr);
        fb.i32Const(mem.DX_BUF); fb.localSet(dxPtr);
        fb.loopVoid();
        for (let limb = 0; limb < 10; limb++) {
            fb.i32Const(mem.SCR_TMP0);
            fb.localGet(gxPtr); fb.i32Load(limb * 4);
            fb.vSplat32Dynamic();
            fb.vStore(limb * 16);
        }
        fb.i32Const(mem.SCR_TMP0); fb.i32Const(mem.ANCHOR_X); fb.localGet(dxPtr);
        fb.call(fnIdx.fe_sub4);
        fb.localGet(dxPtr); fb.localGet(dxPtr); fb.call(fnIdx.fe_norm4);
        fb.vSplat32(0); fb.localSet(orV);
        for (let limb = 0; limb < 10; limb++) {
            fb.localGet(orV); fb.localGet(dxPtr); fb.vLoad(limb * 16); fb.vOr(); fb.localSet(orV);
        }
        fb.localGet(dxPtr); fb.localGet(oneV); fb.localGet(dxPtr); fb.vLoad(0);
        fb.localGet(orV); fb.localGet(zeroV); fb.i32x4Eq();
        fb.vBitselect(); fb.vStore(0);

        fb.localGet(i); fb.i32Eqz();
        fb.ifVoid();
        for (let limb = 0; limb < 10; limb++) {
            fb.i32Const(mem.PROD_BUF); fb.localGet(dxPtr); fb.vLoad(limb * 16); fb.vStore(limb * 16);
        }
        fb.elseOp();
        fb.localGet(i); fb.i32Const(FE4); fb.i32Mul(); fb.i32Const(mem.PROD_BUF); fb.i32Add();
        fb.localTee(prodPtr); fb.i32Const(FE4); fb.i32Sub(); fb.localSet(prevProdPtr);
        fb.localGet(prevProdPtr); fb.localGet(dxPtr); fb.localGet(prodPtr);
        fb.call(fnIdx.fe_mul4);
        fb.end();

        fb.localGet(gxPtr); fb.i32Const(40); fb.i32Add(); fb.localSet(gxPtr);
        fb.localGet(dxPtr); fb.i32Const(FE4); fb.i32Add(); fb.localSet(dxPtr);
        fb.localGet(i); fb.i32Const(1); fb.i32Add(); fb.localTee(i);
        fb.i32Const(B); fb.i32LtU();
        fb.brIf(0);
        fb.end();

        const DX_B = mem.DX_BUF + B * FE4;
        const PROD_Bm1 = mem.PROD_BUF + (B - 1) * FE4;
        const PROD_B = mem.PROD_BUF + B * FE4;
        fb.i32Const(mem.ADV_X); fb.i32Const(mem.ANCHOR_X); fb.i32Const(DX_B); fb.call(fnIdx.fe_sub4);
        fb.i32Const(DX_B); fb.i32Const(DX_B); fb.call(fnIdx.fe_norm4);
        fb.vSplat32(0); fb.localSet(orV);
        for (let limb = 0; limb < 10; limb++) {
            fb.localGet(orV); fb.i32Const(DX_B); fb.vLoad(limb * 16); fb.vOr(); fb.localSet(orV);
        }
        fb.i32Const(DX_B); fb.localGet(oneV); fb.i32Const(DX_B); fb.vLoad(0);
        fb.localGet(orV); fb.localGet(zeroV); fb.i32x4Eq(); fb.vBitselect(); fb.vStore(0);
        fb.i32Const(PROD_Bm1); fb.i32Const(DX_B); fb.i32Const(PROD_B); fb.call(fnIdx.fe_mul4);

        fb.i32Const(PROD_B); fb.i32Const(mem.SCR_ACC_INV); fb.call(fnIdx.fe_inv4);
        fb.i32Const(mem.SCR_ACC_INV); fb.i32Const(PROD_Bm1); fb.i32Const(mem.SCR_ADV_INV); fb.call(fnIdx.fe_mul4);
        fb.i32Const(mem.SCR_ACC_INV); fb.i32Const(DX_B); fb.i32Const(mem.SCR_ACC_INV); fb.call(fnIdx.fe_mul4);

        fb.i32Const(B - 1); fb.localSet(i);
        fb.loopVoid();
        fb.localGet(i); fb.i32Const(40); fb.i32Mul();
        fb.localTee(lane);
        fb.i32Const(mem.GX_TABLE); fb.i32Add(); fb.localSet(gxPtr);
        fb.localGet(lane); fb.i32Const(mem.GY_TABLE); fb.i32Add(); fb.localSet(gyPtr);

        fb.localGet(i);
        fb.ifVoid();
        fb.i32Const(mem.SCR_ACC_INV);
        fb.localGet(i); fb.i32Const(1); fb.i32Sub(); fb.i32Const(FE4); fb.i32Mul(); fb.i32Const(mem.PROD_BUF); fb.i32Add();
        fb.i32Const(mem.SCR_INV_DX); fb.call(fnIdx.fe_mul4);
        fb.i32Const(mem.SCR_ACC_INV);
        fb.localGet(i); fb.i32Const(FE4); fb.i32Mul(); fb.i32Const(mem.DX_BUF); fb.i32Add();
        fb.i32Const(mem.SCR_ACC_INV); fb.call(fnIdx.fe_mul4);
        fb.elseOp();
        for (let limb = 0; limb < 10; limb++) {
            fb.i32Const(mem.SCR_INV_DX); fb.i32Const(mem.SCR_ACC_INV); fb.vLoad(limb * 16); fb.vStore(limb * 16);
        }
        fb.end();

        for (let limb = 0; limb < 10; limb++) {
            fb.i32Const(mem.SCR_TMP0); fb.localGet(gxPtr); fb.i32Load(limb * 4); fb.vSplat32Dynamic(); fb.vStore(limb * 16);
            fb.i32Const(mem.SCR_TMP1); fb.localGet(gyPtr); fb.i32Load(limb * 4); fb.vSplat32Dynamic(); fb.vStore(limb * 16);
        }

        fb.i32Const(mem.SCR_TMP1); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_DY); fb.call(fnIdx.fe_sub4);
        fb.i32Const(mem.SCR_DY); fb.i32Const(mem.SCR_INV_DX); fb.i32Const(mem.SCR_LAM); fb.call(fnIdx.fe_mul4);
        fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_TMP0); fb.i32Const(mem.SCR_TMP0); fb.call(fnIdx.fe_add4);
        fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe_sqr4);
        fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_TMP0); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe_sub4);
        fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe_norm4);
        fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe_sub4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe_mul4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe_sub4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe_norm4);
        fb.vSplat32(2); fb.i32Const(mem.SCR_NY); fb.vLoad(0); fb.localGet(oneV); fb.vAnd(); fb.i32x4Add(); fb.localSet(pfxV);

        fb.i32Const(mem.SCR_TMP1); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_DY_M); fb.call(fnIdx.fe_add4);
        fb.i32Const(mem.SCR_DY_M); fb.i32Const(mem.SCR_INV_DX); fb.i32Const(mem.SCR_LAM_M); fb.call(fnIdx.fe_mul4);
        fb.i32Const(mem.SCR_LAM_M); fb.i32Const(mem.SCR_NX_M); fb.call(fnIdx.fe_sqr4);
        fb.i32Const(mem.SCR_NX_M); fb.i32Const(mem.SCR_TMP0); fb.i32Const(mem.SCR_NX_M); fb.call(fnIdx.fe_sub4);
        fb.i32Const(mem.SCR_NX_M); fb.i32Const(mem.SCR_NX_M); fb.call(fnIdx.fe_norm4);
        fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_NX_M); fb.i32Const(mem.SCR_NY_M); fb.call(fnIdx.fe_sub4);
        fb.i32Const(mem.SCR_NY_M); fb.i32Const(mem.SCR_LAM_M); fb.i32Const(mem.SCR_NY_M); fb.call(fnIdx.fe_mul4);
        fb.i32Const(mem.SCR_NY_M); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_NY_M); fb.call(fnIdx.fe_add4);
        fb.i32Const(mem.SCR_NY_M); fb.i32Const(mem.SCR_NY_M); fb.call(fnIdx.fe_norm4);
        fb.vSplat32(3); fb.i32Const(mem.SCR_NY_M); fb.vLoad(0); fb.localGet(oneV); fb.vAnd(); fb.i32x4Sub(); fb.localSet(pfxMV);

        fb.localGet(i); fb.i32Const(1); fb.i32Add(); fb.localSet(k);
        if (dualStream) {
            fb.i32Const(mem.SCR_NX); fb.localGet(pfxV);
            fb.i32Const(mem.SCR_NX_M); fb.localGet(pfxMV);
            fb.localGet(1);
            fb.call(fnIdx.hash_check8);
            fb.localSet(mask);
            emitRecordMask8(k);
        } else {
            fb.i32Const(mem.SCR_NX); fb.localGet(pfxV); fb.localGet(1);
            fb.call(fnIdx.hash_check4);
            fb.localTee(mask);
            fb.ifVoid();
            emitRecordMatch(k, false, 1);
            fb.end();

            fb.i32Const(mem.SCR_NX_M); fb.localGet(pfxMV); fb.localGet(1);
            fb.call(fnIdx.hash_check4);
            fb.localTee(mask);
            fb.ifVoid();
            emitRecordMatch(k, false, 2);
            fb.end();
        }

        fb.localGet(i); fb.i32Const(1); fb.i32Sub(); fb.localTee(i);
        fb.i32Const(0); fb.i32GeS();
        fb.brIf(0);
        fb.end();

        fb.i32Const(mem.ADV_Y); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_DY); fb.call(fnIdx.fe_sub4);
        fb.i32Const(mem.SCR_DY); fb.i32Const(mem.SCR_ADV_INV); fb.i32Const(mem.SCR_LAM); fb.call(fnIdx.fe_mul4);
        fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe_sqr4);
        fb.i32Const(mem.SCR_NX); fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe_sub4);
        fb.i32Const(mem.SCR_NX); fb.i32Const(mem.ADV_X); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe_sub4);
        fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe_norm4);
        fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe_sub4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe_mul4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe_sub4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe_norm4);
        for (let limb = 0; limb < 10; limb++) {
            fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_NX); fb.vLoad(limb * 16); fb.vStore(limb * 16);
            fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_NY); fb.vLoad(limb * 16); fb.vStore(limb * 16);
        }

        fb.localGet(batch); fb.i32Const(1); fb.i32Add(); fb.localTee(batch);
        fb.localGet(0); fb.i32LtU();
        fb.brIf(0);
        fb.end();
        fb.end();

        fb.localGet(mCount);
        return fb.buildBody();
    }

    // ======================= NOVA-V2 9x29 Fused Comba SIMD Builders =======================
    function emitMul31264(fb, cLocal) {
        emitMul977(fb, cLocal);
        fb.i64x2ShlImm(5);
    }

    function emitMul977Vec32(fb, cLocal) {
        fb.localGet(cLocal); fb.i32x4ShlImm(10);
        fb.localGet(cLocal); fb.i32x4ShlImm(5);
        fb.i32x4Sub();
        fb.localGet(cLocal); fb.i32x4ShlImm(4);
        fb.i32x4Sub();
        fb.localGet(cLocal);
        fb.i32x4Add();
    }

    function emitFold9Limbs(fb, limbs, cLocal, tmp, m29, m24) {
        for (let i = 0; i < 8; i++) {
            if (i === 0) fb.localGet(limbs[0]);
            else { fb.localGet(limbs[i]); fb.localGet(cLocal); fb.i32x4Add(); }
            fb.localTee(tmp); fb.localGet(m29); fb.vAnd(); fb.localSet(limbs[i]);
            fb.localGet(tmp); fb.i32x4ShrUImm(29); fb.localSet(cLocal);
        }
        fb.localGet(limbs[8]); fb.localGet(cLocal); fb.i32x4Add(); fb.localSet(tmp);
        fb.localGet(tmp); fb.localGet(m24); fb.vAnd(); fb.localSet(limbs[8]);
        fb.localGet(tmp); fb.i32x4ShrUImm(24); fb.localSet(cLocal);

        fb.localGet(limbs[0]); emitMul977Vec32(fb, cLocal); fb.i32x4Add();
        fb.localTee(tmp); fb.localGet(m29); fb.vAnd(); fb.localSet(limbs[0]);

        fb.localGet(limbs[1]); fb.localGet(cLocal); fb.i32x4ShlImm(3); fb.i32x4Add();
        fb.localGet(tmp); fb.i32x4ShrUImm(29); fb.i32x4Add();
        fb.localTee(tmp); fb.localGet(m29); fb.vAnd(); fb.localSet(limbs[1]);

        fb.localGet(limbs[2]); fb.localGet(tmp); fb.i32x4ShrUImm(29); fb.i32x4Add();
        fb.localSet(limbs[2]);
    }

    function emitCanon9Limbs(fb, limbs, t, cLocal, tmp, m29, m24, onlyLimb0 = false, oneFold = false) {
        emitFold9Limbs(fb, limbs, cLocal, tmp, m29, m24);
        if (!oneFold) emitFold9Limbs(fb, limbs, cLocal, tmp, m29, m24);

        fb.localGet(limbs[0]); fb.vSplat32(977); fb.i32x4Add();
        fb.localTee(tmp); fb.localGet(m29); fb.vAnd(); fb.localSet(t[0]);
        fb.localGet(tmp); fb.i32x4ShrUImm(29); fb.localSet(cLocal);

        fb.localGet(limbs[1]); fb.vSplat32(8); fb.i32x4Add();
        fb.localGet(cLocal); fb.i32x4Add();
        fb.localSet(tmp);
        if (!onlyLimb0) { fb.localGet(tmp); fb.localGet(m29); fb.vAnd(); fb.localSet(t[1]); }
        fb.localGet(tmp); fb.i32x4ShrUImm(29); fb.localSet(cLocal);

        for (let i = 2; i < 8; i++) {
            fb.localGet(limbs[i]); fb.localGet(cLocal); fb.i32x4Add();
            fb.localSet(tmp);
            if (!onlyLimb0) { fb.localGet(tmp); fb.localGet(m29); fb.vAnd(); fb.localSet(t[i]); }
            fb.localGet(tmp); fb.i32x4ShrUImm(29); fb.localSet(cLocal);
        }

        fb.localGet(limbs[8]); fb.localGet(cLocal); fb.i32x4Add();
        fb.localSet(tmp);
        if (!onlyLimb0) { fb.localGet(tmp); fb.localGet(m24); fb.vAnd(); fb.localSet(t[8]); }

        fb.localGet(tmp); fb.i32x4ShrUImm(24);
        fb.vSplat32(0); fb.i32x4Eq(); fb.localSet(cLocal);

        fb.localGet(limbs[0]); fb.localGet(t[0]); fb.localGet(cLocal);
        fb.vBitselect(); fb.localSet(limbs[0]);
        if (!onlyLimb0) {
            for (let i = 1; i < 9; i++) {
                fb.localGet(limbs[i]); fb.localGet(t[i]); fb.localGet(cLocal);
                fb.vBitselect(); fb.localSet(limbs[i]);
            }
        }
    }

    function buildFe9AddSub(isSub) {
        const fb = new WasmFuncBuilder(3);
        const a = fb.allocLocal(VALTYPE.v128, 9);
        const c = fb.allocLocal(VALTYPE.v128);
        const tmp = fb.allocLocal(VALTYPE.v128);
        const m29 = fb.allocLocal(VALTYPE.v128);
        const m24 = fb.allocLocal(VALTYPE.v128);
        fb.vSplat32(M29); fb.localSet(m29);
        fb.vSplat32(M24); fb.localSet(m24);

        for (let i = 0; i < 9; i++) {
            fb.localGet(0); fb.vLoad(i * 16);
            if (isSub) {
                fb.vSplat32(TWO_P9[i]); fb.i32x4Add();
                fb.localGet(1); fb.vLoad(i * 16);
                fb.i32x4Sub();
            } else {
                fb.localGet(1); fb.vLoad(i * 16);
                fb.i32x4Add();
            }
            fb.localSet(a[i]);
        }
        emitFold9Limbs(fb, a, c, tmp, m29, m24);
        for (let i = 0; i < 9; i++) {
            fb.localGet(2); fb.localGet(a[i]); fb.vStore(i * 16);
        }
        return fb.buildBody();
    }

    function buildFe9Norm() {
        const fb = new WasmFuncBuilder(2);
        const a = fb.allocLocal(VALTYPE.v128, 9);
        const t = fb.allocLocal(VALTYPE.v128, 9);
        const c = fb.allocLocal(VALTYPE.v128);
        const tmp = fb.allocLocal(VALTYPE.v128);
        const m29 = fb.allocLocal(VALTYPE.v128);
        const m24 = fb.allocLocal(VALTYPE.v128);
        fb.vSplat32(M29); fb.localSet(m29);
        fb.vSplat32(M24); fb.localSet(m24);

        for (let i = 0; i < 9; i++) {
            fb.localGet(0); fb.vLoad(i * 16); fb.localSet(a[i]);
        }
        emitCanon9Limbs(fb, a, t, c, tmp, m29, m24, false, true);
        for (let i = 0; i < 9; i++) {
            fb.localGet(1); fb.localGet(a[i]); fb.vStore(i * 16);
        }
        return fb.buildBody();
    }

    function buildFe9AddSubScalar(isSub) {
        const fb = new WasmFuncBuilder(3);
        const a = fb.allocLocal(VALTYPE.v128, 9);
        const c = fb.allocLocal(VALTYPE.v128);
        const tmp = fb.allocLocal(VALTYPE.v128);
        const m29 = fb.allocLocal(VALTYPE.v128);
        const m24 = fb.allocLocal(VALTYPE.v128);
        fb.vSplat32(M29); fb.localSet(m29);
        fb.vSplat32(M24); fb.localSet(m24);

        for (let i = 0; i < 9; i++) {
            fb.localGet(0); fb.i32Load(i * 4); fb.vSplat32Dynamic();
            if (isSub) {
                fb.vSplat32(TWO_P9[i]); fb.i32x4Add();
                fb.localGet(1); fb.vLoad(i * 16);
                fb.i32x4Sub();
            } else {
                fb.localGet(1); fb.vLoad(i * 16);
                fb.i32x4Add();
            }
            fb.localSet(a[i]);
        }
        emitFold9Limbs(fb, a, c, tmp, m29, m24);
        for (let i = 0; i < 9; i++) {
            fb.localGet(2); fb.localGet(a[i]); fb.vStore(i * 16);
        }
        return fb.buildBody();
    }

    function buildFe9SubScalarDx() {
        const fb = new WasmFuncBuilder(3);
        const a = fb.allocLocal(VALTYPE.v128, 9);
        const sc = fb.allocLocal(VALTYPE.v128);
        const vc = fb.allocLocal(VALTYPE.v128);
        const diffXor = fb.allocLocal(VALTYPE.v128);
        const c = fb.allocLocal(VALTYPE.v128);
        const m29 = fb.allocLocal(VALTYPE.v128);
        const m24 = fb.allocLocal(VALTYPE.v128);
        fb.vSplat32(M29); fb.localSet(m29);
        fb.vSplat32(M24); fb.localSet(m24);

        for (let i = 0; i < 9; i++) {
            fb.localGet(0); fb.i32Load(i * 4); fb.vSplat32Dynamic(); fb.localTee(sc);
            fb.localGet(1); fb.vLoad(i * 16); fb.localSet(vc);
            if (i === 0) {
                fb.localGet(vc); fb.vXor(); fb.localSet(diffXor);
            } else {
                fb.localGet(vc); fb.vXor();
                fb.localGet(diffXor); fb.vOr(); fb.localSet(diffXor);
            }
            fb.localGet(sc); fb.vSplat32(TWO_P9[i]); fb.i32x4Add();
            fb.localGet(vc); fb.i32x4Sub();
            fb.localSet(a[i]);
        }
        emitFold9Limbs(fb, a, c, sc, m29, m24);

        // If scalar == vec (diffXor == 0 on any lane), replace dx on those lanes with 1.
        fb.localGet(diffXor); fb.vSplat32(0); fb.i32x4Eq(); fb.localSet(diffXor);
        fb.localGet(2);
        fb.vSplat32(1); fb.localGet(a[0]); fb.localGet(diffXor); fb.vBitselect();
        fb.vStore(0);
        fb.localGet(diffXor); fb.vNot(); fb.localSet(diffXor);
        for (let i = 1; i < 9; i++) {
            fb.localGet(2); fb.localGet(a[i]); fb.localGet(diffXor); fb.vAnd(); fb.vStore(i * 16);
        }
        return fb.buildBody();
    }

    function buildFe9SubNorm() {
        const fb = new WasmFuncBuilder(3);
        const a = fb.allocLocal(VALTYPE.v128, 9);
        const t = fb.allocLocal(VALTYPE.v128, 9);
        const c = fb.allocLocal(VALTYPE.v128);
        const tmp = fb.allocLocal(VALTYPE.v128);
        const m29 = fb.allocLocal(VALTYPE.v128);
        const m24 = fb.allocLocal(VALTYPE.v128);
        fb.vSplat32(M29); fb.localSet(m29);
        fb.vSplat32(M24); fb.localSet(m24);

        for (let i = 0; i < 9; i++) {
            fb.localGet(0); fb.vLoad(i * 16);
            fb.vSplat32(TWO_P9[i]); fb.i32x4Add();
            fb.localGet(1); fb.vLoad(i * 16);
            fb.i32x4Sub();
            fb.localSet(a[i]);
        }
        emitCanon9Limbs(fb, a, t, c, tmp, m29, m24, false, true);
        for (let i = 0; i < 9; i++) {
            fb.localGet(2); fb.localGet(a[i]); fb.vStore(i * 16);
        }
        return fb.buildBody();
    }

    function buildFe9Parity(isAdd) {
        const fb = new WasmFuncBuilder(2);
        const a = fb.allocLocal(VALTYPE.v128, 9);
        const t0 = fb.allocLocal(VALTYPE.v128);
        const c = fb.allocLocal(VALTYPE.v128);
        const tmp = fb.allocLocal(VALTYPE.v128);
        const m29 = fb.allocLocal(VALTYPE.v128);
        const m24 = fb.allocLocal(VALTYPE.v128);
        fb.vSplat32(M29); fb.localSet(m29);
        fb.vSplat32(M24); fb.localSet(m24);

        for (let i = 0; i < 9; i++) {
            fb.localGet(0); fb.vLoad(i * 16);
            if (!isAdd) {
                fb.vSplat32(TWO_P9[i]); fb.i32x4Add();
                fb.localGet(1); fb.vLoad(i * 16);
                fb.i32x4Sub();
            } else {
                fb.localGet(1); fb.vLoad(i * 16);
                fb.i32x4Add();
            }
            fb.localSet(a[i]);
        }
        emitCanon9Limbs(fb, a, [t0], c, tmp, m29, m24, true);

        if (!isAdd) {
            fb.vSplat32(2);
            fb.localGet(a[0]); fb.vSplat32(1); fb.vAnd();
            fb.i32x4Add();
        } else {
            fb.vSplat32(3);
            fb.localGet(a[0]); fb.vSplat32(1); fb.vAnd();
            fb.i32x4Sub();
        }
        return fb.buildBody();
    }

    function emitCombaTopCarry9(fb, res, c, t, m29, m24) {
        for (let pass = 0; pass < 2; pass++) {
            fb.localGet(res[0]); emitMul977(fb, c); fb.i64x2Add();
            fb.localTee(t); fb.localGet(m29); fb.vAnd(); fb.localSet(res[0]);

            fb.localGet(res[1]); fb.localGet(c); fb.i64x2ShlImm(3); fb.i64x2Add();
            fb.localGet(t); fb.i64x2ShrUImm(29); fb.i64x2Add();
            fb.localTee(t); fb.localGet(m29); fb.vAnd(); fb.localSet(res[1]);

            if (pass === 0) {
                fb.localGet(t); fb.i64x2ShrUImm(29); fb.localSet(c);
                for (let i = 2; i < 8; i++) {
                    fb.localGet(res[i]); fb.localGet(c); fb.i64x2Add();
                    fb.localTee(t); fb.localGet(m29); fb.vAnd(); fb.localSet(res[i]);
                    fb.localGet(t); fb.i64x2ShrUImm(29); fb.localSet(c);
                }
                fb.localGet(res[8]); fb.localGet(c); fb.i64x2Add();
                fb.localTee(t); fb.localGet(m24); fb.vAnd(); fb.localSet(res[8]);
                fb.localGet(t); fb.i64x2ShrUImm(24); fb.localSet(c);
            } else {
                fb.localGet(res[2]); fb.localGet(t); fb.i64x2ShrUImm(29); fb.i64x2Add(); fb.localSet(res[2]);
            }
        }
    }

    function buildFe9Mul() {
        const fb = new WasmFuncBuilder(3);
        const a = fb.allocLocal(VALTYPE.v128, 9);
        const b = fb.allocLocal(VALTYPE.v128, 9);
        const h = fb.allocLocal(VALTYPE.v128, 9);
        const res = fb.allocLocal(VALTYPE.v128, 9);
        const acc = fb.allocLocal(VALTYPE.v128);
        const c = fb.allocLocal(VALTYPE.v128);
        const t = fb.allocLocal(VALTYPE.v128);
        const m29 = fb.allocLocal(VALTYPE.v128);
        const m24 = fb.allocLocal(VALTYPE.v128);

        fb.vSplat64(BigInt(M29)); fb.localSet(m29);
        fb.vSplat64(BigInt(M24)); fb.localSet(m24);

        for (let i = 0; i < 9; i++) {
            fb.localGet(0); fb.vLoad(i * 16); fb.localSet(a[i]);
            fb.localGet(1); fb.vLoad(i * 16); fb.localSet(b[i]);
        }

        for (let pass = 0; pass < 2; pass++) {
            const extMul = () => {
                if (pass === 0) fb.i64x2ExtMulLowU();
                else fb.i64x2ExtMulHighU();
            };

            for (let m = 0; m < 8; m++) {
                const k = 9 + m;
                let hasAcc = false;
                if (m > 0) { fb.localGet(c); hasAcc = true; }
                for (let i = m + 1; i < 9; i++) {
                    fb.localGet(a[i]); fb.localGet(b[k - i]); extMul();
                    if (hasAcc) fb.i64x2Add();
                    else hasAcc = true;
                }
                fb.localTee(acc); fb.localGet(m29); fb.vAnd(); fb.localSet(h[m]);
                fb.localGet(acc); fb.i64x2ShrUImm(29); fb.localSet(c);
            }
            fb.localGet(c); fb.localSet(h[8]);

            for (let k = 0; k < 9; k++) {
                let hasAcc = false;
                if (k > 0) { fb.localGet(c); hasAcc = true; }
                for (let i = 0; i <= k; i++) {
                    fb.localGet(a[i]); fb.localGet(b[k - i]); extMul();
                    if (hasAcc) fb.i64x2Add();
                    else hasAcc = true;
                }
                if (k === 0) {
                    emitMul31264(fb, h[0]); fb.i64x2Add();
                    emitMul31264(fb, h[8]); fb.i64x2ShlImm(8); fb.i64x2Add();
                } else if (k < 8) {
                    emitMul31264(fb, h[k]); fb.i64x2Add();
                    fb.localGet(h[k - 1]); fb.i64x2ShlImm(8); fb.i64x2Add();
                    if (k === 1) { fb.localGet(h[8]); fb.i64x2ShlImm(16); fb.i64x2Add(); }
                } else {
                    emitMul31264(fb, h[8]); fb.i64x2Add();
                    fb.localGet(h[7]); fb.i64x2ShlImm(8); fb.i64x2Add();
                }
                fb.localTee(acc); fb.localGet(k < 8 ? m29 : m24); fb.vAnd(); fb.localSet(res[k]);
                fb.localGet(acc); fb.i64x2ShrUImm(k < 8 ? 29 : 24); fb.localSet(c);
            }
            emitCombaTopCarry9(fb, res, c, t, m29, m24);

            if (pass === 0) {
                for (let k = 0; k < 9; k++) {
                    fb.localGet(2); fb.localGet(res[k]); fb.vStore(k * 16);
                }
            }
        }

        for (let k = 0; k < 9; k++) {
            fb.localGet(2);
            fb.localGet(2); fb.vLoad(k * 16);
            fb.localGet(res[k]);
            fb.vShuffle(PACK_LO_HI_SHUFFLE);
            fb.vStore(k * 16);
        }
        return fb.buildBody();
    }

    function buildFe9Sqr() {
        const fb = new WasmFuncBuilder(2);
        const a = fb.allocLocal(VALTYPE.v128, 9);
        const h = fb.allocLocal(VALTYPE.v128, 9);
        const res = fb.allocLocal(VALTYPE.v128, 9);
        const acc = fb.allocLocal(VALTYPE.v128);
        const c = fb.allocLocal(VALTYPE.v128);
        const t = fb.allocLocal(VALTYPE.v128);
        const m29 = fb.allocLocal(VALTYPE.v128);
        const m24 = fb.allocLocal(VALTYPE.v128);

        fb.vSplat64(BigInt(M29)); fb.localSet(m29);
        fb.vSplat64(BigInt(M24)); fb.localSet(m24);

        for (let i = 0; i < 9; i++) {
            fb.localGet(0); fb.vLoad(i * 16); fb.localSet(a[i]);
        }

        for (let pass = 0; pass < 2; pass++) {
            const extMul = () => {
                if (pass === 0) fb.i64x2ExtMulLowU();
                else fb.i64x2ExtMulHighU();
            };

            const emitDiagSqr = (k, iStart) => {
                const iEnd = (k - 1) >> 1;
                let hasAcc = false;
                for (let i = iStart; i <= iEnd; i++) {
                    fb.localGet(a[i]); fb.localGet(a[k - i]); extMul();
                    if (hasAcc) fb.i64x2Add();
                    else hasAcc = true;
                }
                if (hasAcc) fb.i64x2ShlImm(1);
                if ((k & 1) === 0) {
                    const mid = k >> 1;
                    fb.localGet(a[mid]); fb.localGet(a[mid]); extMul();
                    if (hasAcc) fb.i64x2Add();
                }
            };

            for (let m = 0; m < 8; m++) {
                const k = 9 + m;
                emitDiagSqr(k, m + 1);
                if (m > 0) { fb.localGet(c); fb.i64x2Add(); }
                fb.localTee(acc); fb.localGet(m29); fb.vAnd(); fb.localSet(h[m]);
                fb.localGet(acc); fb.i64x2ShrUImm(29); fb.localSet(c);
            }
            fb.localGet(c); fb.localSet(h[8]);

            for (let k = 0; k < 9; k++) {
                emitDiagSqr(k, 0);
                if (k > 0) { fb.localGet(c); fb.i64x2Add(); }
                if (k === 0) {
                    emitMul31264(fb, h[0]); fb.i64x2Add();
                    emitMul31264(fb, h[8]); fb.i64x2ShlImm(8); fb.i64x2Add();
                } else if (k < 8) {
                    emitMul31264(fb, h[k]); fb.i64x2Add();
                    fb.localGet(h[k - 1]); fb.i64x2ShlImm(8); fb.i64x2Add();
                    if (k === 1) { fb.localGet(h[8]); fb.i64x2ShlImm(16); fb.i64x2Add(); }
                } else {
                    emitMul31264(fb, h[8]); fb.i64x2Add();
                    fb.localGet(h[7]); fb.i64x2ShlImm(8); fb.i64x2Add();
                }
                fb.localTee(acc); fb.localGet(k < 8 ? m29 : m24); fb.vAnd(); fb.localSet(res[k]);
                fb.localGet(acc); fb.i64x2ShrUImm(k < 8 ? 29 : 24); fb.localSet(c);
            }
            emitCombaTopCarry9(fb, res, c, t, m29, m24);

            if (pass === 0) {
                for (let k = 0; k < 9; k++) {
                    fb.localGet(1); fb.localGet(res[k]); fb.vStore(k * 16);
                }
            }
        }

        for (let k = 0; k < 9; k++) {
            fb.localGet(1);
            fb.localGet(1); fb.vLoad(k * 16);
            fb.localGet(res[k]);
            fb.vShuffle(PACK_LO_HI_SHUFFLE);
            fb.vStore(k * 16);
        }
        return fb.buildBody();
    }

    function buildFe9Inv(mem, fnIdx) {
        const fb = new WasmFuncBuilder(2);
        const loopI = fb.allocLocal(VALTYPE.i32);

        const sqrN = (srcPtr, n, dstPtr) => {
            if (n === 1) { fb.i32Const(srcPtr); fb.i32Const(dstPtr); fb.call(fnIdx.fe9_sqr4); return; }
            fb.i32Const(srcPtr); fb.i32Const(dstPtr); fb.call(fnIdx.fe9_sqr4);
            if (n === 2) { fb.i32Const(dstPtr); fb.i32Const(dstPtr); fb.call(fnIdx.fe9_sqr4); return; }
            fb.i32Const(n - 1); fb.localSet(loopI);
            fb.loopVoid();
            fb.i32Const(dstPtr); fb.i32Const(dstPtr); fb.call(fnIdx.fe9_sqr4);
            fb.localGet(loopI); fb.i32Const(1); fb.i32Sub(); fb.localTee(loopI);
            fb.brIf(0);
            fb.end();
        };

        const mul = (aPtr, bPtr, dstPtr) => {
            fb.i32Const(aPtr); fb.i32Const(bPtr); fb.i32Const(dstPtr); fb.call(fnIdx.fe9_mul4);
        };

        fb.localGet(0); fb.i32Const(mem.INV_ACC); fb.call(fnIdx.fe9_sqr4);
        fb.i32Const(mem.INV_ACC); fb.localGet(0); fb.i32Const(mem.INV_X2); fb.call(fnIdx.fe9_mul4);
        sqrN(mem.INV_X2, 1, mem.INV_ACC);
        fb.i32Const(mem.INV_ACC); fb.localGet(0); fb.i32Const(mem.INV_X3); fb.call(fnIdx.fe9_mul4);
        sqrN(mem.INV_X3, 3, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X3, mem.INV_X6);
        sqrN(mem.INV_X6, 3, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X3, mem.INV_X9);
        sqrN(mem.INV_X9, 2, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X2, mem.INV_X11);
        sqrN(mem.INV_X11, 11, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X11, mem.INV_X22);
        sqrN(mem.INV_X22, 22, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X22, mem.INV_X44);
        sqrN(mem.INV_X44, 44, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X44, mem.INV_X88);
        sqrN(mem.INV_X88, 88, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X88, mem.INV_X176);
        sqrN(mem.INV_X176, 44, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X44, mem.INV_X220);
        sqrN(mem.INV_X220, 3, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X3, mem.INV_X223);
        sqrN(mem.INV_X223, 23, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X22, mem.INV_ACC);
        sqrN(mem.INV_ACC, 5, mem.INV_ACC);
        fb.i32Const(mem.INV_ACC); fb.localGet(0); fb.i32Const(mem.INV_ACC); fb.call(fnIdx.fe9_mul4);
        sqrN(mem.INV_ACC, 3, mem.INV_ACC); mul(mem.INV_ACC, mem.INV_X2, mem.INV_ACC);
        sqrN(mem.INV_ACC, 2, mem.INV_ACC);
        fb.i32Const(mem.INV_ACC); fb.localGet(0); fb.localGet(1); fb.call(fnIdx.fe9_mul4);

        return fb.buildBody();
    }

    function emitPackPubToW9(fb, xPtrLocal, pfxVecLocal, W, tHi, tLo) {
        fb.localGet(pfxVecLocal); fb.i32x4ShlImm(24);
        fb.localGet(xPtrLocal); fb.vLoad(8 * 16); fb.vOr();
        fb.localSet(W[0]);

        fb.localGet(xPtrLocal); fb.vLoad(7 * 16); fb.i32x4ShlImm(3);
        fb.localGet(xPtrLocal); fb.vLoad(6 * 16); fb.localTee(tHi);
        fb.i32x4ShrUImm(26); fb.vOr(); fb.localSet(W[1]);

        fb.localGet(tHi); fb.i32x4ShlImm(6);
        fb.localGet(xPtrLocal); fb.vLoad(5 * 16); fb.localTee(tLo);
        fb.i32x4ShrUImm(23); fb.vOr(); fb.localSet(W[2]);

        fb.localGet(tLo); fb.i32x4ShlImm(9);
        fb.localGet(xPtrLocal); fb.vLoad(4 * 16); fb.localTee(tHi);
        fb.i32x4ShrUImm(20); fb.vOr(); fb.localSet(W[3]);

        fb.localGet(tHi); fb.i32x4ShlImm(12);
        fb.localGet(xPtrLocal); fb.vLoad(3 * 16); fb.localTee(tLo);
        fb.i32x4ShrUImm(17); fb.vOr(); fb.localSet(W[4]);

        fb.localGet(tLo); fb.i32x4ShlImm(15);
        fb.localGet(xPtrLocal); fb.vLoad(2 * 16); fb.localTee(tHi);
        fb.i32x4ShrUImm(14); fb.vOr(); fb.localSet(W[5]);

        fb.localGet(tHi); fb.i32x4ShlImm(18);
        fb.localGet(xPtrLocal); fb.vLoad(1 * 16); fb.localTee(tLo);
        fb.i32x4ShrUImm(11); fb.vOr(); fb.localSet(W[6]);

        fb.localGet(tLo); fb.i32x4ShlImm(21);
        fb.localGet(xPtrLocal); fb.vLoad(0 * 16); fb.localTee(tHi);
        fb.i32x4ShrUImm(8); fb.vOr(); fb.localSet(W[7]);

        fb.localGet(tHi); fb.i32x4ShlImm(24);
        fb.vSplat32(0x00800000); fb.vOr(); fb.localSet(W[8]);
    }

    function buildHash9Check4(mem = null) {
        const fb = new WasmFuncBuilder(3);
        const W = fb.allocLocal(VALTYPE.v128, 16);
        const st = fb.allocLocal(VALTYPE.v128, 8);
        const temps = {
            tmp1: fb.allocLocal(VALTYPE.v128),
            tmp2: fb.allocLocal(VALTYPE.v128),
            t1: fb.allocLocal(VALTYPE.v128),
            t2: fb.allocLocal(VALTYPE.v128),
        };
        const tgtVec = fb.allocLocal(VALTYPE.v128);

        fb.localGet(2); fb.vSplat32Dynamic(); fb.localSet(tgtVec);
        emitPackPubToW9(fb, 0, 1, W, temps.t1, temps.t2);
        const stream = createHashStream(fb, W, st, tgtVec, temps, mem);
        stream.initSha();
        for (let t = 0; t < 64; t++) stream.shaRound(t);
        stream.finishShaToX();
        stream.saveLeftAndRunRightAndFinish();
        return fb.buildBody();
    }

    function buildHash9DualSignCheck4(mem = null) {
        const fb = new WasmFuncBuilder(3);
        const W = fb.allocLocal(VALTYPE.v128, 16);
        const Wsave = fb.allocLocal(VALTYPE.v128, 9);
        const st = fb.allocLocal(VALTYPE.v128, 8);
        const temps = {
            tmp1: fb.allocLocal(VALTYPE.v128),
            tmp2: fb.allocLocal(VALTYPE.v128),
            t1: fb.allocLocal(VALTYPE.v128),
            t2: fb.allocLocal(VALTYPE.v128),
        };
        const tgtVec = fb.allocLocal(VALTYPE.v128);
        const maskPos = fb.allocLocal(VALTYPE.i32);

        fb.localGet(2); fb.vSplat32Dynamic(); fb.localSet(tgtVec);
        emitPackPubToW9(fb, 0, 1, W, temps.t1, temps.t2);
        for (let i = 0; i < 9; i++) {
            fb.localGet(W[i]); fb.localSet(Wsave[i]);
        }

        const stream1 = createHashStream(fb, W, st, tgtVec, temps, mem);
        stream1.initSha();
        for (let t = 0; t < 64; t++) stream1.shaRound(t);
        stream1.finishShaToX();
        stream1.saveLeftAndRunRightAndFinish();
        fb.localSet(maskPos);

        // Toggle only compressed parity byte (0x02 <-> 0x03) in W[0], reuse W[1..8] directly
        fb.localGet(Wsave[0]); fb.vSplat32(0x01000000); fb.vXor(); fb.localSet(W[0]);
        for (let i = 1; i < 9; i++) {
            fb.localGet(Wsave[i]); fb.localSet(W[i]);
        }
        const stream2 = createHashStream(fb, W, st, tgtVec, temps, mem);
        stream2.initSha();
        for (let t = 0; t < 64; t++) stream2.shaRound(t);
        stream2.finishShaToX();
        stream2.saveLeftAndRunRightAndFinish();
        fb.i32Const(4); fb.i32Shl();
        fb.localGet(maskPos); fb.i32Or();
        return fb.buildBody();
    }

    function buildHash9Check8(mem = null) {
        const fb = new WasmFuncBuilder(5);
        const maskA = fb.allocLocal(VALTYPE.i32);
        const runOne = (xIdx, pfxIdx) => {
            const W = fb.allocLocal(VALTYPE.v128, 16);
            const st = fb.allocLocal(VALTYPE.v128, 8);
            const temps = {
                tmp1: fb.allocLocal(VALTYPE.v128),
                tmp2: fb.allocLocal(VALTYPE.v128),
                t1: fb.allocLocal(VALTYPE.v128),
                t2: fb.allocLocal(VALTYPE.v128),
            };
            const tgtVec = fb.allocLocal(VALTYPE.v128);
            fb.localGet(4); fb.vSplat32Dynamic(); fb.localSet(tgtVec);
            emitPackPubToW9(fb, xIdx, pfxIdx, W, temps.t1, temps.t2);
            const s = createHashStream(fb, W, st, tgtVec, temps, mem);
            s.initSha();
            for (let t = 0; t < 64; t++) s.shaRound(t);
            s.finishShaToX();
            s.saveLeftAndRunRightAndFinish();
        };
        runOne(0, 1);
        fb.localSet(maskA);
        runOne(2, 3);
        fb.i32Const(4); fb.i32Shl();
        fb.localGet(maskA); fb.i32Or();
        return fb.buildBody();
    }

    function buildSweepBatches9(mem, fnIdx, dualStream) {
        const B = mem.batchB;
        const FE4 = mem.FE4_9;
        const fb = new WasmFuncBuilder(2);

        const batch = fb.allocLocal(VALTYPE.i32);
        const i = fb.allocLocal(VALTYPE.i32);
        const k = fb.allocLocal(VALTYPE.i32);
        const mCount = fb.allocLocal(VALTYPE.i32);
        const gxPtr = fb.allocLocal(VALTYPE.i32);
        const gyPtr = fb.allocLocal(VALTYPE.i32);
        const dxPtr = fb.allocLocal(VALTYPE.i32);
        const prodPtr = fb.allocLocal(VALTYPE.i32);
        const prevProdPtr = fb.allocLocal(VALTYPE.i32);
        const mask = fb.allocLocal(VALTYPE.i32);
        const lane = fb.allocLocal(VALTYPE.i32);

        const pfxV = fb.allocLocal(VALTYPE.v128);
        const pfxMV = fb.allocLocal(VALTYPE.v128);
        const oneV = fb.allocLocal(VALTYPE.v128);

        const emitRecordMatch = (stepValLocal, isConstStep, signCode) => {
            for (let ln = 0; ln < 4; ln++) {
                fb.localGet(mask); fb.i32Const(1 << ln); fb.i32And();
                fb.ifVoid();
                fb.localGet(mCount); fb.i32Const(mem.MAX_MATCHES); fb.i32LtU();
                fb.ifVoid();
                fb.localGet(mCount); fb.i32Const(4); fb.i32Shl(); fb.i32Const(mem.MATCH_BUF); fb.i32Add();
                fb.localTee(lane);
                fb.localGet(batch); fb.i32Store(0);
                fb.localGet(lane);
                if (isConstStep) fb.i32Const(stepValLocal);
                else fb.localGet(stepValLocal);
                fb.i32Store(4);
                fb.localGet(lane); fb.i32Const(ln); fb.i32Store(8);
                fb.localGet(lane); fb.i32Const(signCode); fb.i32Store(12);
                fb.localGet(mCount); fb.i32Const(1); fb.i32Add(); fb.localSet(mCount);
                fb.end();
                fb.end();
            }
        };

        const emitRecordMask8 = (stepExpr) => {
            fb.localGet(mask);
            fb.ifVoid();
            for (let b = 0; b < 8; b++) {
                const signCode = b < 4 ? 1 : 2;
                const ln = b & 3;
                fb.localGet(mask); fb.i32Const(1 << b); fb.i32And();
                fb.ifVoid();
                fb.localGet(mCount); fb.i32Const(mem.MAX_MATCHES); fb.i32LtU();
                fb.ifVoid();
                fb.localGet(mCount); fb.i32Const(4); fb.i32Shl(); fb.i32Const(mem.MATCH_BUF); fb.i32Add();
                fb.localTee(lane);
                fb.localGet(batch); fb.i32Store(0);
                fb.localGet(lane); fb.localGet(stepExpr); fb.i32Store(4);
                fb.localGet(lane); fb.i32Const(ln); fb.i32Store(8);
                fb.localGet(lane); fb.i32Const(signCode); fb.i32Store(12);
                fb.localGet(mCount); fb.i32Const(1); fb.i32Add(); fb.localSet(mCount);
                fb.end();
                fb.end();
            }
            fb.end();
        };

        fb.vSplat32(1); fb.localSet(oneV);
        fb.i32Const(0); fb.localSet(mCount);
        fb.i32Const(0); fb.localSet(batch);

        fb.blockVoid();
        fb.localGet(0); fb.i32Const(0); fb.i32GeS(); fb.i32Eqz(); fb.brIf(0);
        fb.localGet(0); fb.i32Eqz(); fb.brIf(0);

        fb.loopVoid();
        fb.i32Const(mem.ANCHOR_X);
        fb.vSplat32(2);
        fb.i32Const(mem.ANCHOR_Y); fb.vLoad(0);
        fb.localGet(oneV); fb.vAnd();
        fb.i32x4Add();
        fb.localGet(1);
        fb.call(fnIdx.hash9_check4);
        fb.localTee(mask);
        fb.ifVoid();
        emitRecordMatch(0, true, 0);
        fb.end();

        fb.i32Const(0); fb.localSet(i);
        fb.i32Const(mem.GX_TABLE); fb.localSet(gxPtr);
        fb.i32Const(mem.DX_BUF); fb.localSet(dxPtr);
        fb.loopVoid();
        fb.localGet(gxPtr); fb.i32Const(mem.ANCHOR_X); fb.localGet(dxPtr);
        fb.call(fnIdx.fe9_sub_s_dx4);

        fb.localGet(i); fb.i32Eqz();
        fb.ifVoid();
        for (let limb = 0; limb < 9; limb++) {
            fb.i32Const(mem.PROD_BUF); fb.localGet(dxPtr); fb.vLoad(limb * 16); fb.vStore(limb * 16);
        }
        fb.elseOp();
        fb.localGet(i); fb.i32Const(FE4); fb.i32Mul(); fb.i32Const(mem.PROD_BUF); fb.i32Add();
        fb.localTee(prodPtr); fb.i32Const(FE4); fb.i32Sub(); fb.localSet(prevProdPtr);
        fb.localGet(prevProdPtr); fb.localGet(dxPtr); fb.localGet(prodPtr);
        fb.call(fnIdx.fe9_mul4);
        fb.end();

        fb.localGet(gxPtr); fb.i32Const(36); fb.i32Add(); fb.localSet(gxPtr);
        fb.localGet(dxPtr); fb.i32Const(FE4); fb.i32Add(); fb.localSet(dxPtr);
        fb.localGet(i); fb.i32Const(1); fb.i32Add(); fb.localTee(i);
        fb.i32Const(B); fb.i32LtU();
        fb.brIf(0);
        fb.end();

        const DX_B = mem.DX_BUF + B * FE4;
        const PROD_Bm1 = mem.PROD_BUF + (B - 1) * FE4;
        const PROD_B = mem.PROD_BUF + B * FE4;
        fb.i32Const(mem.ADV_X); fb.i32Const(mem.ANCHOR_X); fb.i32Const(DX_B); fb.call(fnIdx.fe9_sub_norm4);
        // DX_B is canonical (< P); protect dx_adv == 0 lanes inside anchor step via fe9_inv4 chain safety
        fb.i32Const(PROD_Bm1); fb.i32Const(DX_B); fb.i32Const(PROD_B); fb.call(fnIdx.fe9_mul4);

        fb.i32Const(PROD_B); fb.i32Const(mem.SCR_ACC_INV); fb.call(fnIdx.fe9_inv4);
        fb.i32Const(mem.SCR_ACC_INV); fb.i32Const(PROD_Bm1); fb.i32Const(mem.SCR_ADV_INV); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_ACC_INV); fb.i32Const(DX_B); fb.i32Const(mem.SCR_ACC_INV); fb.call(fnIdx.fe9_mul4);

        fb.i32Const(B - 1); fb.localSet(i);
        fb.loopVoid();
        fb.localGet(i); fb.i32Const(36); fb.i32Mul();
        fb.localTee(lane);
        fb.i32Const(mem.GX_TABLE); fb.i32Add(); fb.localSet(gxPtr);
        fb.localGet(lane); fb.i32Const(mem.GY_TABLE); fb.i32Add(); fb.localSet(gyPtr);

        fb.localGet(i);
        fb.ifVoid();
        fb.i32Const(mem.SCR_ACC_INV);
        fb.localGet(i); fb.i32Const(1); fb.i32Sub(); fb.i32Const(FE4); fb.i32Mul(); fb.i32Const(mem.PROD_BUF); fb.i32Add();
        fb.i32Const(mem.SCR_INV_DX); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_ACC_INV);
        fb.localGet(i); fb.i32Const(FE4); fb.i32Mul(); fb.i32Const(mem.DX_BUF); fb.i32Add();
        fb.i32Const(mem.SCR_ACC_INV); fb.call(fnIdx.fe9_mul4);
        fb.elseOp();
        for (let limb = 0; limb < 9; limb++) {
            fb.i32Const(mem.SCR_INV_DX); fb.i32Const(mem.SCR_ACC_INV); fb.vLoad(limb * 16); fb.vStore(limb * 16);
        }
        fb.end();

        fb.localGet(gyPtr); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_DY); fb.call(fnIdx.fe9_sub_s4);
        fb.i32Const(mem.SCR_DY); fb.i32Const(mem.SCR_INV_DX); fb.i32Const(mem.SCR_LAM); fb.call(fnIdx.fe9_mul4);
        fb.localGet(gxPtr); fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_TMP0); fb.call(fnIdx.fe9_add_s4);
        fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe9_sqr4);
        fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_TMP0); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe9_sub_norm4);
        fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe9_sub4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.ANCHOR_Y); fb.call(fnIdx.fe9_sub_parity4); fb.localSet(pfxV);

        fb.localGet(gyPtr); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_DY_M); fb.call(fnIdx.fe9_add_s4);
        fb.i32Const(mem.SCR_DY_M); fb.i32Const(mem.SCR_INV_DX); fb.i32Const(mem.SCR_LAM_M); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_LAM_M); fb.i32Const(mem.SCR_NX_M); fb.call(fnIdx.fe9_sqr4);
        fb.i32Const(mem.SCR_NX_M); fb.i32Const(mem.SCR_TMP0); fb.i32Const(mem.SCR_NX_M); fb.call(fnIdx.fe9_sub_norm4);
        fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_NX_M); fb.i32Const(mem.SCR_NY_M); fb.call(fnIdx.fe9_sub4);
        fb.i32Const(mem.SCR_NY_M); fb.i32Const(mem.SCR_LAM_M); fb.i32Const(mem.SCR_NY_M); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_NY_M); fb.i32Const(mem.ANCHOR_Y); fb.call(fnIdx.fe9_add_parity4); fb.localSet(pfxMV);

        fb.localGet(i); fb.i32Const(1); fb.i32Add(); fb.localSet(k);
        if (dualStream) {
            fb.i32Const(mem.SCR_NX); fb.localGet(pfxV);
            fb.i32Const(mem.SCR_NX_M); fb.localGet(pfxMV);
            fb.localGet(1);
            fb.call(fnIdx.hash9_check8);
            fb.localSet(mask);
            emitRecordMask8(k);
        } else {
            fb.i32Const(mem.SCR_NX); fb.localGet(pfxV); fb.localGet(1);
            fb.call(fnIdx.hash9_check4);
            fb.localTee(mask);
            fb.ifVoid();
            emitRecordMatch(k, false, 1);
            fb.end();

            fb.i32Const(mem.SCR_NX_M); fb.localGet(pfxMV); fb.localGet(1);
            fb.call(fnIdx.hash9_check4);
            fb.localTee(mask);
            fb.ifVoid();
            emitRecordMatch(k, false, 2);
            fb.end();
        }

        fb.localGet(i); fb.i32Const(1); fb.i32Sub(); fb.localTee(i);
        fb.i32Const(0); fb.i32GeS();
        fb.brIf(0);
        fb.end();

        fb.i32Const(mem.ADV_Y); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_DY); fb.call(fnIdx.fe9_sub4);
        fb.i32Const(mem.SCR_DY); fb.i32Const(mem.SCR_ADV_INV); fb.i32Const(mem.SCR_LAM); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe9_sqr4);
        fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.ADV_X); fb.i32Const(mem.SCR_TMP0); fb.call(fnIdx.fe9_add4);
        fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_TMP0); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe9_sub_norm4);
        fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe9_sub4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe9_sub_norm4);
        for (let limb = 0; limb < 9; limb++) {
            fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_NX); fb.vLoad(limb * 16); fb.vStore(limb * 16);
            fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_NY); fb.vLoad(limb * 16); fb.vStore(limb * 16);
        }

        fb.localGet(batch); fb.i32Const(1); fb.i32Add(); fb.localTee(batch);
        fb.localGet(0); fb.i32LtU();
        fb.brIf(0);
        fb.end();
        fb.end();

        fb.localGet(mCount);
        return fb.buildBody();
    }

    function buildSweepBatchesD6(mem, fnIdx) {
        const B = mem.batchB;
        const FE4 = mem.FE4_9;
        const fb = new WasmFuncBuilder(2);

        const batch = fb.allocLocal(VALTYPE.i32);
        const i = fb.allocLocal(VALTYPE.i32);
        const k = fb.allocLocal(VALTYPE.i32);
        const mCount = fb.allocLocal(VALTYPE.i32);
        const gxPtr = fb.allocLocal(VALTYPE.i32);
        const gyPtr = fb.allocLocal(VALTYPE.i32);
        const dxPtr = fb.allocLocal(VALTYPE.i32);
        const prodPtr = fb.allocLocal(VALTYPE.i32);
        const prevProdPtr = fb.allocLocal(VALTYPE.i32);
        const mask = fb.allocLocal(VALTYPE.i32);
        const lane = fb.allocLocal(VALTYPE.i32);

        const pfxV = fb.allocLocal(VALTYPE.v128);
        const pfxMV = fb.allocLocal(VALTYPE.v128);
        const rawMask = fb.allocLocal(VALTYPE.i32);
        const oneV = fb.allocLocal(VALTYPE.v128);

        const emitRec = (stepExpr, isConst, orbitCode) => {
            for (let ln = 0; ln < 4; ln++) {
                fb.localGet(mask); fb.i32Const(1 << ln); fb.i32And();
                fb.ifVoid();
                fb.localGet(mCount); fb.i32Const(mem.MAX_MATCHES); fb.i32LtU();
                fb.ifVoid();
                fb.localGet(mCount); fb.i32Const(4); fb.i32Shl(); fb.i32Const(mem.MATCH_BUF); fb.i32Add();
                fb.localTee(lane);
                fb.localGet(batch); fb.i32Store(0);
                fb.localGet(lane);
                if (isConst) fb.i32Const(stepExpr);
                else fb.localGet(stepExpr);
                fb.i32Store(4);
                fb.localGet(lane); fb.i32Const(ln); fb.i32Store(8);
                fb.localGet(lane); fb.i32Const(orbitCode); fb.i32Store(12);
                fb.localGet(mCount); fb.i32Const(1); fb.i32Add(); fb.localSet(mCount);
                fb.end();
                fb.end();
            }
        };

        const emitDualSignPair = (baseOrbitCode, stepExpr, isConst) => {
            fb.localTee(rawMask);
            fb.ifVoid();
            fb.localGet(rawMask); fb.i32Const(15); fb.i32And();
            fb.localTee(mask);
            fb.ifVoid(); emitRec(stepExpr, isConst, baseOrbitCode); fb.end();
            fb.localGet(rawMask); fb.i32Const(4); fb.i32ShrU();
            fb.localTee(mask);
            fb.ifVoid(); emitRec(stepExpr, isConst, baseOrbitCode + 1); fb.end();
            fb.end();
        };

        const emitHash6Orbit = (nxPtr, pfxLoc, stepExpr, isConst, baseOrbitCode) => {
            fb.i32Const(nxPtr); fb.localGet(pfxLoc); fb.localGet(1);
            fb.call(fnIdx.hash9_dual_sign_check4);
            emitDualSignPair(baseOrbitCode, stepExpr, isConst);

            fb.i32Const(nxPtr); fb.i32Const(mem.CONST_BETA); fb.i32Const(mem.SCR_NX_B1); fb.call(fnIdx.fe9_mul4);
            fb.i32Const(mem.SCR_NX_B1); fb.i32Const(mem.SCR_NX_B1); fb.call(fnIdx.fe9_norm4);
            fb.i32Const(mem.SCR_NX_B1); fb.localGet(pfxLoc); fb.localGet(1);
            fb.call(fnIdx.hash9_dual_sign_check4);
            emitDualSignPair(baseOrbitCode + 2, stepExpr, isConst);

            fb.i32Const(nxPtr); fb.i32Const(mem.SCR_NX_B1); fb.i32Const(mem.SCR_TMP1); fb.call(fnIdx.fe9_add4);
            fb.i32Const(mem.CONST_BETA2); fb.i32Const(mem.SCR_TMP1); fb.i32Const(mem.SCR_NX_B2); fb.call(fnIdx.fe9_sub_norm4);
            fb.i32Const(mem.SCR_NX_B2); fb.localGet(pfxLoc); fb.localGet(1);
            fb.call(fnIdx.hash9_dual_sign_check4);
            emitDualSignPair(baseOrbitCode + 4, stepExpr, isConst);
        };

        fb.vSplat32(1); fb.localSet(oneV);
        fb.i32Const(0); fb.localSet(mCount);
        fb.i32Const(0); fb.localSet(batch);

        fb.blockVoid();
        fb.localGet(0); fb.i32Const(0); fb.i32GeS(); fb.i32Eqz(); fb.brIf(0);
        fb.localGet(0); fb.i32Eqz(); fb.brIf(0);

        fb.loopVoid();
        fb.vSplat32(2); fb.i32Const(mem.ANCHOR_Y); fb.vLoad(0); fb.localGet(oneV); fb.vAnd(); fb.i32x4Add();
        fb.localSet(pfxV);
        emitHash6Orbit(mem.ANCHOR_X, pfxV, 0, true, 1);

        fb.i32Const(0); fb.localSet(i);
        fb.i32Const(mem.GX_TABLE); fb.localSet(gxPtr);
        fb.i32Const(mem.DX_BUF); fb.localSet(dxPtr);
        fb.loopVoid();
        fb.localGet(gxPtr); fb.i32Const(mem.ANCHOR_X); fb.localGet(dxPtr);
        fb.call(fnIdx.fe9_sub_s_dx4);

        fb.localGet(i); fb.i32Eqz();
        fb.ifVoid();
        for (let limb = 0; limb < 9; limb++) {
            fb.i32Const(mem.PROD_BUF); fb.localGet(dxPtr); fb.vLoad(limb * 16); fb.vStore(limb * 16);
        }
        fb.elseOp();
        fb.localGet(i); fb.i32Const(FE4); fb.i32Mul(); fb.i32Const(mem.PROD_BUF); fb.i32Add();
        fb.localTee(prodPtr); fb.i32Const(FE4); fb.i32Sub(); fb.localSet(prevProdPtr);
        fb.localGet(prevProdPtr); fb.localGet(dxPtr); fb.localGet(prodPtr);
        fb.call(fnIdx.fe9_mul4);
        fb.end();

        fb.localGet(gxPtr); fb.i32Const(36); fb.i32Add(); fb.localSet(gxPtr);
        fb.localGet(dxPtr); fb.i32Const(FE4); fb.i32Add(); fb.localSet(dxPtr);
        fb.localGet(i); fb.i32Const(1); fb.i32Add(); fb.localTee(i);
        fb.i32Const(B); fb.i32LtU();
        fb.brIf(0);
        fb.end();

        const DX_B = mem.DX_BUF + B * FE4;
        const PROD_Bm1 = mem.PROD_BUF + (B - 1) * FE4;
        const PROD_B = mem.PROD_BUF + B * FE4;
        fb.i32Const(mem.ADV_X); fb.i32Const(mem.ANCHOR_X); fb.i32Const(DX_B); fb.call(fnIdx.fe9_sub_norm4);
        fb.i32Const(PROD_Bm1); fb.i32Const(DX_B); fb.i32Const(PROD_B); fb.call(fnIdx.fe9_mul4);

        fb.i32Const(PROD_B); fb.i32Const(mem.SCR_ACC_INV); fb.call(fnIdx.fe9_inv4);
        fb.i32Const(mem.SCR_ACC_INV); fb.i32Const(PROD_Bm1); fb.i32Const(mem.SCR_ADV_INV); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_ACC_INV); fb.i32Const(DX_B); fb.i32Const(mem.SCR_ACC_INV); fb.call(fnIdx.fe9_mul4);

        fb.i32Const(B - 1); fb.localSet(i);
        fb.loopVoid();
        fb.localGet(i); fb.i32Const(36); fb.i32Mul();
        fb.localTee(lane);
        fb.i32Const(mem.GX_TABLE); fb.i32Add(); fb.localSet(gxPtr);
        fb.localGet(lane); fb.i32Const(mem.GY_TABLE); fb.i32Add(); fb.localSet(gyPtr);

        fb.localGet(i);
        fb.ifVoid();
        fb.i32Const(mem.SCR_ACC_INV);
        fb.localGet(i); fb.i32Const(1); fb.i32Sub(); fb.i32Const(FE4); fb.i32Mul(); fb.i32Const(mem.PROD_BUF); fb.i32Add();
        fb.i32Const(mem.SCR_INV_DX); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_ACC_INV);
        fb.localGet(i); fb.i32Const(FE4); fb.i32Mul(); fb.i32Const(mem.DX_BUF); fb.i32Add();
        fb.i32Const(mem.SCR_ACC_INV); fb.call(fnIdx.fe9_mul4);
        fb.elseOp();
        for (let limb = 0; limb < 9; limb++) {
            fb.i32Const(mem.SCR_INV_DX); fb.i32Const(mem.SCR_ACC_INV); fb.vLoad(limb * 16); fb.vStore(limb * 16);
        }
        fb.end();

        fb.localGet(gyPtr); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_DY); fb.call(fnIdx.fe9_sub_s4);
        fb.i32Const(mem.SCR_DY); fb.i32Const(mem.SCR_INV_DX); fb.i32Const(mem.SCR_LAM); fb.call(fnIdx.fe9_mul4);
        fb.localGet(gxPtr); fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_TMP0); fb.call(fnIdx.fe9_add_s4);
        fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe9_sqr4);
        fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_TMP0); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe9_sub_norm4);
        fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe9_sub4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.ANCHOR_Y); fb.call(fnIdx.fe9_sub_parity4); fb.localSet(pfxV);

        fb.localGet(gyPtr); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_DY_M); fb.call(fnIdx.fe9_add_s4);
        fb.i32Const(mem.SCR_DY_M); fb.i32Const(mem.SCR_INV_DX); fb.i32Const(mem.SCR_LAM_M); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_LAM_M); fb.i32Const(mem.SCR_NX_M); fb.call(fnIdx.fe9_sqr4);
        fb.i32Const(mem.SCR_NX_M); fb.i32Const(mem.SCR_TMP0); fb.i32Const(mem.SCR_NX_M); fb.call(fnIdx.fe9_sub_norm4);
        fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_NX_M); fb.i32Const(mem.SCR_NY_M); fb.call(fnIdx.fe9_sub4);
        fb.i32Const(mem.SCR_NY_M); fb.i32Const(mem.SCR_LAM_M); fb.i32Const(mem.SCR_NY_M); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_NY_M); fb.i32Const(mem.ANCHOR_Y); fb.call(fnIdx.fe9_add_parity4); fb.localSet(pfxMV);

        fb.localGet(i); fb.i32Const(1); fb.i32Add(); fb.localSet(k);
        emitHash6Orbit(mem.SCR_NX, pfxV, k, false, 1);
        emitHash6Orbit(mem.SCR_NX_M, pfxMV, k, false, 7);

        fb.localGet(i); fb.i32Const(1); fb.i32Sub(); fb.localTee(i);
        fb.i32Const(0); fb.i32GeS();
        fb.brIf(0);
        fb.end();

        fb.i32Const(mem.ADV_Y); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_DY); fb.call(fnIdx.fe9_sub4);
        fb.i32Const(mem.SCR_DY); fb.i32Const(mem.SCR_ADV_INV); fb.i32Const(mem.SCR_LAM); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe9_sqr4);
        fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.ADV_X); fb.i32Const(mem.SCR_TMP0); fb.call(fnIdx.fe9_add4);
        fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_TMP0); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe9_sub_norm4);
        fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe9_sub4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe9_mul4);
        fb.i32Const(mem.SCR_NY); fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_NY); fb.call(fnIdx.fe9_sub_norm4);
        for (let limb = 0; limb < 9; limb++) {
            fb.i32Const(mem.ANCHOR_X); fb.i32Const(mem.SCR_NX); fb.vLoad(limb * 16); fb.vStore(limb * 16);
            fb.i32Const(mem.ANCHOR_Y); fb.i32Const(mem.SCR_NY); fb.vLoad(limb * 16); fb.vStore(limb * 16);
        }

        fb.localGet(batch); fb.i32Const(1); fb.i32Add(); fb.localTee(batch);
        fb.localGet(0); fb.i32LtU();
        fb.brIf(0);
        fb.end();
        fb.end();

        fb.localGet(mCount);
        return fb.buildBody();
    }

    function compileNovaModule({ batchB = 256, dualStream = false, multiTarget = false, orbitD6 = false } = {}) {
        const cache = global.__NOVA_WASM_MODULE_CACHE || (global.__NOVA_WASM_MODULE_CACHE = new Map());
        const cacheKey = `${batchB}|${dualStream ? 1 : 0}|${multiTarget ? 1 : 0}|${orbitD6 ? 1 : 0}`;
        const mem = getMemoryLayout(batchB, multiTarget, orbitD6);
        if (cache.has(cacheKey)) {
            const cached = cache.get(cacheKey);
            return { module: cached.module, mem, wasmByteLength: cached.wasmByteLength };
        }

        const fnIdx = {
            fe_add4: 0, fe_sub4: 1, fe_norm4: 2, fe_mul4: 3, fe_sqr4: 4,
            fe_inv4: 5, hash_check4: 6, hash_check8: 7,
            fe9_add4: 8, fe9_sub4: 9, fe9_norm4: 10, fe9_mul4: 11, fe9_sqr4: 12,
            fe9_inv4: 13, fe9_add_s4: 14, fe9_sub_s4: 15, fe9_sub_s_dx4: 16,
            fe9_sub_norm4: 17, fe9_sub_parity4: 18, fe9_add_parity4: 19,
            hash9_check4: 20, hash9_check8: 21,
            sweep_batches: 22,
            ut_hash_check4: 23, ut_hash_check8: 24,
            hash9_dual_sign_check4: 25,
        };

        const types = [
            [0x60, 3, VALTYPE.i32, VALTYPE.i32, VALTYPE.i32, 0],
            [0x60, 2, VALTYPE.i32, VALTYPE.i32, 0],
            [0x60, 3, VALTYPE.i32, VALTYPE.v128, VALTYPE.i32, 1, VALTYPE.i32],
            [0x60, 5, VALTYPE.i32, VALTYPE.v128, VALTYPE.i32, VALTYPE.v128, VALTYPE.i32, 1, VALTYPE.i32],
            [0x60, 2, VALTYPE.i32, VALTYPE.i32, 1, VALTYPE.i32],
            [0x60, 3, VALTYPE.i32, VALTYPE.i32, VALTYPE.i32, 1, VALTYPE.i32],
            [0x60, 5, VALTYPE.i32, VALTYPE.i32, VALTYPE.i32, VALTYPE.i32, VALTYPE.i32, 1, VALTYPE.i32],
            [0x60, 2, VALTYPE.i32, VALTYPE.i32, 1, VALTYPE.v128],
        ];
        const funcTypes = [
            0, 0, 1, 0, 1, 1, 2, 3,
            0, 0, 1, 0, 1, 1, 0, 0, 0, 0, 7, 7, 2, 3,
            4, 5, 6, 2,
        ];

        const bodies = [
            buildFeAddSub(false),
            buildFeAddSub(true),
            buildFeNorm(),
            buildFeMul(),
            buildFeSqr(),
            buildFeInv(mem, fnIdx),
            buildHashCheck4(mem),
            buildHashCheck8(mem),
            buildFe9AddSub(false),
            buildFe9AddSub(true),
            buildFe9Norm(),
            buildFe9Mul(),
            buildFe9Sqr(),
            buildFe9Inv(mem, fnIdx),
            buildFe9AddSubScalar(false),
            buildFe9AddSubScalar(true),
            buildFe9SubScalarDx(),
            buildFe9SubNorm(),
            buildFe9Parity(false),
            buildFe9Parity(true),
            buildHash9Check4(mem),
            buildHash9Check8(mem),
            orbitD6 ? buildSweepBatchesD6(mem, fnIdx) : buildSweepBatches9(mem, fnIdx, dualStream),
            (() => {
                const fb = new WasmFuncBuilder(3);
                fb.localGet(0); fb.localGet(1); fb.vLoad(0); fb.localGet(2);
                fb.call(fnIdx.hash_check4);
                return fb.buildBody();
            })(),
            (() => {
                const fb = new WasmFuncBuilder(5);
                fb.localGet(0); fb.localGet(1); fb.vLoad(0);
                fb.localGet(2); fb.localGet(3); fb.vLoad(0);
                fb.localGet(4);
                fb.call(fnIdx.hash_check8);
                return fb.buildBody();
            })(),
            buildHash9DualSignCheck4(mem),
        ];

        const pages = Math.max(16, Math.ceil((mem.TOTAL_BYTES + 65536) / 65536));
        const typeSec = sec(1, [...uleb(types.length), ...types.flat()]);
        const funcSec = sec(3, [...uleb(funcTypes.length), ...funcTypes]);
        const memSec = sec(5, [1, 0x00, ...uleb(pages)]);

        const exportEntries = [
            ['memory', 0x02, 0],
            ['fe_add4', 0x00, fnIdx.fe_add4],
            ['fe_sub4', 0x00, fnIdx.fe_sub4],
            ['fe_norm4', 0x00, fnIdx.fe_norm4],
            ['fe_mul4', 0x00, fnIdx.fe_mul4],
            ['fe_sqr4', 0x00, fnIdx.fe_sqr4],
            ['fe_inv4', 0x00, fnIdx.fe_inv4],
            ['fe9_norm4', 0x00, fnIdx.fe9_norm4],
            ['fe9_mul4', 0x00, fnIdx.fe9_mul4],
            ['fe9_sqr4', 0x00, fnIdx.fe9_sqr4],
            ['fe9_inv4', 0x00, fnIdx.fe9_inv4],
            ['fe9_sub_s_dx4', 0x00, fnIdx.fe9_sub_s_dx4],
            ['sweep_batches', 0x00, fnIdx.sweep_batches],
            ['ut_hash_check4', 0x00, fnIdx.ut_hash_check4],
            ['ut_hash_check8', 0x00, fnIdx.ut_hash_check8],
        ];
        const exportSec = sec(7, [
            ...uleb(exportEntries.length),
            ...exportEntries.flatMap(([name, kind, idx]) => [...strBytes(name), kind, ...uleb(idx)]),
        ]);
        const codeSec = sec(10, [
            ...uleb(bodies.length),
            ...bodies.flatMap((b) => [...uleb(b.length), ...b]),
        ]);

        const wasmBytes = new Uint8Array([
            0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
            ...typeSec, ...funcSec, ...memSec, ...exportSec, ...codeSec,
        ]);

        ensure(typeof WebAssembly !== 'undefined' && WebAssembly.validate(wasmBytes), 'NOVA WASM v128 validation failed');
        const module = new WebAssembly.Module(wasmBytes);
        cache.set(cacheKey, { module, wasmByteLength: wasmBytes.length });
        return { module, mem, wasmByteLength: wasmBytes.length };
    }

    // ======================= Pure-JS Field / EC & Exact Hash160 Verification =======================
    function modP(a) {
        const r = a % SECP_P;
        return r >= 0n ? r : r + SECP_P;
    }

    function modInvP(a) {
        let u = modP(a);
        if (u === 0n) return 0n;
        let v = SECP_P, x1 = 1n, x2 = 0n;
        while (u !== 1n) {
            const q = v / u;
            const r = v - q * u;
            const x = x2 - q * x1;
            v = u; u = r;
            x2 = x1; x1 = x;
        }
        return modP(x1);
    }

    function pointAddAffine(x1, y1, x2, y2) {
        if (x1 === 0n && y1 === 0n) return [x2, y2];
        if (x2 === 0n && y2 === 0n) return [x1, y1];
        if (x1 === x2) {
            if (y1 === y2) {
                const lam = ((3n * x1 * x1) % SECP_P) * modInvP((2n * y1) % SECP_P) % SECP_P;
                const x3 = ((lam * lam - 2n * x1) % SECP_P + SECP_P) % SECP_P;
                const y3 = ((lam * (x1 - x3) - y1) % SECP_P + SECP_P) % SECP_P;
                return [x3, y3];
            }
            return [0n, 0n];
        }
        const dx = ((x2 - x1) % SECP_P + SECP_P) % SECP_P;
        const dy = ((y2 - y1) % SECP_P + SECP_P) % SECP_P;
        const lam = (dy * modInvP(dx)) % SECP_P;
        const x3 = ((lam * lam - x1 - x2) % SECP_P + SECP_P) % SECP_P;
        const y3 = ((lam * (x1 - x3) - y1) % SECP_P + SECP_P) % SECP_P;
        return [x3, y3];
    }

    function jacDouble(X1, Y1, Z1) {
        if (Z1 === 0n || Y1 === 0n) return [0n, 1n, 0n];
        const A = (X1 * X1) % SECP_P;
        const B = (Y1 * Y1) % SECP_P;
        const C = (B * B) % SECP_P;
        const t1 = (X1 + B) % SECP_P;
        const D = modP(2n * (t1 * t1 - A - C));
        const E = (3n * A) % SECP_P;
        const F = (E * E) % SECP_P;
        const X3 = modP(F - 2n * D);
        const Y3 = modP(E * (D - X3) - 8n * C);
        const Z3 = (2n * Y1 * Z1) % SECP_P;
        return [X3, Y3, Z3];
    }

    function jacAddMixed(X1, Y1, Z1, x2, y2) {
        if (Z1 === 0n) return (x2 === 0n && y2 === 0n) ? [0n, 1n, 0n] : [x2, y2, 1n];
        if (x2 === 0n && y2 === 0n) return [X1, Y1, Z1];
        const Z1Z1 = (Z1 * Z1) % SECP_P;
        const U2 = (x2 * Z1Z1) % SECP_P;
        const S2 = ((y2 * Z1) % SECP_P) * Z1Z1 % SECP_P;
        const H = modP(U2 - X1);
        const r = modP(S2 - Y1);
        if (H === 0n) {
            if (r === 0n) return jacDouble(X1, Y1, Z1);
            return [0n, 1n, 0n];
        }
        const HH = (H * H) % SECP_P;
        const HHH = (HH * H) % SECP_P;
        const V = (X1 * HH) % SECP_P;
        const X3 = modP(r * r - HHH - 2n * V);
        const Y3 = modP(r * (V - X3) - Y1 * HHH);
        const Z3 = (Z1 * H) % SECP_P;
        return [X3, Y3, Z3];
    }

    function jacToAffine(X, Y, Z) {
        if (Z === 0n) return [0n, 0n];
        const zInv = modInvP(Z);
        const zInv2 = (zInv * zInv) % SECP_P;
        const zInv3 = (zInv2 * zInv) % SECP_P;
        return [(X * zInv2) % SECP_P, (Y * zInv3) % SECP_P];
    }

    function jacBatchToAffine(pts) {
        const n = pts.length;
        if (n === 0) return [];
        const prod = new Array(n);
        let acc = 1n;
        for (let i = 0; i < n; i++) {
            const z = pts[i][2];
            if (z !== 0n) {
                acc = (acc * z) % SECP_P;
            }
            prod[i] = acc;
        }
        let invAcc = modInvP(acc);
        const out = new Array(n);
        for (let i = n - 1; i >= 0; i--) {
            const pt = pts[i];
            const Z = pt[2];
            if (Z === 0n) {
                out[i] = [0n, 0n];
                continue;
            }
            const prev = i > 0 ? prod[i - 1] : 1n;
            const zInv = (invAcc * prev) % SECP_P;
            invAcc = (invAcc * Z) % SECP_P;
            const zInv2 = (zInv * zInv) % SECP_P;
            const zInv3 = (zInv2 * zInv) % SECP_P;
            out[i] = [(pt[0] * zInv2) % SECP_P, (pt[1] * zInv3) % SECP_P];
        }
        return out;
    }

    let _G_POW2 = null;
    function getGPow2Table() {
        if (_G_POW2) return _G_POW2;
        const jacPts = new Array(256);
        let X = GX, Y = GY, Z = 1n;
        jacPts[0] = [X, Y, Z];
        for (let i = 1; i < 256; i++) {
            [X, Y, Z] = jacDouble(X, Y, Z);
            jacPts[i] = [X, Y, Z];
        }
        _G_POW2 = jacBatchToAffine(jacPts);
        return _G_POW2;
    }

    function scalarMulJacBase(k) {
        let scalar = ((k % SECP_N) + SECP_N) % SECP_N;
        if (scalar === 0n) return [0n, 1n, 0n];
        const tbl = getGPow2Table();
        let rx = 0n, ry = 1n, rz = 0n;
        let bit = 0;
        while (scalar > 0n) {
            if (scalar & 1n) {
                const pt = tbl[bit];
                [rx, ry, rz] = jacAddMixed(rx, ry, rz, pt[0], pt[1]);
            }
            scalar >>= 1n;
            bit++;
        }
        return [rx, ry, rz];
    }

    function scalarMul(k, bx = GX, by = GY) {
        let scalar = ((k % SECP_N) + SECP_N) % SECP_N;
        if (scalar === 0n) return [0n, 0n];
        if (bx === GX && by === GY) {
            const [rx, ry, rz] = scalarMulJacBase(scalar);
            return jacToAffine(rx, ry, rz);
        }
        const px = modP(bx), py = modP(by);
        if (px === 0n && py === 0n) return [0n, 0n];
        const bitLen = scalar.toString(2).length;
        let rx = px, ry = py, rz = 1n;
        for (let i = bitLen - 2; i >= 0; i--) {
            [rx, ry, rz] = jacDouble(rx, ry, rz);
            if ((scalar >> BigInt(i)) & 1n) {
                [rx, ry, rz] = jacAddMixed(rx, ry, rz, px, py);
            }
        }
        return jacToAffine(rx, ry, rz);
    }

    const _shaW = new Int32Array(64);
    function sha256Bytes33(pub33) {
        for (let i = 0; i < 8; i++) {
            const p = i * 4;
            _shaW[i] = ((pub33[p] << 24) | (pub33[p + 1] << 16) | (pub33[p + 2] << 8) | pub33[p + 3]) | 0;
        }
        _shaW[8] = ((pub33[32] << 24) | 0x00800000) | 0;
        _shaW[9] = 0; _shaW[10] = 0; _shaW[11] = 0;
        _shaW[12] = 0; _shaW[13] = 0; _shaW[14] = 0;
        _shaW[15] = 264;
        for (let t = 16; t < 64; t++) {
            const w15 = _shaW[t - 15];
            const w2 = _shaW[t - 2];
            const s0 = ((w15 >>> 7) | (w15 << 25)) ^ ((w15 >>> 18) | (w15 << 14)) ^ (w15 >>> 3);
            const s1 = ((w2 >>> 17) | (w2 << 15)) ^ ((w2 >>> 19) | (w2 << 13)) ^ (w2 >>> 10);
            _shaW[t] = (_shaW[t - 16] + s0 + _shaW[t - 7] + s1) | 0;
        }
        let a = SHA256_H0[0], b = SHA256_H0[1], c = SHA256_H0[2], d = SHA256_H0[3];
        let e = SHA256_H0[4], f = SHA256_H0[5], g = SHA256_H0[6], h = SHA256_H0[7];
        for (let t = 0; t < 64; t++) {
            const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
            const ch = (e & f) ^ ((~e) & g);
            const t1 = (h + S1 + ch + SHA256_K[t] + _shaW[t]) | 0;
            const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
            const maj = (a & b) ^ (a & c) ^ (b & c);
            const t2 = (S0 + maj) | 0;
            h = g; g = f; f = e; e = (d + t1) | 0;
            d = c; c = b; b = a; a = (t1 + t2) | 0;
        }
        const H = [
            (SHA256_H0[0] + a) >>> 0, (SHA256_H0[1] + b) >>> 0,
            (SHA256_H0[2] + c) >>> 0, (SHA256_H0[3] + d) >>> 0,
            (SHA256_H0[4] + e) >>> 0, (SHA256_H0[5] + f) >>> 0,
            (SHA256_H0[6] + g) >>> 0, (SHA256_H0[7] + h) >>> 0,
        ];
        const out = new Uint8Array(32);
        for (let i = 0; i < 8; i++) {
            const v = H[i];
            out[i * 4] = (v >>> 24) & 0xFF;
            out[i * 4 + 1] = (v >>> 16) & 0xFF;
            out[i * 4 + 2] = (v >>> 8) & 0xFF;
            out[i * 4 + 3] = v & 0xFF;
        }
        return out;
    }

    function ripemd160Bytes32(msg32) {
        const X = new Int32Array(16);
        for (let i = 0; i < 8; i++) {
            const p = i * 4;
            X[i] = (msg32[p] | (msg32[p + 1] << 8) | (msg32[p + 2] << 16) | (msg32[p + 3] << 24)) | 0;
        }
        X[8] = 0x80;
        X[14] = 256;

        const rol = (x, s) => ((x << s) | (x >>> (32 - s))) | 0;
        const rmdF = (j, x, y, z) => {
            if (j < 16) return x ^ y ^ z;
            if (j < 32) return (x & y) | ((~x) & z);
            if (j < 48) return (x | (~y)) ^ z;
            if (j < 64) return (x & z) | (y & (~z));
            return x ^ (y | (~z));
        };

        let al = RMD_H0[0] | 0, bl = RMD_H0[1] | 0, cl = RMD_H0[2] | 0, dl = RMD_H0[3] | 0, el = RMD_H0[4] | 0;
        let ar = al, br = bl, cr = cl, dr = dl, er = el;
        for (let j = 0; j < 80; j++) {
            const rnd = Math.floor(j / 16);
            const tl = (rol((al + rmdF(j, bl, cl, dl) + X[RMD_ZL[j]] + RMD_KL[rnd]) | 0, RMD_SL[j]) + el) | 0;
            al = el; el = dl; dl = rol(cl, 10); cl = bl; bl = tl;

            const tr = (rol((ar + rmdF(79 - j, br, cr, dr) + X[RMD_ZR[j]] + RMD_KR[rnd]) | 0, RMD_SR[j]) + er) | 0;
            ar = er; er = dr; dr = rol(cr, 10); cr = br; br = tr;
        }
        const words = [
            (RMD_H0[1] + cl + dr) >>> 0,
            (RMD_H0[2] + dl + er) >>> 0,
            (RMD_H0[3] + el + ar) >>> 0,
            (RMD_H0[4] + al + br) >>> 0,
            (RMD_H0[0] + bl + cr) >>> 0,
        ];
        const out = new Uint8Array(20);
        for (let i = 0; i < 5; i++) {
            const w = words[i];
            out[i * 4] = w & 0xFF;
            out[i * 4 + 1] = (w >>> 8) & 0xFF;
            out[i * 4 + 2] = (w >>> 16) & 0xFF;
            out[i * 4 + 3] = (w >>> 24) & 0xFF;
        }
        return out;
    }

    function computeHash160Bytes(k) {
        const [x, y] = scalarMul(k);
        const pub = new Uint8Array(33);
        pub[0] = (y & 1n) === 0n ? 0x02 : 0x03;
        let cur = x;
        for (let i = 32; i >= 1; i--) {
            pub[i] = Number(cur & 0xFFn);
            cur >>= 8n;
        }
        return ripemd160Bytes32(sha256Bytes33(pub));
    }

    function bytesToHex(bytes) {
        let hex = '';
        for (let i = 0; i < bytes.length; i++) {
            hex += bytes[i].toString(16).padStart(2, '0');
        }
        return hex;
    }

    function computeHash160Hex(k) {
        return bytesToHex(computeHash160Bytes(k));
    }

    function bigIntTo10x26(v) {
        const limbs = new Uint32Array(10);
        let cur = ((v % SECP_P) + SECP_P) % SECP_P;
        for (let i = 0; i < 9; i++) {
            limbs[i] = Number(cur & 0x3FFFFFFn);
            cur >>= 26n;
        }
        limbs[9] = Number(cur & 0x3FFFFFn);
        return limbs;
    }

    function read10x26Lane(m32, ptr, lane) {
        let val = 0n;
        for (let i = 9; i >= 0; i--) {
            val = (val << (i === 9 ? 0n : 26n)) + BigInt(m32[(ptr + i * 16 + lane * 4) >> 2] >>> 0);
        }
        return val;
    }

    function write10x26Lane(m32, ptr, lane, valBig) {
        const limbs = bigIntTo10x26(valBig);
        for (let i = 0; i < 10; i++) {
            m32[(ptr + i * 16 + lane * 4) >> 2] = limbs[i];
        }
    }

    function write10x26Splat(m32, ptr, valBig) {
        const limbs = bigIntTo10x26(valBig);
        for (let i = 0; i < 10; i++) {
            const base = (ptr + i * 16) >> 2;
            const lv = limbs[i];
            m32[base] = lv; m32[base + 1] = lv; m32[base + 2] = lv; m32[base + 3] = lv;
        }
    }

    function bigIntTo9x29(v) {
        const limbs = new Uint32Array(9);
        let cur = ((v % SECP_P) + SECP_P) % SECP_P;
        for (let i = 0; i < 8; i++) {
            limbs[i] = Number(cur & 0x1FFFFFFFn);
            cur >>= 29n;
        }
        limbs[8] = Number(cur & 0x00FFFFFFn);
        return limbs;
    }

    function read9x29Lane(m32, ptr, lane) {
        let val = 0n;
        for (let i = 8; i >= 0; i--) {
            val = (val << (i === 8 ? 0n : 29n)) + BigInt(m32[(ptr + i * 16 + lane * 4) >> 2] >>> 0);
        }
        return val;
    }

    function write9x29Lane(m32, ptr, lane, valBig) {
        const limbs = bigIntTo9x29(valBig);
        for (let i = 0; i < 9; i++) {
            m32[(ptr + i * 16 + lane * 4) >> 2] = limbs[i];
        }
    }

    function write9x29Splat(m32, ptr, valBig) {
        const limbs = bigIntTo9x29(valBig);
        for (let i = 0; i < 9; i++) {
            const base = (ptr + i * 16) >> 2;
            const lv = limbs[i];
            m32[base] = lv; m32[base + 1] = lv; m32[base + 2] = lv; m32[base + 3] = lv;
        }
    }

    class FeistelBlockPermuter {
        constructor(numBlocks, seed = 0x4E4F5641) {
            this.numBlocks = Number(numBlocks);
            ensure(this.numBlocks >= 1 && this.numBlocks <= 0x3FFFFFFF, 'FeistelBlockPermuter numBlocks out of 30-bit range');
            let bits = 2;
            while ((1 << bits) < this.numBlocks) bits++;
            if (bits & 1) bits++;
            this.bits = bits;
            this.domainMask = (1 << bits) - 1;
            this.leftBits = bits >> 1;
            this.rightBits = bits >> 1;
            this.leftMask = (1 << this.leftBits) - 1;
            this.rightMask = (1 << this.rightBits) - 1;
            this.keys = [
                (seed ^ 0x9E3779B9) >>> 0,
                (seed ^ 0x85EBCA6B) >>> 0,
                (seed ^ 0xC2B2AE35) >>> 0,
                (seed ^ 0x27D4EB2F) >>> 0,
            ];
        }

        _roundFn(rVal, k) {
            let x = (rVal ^ k) >>> 0;
            x = Math.imul(x ^ (x >>> 16), 0x7FEB352D) >>> 0;
            x = Math.imul(x ^ (x >>> 15), 0x846CA68B) >>> 0;
            return (x ^ (x >>> 16)) >>> 0;
        }

        _feistelBits(idx) {
            let L = (idx >>> this.rightBits) & this.leftMask;
            let R = idx & this.rightMask;
            for (let r = 0; r < 4; r++) {
                const newL = R & this.leftMask;
                const newR = (L ^ (this._roundFn(R, this.keys[r]) & this.rightMask)) & this.rightMask;
                L = newL;
                R = newR;
            }
            return ((L << this.rightBits) | R) & this.domainMask;
        }

        permute(idx) {
            if (this.numBlocks === 1) return 0;
            let x = idx;
            do {
                x = this._feistelBits(x);
            } while (x >= this.numBlocks);
            return x;
        }
    }

    function createNovaRunner({ batchB = 256, dualStream = false, multiTarget = false, orbitD6 = false } = {}) {
        const compiled = compileNovaModule({ batchB, dualStream, multiTarget, orbitD6 });
        const inst = new WebAssembly.Instance(compiled.module);
        const ex = inst.exports;
        const mem = compiled.mem;
        const m32 = new Uint32Array(ex.memory.buffer);
        const m8 = new Uint8Array(ex.memory.buffer);

        const jacTable = new Array(batchB);
        let jx = GX, jy = GY, jz = 1n;
        for (let i = 0; i < batchB; i++) {
            jacTable[i] = [jx, jy, jz];
            if (i + 1 < batchB) [jx, jy, jz] = jacAddMixed(jx, jy, jz, GX, GY);
        }
        const affTable = jacBatchToAffine(jacTable);
        for (let i = 0; i < batchB; i++) {
            const lx = bigIntTo9x29(affTable[i][0]);
            const ly = bigIntTo9x29(affTable[i][1]);
            const bx = (mem.GX_TABLE + i * 36) >> 2;
            const by = (mem.GY_TABLE + i * 36) >> 2;
            for (let l = 0; l < 9; l++) {
                m32[bx + l] = lx[l];
                m32[by + l] = ly[l];
            }
        }

        const laneStride = 2 * batchB + 1;
        const batchStride = 4 * laneStride;
        const laneStridePt = scalarMul(BigInt(laneStride));
        const advPt = scalarMul(BigInt(batchStride));
        write9x29Splat(m32, mem.ADV_X, advPt[0]);
        write9x29Splat(m32, mem.ADV_Y, advPt[1]);
        if (mem.orbitD6) {
            write9x29Splat(m32, mem.CONST_BETA, SECP_BETA);
            write9x29Splat(m32, mem.CONST_BETA2, 0n);
        }

        let targetHex = null;
        let targetW2Adj = 0;
        let targetSet = null;
        let anchorStartKey = 0n;

        return {
            batchB,
            dualStream,
            multiTarget: Boolean(multiTarget),
            orbitD6: Boolean(orbitD6),
            laneStride,
            batchStride,
            keysPerBatch: orbitD6 ? (batchStride * 6) : batchStride,
            wasmByteLength: compiled.wasmByteLength,
            ex,
            mem,
            m32,
            m8,
            initTarget(targetHash160Hex) {
                const clean = String(targetHash160Hex).trim().toLowerCase();
                ensure(/^[0-9a-f]{40}$/.test(clean), 'Target HASH160 must be 40 hex chars');
                targetHex = clean;
                const b8 = parseInt(clean.slice(16, 18), 16);
                const b9 = parseInt(clean.slice(18, 20), 16);
                const b10 = parseInt(clean.slice(20, 22), 16);
                const b11 = parseInt(clean.slice(22, 24), 16);
                const w2 = (b8 | (b9 << 8) | (b10 << 16) | (b11 << 24)) >>> 0;
                targetW2Adj = (w2 - RMD_H0[3]) >>> 0;
            },
            initTargetSet(hash160List) {
                ensure(mem.multiTarget, 'initTargetSet requires multiTarget: true runner');
                const bloomStart32 = mem.BLOOM_BUF >> 2;
                const bloomEnd32 = bloomStart32 + (mem.BLOOM_BYTES >> 2);
                m32.fill(0, bloomStart32, bloomEnd32);
                const nextSet = new Set();
                if (hash160List) {
                    for (const raw of hash160List) {
                        const clean = String(raw || '').trim().toLowerCase();
                        if (!/^[0-9a-f]{40}$/.test(clean)) continue;
                        nextSet.add(clean);
                        const b8 = parseInt(clean.slice(16, 18), 16);
                        const b9 = parseInt(clean.slice(18, 20), 16);
                        const b10 = parseInt(clean.slice(20, 22), 16);
                        const b11 = parseInt(clean.slice(22, 24), 16);
                        const w2 = (b8 | (b9 << 8) | (b10 << 16) | (b11 << 24)) >>> 0;
                        const w = (w2 - RMD_H0[3]) >>> 0;
                        const h1 = w & 0x3FFFFF;
                        const h2 = ((w >>> 10) ^ Math.imul(w, 0x9E3779B1 | 0)) & 0x3FFFFF;
                        const h3 = ((w >>> 7) ^ Math.imul(w, 0x85EBCA6B | 0)) & 0x3FFFFF;
                        m32[bloomStart32 + (h1 >>> 5)] |= (1 << (h1 & 31));
                        m32[bloomStart32 + (h2 >>> 5)] |= (1 << (h2 & 31));
                        m32[bloomStart32 + (h3 >>> 5)] |= (1 << (h3 & 31));
                    }
                }
                targetSet = nextSet;
                return nextSet.size;
            },
            setStartKey(startK) {
                anchorStartKey = BigInt(startK);
                const bBig = BigInt(batchB);
                const p0 = scalarMulJacBase(anchorStartKey + bBig);
                const p1 = jacAddMixed(p0[0], p0[1], p0[2], laneStridePt[0], laneStridePt[1]);
                const p2 = jacAddMixed(p1[0], p1[1], p1[2], laneStridePt[0], laneStridePt[1]);
                const p3 = jacAddMixed(p2[0], p2[1], p2[2], laneStridePt[0], laneStridePt[1]);
                const pts = jacBatchToAffine([p0, p1, p2, p3]);
                for (let lane = 0; lane < 4; lane++) {
                    write9x29Lane(m32, mem.ANCHOR_X, lane, pts[lane][0]);
                    write9x29Lane(m32, mem.ANCHOR_Y, lane, pts[lane][1]);
                }
            },
            scanBatches(nBatches, minK = 1n, maxK = SECP_N - 1n) {
                const isMulti = Boolean(mem.multiTarget);
                const isD6 = Boolean(mem.orbitD6);
                if (isMulti) {
                    ensure(targetSet !== null && targetSet.size > 0, 'initTargetSet must be called before scanBatches');
                } else {
                    ensure(targetHex !== null, 'initTarget must be called before scanBatches');
                }
                const matchCount = ex.sweep_batches(nBatches, isMulti ? 0 : targetW2Adj);
                const baseBatchStart = anchorStartKey;
                anchorStartKey += BigInt(nBatches) * BigInt(batchStride);
                let solvedKey = null;
                let matchedH160 = null;

                if (matchCount > 0) {
                    const bBig = BigInt(batchB);
                    const lsBig = BigInt(laneStride);
                    const bsBig = BigInt(batchStride);
                    for (let m = 0; m < matchCount; m++) {
                        const base = (mem.MATCH_BUF + m * 16) >> 2;
                        const batchIdx = m32[base];
                        const stepIdx = m32[base + 1];
                        const laneIdx = m32[base + 2];
                        const signCode = m32[base + 3];
                        const centerK = baseBatchStart + BigInt(batchIdx) * bsBig + bBig + BigInt(laneIdx) * lsBig;
                        let candK = centerK;
                        let subSlot = 0;
                        if (isD6) {
                            const baseP = (signCode <= 6) ? (centerK + BigInt(stepIdx)) : (centerK - BigInt(stepIdx));
                            subSlot = (signCode - 1) % 6;
                            if (subSlot === 0) candK = baseP;
                            else if (subSlot === 1) candK = SECP_N - baseP;
                            else if (subSlot === 2) candK = (SECP_LAMBDA * baseP) % SECP_N;
                            else if (subSlot === 3) candK = SECP_N - ((SECP_LAMBDA * baseP) % SECP_N);
                            else if (subSlot === 4) candK = (SECP_LAMBDA2 * baseP) % SECP_N;
                            else candK = SECP_N - ((SECP_LAMBDA2 * baseP) % SECP_N);
                        } else {
                            if (signCode === 1) candK = centerK + BigInt(stepIdx);
                            else if (signCode === 2) candK = centerK - BigInt(stepIdx);
                        }

                        const inBounds = (subSlot === 0 || !isMulti)
                            ? (candK >= minK && candK <= maxK)
                            : (candK >= 1n && candK < SECP_N);
                        if (inBounds) {
                            const h160 = computeHash160Hex(candK);
                            if (isMulti ? targetSet.has(h160) : (h160 === targetHex)) {
                                solvedKey = candK;
                                matchedH160 = h160;
                                break;
                            }
                        }
                    }
                }
                return {
                    keysChecked: nBatches * batchStride * (isD6 ? 6 : 1),
                    pointsChecked: nBatches * batchStride,
                    solvedKey,
                    matchedH160,
                    matchCount,
                };
            },
        };
    }

    // ======================= NOVA-V2 Kangaroo SIMD WASM Kernel =======================
    function getKangarooMemoryLayout(numGroups) {
        ensure(numGroups >= 1 && numGroups <= 256, 'numGroups must be in [1..256]');
        const FE4 = 160;
        const J_COUNT = 32;
        const M = numGroups * 4;
        const MAX_DP_HITS = 4096;
        let off = 0;
        const alloc = (bytes) => {
            const cur = (off + 15) & ~15;
            off = cur + bytes;
            return cur;
        };

        const KX = alloc(numGroups * FE4);
        const KY = alloc(numGroups * FE4);
        const JX_CUR = alloc(numGroups * FE4);
        const JY_CUR = alloc(numGroups * FE4);
        const DX_BUF = alloc(numGroups * FE4);
        const PROD_BUF = alloc(numGroups * FE4);

        const SCR_DY = alloc(FE4);
        const SCR_LAM = alloc(FE4);
        const SCR_NX = alloc(FE4);
        const SCR_NY = alloc(FE4);
        const SCR_ACC_INV = alloc(FE4);
        const SCR_INV_DX = alloc(FE4);

        const INV_X2 = alloc(FE4);
        const INV_X3 = alloc(FE4);
        const INV_X6 = alloc(FE4);
        const INV_X9 = alloc(FE4);
        const INV_X11 = alloc(FE4);
        const INV_X22 = alloc(FE4);
        const INV_X44 = alloc(FE4);
        const INV_X88 = alloc(FE4);
        const INV_X176 = alloc(FE4);
        const INV_X220 = alloc(FE4);
        const INV_X223 = alloc(FE4);
        const INV_ACC = alloc(FE4);

        const JX_TBL = alloc(J_COUNT * 40);
        const JY_TBL = alloc(J_COUNT * 40);
        const JD_LO = alloc(J_COUNT * 8);
        const JD_HI = alloc(J_COUNT * 8);
        const KD_LO = alloc(M * 8);
        const KD_HI = alloc(M * 8);
        const DP_BUF = alloc(MAX_DP_HITS * 64);
        const TOTAL_BYTES = off;

        return {
            numGroups, M, FE4, J_COUNT, MAX_DP_HITS,
            KX, KY, JX_CUR, JY_CUR, DX_BUF, PROD_BUF,
            SCR_DY, SCR_LAM, SCR_NX, SCR_NY, SCR_ACC_INV, SCR_INV_DX,
            INV_X2, INV_X3, INV_X6, INV_X9, INV_X11, INV_X22, INV_X44,
            INV_X88, INV_X176, INV_X220, INV_X223, INV_ACC,
            JX_TBL, JY_TBL, JD_LO, JD_HI, KD_LO, KD_HI, DP_BUF, TOTAL_BYTES,
        };
    }

    function buildKangStepCycles(mem, fnIdx) {
        const fb = new WasmFuncBuilder(2);
        const cyc = fb.allocLocal(VALTYPE.i32);
        const g = fb.allocLocal(VALTYPE.i32);
        const off160 = fb.allocLocal(VALTYPE.i32);
        const kOff8Base = fb.allocLocal(VALTYPE.i32);
        const jIdx = fb.allocLocal(VALTYPE.i32);
        const jOff8 = fb.allocLocal(VALTYPE.i32);
        const jOff40 = fb.allocLocal(VALTYPE.i32);
        const dpCount = fb.allocLocal(VALTYPE.i32);
        const mask = fb.allocLocal(VALTYPE.i32);
        const dpOff = fb.allocLocal(VALTYPE.i32);
        const oldLo = fb.allocLocal(VALTYPE.i64);
        const newLo = fb.allocLocal(VALTYPE.i64);
        const dpMaskVec = fb.allocLocal(VALTYPE.v128);
        const vZero = fb.allocLocal(VALTYPE.v128);

        const G = mem.numGroups;
        const LAST_OFF160 = (G - 1) * 160;
        const LAST_KOFF8 = (G - 1) * 32;

        fb.localGet(1); fb.vSplat32Dynamic(); fb.localSet(dpMaskVec);
        fb.vSplat32(0); fb.localSet(vZero);
        fb.i32Const(0); fb.localSet(dpCount);

        fb.localGet(0); fb.i32Const(0); fb.i32GeS();
        fb.ifVoid();
        fb.localGet(0); fb.i32Eqz();
        fb.ifVoid();
        fb.elseOp();

        fb.i32Const(0); fb.localSet(cyc);
        fb.loopVoid();

        // ---- FORWARD PASS: g = 0 .. G-1 ----
        fb.i32Const(0); fb.localSet(g);
        fb.i32Const(0); fb.localSet(off160);
        fb.i32Const(0); fb.localSet(kOff8Base);
        fb.loopVoid();

        for (let lane = 0; lane < 4; lane++) {
            // Use limb 1 (bits 26..30 of canonical x) -> independent of dpMask32 on limb 0
            fb.localGet(off160); fb.i32Load(mem.KX + 16 + lane * 4);
            fb.i32Const(31); fb.i32And(); fb.localTee(jIdx);
            fb.i32Const(3); fb.i32Shl(); fb.localSet(jOff8);
            fb.localGet(jIdx); fb.i32Const(40); fb.i32Mul(); fb.localSet(jOff40);

            fb.localGet(kOff8Base); fb.i64Load(mem.KD_LO + lane * 8); fb.localTee(oldLo);
            fb.localGet(jOff8); fb.i64Load(mem.JD_LO); fb.i64Add(); fb.localSet(newLo);
            fb.localGet(kOff8Base); fb.localGet(newLo); fb.i64Store(mem.KD_LO + lane * 8);

            fb.localGet(kOff8Base);
            fb.localGet(kOff8Base); fb.i64Load(mem.KD_HI + lane * 8);
            fb.localGet(jOff8); fb.i64Load(mem.JD_HI); fb.i64Add();
            fb.localGet(newLo); fb.localGet(oldLo); fb.i64LtU(); fb.i64ExtendI32U(); fb.i64Add();
            fb.i64Store(mem.KD_HI + lane * 8);

            for (let l = 0; l < 10; l++) {
                fb.localGet(off160);
                fb.localGet(jOff40); fb.i32Load(mem.JX_TBL + l * 4);
                fb.i32Store(mem.JX_CUR + l * 16 + lane * 4);

                fb.localGet(off160);
                fb.localGet(jOff40); fb.i32Load(mem.JY_TBL + l * 4);
                fb.i32Store(mem.JY_CUR + l * 16 + lane * 4);
            }
        }

        fb.localGet(off160); fb.i32Const(mem.JX_CUR); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.KX); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.DX_BUF); fb.i32Add();
        fb.call(fnIdx.fe_sub4);

        fb.localGet(g); fb.i32Eqz();
        fb.ifVoid();
        for (let l = 0; l < 10; l++) {
            fb.i32Const(mem.PROD_BUF);
            fb.i32Const(mem.DX_BUF); fb.vLoad(l * 16);
            fb.vStore(l * 16);
        }
        fb.elseOp();
        fb.localGet(off160); fb.i32Const(mem.PROD_BUF - 160); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.DX_BUF); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.PROD_BUF); fb.i32Add();
        fb.call(fnIdx.fe_mul4);
        fb.end();

        fb.localGet(off160); fb.i32Const(160); fb.i32Add(); fb.localSet(off160);
        fb.localGet(kOff8Base); fb.i32Const(32); fb.i32Add(); fb.localSet(kOff8Base);
        fb.localGet(g); fb.i32Const(1); fb.i32Add(); fb.localTee(g);
        fb.i32Const(G); fb.i32LtU(); fb.brIf(0);
        fb.end();

        // ---- SINGLE 4-LANE FERMAT INVERSION ----
        fb.i32Const(mem.PROD_BUF + LAST_OFF160);
        fb.i32Const(mem.SCR_ACC_INV);
        fb.call(fnIdx.fe_inv4);

        // ---- BACKWARD PASS: g = G-1 .. 0 ----
        fb.i32Const(G - 1); fb.localSet(g);
        fb.i32Const(LAST_OFF160); fb.localSet(off160);
        fb.i32Const(LAST_KOFF8); fb.localSet(kOff8Base);
        fb.loopVoid();

        fb.localGet(g); fb.i32Eqz();
        fb.ifVoid();
        for (let l = 0; l < 10; l++) {
            fb.i32Const(mem.SCR_INV_DX);
            fb.i32Const(mem.SCR_ACC_INV); fb.vLoad(l * 16);
            fb.vStore(l * 16);
        }
        fb.elseOp();
        fb.i32Const(mem.SCR_ACC_INV);
        fb.localGet(off160); fb.i32Const(mem.PROD_BUF - 160); fb.i32Add();
        fb.i32Const(mem.SCR_INV_DX);
        fb.call(fnIdx.fe_mul4);

        fb.i32Const(mem.SCR_ACC_INV);
        fb.localGet(off160); fb.i32Const(mem.DX_BUF); fb.i32Add();
        fb.i32Const(mem.SCR_ACC_INV);
        fb.call(fnIdx.fe_mul4);
        fb.end();

        fb.localGet(off160); fb.i32Const(mem.JY_CUR); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.KY); fb.i32Add();
        fb.i32Const(mem.SCR_DY);
        fb.call(fnIdx.fe_sub4);

        fb.i32Const(mem.SCR_DY); fb.i32Const(mem.SCR_INV_DX); fb.i32Const(mem.SCR_LAM);
        fb.call(fnIdx.fe_mul4);

        fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe_sqr4);
        fb.i32Const(mem.SCR_NX);
        fb.localGet(off160); fb.i32Const(mem.KX); fb.i32Add();
        fb.i32Const(mem.SCR_NX);
        fb.call(fnIdx.fe_sub4);

        fb.i32Const(mem.SCR_NX);
        fb.localGet(off160); fb.i32Const(mem.JX_CUR); fb.i32Add();
        fb.i32Const(mem.SCR_NX);
        fb.call(fnIdx.fe_sub4);

        fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe_norm4);

        fb.localGet(off160); fb.i32Const(mem.KX); fb.i32Add();
        fb.i32Const(mem.SCR_NX);
        fb.i32Const(mem.SCR_DY);
        fb.call(fnIdx.fe_sub4);

        fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_DY); fb.i32Const(mem.SCR_NY);
        fb.call(fnIdx.fe_mul4);

        fb.i32Const(mem.SCR_NY);
        fb.localGet(off160); fb.i32Const(mem.KY); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.KY); fb.i32Add();
        fb.call(fnIdx.fe_sub4);

        for (let l = 0; l < 10; l++) {
            fb.localGet(off160);
            fb.i32Const(mem.SCR_NX); fb.vLoad(l * 16);
            fb.vStore(mem.KX + l * 16);
        }

        // ---- SIMD 4-LANE DP CHECK ----
        fb.localGet(off160); fb.vLoad(mem.KX);
        fb.localGet(dpMaskVec); fb.vAnd();
        fb.localGet(vZero); fb.i32x4Eq();
        fb.i32x4Bitmask(); fb.localTee(mask);
        fb.ifVoid();
        for (let lane = 0; lane < 4; lane++) {
            fb.localGet(mask); fb.i32Const(1 << lane); fb.i32And();
            fb.ifVoid();
            fb.localGet(dpCount); fb.i32Const(mem.MAX_DP_HITS); fb.i32LtU();
            fb.ifVoid();
            fb.localGet(dpCount); fb.i32Const(6); fb.i32Shl(); fb.i32Const(mem.DP_BUF); fb.i32Add(); fb.localSet(dpOff);
            fb.localGet(dpOff); fb.localGet(g); fb.i32Const(2); fb.i32Shl(); fb.i32Const(lane); fb.i32Add(); fb.i32Store(0);
            fb.localGet(dpOff); fb.i32Const(0); fb.i32Store(4);
            fb.localGet(dpOff); fb.localGet(kOff8Base); fb.i64Load(mem.KD_LO + lane * 8); fb.i64Store(8);
            fb.localGet(dpOff); fb.localGet(kOff8Base); fb.i64Load(mem.KD_HI + lane * 8); fb.i64Store(16);
            for (let l = 0; l < 10; l++) {
                fb.localGet(dpOff);
                fb.localGet(off160); fb.i32Load(mem.KX + l * 16 + lane * 4);
                fb.i32Store(24 + l * 4);
            }
            fb.localGet(dpCount); fb.i32Const(1); fb.i32Add(); fb.localSet(dpCount);
            fb.end();
            fb.end();
        }
        fb.end();

        fb.localGet(off160); fb.i32Const(160); fb.i32Sub(); fb.localSet(off160);
        fb.localGet(kOff8Base); fb.i32Const(32); fb.i32Sub(); fb.localSet(kOff8Base);
        fb.localGet(g); fb.i32Const(1); fb.i32Sub(); fb.localTee(g);
        fb.i32Const(0); fb.i32GeS(); fb.brIf(0);
        fb.end();

        fb.localGet(cyc); fb.i32Const(1); fb.i32Add(); fb.localTee(cyc);
        fb.localGet(0); fb.i32LtU(); fb.brIf(0);
        fb.end();

        fb.end();
        fb.end();

        fb.localGet(dpCount);
        return fb.buildBody();
    }

    const _kangModuleCache = new Map();
    function compileNovaKangarooModule(numGroups) {
        if (_kangModuleCache.has(numGroups)) return _kangModuleCache.get(numGroups);
        const mem = getKangarooMemoryLayout(numGroups);
        const fnIdx = {
            fe_add4: 0, fe_sub4: 1, fe_norm4: 2, fe_mul4: 3, fe_sqr4: 4, fe_inv4: 5,
            kang_step_cycles: 6,
        };
        const types = [
            [0x60, 3, VALTYPE.i32, VALTYPE.i32, VALTYPE.i32, 0],
            [0x60, 2, VALTYPE.i32, VALTYPE.i32, 0],
            [0x60, 2, VALTYPE.i32, VALTYPE.i32, 1, VALTYPE.i32],
        ];
        const funcTypes = [0, 0, 1, 0, 1, 1, 2];
        const bodies = [
            buildFeAddSub(false),
            buildFeAddSub(true),
            buildFeNorm(),
            buildFeMul(),
            buildFeSqr(),
            buildFeInv(mem, fnIdx),
            buildKangStepCycles(mem, fnIdx),
        ];

        const pages = Math.max(8, Math.ceil((mem.TOTAL_BYTES + 65536) / 65536));
        const typeSec = sec(1, [...uleb(types.length), ...types.flat()]);
        const funcSec = sec(3, [...uleb(funcTypes.length), ...funcTypes]);
        const memSec = sec(5, [1, 0x00, ...uleb(pages)]);
        const exportEntries = [
            ['memory', 0x02, 0],
            ['fe_add4', 0x00, fnIdx.fe_add4],
            ['fe_sub4', 0x00, fnIdx.fe_sub4],
            ['fe_norm4', 0x00, fnIdx.fe_norm4],
            ['fe_mul4', 0x00, fnIdx.fe_mul4],
            ['fe_sqr4', 0x00, fnIdx.fe_sqr4],
            ['fe_inv4', 0x00, fnIdx.fe_inv4],
            ['kang_step_cycles', 0x00, fnIdx.kang_step_cycles],
        ];
        const exportSec = sec(7, [
            ...uleb(exportEntries.length),
            ...exportEntries.flatMap(([name, kind, idx]) => [...strBytes(name), kind, ...uleb(idx)]),
        ]);
        const codeSec = sec(10, [
            ...uleb(bodies.length),
            ...bodies.flatMap((b) => [...uleb(b.length), ...b]),
        ]);
        const wasmBytes = new Uint8Array([
            0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
            ...typeSec, ...funcSec, ...memSec, ...exportSec, ...codeSec,
        ]);
        ensure(WebAssembly.validate(wasmBytes), 'NOVA-V2 Kangaroo WASM validation failed');
        const mod = new WebAssembly.Module(wasmBytes);
        const out = { module: mod, mem, wasmByteLength: wasmBytes.length };
        _kangModuleCache.set(numGroups, out);
        return out;
    }

    // ============ NOVA-V2 Canon-D2 + Sniper-Net Kangaroo WASM Kernel ============
    function getCanonD2KangarooMemoryLayout(numGroups, enableSniper = true) {
        ensure(numGroups >= 1 && numGroups <= 256, 'numGroups must be in [1..256]');
        const FE4 = 160;
        const J_COUNT = 256;
        const M = numGroups * 4;
        const MAX_DP_HITS = 4096;
        const USE_SNIPER = Boolean(enableSniper);
        const NET_LOG2_SLOTS = USE_SNIPER ? 24 : 0; // 2^24 4-bit slots = 8 MB per worker when active
        const NET_SLOTS = USE_SNIPER ? (1 << NET_LOG2_SLOTS) : 0;
        const NET_MASK = USE_SNIPER ? (NET_SLOTS - 1) : 0;
        const NET_BYTES = USE_SNIPER ? (NET_SLOTS >> 1) : 0;
        let off = 0;
        const alloc = (bytes) => {
            const cur = (off + 15) & ~15;
            off = cur + bytes;
            return cur;
        };

        const KX = alloc(numGroups * FE4);
        const KY = alloc(numGroups * FE4);
        const JX_CUR = alloc(numGroups * FE4);
        const JY_CUR = alloc(numGroups * FE4);
        const DX_BUF = alloc(numGroups * FE4);
        const PROD_BUF = alloc(numGroups * FE4);

        const SCR_DY = alloc(FE4);
        const SCR_LAM = alloc(FE4);
        const SCR_NX = alloc(FE4);
        const SCR_NY = alloc(FE4);
        const SCR_ACC_INV = alloc(FE4);
        const SCR_INV_DX = alloc(FE4);

        const INV_X2 = alloc(FE4);
        const INV_X3 = alloc(FE4);
        const INV_X6 = alloc(FE4);
        const INV_X9 = alloc(FE4);
        const INV_X11 = alloc(FE4);
        const INV_X22 = alloc(FE4);
        const INV_X44 = alloc(FE4);
        const INV_X88 = alloc(FE4);
        const INV_X176 = alloc(FE4);
        const INV_X220 = alloc(FE4);
        const INV_X223 = alloc(FE4);
        const INV_ACC = alloc(FE4);

        const JX_TBL = alloc(J_COUNT * 40);
        const JY_TBL = alloc(J_COUNT * 40);
        const JY_NEG_TBL = alloc(J_COUNT * 40);
        const JD_LO = alloc(J_COUNT * 8);
        const JD_HI = alloc(J_COUNT * 8);
        const KD_LO = alloc(M * 8);
        const KD_HI = alloc(M * 8);
        const DP_BUF = alloc(MAX_DP_HITS * 64);

        // Keep hot cycle-escape state contiguous in L2 cache before optional 8 MB NET_BUF
        const PREV1_X0 = alloc(M * 4);
        const PREV2_X0 = alloc(M * 4);
        const PREV3_X0 = alloc(M * 4);
        const CUR_X0 = alloc(M * 4);
        const FORCE_ESC = alloc(M * 4);
        const ESC_CNT = alloc(16);
        const EVENT_CYCLES = alloc(16);

        const HERD_BIT = USE_SNIPER ? alloc(M * 4) : 0;
        const CROSS_STREAK = USE_SNIPER ? alloc(M * 4) : 0;
        const SELF_STREAK = USE_SNIPER ? alloc(M * 4) : 0;
        const SNIPER_BUF = USE_SNIPER ? alloc(64 * 8) : 0;
        const ZOMBIE_BUF = USE_SNIPER ? alloc(64 * 8) : 0;
        const SNIPER_CNT = USE_SNIPER ? alloc(16) : 0;
        const ZOMBIE_CNT = USE_SNIPER ? alloc(16) : 0;
        const NET_BUF = USE_SNIPER ? alloc(NET_BYTES) : 0;
        const TOTAL_BYTES = off;

        return {
            numGroups, M, FE4, J_COUNT, MAX_DP_HITS, USE_SNIPER, NET_MASK, NET_BYTES,
            KX, KY, JX_CUR, JY_CUR, DX_BUF, PROD_BUF,
            SCR_DY, SCR_LAM, SCR_NX, SCR_NY, SCR_ACC_INV, SCR_INV_DX,
            INV_X2, INV_X3, INV_X6, INV_X9, INV_X11, INV_X22, INV_X44,
            INV_X88, INV_X176, INV_X220, INV_X223, INV_ACC,
            JX_TBL, JY_TBL, JY_NEG_TBL, JD_LO, JD_HI, KD_LO, KD_HI, DP_BUF,
            NET_BUF, HERD_BIT, CROSS_STREAK, SELF_STREAK,
            SNIPER_BUF, ZOMBIE_BUF, SNIPER_CNT, ZOMBIE_CNT, EVENT_CYCLES,
            PREV1_X0, PREV2_X0, PREV3_X0, CUR_X0, FORCE_ESC, ESC_CNT,
            TOTAL_BYTES,
        };
    }

    function buildCanonD2KangStepCycles(mem, fnIdx) {
        const fb = new WasmFuncBuilder(2);
        const cyc = fb.allocLocal(VALTYPE.i32);
        const g = fb.allocLocal(VALTYPE.i32);
        const off160 = fb.allocLocal(VALTYPE.i32);
        const kOff8Base = fb.allocLocal(VALTYPE.i32);
        const jIdx = fb.allocLocal(VALTYPE.i32);
        const jOff8 = fb.allocLocal(VALTYPE.i32);
        const jOff40 = fb.allocLocal(VALTYPE.i32);
        const dpCount = fb.allocLocal(VALTYPE.i32);
        const mask = fb.allocLocal(VALTYPE.i32);
        const dpOff = fb.allocLocal(VALTYPE.i32);
        const oldLo = fb.allocLocal(VALTYPE.i64);
        const newLo = fb.allocLocal(VALTYPE.i64);
        const dpMaskVec = fb.allocLocal(VALTYPE.v128);
        const vZero = fb.allocLocal(VALTYPE.v128);

        const isOdd = fb.allocLocal(VALTYPE.i32);
        const kIdx = fb.allocLocal(VALTYPE.i32);
        const kOff4 = fb.allocLocal(VALTYPE.i32);
        const curX0 = fb.allocLocal(VALTYPE.i32);
        const newX0 = fb.allocLocal(VALTYPE.i32);
        const p1 = fb.allocLocal(VALTYPE.i32);
        const p2 = fb.allocLocal(VALTYPE.i32);
        const p3 = fb.allocLocal(VALTYPE.i32);
        const jdLo = fb.allocLocal(VALTYPE.i64);
        const jdHi = fb.allocLocal(VALTYPE.i64);
        const slot = fb.allocLocal(VALTYPE.i32);
        const wOff = fb.allocLocal(VALTYPE.i32);
        const nShift = fb.allocLocal(VALTYPE.i32);
        const nWord = fb.allocLocal(VALTYPE.i32);
        const nib = fb.allocLocal(VALTYPE.i32);
        const myBit = fb.allocLocal(VALTYPE.i32);
        const strk = fb.allocLocal(VALTYPE.i32);
        const sCnt = fb.allocLocal(VALTYPE.i32);
        const zCnt = fb.allocLocal(VALTYPE.i32);

        const G = mem.numGroups;
        const LAST_OFF160 = (G - 1) * 160;
        const LAST_KOFF8 = (G - 1) * 32;
        const J_MASK = mem.J_COUNT - 1;

        fb.localGet(1); fb.vSplat32Dynamic(); fb.localSet(dpMaskVec);
        fb.vSplat32(0); fb.localSet(vZero);
        fb.i32Const(0); fb.localSet(dpCount);
        if (mem.USE_SNIPER) {
            fb.i32Const(mem.SNIPER_CNT); fb.i32Const(0); fb.i32Store(0);
            fb.i32Const(mem.ZOMBIE_CNT); fb.i32Const(0); fb.i32Store(0);
        }
        fb.i32Const(mem.EVENT_CYCLES); fb.i32Const(0); fb.i32Store(0);

        fb.localGet(0); fb.i32Const(0); fb.i32GeS();
        fb.ifVoid();
        fb.localGet(0); fb.i32Eqz();
        fb.ifVoid();
        fb.elseOp();

        if (mem.USE_SNIPER) fb.blockVoid();
        fb.i32Const(0); fb.localSet(cyc);
        fb.loopVoid();

        // ---- FORWARD PASS: g = 0 .. G-1 ----
        fb.i32Const(0); fb.localSet(g);
        fb.i32Const(0); fb.localSet(off160);
        fb.i32Const(0); fb.localSet(kOff8Base);
        fb.loopVoid();

        for (let lane = 0; lane < 4; lane++) {
            fb.localGet(g); fb.i32Const(2); fb.i32Shl(); fb.i32Const(lane); fb.i32Add();
            fb.i32Const(2); fb.i32Shl(); fb.localSet(kOff4);

            fb.localGet(kOff4);
            fb.localGet(off160); fb.i32Load(mem.KX + lane * 4);
            fb.i32Store(mem.CUR_X0);

            fb.localGet(off160); fb.i32Load(mem.KX + 16 + lane * 4);
            fb.i32Const(J_MASK); fb.i32And(); fb.localSet(jIdx);

            fb.localGet(kOff4); fb.i32Load(mem.FORCE_ESC);
            fb.ifVoid();
                fb.localGet(jIdx); fb.i32Const(1); fb.i32Add(); fb.i32Const(J_MASK); fb.i32And(); fb.localSet(jIdx);
                fb.localGet(kOff4); fb.i32Const(0); fb.i32Store(mem.FORCE_ESC);
                fb.i32Const(mem.ESC_CNT); fb.i32Const(mem.ESC_CNT); fb.i32Load(0); fb.i32Const(1); fb.i32Add(); fb.i32Store(0);
            fb.end();

            fb.localGet(off160); fb.i32Load(mem.KY + lane * 4);
            fb.i32Const(1); fb.i32And(); fb.localSet(isOdd);

            fb.localGet(jIdx); fb.i32Const(3); fb.i32Shl(); fb.localSet(jOff8);
            fb.localGet(jIdx); fb.i32Const(40); fb.i32Mul(); fb.localSet(jOff40);

            fb.localGet(kOff8Base); fb.i64Load(mem.KD_LO + lane * 8); fb.localSet(oldLo);
            fb.localGet(jOff8); fb.i64Load(mem.JD_LO); fb.localSet(jdLo);
            fb.localGet(jOff8); fb.i64Load(mem.JD_HI); fb.localSet(jdHi);

            for (let l = 0; l < 10; l++) {
                fb.localGet(off160);
                fb.localGet(jOff40); fb.i32Load(mem.JX_TBL + l * 4);
                fb.i32Store(mem.JX_CUR + l * 16 + lane * 4);
            }

            fb.localGet(isOdd); fb.i32Eqz();
            fb.ifVoid();
                fb.localGet(oldLo); fb.localGet(jdLo); fb.i64Add(); fb.localSet(newLo);
                fb.localGet(kOff8Base); fb.localGet(newLo); fb.i64Store(mem.KD_LO + lane * 8);
                fb.localGet(kOff8Base);
                fb.localGet(kOff8Base); fb.i64Load(mem.KD_HI + lane * 8);
                fb.localGet(jdHi); fb.i64Add();
                fb.localGet(newLo); fb.localGet(oldLo); fb.i64LtU(); fb.i64ExtendI32U(); fb.i64Add();
                fb.i64Store(mem.KD_HI + lane * 8);

                for (let l = 0; l < 10; l++) {
                    fb.localGet(off160);
                    fb.localGet(jOff40); fb.i32Load(mem.JY_TBL + l * 4);
                    fb.i32Store(mem.JY_CUR + l * 16 + lane * 4);
                }
            fb.elseOp();
                fb.localGet(oldLo); fb.localGet(jdLo); fb.i64Sub(); fb.localSet(newLo);
                fb.localGet(kOff8Base); fb.localGet(newLo); fb.i64Store(mem.KD_LO + lane * 8);
                fb.localGet(kOff8Base);
                fb.localGet(kOff8Base); fb.i64Load(mem.KD_HI + lane * 8);
                fb.localGet(jdHi); fb.i64Sub();
                fb.localGet(oldLo); fb.localGet(jdLo); fb.i64LtU(); fb.i64ExtendI32U(); fb.i64Sub();
                fb.i64Store(mem.KD_HI + lane * 8);

                for (let l = 0; l < 10; l++) {
                    fb.localGet(off160);
                    fb.localGet(jOff40); fb.i32Load(mem.JY_NEG_TBL + l * 4);
                    fb.i32Store(mem.JY_CUR + l * 16 + lane * 4);
                }
            fb.end();
        }

        fb.localGet(off160); fb.i32Const(mem.JX_CUR); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.KX); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.DX_BUF); fb.i32Add();
        fb.call(fnIdx.fe_sub4);

        fb.localGet(g); fb.i32Eqz();
        fb.ifVoid();
        for (let l = 0; l < 10; l++) {
            fb.i32Const(mem.PROD_BUF);
            fb.i32Const(mem.DX_BUF); fb.vLoad(l * 16);
            fb.vStore(l * 16);
        }
        fb.elseOp();
        fb.localGet(off160); fb.i32Const(mem.PROD_BUF - 160); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.DX_BUF); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.PROD_BUF); fb.i32Add();
        fb.call(fnIdx.fe_mul4);
        fb.end();

        fb.localGet(off160); fb.i32Const(160); fb.i32Add(); fb.localSet(off160);
        fb.localGet(kOff8Base); fb.i32Const(32); fb.i32Add(); fb.localSet(kOff8Base);
        fb.localGet(g); fb.i32Const(1); fb.i32Add(); fb.localTee(g);
        fb.i32Const(G); fb.i32LtU(); fb.brIf(0);
        fb.end();

        // ---- SINGLE 4-LANE FERMAT INVERSION ----
        fb.i32Const(mem.PROD_BUF + LAST_OFF160);
        fb.i32Const(mem.SCR_ACC_INV);
        fb.call(fnIdx.fe_inv4);

        // ---- BACKWARD PASS: g = G-1 .. 0 ----
        fb.i32Const(G - 1); fb.localSet(g);
        fb.i32Const(LAST_OFF160); fb.localSet(off160);
        fb.i32Const(LAST_KOFF8); fb.localSet(kOff8Base);
        fb.loopVoid();

        fb.localGet(g); fb.i32Eqz();
        fb.ifVoid();
        for (let l = 0; l < 10; l++) {
            fb.i32Const(mem.SCR_INV_DX);
            fb.i32Const(mem.SCR_ACC_INV); fb.vLoad(l * 16);
            fb.vStore(l * 16);
        }
        fb.elseOp();
        fb.i32Const(mem.SCR_ACC_INV);
        fb.localGet(off160); fb.i32Const(mem.PROD_BUF - 160); fb.i32Add();
        fb.i32Const(mem.SCR_INV_DX);
        fb.call(fnIdx.fe_mul4);

        fb.i32Const(mem.SCR_ACC_INV);
        fb.localGet(off160); fb.i32Const(mem.DX_BUF); fb.i32Add();
        fb.i32Const(mem.SCR_ACC_INV);
        fb.call(fnIdx.fe_mul4);
        fb.end();

        fb.localGet(off160); fb.i32Const(mem.JY_CUR); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.KY); fb.i32Add();
        fb.i32Const(mem.SCR_DY);
        fb.call(fnIdx.fe_sub4);

        fb.i32Const(mem.SCR_DY); fb.i32Const(mem.SCR_INV_DX); fb.i32Const(mem.SCR_LAM);
        fb.call(fnIdx.fe_mul4);

        fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe_sqr4);
        fb.i32Const(mem.SCR_NX);
        fb.localGet(off160); fb.i32Const(mem.KX); fb.i32Add();
        fb.i32Const(mem.SCR_NX);
        fb.call(fnIdx.fe_sub4);

        fb.i32Const(mem.SCR_NX);
        fb.localGet(off160); fb.i32Const(mem.JX_CUR); fb.i32Add();
        fb.i32Const(mem.SCR_NX);
        fb.call(fnIdx.fe_sub4);

        fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe_norm4);

        fb.localGet(off160); fb.i32Const(mem.KX); fb.i32Add();
        fb.i32Const(mem.SCR_NX);
        fb.i32Const(mem.SCR_DY);
        fb.call(fnIdx.fe_sub4);

        fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_DY); fb.i32Const(mem.SCR_NY);
        fb.call(fnIdx.fe_mul4);

        fb.i32Const(mem.SCR_NY);
        fb.localGet(off160); fb.i32Const(mem.KY); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.KY); fb.i32Add();
        fb.call(fnIdx.fe_sub4);

        fb.localGet(off160); fb.i32Const(mem.KY); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.KY); fb.i32Add();
        fb.call(fnIdx.fe_norm4);

        for (let l = 0; l < 10; l++) {
            fb.localGet(off160);
            fb.i32Const(mem.SCR_NX); fb.vLoad(l * 16);
            fb.vStore(mem.KX + l * 16);
        }

        // ---- SIMD 4-LANE DP CHECK ----
        fb.localGet(off160); fb.vLoad(mem.KX);
        fb.localGet(dpMaskVec); fb.vAnd();
        fb.localGet(vZero); fb.i32x4Eq();
        fb.i32x4Bitmask(); fb.localTee(mask);
        fb.ifVoid();
        for (let lane = 0; lane < 4; lane++) {
            fb.localGet(mask); fb.i32Const(1 << lane); fb.i32And();
            fb.ifVoid();
            fb.localGet(dpCount); fb.i32Const(mem.MAX_DP_HITS); fb.i32LtU();
            fb.ifVoid();
            fb.localGet(dpCount); fb.i32Const(6); fb.i32Shl(); fb.i32Const(mem.DP_BUF); fb.i32Add(); fb.localSet(dpOff);
            fb.localGet(dpOff); fb.localGet(g); fb.i32Const(2); fb.i32Shl(); fb.i32Const(lane); fb.i32Add(); fb.i32Store(0);
            fb.localGet(dpOff); fb.localGet(off160); fb.i32Load(mem.KY + lane * 4); fb.i32Const(1); fb.i32And(); fb.i32Store(4);
            fb.localGet(dpOff); fb.localGet(kOff8Base); fb.i64Load(mem.KD_LO + lane * 8); fb.i64Store(8);
            fb.localGet(dpOff); fb.localGet(kOff8Base); fb.i64Load(mem.KD_HI + lane * 8); fb.i64Store(16);
            for (let l = 0; l < 10; l++) {
                fb.localGet(dpOff);
                fb.localGet(off160); fb.i32Load(mem.KX + l * 16 + lane * 4);
                fb.i32Store(24 + l * 4);
            }
            fb.localGet(dpCount); fb.i32Const(1); fb.i32Add(); fb.localSet(dpCount);
            fb.end();
            fb.end();
        }
        fb.end();

        // ---- CANONICAL-ANCHOR 1/2/4-CYCLE ESCAPE + DYNAMIC {1,2,4} SNIPER-NET ----
        for (let lane = 0; lane < 4; lane++) {
            fb.localGet(g); fb.i32Const(2); fb.i32Shl(); fb.i32Const(lane); fb.i32Add(); fb.localTee(kIdx);
            fb.i32Const(2); fb.i32Shl(); fb.localSet(kOff4);

            fb.localGet(off160); fb.i32Load(mem.KX + lane * 4); fb.localSet(newX0);
            fb.localGet(kOff4); fb.i32Load(mem.CUR_X0); fb.localSet(curX0);
            fb.localGet(kOff4); fb.i32Load(mem.PREV1_X0); fb.localSet(p1);
            fb.localGet(kOff4); fb.i32Load(mem.PREV2_X0); fb.localSet(p2);
            fb.localGet(kOff4); fb.i32Load(mem.PREV3_X0); fb.localSet(p3);

            fb.localGet(newX0); fb.localGet(curX0); fb.i32Eq();
            fb.localGet(newX0); fb.localGet(p1); fb.i32Eq();
            fb.localGet(newX0); fb.localGet(curX0); fb.i32LtU();
            fb.i32And();
            fb.i32Or();
            fb.localGet(newX0); fb.localGet(p3); fb.i32Eq();
            fb.localGet(newX0); fb.localGet(curX0); fb.i32LtU();
            fb.i32And();
            fb.localGet(newX0); fb.localGet(p1); fb.i32LtU();
            fb.i32And();
            fb.localGet(newX0); fb.localGet(p2); fb.i32LtU();
            fb.i32And();
            fb.i32Or();
            fb.ifVoid();
                fb.localGet(kOff4); fb.i32Const(1); fb.i32Store(mem.FORCE_ESC);
            fb.end();

            fb.localGet(kOff4); fb.localGet(p2); fb.i32Store(mem.PREV3_X0);
            fb.localGet(kOff4); fb.localGet(p1); fb.i32Store(mem.PREV2_X0);
            fb.localGet(kOff4); fb.localGet(curX0); fb.i32Store(mem.PREV1_X0);

            if (mem.USE_SNIPER) {
                fb.localGet(kOff4); fb.i32Load(mem.HERD_BIT); fb.localTee(myBit);
                fb.localGet(myBit); fb.i32Const(1); fb.i32ShrU();
                fb.localGet(off160); fb.i32Load(mem.KY + lane * 4); fb.i32Const(1); fb.i32And();
                fb.i32And();
                fb.i32Shl();
                fb.localSet(myBit);

                fb.localGet(newX0);
                fb.localGet(off160); fb.i32Load(mem.KX + 16 + lane * 4);
                fb.i32Const(11); fb.i32Shl(); fb.i32Xor();
                fb.i32Const(mem.NET_MASK); fb.i32And(); fb.localTee(slot);

                fb.i32Const(3); fb.i32ShrU(); fb.i32Const(2); fb.i32Shl(); fb.localSet(wOff);
                fb.localGet(slot); fb.i32Const(7); fb.i32And(); fb.i32Const(2); fb.i32Shl(); fb.localSet(nShift);

                fb.localGet(wOff); fb.i32Load(mem.NET_BUF); fb.localTee(nWord);
                fb.localGet(nShift); fb.i32ShrU(); fb.i32Const(7); fb.i32And(); fb.localSet(nib);

                // Cross-herd / opposite-sign Sniper check (Hexa-Tap >= 6)
                fb.localGet(nib); fb.localGet(myBit); fb.i32Const(7); fb.i32Xor(); fb.i32And();
                fb.ifVoid();
                    fb.localGet(kOff4); fb.i32Load(mem.CROSS_STREAK); fb.i32Const(1); fb.i32Add(); fb.localTee(strk);
                    fb.i32Const(6); fb.i32GeU();
                    fb.ifVoid();
                        fb.i32Const(mem.SNIPER_CNT); fb.i32Load(0); fb.localTee(sCnt);
                        fb.i32Const(64); fb.i32LtU();
                        fb.ifVoid();
                            fb.localGet(sCnt); fb.i32Const(3); fb.i32Shl(); fb.i32Const(mem.SNIPER_BUF); fb.i32Add();
                            fb.localGet(kIdx); fb.i32Store(0);
                            fb.i32Const(mem.SNIPER_CNT); fb.localGet(sCnt); fb.i32Const(1); fb.i32Add(); fb.i32Store(0);
                        fb.end();
                        fb.localGet(kOff4); fb.i32Const(0); fb.i32Store(mem.CROSS_STREAK);
                    fb.elseOp();
                        fb.localGet(kOff4); fb.localGet(strk); fb.i32Store(mem.CROSS_STREAK);
                    fb.end();
                fb.elseOp();
                    fb.localGet(kOff4); fb.i32Const(0); fb.i32Store(mem.CROSS_STREAK);
                fb.end();

                // Self-herd check (Streak >= 16 -> batched ZOMBIE_BUF)
                fb.localGet(nib); fb.localGet(myBit); fb.i32And();
                fb.ifVoid();
                    fb.localGet(kOff4); fb.i32Load(mem.SELF_STREAK); fb.i32Const(1); fb.i32Add(); fb.localTee(strk);
                    fb.i32Const(16); fb.i32GeU();
                    fb.ifVoid();
                        fb.i32Const(mem.ZOMBIE_CNT); fb.i32Load(0); fb.localTee(zCnt);
                        fb.i32Const(64); fb.i32LtU();
                        fb.ifVoid();
                            fb.localGet(zCnt); fb.i32Const(3); fb.i32Shl(); fb.i32Const(mem.ZOMBIE_BUF); fb.i32Add();
                            fb.localGet(kIdx); fb.i32Store(0);
                            fb.i32Const(mem.ZOMBIE_CNT); fb.localGet(zCnt); fb.i32Const(1); fb.i32Add(); fb.i32Store(0);
                        fb.end();
                        fb.localGet(kOff4); fb.i32Const(0); fb.i32Store(mem.SELF_STREAK);
                    fb.elseOp();
                        fb.localGet(kOff4); fb.localGet(strk); fb.i32Store(mem.SELF_STREAK);
                    fb.end();
                fb.elseOp();
                    fb.localGet(kOff4); fb.i32Const(0); fb.i32Store(mem.SELF_STREAK);
                fb.end();

                fb.localGet(wOff);
                fb.localGet(nWord); fb.localGet(myBit); fb.localGet(nShift); fb.i32Shl(); fb.i32Or();
                fb.i32Store(mem.NET_BUF);
            }
        }

        fb.localGet(off160); fb.i32Const(160); fb.i32Sub(); fb.localSet(off160);
        fb.localGet(kOff8Base); fb.i32Const(32); fb.i32Sub(); fb.localSet(kOff8Base);
        fb.localGet(g); fb.i32Const(1); fb.i32Sub(); fb.localTee(g);
        fb.i32Const(0); fb.i32GeS(); fb.brIf(0);
        fb.end();

        if (mem.USE_SNIPER) {
            fb.i32Const(mem.EVENT_CYCLES); fb.localGet(cyc); fb.i32Const(1); fb.i32Add(); fb.i32Store(0);
            fb.i32Const(mem.SNIPER_CNT); fb.i32Load(0);
            fb.i32Const(mem.ZOMBIE_CNT); fb.i32Load(0); fb.i32Const(16); fb.i32GeU();
            fb.i32Or();
            fb.ifVoid();
            fb.br(2);
            fb.end();
        }

        fb.localGet(cyc); fb.i32Const(1); fb.i32Add(); fb.localTee(cyc);
        fb.localGet(0); fb.i32LtU(); fb.brIf(0);
        fb.end();
        if (mem.USE_SNIPER) fb.end();
        if (!mem.USE_SNIPER) {
            fb.i32Const(mem.EVENT_CYCLES); fb.localGet(0); fb.i32Store(0);
        }

        fb.end();
        fb.end();

        fb.localGet(dpCount);
        return fb.buildBody();
    }

    const _canonD2KangModuleCache = new Map();
    function compileNovaCanonD2KangarooModule(numGroups, enableSniper = true) {
        const sniperFlag = Boolean(enableSniper);
        const cacheKey = `${numGroups}:${sniperFlag ? 1 : 0}`;
        if (_canonD2KangModuleCache.has(cacheKey)) return _canonD2KangModuleCache.get(cacheKey);
        const mem = getCanonD2KangarooMemoryLayout(numGroups, sniperFlag);
        const fnIdx = {
            fe_add4: 0, fe_sub4: 1, fe_norm4: 2, fe_mul4: 3, fe_sqr4: 4, fe_inv4: 5,
            kang_step_cycles: 6,
        };
        const types = [
            [0x60, 3, VALTYPE.i32, VALTYPE.i32, VALTYPE.i32, 0],
            [0x60, 2, VALTYPE.i32, VALTYPE.i32, 0],
            [0x60, 2, VALTYPE.i32, VALTYPE.i32, 1, VALTYPE.i32],
        ];
        const funcTypes = [0, 0, 1, 0, 1, 1, 2];
        const bodies = [
            buildFeAddSub(false),
            buildFeAddSub(true),
            buildFeNorm(),
            buildFeMul(),
            buildFeSqr(),
            buildFeInv(mem, fnIdx),
            buildCanonD2KangStepCycles(mem, fnIdx),
        ];

        const pages = Math.max(8, Math.ceil((mem.TOTAL_BYTES + 65536) / 65536));
        const typeSec = sec(1, [...uleb(types.length), ...types.flat()]);
        const funcSec = sec(3, [...uleb(funcTypes.length), ...funcTypes]);
        const memSec = sec(5, [1, 0x00, ...uleb(pages)]);
        const exportEntries = [
            ['memory', 0x02, 0],
            ['fe_add4', 0x00, fnIdx.fe_add4],
            ['fe_sub4', 0x00, fnIdx.fe_sub4],
            ['fe_norm4', 0x00, fnIdx.fe_norm4],
            ['fe_mul4', 0x00, fnIdx.fe_mul4],
            ['fe_sqr4', 0x00, fnIdx.fe_sqr4],
            ['fe_inv4', 0x00, fnIdx.fe_inv4],
            ['kang_step_cycles', 0x00, fnIdx.kang_step_cycles],
        ];
        const exportSec = sec(7, [
            ...uleb(exportEntries.length),
            ...exportEntries.flatMap(([name, kind, idx]) => [...strBytes(name), kind, ...uleb(idx)]),
        ]);
        const codeSec = sec(10, [
            ...uleb(bodies.length),
            ...bodies.flatMap((b) => [...uleb(b.length), ...b]),
        ]);
        const wasmBytes = new Uint8Array([
            0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
            ...typeSec, ...funcSec, ...memSec, ...exportSec, ...codeSec,
        ]);
        ensure(WebAssembly.validate(wasmBytes), 'NOVA-V2 Canon-D2 Kangaroo WASM validation failed');
        const mod = new WebAssembly.Module(wasmBytes);
        const out = { module: mod, mem, wasmByteLength: wasmBytes.length };
        _canonD2KangModuleCache.set(cacheKey, out);
        return out;
    }

    function read10x26LaneModP(m32, baseOff, g, lane) {
        const base32 = (baseOff + g * 160 + lane * 4) >> 2;
        let val = 0n;
        for (let l = 9; l >= 0; l--) {
            val = (val << (l === 9 ? 0n : 26n)) + BigInt(m32[base32 + l * 4] >>> 0);
        }
        return modP(val);
    }

    function readSigned128(lo, hi) {
        const u = lo | (hi << 64n);
        return hi >= (1n << 63n) ? u - (1n << 128n) : u;
    }

    const INV2_N = (SECP_N + 1n) >> 1n;
    function modN(v) {
        const r = v % SECP_N;
        return r < 0n ? r + SECP_N : r;
    }
    function modHalfN(v) {
        const m = modN(v);
        return (m & 1n) === 0n ? (m >> 1n) : ((m * INV2_N) % SECP_N);
    }
    function modPow(base, exp, mod) {
        let r = 1n;
        let b = ((base % mod) + mod) % mod;
        let e = exp;
        while (e > 0n) {
            if (e & 1n) r = (r * b) % mod;
            b = (b * b) % mod;
            e >>= 1n;
        }
        return r;
    }
    function isqrtBig(n) {
        if (n < 2n) return n;
        let x0 = 1n << BigInt((n.toString(2).length + 1) >> 1);
        while (true) {
            const x1 = (x0 + n / x0) >> 1n;
            if (x1 >= x0) return x0;
            x0 = x1;
        }
    }

    // ======================= NOVA-V2 BSGS SIMD WASM Kernel =======================
    function getBsgsMemoryLayout(numGroups) {
        ensure(numGroups >= 1 && numGroups <= 256, 'BSGS numGroups must be in [1..256]');
        const FE4 = 160;
        const M = numGroups * 4;
        const MAX_HITS = 4096;
        const BLOOM_BYTES = 262144; // 65536 * 4 (2^21 bits, matching SiriusBSGSEngine)
        let off = 0;
        const alloc = (bytes) => {
            const cur = (off + 15) & ~15;
            off = cur + bytes;
            return cur;
        };

        const KX = alloc(numGroups * FE4);
        const KY = alloc(numGroups * FE4);
        const DX_BUF = alloc(numGroups * FE4);
        const PROD_BUF = alloc(numGroups * FE4);

        const STEP_X = alloc(FE4);
        const STEP_Y = alloc(FE4);

        const SCR_DY = alloc(FE4);
        const SCR_LAM = alloc(FE4);
        const SCR_NX = alloc(FE4);
        const SCR_NY = alloc(FE4);
        const SCR_ACC_INV = alloc(FE4);
        const SCR_INV_DX = alloc(FE4);

        const INV_X2 = alloc(FE4);
        const INV_X3 = alloc(FE4);
        const INV_X6 = alloc(FE4);
        const INV_X9 = alloc(FE4);
        const INV_X11 = alloc(FE4);
        const INV_X22 = alloc(FE4);
        const INV_X44 = alloc(FE4);
        const INV_X88 = alloc(FE4);
        const INV_X176 = alloc(FE4);
        const INV_X220 = alloc(FE4);
        const INV_X223 = alloc(FE4);
        const INV_ACC = alloc(FE4);

        const CYC_DONE = alloc(16);
        const BLOOM_BUF = alloc(BLOOM_BYTES);
        const HIT_BUF = alloc(MAX_HITS * 16); // [u32 cyc, u32 kIdx, u32 lo32, u32 hi32]
        const TOTAL_BYTES = off;

        return {
            numGroups, M, FE4, MAX_HITS, BLOOM_BYTES,
            KX, KY, DX_BUF, PROD_BUF, STEP_X, STEP_Y,
            SCR_DY, SCR_LAM, SCR_NX, SCR_NY, SCR_ACC_INV, SCR_INV_DX,
            INV_X2, INV_X3, INV_X6, INV_X9, INV_X11, INV_X22, INV_X44,
            INV_X88, INV_X176, INV_X220, INV_X223, INV_ACC,
            CYC_DONE, BLOOM_BUF, HIT_BUF, TOTAL_BYTES,
        };
    }

    function buildBsgsStepCycles(mem, fnIdx) {
        const fb = new WasmFuncBuilder(1); // param 0: nCycles -> returns hitCount
        const cyc = fb.allocLocal(VALTYPE.i32);
        const g = fb.allocLocal(VALTYPE.i32);
        const off160 = fb.allocLocal(VALTYPE.i32);
        const hitCount = fb.allocLocal(VALTYPE.i32);
        const l0 = fb.allocLocal(VALTYPE.i32);
        const l1 = fb.allocLocal(VALTYPE.i32);
        const l2 = fb.allocLocal(VALTYPE.i32);
        const lo32 = fb.allocLocal(VALTYPE.i32);
        const hi32 = fb.allocLocal(VALTYPE.i32);
        const hIdx = fb.allocLocal(VALTYPE.i32);
        const hitOff = fb.allocLocal(VALTYPE.i32);
        const eqMask = fb.allocLocal(VALTYPE.i32);
        const vAcc = fb.allocLocal(VALTYPE.v128);
        const vZero = fb.allocLocal(VALTYPE.v128);

        const G = mem.numGroups;
        const LAST_OFF160 = (G - 1) * 160;

        fb.vSplat32(0); fb.localSet(vZero);
        fb.i32Const(0); fb.localSet(hitCount);
        fb.i32Const(mem.CYC_DONE); fb.i32Const(0); fb.i32Store(0);

        fb.blockVoid(); // outer break block (br 0 returns early on KX === STEP_X)
        fb.localGet(0); fb.i32Const(0); fb.i32GeS();
        fb.ifVoid();
        fb.localGet(0); fb.i32Eqz();
        fb.ifVoid();
        fb.elseOp();

        fb.i32Const(0); fb.localSet(cyc);
        fb.loopVoid();

        // ---- 1. PRE-STEP BLOOM CHECK & EXACT STEP_X COLLISION CHECK ----
        fb.i32Const(0); fb.localSet(g);
        fb.i32Const(0); fb.localSet(off160);
        fb.loopVoid();

        // Check if any lane has KX === STEP_X (which implies DX === 0 and k = sc +/- M*S!)
        fb.localGet(off160); fb.vLoad(mem.KX);
        fb.i32Const(mem.STEP_X); fb.vLoad(0); fb.vXor(); fb.localSet(vAcc);
        for (let l = 1; l < 10; l++) {
            fb.localGet(vAcc);
            fb.localGet(off160); fb.vLoad(mem.KX + l * 16);
            fb.i32Const(mem.STEP_X); fb.vLoad(l * 16); fb.vXor();
            fb.vOr(); fb.localSet(vAcc);
        }
        fb.localGet(vAcc); fb.localGet(vZero); fb.i32x4Eq(); fb.i32x4Bitmask();
        fb.localTee(eqMask);
        fb.ifVoid();
        for (let lane = 0; lane < 4; lane++) {
            fb.localGet(eqMask); fb.i32Const(1 << lane); fb.i32And();
            fb.ifVoid();
            fb.localGet(hitCount); fb.i32Const(mem.MAX_HITS); fb.i32LtU();
            fb.ifVoid();
            fb.localGet(hitCount); fb.i32Const(4); fb.i32Shl(); fb.i32Const(mem.HIT_BUF); fb.i32Add(); fb.localSet(hitOff);
            fb.localGet(hitOff); fb.localGet(cyc); fb.i32Const(0x80000000 | 0); fb.i32Or(); fb.i32Store(0);
            fb.localGet(hitOff); fb.localGet(g); fb.i32Const(2); fb.i32Shl(); fb.i32Const(lane); fb.i32Or(); fb.i32Store(4);
            fb.localGet(hitOff); fb.i32Const(0); fb.i32Store(8);
            fb.localGet(hitOff); fb.i32Const(0); fb.i32Store(12);
            fb.localGet(hitCount); fb.i32Const(1); fb.i32Add(); fb.localSet(hitCount);
            fb.end();
            fb.end();
        }
        fb.i32Const(mem.CYC_DONE); fb.localGet(cyc); fb.i32Store(0);
        fb.br(5); // exit outer blockVoid immediately on exact KX === STEP_X hit
        fb.end();

        // Wait: instead of guessing branch depth, let's compute Bloom per lane right here cleanly!
        for (let lane = 0; lane < 4; lane++) {
            fb.localGet(off160); fb.i32Load(mem.KX + lane * 4); fb.localSet(l0);
            fb.localGet(off160); fb.i32Load(mem.KX + 16 + lane * 4); fb.localSet(l1);
            fb.localGet(off160); fb.i32Load(mem.KX + 32 + lane * 4); fb.localSet(l2);

            fb.localGet(l0); fb.localGet(l1); fb.i32Const(26); fb.i32Shl(); fb.i32Or(); fb.localSet(lo32);
            fb.localGet(l1); fb.i32Const(6); fb.i32ShrU(); fb.localGet(l2); fb.i32Const(20); fb.i32Shl(); fb.i32Or(); fb.localSet(hi32);

            // Check (lo32 | hi32) === 0 (possible Point at Infinity j = 0)
            fb.localGet(lo32); fb.localGet(hi32); fb.i32Or(); fb.i32Eqz();
            fb.ifVoid();
            fb.localGet(hitCount); fb.i32Const(mem.MAX_HITS); fb.i32LtU();
            fb.ifVoid();
            fb.localGet(hitCount); fb.i32Const(4); fb.i32Shl(); fb.i32Const(mem.HIT_BUF); fb.i32Add(); fb.localSet(hitOff);
            fb.localGet(hitOff); fb.localGet(cyc); fb.i32Store(0);
            fb.localGet(hitOff); fb.localGet(g); fb.i32Const(2); fb.i32Shl(); fb.i32Const(lane); fb.i32Or(); fb.i32Store(4);
            fb.localGet(hitOff); fb.i32Const(0); fb.i32Store(8);
            fb.localGet(hitOff); fb.i32Const(0); fb.i32Store(12);
            fb.localGet(hitCount); fb.i32Const(1); fb.i32Add(); fb.localSet(hitCount);
            fb.end();
            fb.elseOp();
            // h1 = lo32 & 0x1FFFFF
            fb.localGet(lo32); fb.i32Const(0x1FFFFF); fb.i32And(); fb.localTee(hIdx);
            fb.i32Const(5); fb.i32ShrU(); fb.i32Const(2); fb.i32Shl();
            fb.i32Load(mem.BLOOM_BUF);
            fb.i32Const(1); fb.localGet(hIdx); fb.i32Const(31); fb.i32And(); fb.i32Shl();
            fb.i32And(); fb.i32Const(0); fb.i32Ne();
            fb.ifVoid();
            // h2 = ((lo32 >>> 11) ^ (hi32 << 5)) & 0x1FFFFF
            fb.localGet(lo32); fb.i32Const(11); fb.i32ShrU();
            fb.localGet(hi32); fb.i32Const(5); fb.i32Shl();
            fb.i32Xor(); fb.i32Const(0x1FFFFF); fb.i32And(); fb.localTee(hIdx);
            fb.i32Const(5); fb.i32ShrU(); fb.i32Const(2); fb.i32Shl();
            fb.i32Load(mem.BLOOM_BUF);
            fb.i32Const(1); fb.localGet(hIdx); fb.i32Const(31); fb.i32And(); fb.i32Shl();
            fb.i32And(); fb.i32Const(0); fb.i32Ne();
            fb.ifVoid();
            // h3 = (Math.imul(lo32 ^ hi32, 0x9E3779B1) >>> 11) & 0x1FFFFF
            fb.localGet(lo32); fb.localGet(hi32); fb.i32Xor();
            fb.i32Const(0x9E3779B1 | 0); fb.i32Mul();
            fb.i32Const(11); fb.i32ShrU(); fb.i32Const(0x1FFFFF); fb.i32And(); fb.localTee(hIdx);
            fb.i32Const(5); fb.i32ShrU(); fb.i32Const(2); fb.i32Shl();
            fb.i32Load(mem.BLOOM_BUF);
            fb.i32Const(1); fb.localGet(hIdx); fb.i32Const(31); fb.i32And(); fb.i32Shl();
            fb.i32And(); fb.i32Const(0); fb.i32Ne();
            fb.ifVoid();
            fb.localGet(hitCount); fb.i32Const(mem.MAX_HITS); fb.i32LtU();
            fb.ifVoid();
            fb.localGet(hitCount); fb.i32Const(4); fb.i32Shl(); fb.i32Const(mem.HIT_BUF); fb.i32Add(); fb.localSet(hitOff);
            fb.localGet(hitOff); fb.localGet(cyc); fb.i32Store(0);
            fb.localGet(hitOff); fb.localGet(g); fb.i32Const(2); fb.i32Shl(); fb.i32Const(lane); fb.i32Or(); fb.i32Store(4);
            fb.localGet(hitOff); fb.localGet(lo32); fb.i32Store(8);
            fb.localGet(hitOff); fb.localGet(hi32); fb.i32Store(12);
            fb.localGet(hitCount); fb.i32Const(1); fb.i32Add(); fb.localSet(hitCount);
            fb.end();
            fb.end();
            fb.end();
            fb.end();
            fb.end();
        }

        fb.localGet(off160); fb.i32Const(160); fb.i32Add(); fb.localSet(off160);
        fb.localGet(g); fb.i32Const(1); fb.i32Add(); fb.localTee(g);
        fb.i32Const(G); fb.i32LtU(); fb.brIf(0);
        fb.end(); // end check loop

        // Skip EC step if hitCount > 0 when stepX matched? CheckCYC: simpler, only skip if abort flag? Let's keep clean!
        // ---- 2. FORWARD PASS: DX = STEP_X - KX, accumulate PROD_BUF ----
        fb.i32Const(0); fb.localSet(g);
        fb.i32Const(0); fb.localSet(off160);
        fb.loopVoid();

        fb.i32Const(mem.STEP_X);
        fb.localGet(off160); fb.i32Const(mem.KX); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.DX_BUF); fb.i32Add();
        fb.call(fnIdx.fe_sub4);

        fb.localGet(g); fb.i32Eqz();
        fb.ifVoid();
        for (let l = 0; l < 10; l++) {
            fb.i32Const(mem.PROD_BUF);
            fb.i32Const(mem.DX_BUF); fb.vLoad(l * 16);
            fb.vStore(l * 16);
        }
        fb.elseOp();
        fb.localGet(off160); fb.i32Const(mem.PROD_BUF - 160); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.DX_BUF); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.PROD_BUF); fb.i32Add();
        fb.call(fnIdx.fe_mul4);
        fb.end();

        fb.localGet(off160); fb.i32Const(160); fb.i32Add(); fb.localSet(off160);
        fb.localGet(g); fb.i32Const(1); fb.i32Add(); fb.localTee(g);
        fb.i32Const(G); fb.i32LtU(); fb.brIf(0);
        fb.end();

        // ---- 3. SINGLE 4-LANE FERMAT INVERSION ----
        fb.i32Const(mem.PROD_BUF + LAST_OFF160);
        fb.i32Const(mem.SCR_ACC_INV);
        fb.call(fnIdx.fe_inv4);

        // ---- 4. BACKWARD PASS: g = G-1 .. 0 ----
        fb.i32Const(G - 1); fb.localSet(g);
        fb.i32Const(LAST_OFF160); fb.localSet(off160);
        fb.loopVoid();

        fb.localGet(g); fb.i32Eqz();
        fb.ifVoid();
        for (let l = 0; l < 10; l++) {
            fb.i32Const(mem.SCR_INV_DX);
            fb.i32Const(mem.SCR_ACC_INV); fb.vLoad(l * 16);
            fb.vStore(l * 16);
        }
        fb.elseOp();
        fb.i32Const(mem.SCR_ACC_INV);
        fb.localGet(off160); fb.i32Const(mem.PROD_BUF - 160); fb.i32Add();
        fb.i32Const(mem.SCR_INV_DX);
        fb.call(fnIdx.fe_mul4);

        fb.i32Const(mem.SCR_ACC_INV);
        fb.localGet(off160); fb.i32Const(mem.DX_BUF); fb.i32Add();
        fb.i32Const(mem.SCR_ACC_INV);
        fb.call(fnIdx.fe_mul4);
        fb.end();

        fb.i32Const(mem.STEP_Y);
        fb.localGet(off160); fb.i32Const(mem.KY); fb.i32Add();
        fb.i32Const(mem.SCR_DY);
        fb.call(fnIdx.fe_sub4);

        fb.i32Const(mem.SCR_DY); fb.i32Const(mem.SCR_INV_DX); fb.i32Const(mem.SCR_LAM);
        fb.call(fnIdx.fe_mul4);

        fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe_sqr4);
        fb.i32Const(mem.SCR_NX);
        fb.localGet(off160); fb.i32Const(mem.KX); fb.i32Add();
        fb.i32Const(mem.SCR_NX);
        fb.call(fnIdx.fe_sub4);

        fb.i32Const(mem.SCR_NX);
        fb.i32Const(mem.STEP_X);
        fb.i32Const(mem.SCR_NX);
        fb.call(fnIdx.fe_sub4);

        fb.i32Const(mem.SCR_NX); fb.i32Const(mem.SCR_NX); fb.call(fnIdx.fe_norm4);

        fb.localGet(off160); fb.i32Const(mem.KX); fb.i32Add();
        fb.i32Const(mem.SCR_NX);
        fb.i32Const(mem.SCR_DY);
        fb.call(fnIdx.fe_sub4);

        fb.i32Const(mem.SCR_LAM); fb.i32Const(mem.SCR_DY); fb.i32Const(mem.SCR_NY);
        fb.call(fnIdx.fe_mul4);

        fb.i32Const(mem.SCR_NY);
        fb.localGet(off160); fb.i32Const(mem.KY); fb.i32Add();
        fb.localGet(off160); fb.i32Const(mem.KY); fb.i32Add();
        fb.call(fnIdx.fe_sub4);

        for (let l = 0; l < 10; l++) {
            fb.localGet(off160);
            fb.i32Const(mem.SCR_NX); fb.vLoad(l * 16);
            fb.vStore(mem.KX + l * 16);
        }

        fb.localGet(off160); fb.i32Const(160); fb.i32Sub(); fb.localSet(off160);
        fb.localGet(g); fb.i32Const(1); fb.i32Sub(); fb.localTee(g);
        fb.i32Const(0); fb.i32GeS(); fb.brIf(0);
        fb.end();

        fb.localGet(cyc); fb.i32Const(1); fb.i32Add(); fb.localTee(cyc);
        fb.localGet(0); fb.i32LtU(); fb.brIf(0);
        fb.end(); // end cyc loop

        fb.i32Const(mem.CYC_DONE); fb.localGet(0); fb.i32Store(0);
        fb.end(); // end if nCycles != 0
        fb.end(); // end if nCycles >= 0
        fb.end(); // end outer blockVoid

        fb.localGet(hitCount);
        return fb.buildBody();
    }

    const _bsgsModuleCache = new Map();
    function compileNovaBsgsModule(numGroups) {
        if (_bsgsModuleCache.has(numGroups)) return _bsgsModuleCache.get(numGroups);
        const mem = getBsgsMemoryLayout(numGroups);
        const fnIdx = {
            fe_add4: 0, fe_sub4: 1, fe_norm4: 2, fe_mul4: 3, fe_sqr4: 4, fe_inv4: 5,
            bsgs_step_cycles: 6,
        };
        const types = [
            [0x60, 3, VALTYPE.i32, VALTYPE.i32, VALTYPE.i32, 0],
            [0x60, 2, VALTYPE.i32, VALTYPE.i32, 0],
            [0x60, 1, VALTYPE.i32, 1, VALTYPE.i32],
        ];
        const funcTypes = [0, 0, 1, 0, 1, 1, 2];
        const bodies = [
            buildFeAddSub(false),
            buildFeAddSub(true),
            buildFeNorm(),
            buildFeMul(),
            buildFeSqr(),
            buildFeInv(mem, fnIdx),
            buildBsgsStepCycles(mem, fnIdx),
        ];

        const pages = Math.max(10, Math.ceil((mem.TOTAL_BYTES + 65536) / 65536));
        const typeSec = sec(1, [...uleb(types.length), ...types.flat()]);
        const funcSec = sec(3, [...uleb(funcTypes.length), ...funcTypes]);
        const memSec = sec(5, [1, 0x00, ...uleb(pages)]);
        const exportEntries = [
            ['memory', 0x02, 0],
            ['fe_add4', 0x00, fnIdx.fe_add4],
            ['fe_sub4', 0x00, fnIdx.fe_sub4],
            ['fe_norm4', 0x00, fnIdx.fe_norm4],
            ['fe_mul4', 0x00, fnIdx.fe_mul4],
            ['fe_sqr4', 0x00, fnIdx.fe_sqr4],
            ['fe_inv4', 0x00, fnIdx.fe_inv4],
            ['bsgs_step_cycles', 0x00, fnIdx.bsgs_step_cycles],
        ];
        const exportSec = sec(7, [
            ...uleb(exportEntries.length),
            ...exportEntries.flatMap(([name, kind, idx]) => [...strBytes(name), kind, ...uleb(idx)]),
        ]);
        const codeSec = sec(10, [
            ...uleb(bodies.length),
            ...bodies.flatMap((b) => [...uleb(b.length), ...b]),
        ]);
        const wasmBytes = new Uint8Array([
            0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
            ...typeSec, ...funcSec, ...memSec, ...exportSec, ...codeSec,
        ]);
        ensure(WebAssembly.validate(wasmBytes), 'NOVA-V2 BSGS WASM validation failed');
        const mod = new WebAssembly.Module(wasmBytes);
        const out = { module: mod, mem, wasmByteLength: wasmBytes.length };
        _bsgsModuleCache.set(numGroups, out);
        return out;
    }
    function decompressPubkeyHex(pubHex) {
        const clean = String(pubHex || '').trim().toLowerCase().replace(/^0x/, '');
        if (clean.length === 130 && clean.startsWith('04')) {
            const x = BigInt('0x' + clean.slice(2, 66));
            const y = BigInt('0x' + clean.slice(66, 130));
            ensure((y * y) % SECP_P === (modPow(x, 3n, SECP_P) + 7n) % SECP_P, 'Uncompressed pubkey not on secp256k1');
            return [x, y];
        }
        ensure(clean.length === 66 && (clean.startsWith('02') || clean.startsWith('03')), 'Expected 33-byte or 65-byte secp256k1 pubkey');
        const isOdd = clean.startsWith('03');
        const x = BigInt('0x' + clean.slice(2));
        const rhs = (modPow(x, 3n, SECP_P) + 7n) % SECP_P;
        let y = modPow(rhs, (SECP_P + 1n) >> 2n, SECP_P);
        ensure((y * y) % SECP_P === rhs, 'Pubkey X is not on secp256k1');
        if (((y & 1n) === 1n) !== isOdd) y = SECP_P - y;
        return [x, y];
    }
    function parseRangeBig(v) {
        if (typeof v === 'bigint') return v;
        if (typeof v === 'number') return BigInt(Math.floor(v));
        const clean = String(v || '1').trim().replace(/^0x/i, '');
        return BigInt('0x' + (clean || '1'));
    }
    function mixSeedHex32(seedHex, saltNum) {
        let h = (0x4E4F5641 ^ ((saltNum | 0) * 0x9E3779B1)) >>> 0;
        if (seedHex) {
            const s = String(seedHex);
            for (let i = 0; i < s.length; i++) {
                h = Math.imul(h ^ s.charCodeAt(i), 0x85EBCA6B) >>> 0;
                h = (h ^ (h >>> 13)) >>> 0;
            }
        }
        h = Math.imul(h ^ (h >>> 16), 0x7FEB352D) >>> 0;
        h = Math.imul(h ^ (h >>> 15), 0x846CA68B) >>> 0;
        return (h ^ (h >>> 16)) >>> 0;
    }

    /**
     * NOVA-V2 Kangaroo SIMD Engine (RealPollardKangaroo drop-in replacement)
     *  - v128 4-lane 10x26 Comba EC field arithmetic + single Montgomery batch inversion across G groups
     *  - Full-range Feistel Tame tiling + D2 Symmetric Wild herds (Q and Q_refl = (min+max)G - Q)
     *  - 256-bit-safe JS initDist + 128-bit WASM delta accumulator (supports up to 160-bit puzzles)
     */
    class NovaKangarooSimdEngine {
        constructor(targetPubHex, rangeMin, rangeMax, roleOrOptions = 'DUAL') {
            let opts = {};
            if (typeof roleOrOptions === 'string') {
                opts = { role: roleOrOptions };
            } else if (roleOrOptions && typeof roleOrOptions === 'object') {
                opts = Object.assign({}, roleOrOptions);
            }
            this._isNovaKangaroo = true;
            this.targetPubHex = String(targetPubHex || '').trim().toLowerCase().replace(/^0x/i, '');
            this.rangeMin = parseRangeBig(rangeMin);
            this.rangeMax = parseRangeBig(rangeMax);
            this.baseMin = this.rangeMin;
            this.baseMax = this.rangeMax;
            this.span = (this.rangeMax >= this.rangeMin) ? (this.rangeMax - this.rangeMin + 1n) : 1n;
            this.sumBounds = this.rangeMin + this.rangeMax;
            this.mid = (this.rangeMin + this.rangeMax) >> 1n;
            this.role = (opts.role || 'DUAL').toUpperCase();
            this.options = opts;
            this.baseStrategy = opts.baseStrategy || 'START_0';
            this.tameTraps = new Map();
            this.wildTraps = new Map();
            this.newTrapsToBroadcast = [];
            this.trapCap = 1000000;
            this.totalSteps = 0;
            this.isInitialized = false;
            this.isSolved = false;
            this.solvedKey = null;
            this._d4BoundsHistory = [];
            this._midHistory = [];
            this._lockedNumGroups = Boolean(opts.numGroups);
            this.numGroups = 0;
            this.M = 0;
            this.init();
        }

        _selectNumGroups() {
            if (this._lockedNumGroups && this.options.numGroups) {
                return Math.max(1, Math.min(256, Number(this.options.numGroups) | 0));
            }
            const spanBits = this.span.toString(2).length;
            return spanBits <= 42 ? 64 : 128;
        }

        _shouldUseSniper() {
            return this.span.toString(2).length <= 46;
        }

        _bindWasm(numGroups, useSniper) {
            const sniperFlag = Boolean(useSniper);
            if (this.numGroups === numGroups && this.useSniper === sniperFlag && this.ex) return;
            const compiled = compileNovaCanonD2KangarooModule(numGroups, sniperFlag);
            this.numGroups = numGroups;
            this.useSniper = sniperFlag;
            this.M = numGroups * 4;
            this.mem = compiled.mem;
            this.wasmByteLength = compiled.wasmByteLength;
            this.inst = new WebAssembly.Instance(compiled.module);
            this.ex = this.inst.exports;
            this.m32 = new Uint32Array(this.ex.memory.buffer);
            this.m64 = new BigUint64Array(this.ex.memory.buffer);
            this.isWild = new Uint8Array(this.M);
            this.initDist = new Array(this.M).fill(0n);
        }

        init() {
            try {
                if (!this.targetPubHex) {
                    this.isInitialized = false;
                    return false;
                }
                const [tx, ty] = decompressPubkeyHex(this.targetPubHex);
                this.targetX = tx;
                this.targetY = ty;
                this.targetPoint = { x: tx, y: ty };
                const ng = this._selectNumGroups();
                const useSniper = this._shouldUseSniper();
                this._bindWasm(ng, useSniper);
                this._lastCalibratedSpan = this.span;
                this._calibrateJumpsAndDP();
                this.resetWalk(false);
                this.isInitialized = true;
                return true;
            } catch (err) {
                if (typeof console !== 'undefined' && console.warn) {
                    console.warn('[NovaKangarooSimdEngine Init Error]:', err);
                }
                this.isInitialized = false;
                return false;
            }
        }

        _calibrateJumpsAndDP() {
            const sqrtSpan = isqrtBig(this.span);
            let meanJump = sqrtSpan >> 1n;
            const maxSafeMean = this.span > 32n ? (this.span / 16n) : 1n;
            if (meanJump > maxSafeMean) meanJump = maxSafeMean;
            if (meanJump < 1n) meanJump = 1n;

            const hm = (this.options && this.options.herdMode) || '';
            const isKron = (hm === 'KRONECKER_LATTICE');
            const KRON32 = [0x6A09E667n, 0xBB67AE85n, 0x3C6EF372n, 0xA54FF53An, 0x510E527Fn, 0x9B05688Cn, 0x1F83D9ABn, 0x5BD0AAFFn];
            const J = this.mem.J_COUNT;
            const raw = new Array(J);
            let sumW = 0;
            for (let j = 0; j < J; j++) {
                const baseW = Math.pow(2.0, (j / (J - 1)) * 3.0 - 1.5);
                const w = isKron
                    ? baseW * (0.75 + 0.5 * (Number((BigInt(j + 1) * KRON32[j & 7]) & 0xFFFFn) / 65536.0))
                    : baseW;
                raw[j] = w;
                sumW += w;
            }
            const avgW = sumW / J;
            this.jumpDists = new Array(J);
            const jumpJac = new Array(J);
            for (let j = 0; j < J; j++) {
                let d = (meanJump * BigInt(Math.max(1, Math.round((raw[j] / avgW) * 1024)))) / 1024n;
                if (d < 1n) d = 1n;
                d = d + BigInt(j * 2); // per-slot offset for uniqueness, kept even so parity is preserved
                d = d & ~1n; // force even: required by Tame/Wild Te/To parity-split invariant
                if (d < 2n) d = 2n;
                this.jumpDists[j] = d;
                jumpJac[j] = scalarMulJacBase(d);
            }
            this.jumpPts = jacBatchToAffine(jumpJac);
            for (let j = 0; j < J; j++) {
                const lx = bigIntTo10x26(this.jumpPts[j][0]);
                const ly = bigIntTo10x26(this.jumpPts[j][1]);
                const lyn = bigIntTo10x26(SECP_P - this.jumpPts[j][1]);
                const bx = (this.mem.JX_TBL + j * 40) >> 2;
                const by = (this.mem.JY_TBL + j * 40) >> 2;
                const byn = (this.mem.JY_NEG_TBL + j * 40) >> 2;
                for (let l = 0; l < 10; l++) {
                    this.m32[bx + l] = lx[l];
                    this.m32[by + l] = ly[l];
                    this.m32[byn + l] = lyn[l];
                }
                const d = this.jumpDists[j];
                this.m64[(this.mem.JD_LO >> 3) + j] = d & 0xFFFFFFFFFFFFFFFFn;
                this.m64[(this.mem.JD_HI >> 3) + j] = (d >> 64n) & 0xFFFFFFFFFFFFFFFFn;
            }

            const dpOv = (typeof global.KANGAROO_DP_BITS_OVERRIDE === 'number' && global.KANGAROO_DP_BITS_OVERRIDE > 0)
                ? (global.KANGAROO_DP_BITS_OVERRIDE | 0)
                : 0;
            if (dpOv > 0) {
                this.dpBits = Math.max(4, Math.min(24, dpOv));
            } else {
                const targetDps = (0.08 * Number(sqrtSpan)) / this.M;
                const rawDp = Number.isFinite(targetDps) && targetDps >= 1
                    ? Math.floor(Math.log2(Math.max(16, targetDps)))
                    : (sqrtSpan.toString(2).length - this.M.toString(2).length - 3);
                this.dpBits = Math.max(4, Math.min(24, rawDp));
            }
            this.dpMask32 = ((1 << this.dpBits) - 1) >>> 0;
            this.dpMaskBig = BigInt(this.dpMask32);
            this.chunkCycles = Math.max(8, Math.min(256, Math.floor((1024 * (1 << this.dpBits)) / this.M)));
            this._resetCount = 0;
        }

        _nextTpRand64() {
            let s = (this._tpPrng + 0x9E3779B9) >>> 0;
            this._tpPrng = s;
            const z1 = Math.imul(s ^ (s >>> 16), 0x85EBCA6B) >>> 0;
            const z2 = Math.imul((s ^ 0xA5A55A5A) ^ ((s ^ 0xA5A55A5A) >>> 13), 0xC2B2AE3D) >>> 0;
            return (BigInt(z1) << 32n) | BigInt(z2);
        }

        resetWalk(keepTraps = false) {
            if (!keepTraps) {
                this.tameTraps.clear();
                this.wildTraps.clear();
                this.newTrapsToBroadcast = [];
                this.isSolved = false;
                this.solvedKey = null;
            }
            this._resetCount = (this._resetCount || 0) + 1;
            this.sumBounds = this.rangeMin + this.rangeMax;
            this.mid = (this.rangeMin + this.rangeMax) >> 1n;

            const [midX, midY] = scalarMul(this.mid);
            if (this.targetX === midX && this.targetY === midY) {
                this.isSolved = true;
                this.solvedKey = this.mid;
                return;
            }
            const [qShiftX, qShiftY] = pointAddAffine(this.targetX, this.targetY, midX, SECP_P - midY);
            this.qShiftX = qShiftX;
            this.qShiftY = qShiftY;

            const wId = Number((this.options && this.options.workerId) || 0) | 0;
            const tabIdx = Number((this.options && this.options.tabIndex) || 0) | 0;
            const sessHex = (this.options && this.options.sessionSeedHex) ? this.options.sessionSeedHex : '';
            const seed = mixSeedHex32(sessHex, tabIdx * 1009 + wId * 97 + this._resetCount * 7919);
            this._tpPrng = (seed ^ 0x9E3779B9) >>> 0;
            this.sniperEvents = 0;
            this.sniperSprintsSolved = 0;
            this.zombieTeleports = 0;
            this._netPaintedSteps = 0;

            // Zero cycle-anchor WASM state (+ Sniper-Net when enabled)
            if (this.useSniper) {
                this.m32.fill(0, this.mem.NET_BUF >> 2, (this.mem.NET_BUF + this.mem.NET_BYTES) >> 2);
                this.m32.fill(0, this.mem.CROSS_STREAK >> 2, (this.mem.CROSS_STREAK >> 2) + this.M);
                this.m32.fill(0, this.mem.SELF_STREAK >> 2, (this.mem.SELF_STREAK >> 2) + this.M);
            }
            this.m32.fill(0, this.mem.PREV1_X0 >> 2, (this.mem.PREV1_X0 >> 2) + this.M);
            this.m32.fill(0, this.mem.PREV2_X0 >> 2, (this.mem.PREV2_X0 >> 2) + this.M);
            this.m32.fill(0, this.mem.PREV3_X0 >> 2, (this.mem.PREV3_X0 >> 2) + this.M);
            this.m32.fill(0, this.mem.CUR_X0 >> 2, (this.mem.CUR_X0 >> 2) + this.M);
            this.m32.fill(0, this.mem.FORCE_ESC >> 2, (this.mem.FORCE_ESC >> 2) + this.M);
            this.m32[this.mem.ESC_CNT >> 2] = 0;

            const role = (this.role || 'DUAL').toUpperCase();
            let tameCount, wildCount;
            if (role === 'TAME') {
                tameCount = this.M; wildCount = 0;
            } else if (role === 'WILD') {
                tameCount = 0; wildCount = this.M;
            } else {
                tameCount = this.M >> 1;
                wildCount = this.M - tameCount;
            }

            const tamePerm = tameCount > 0 ? new FeistelBlockPermuter(tameCount, (seed ^ 0xA5A55A5A) >>> 0) : null;
            const wildPerm = wildCount > 0 ? new FeistelBlockPermuter(wildCount, (seed ^ 0x3C3CC3C3) >>> 0) : null;

            const tameCountBig = BigInt(Math.max(1, tameCount));
            const wildCountBig = BigInt(Math.max(1, wildCount));
            const jitterSpan = (this.span / (tameCountBig * 4n)) > 1n ? (this.span / (tameCountBig * 4n)) : 1n;
            const seedMix = (BigInt(seed) * 0x9E3779B97F4A7C15n) + (BigInt(wId + tabIdx * 64 + 1) * 0x517CC1B727220A95n);

            let W_wild = this.span > 64n ? (this.span / 16n) : 1n;
            if (W_wild < 1n) W_wild = 1n;
            const twoW = 2n * W_wild;
            this._wildSpread = W_wild;

            const hm = (this.options && this.options.herdMode) || '';
            const isKron = (hm === 'KRONECKER_LATTICE');
            const isSobol = (hm === 'SOBOL_HYBRID');
            const isGpr4 = (hm === 'GPR_4WAY');
            const KRON64 = [
                0x6A09E667F3BCC908n, 0xBB67AE8584CAA73Bn, 0x3C6EF372FE94F82Bn, 0xA54FF53A5F1D36F1n,
                0x510E527FADE682D1n, 0x9B05688C2B3E6C1Fn, 0x1F83D9ABFB41BD6Bn, 0x5BD0AAFF55490AEFn,
            ];
            const rev24 = (v) => {
                let r = 0, x = v >>> 0;
                for (let b = 0; b < 24; b++) { r = (r << 1) | (x & 1); x >>>= 1; }
                return BigInt(r >>> 0);
            };
            const halfSpan = (this.span >> 1n) > 1n ? (this.span >> 1n) : 1n;
            this._halfSpan = halfSpan;

            const initJac = new Array(this.M);
            for (let k = 0; k < this.M; k++) {
                if (k < tameCount) {
                    this.isWild[k] = 0;
                    if (this.useSniper) this.m32[(this.mem.HERD_BIT >> 2) + k] = 1;
                    let dist;
                    if (isKron) {
                        const nIdx = BigInt(k + 1 + wId * this.M + tabIdx * 4096 + this._resetCount * 131);
                        const frac64 = ((nIdx * KRON64[k & 3]) ^ ((nIdx + 1n) * KRON64[(k + 2) & 3])) & 0xFFFFFFFFFFFFFFFFn;
                        dist = this.rangeMin + ((frac64 * this.span) >> 64n);
                    } else if (isSobol) {
                        const rFrac = rev24(((k + 1) + (seed & 0xFFFF)) & 0xFFFFFF);
                        dist = this.rangeMin + ((rFrac * this.span) >> 24n);
                    } else if (isGpr4) {
                        const halfTame = Math.max(1, tameCount >> 1);
                        const localT = k < halfTame ? k : (k - halfTame);
                        const slot = BigInt(tamePerm.permute(k));
                        const jitter = (seedMix + BigInt(k) * 0x517CC1B727220A95n) % jitterSpan;
                        const quadOff = k < halfTame ? 0n : halfSpan;
                        dist = this.rangeMin + quadOff + ((BigInt(localT) * halfSpan + ((slot * halfSpan) / tameCountBig) + jitter) % halfSpan);
                    } else {
                        const slot = BigInt(tamePerm.permute(k));
                        const jitter = (seedMix + BigInt(k) * 0x517CC1B727220A95n) % jitterSpan;
                        dist = this.rangeMin + ((slot * this.span + (this.span >> 1n) + jitter) / tameCountBig);
                    }
                    if (dist <= this.rangeMin) dist = this.rangeMin + 1n;
                    if (dist >= this.rangeMax) dist = this.rangeMax - 1n;
                    let offT = dist - this.mid;
                    if (offT === 0n) offT = 1n;
                    this.initDist[k] = offT;
                    const absOffT = offT > 0n ? offT : -offT;
                    const pJacT = scalarMulJacBase(absOffT);
                    initJac[k] = offT > 0n ? pJacT : [pJacT[0], SECP_P - pJacT[1], pJacT[2]];
                } else {
                    const localIdx = k - tameCount;
                    this.isWild[k] = 1;
                    if (this.useSniper) this.m32[(this.mem.HERD_BIT >> 2) + k] = 2;
                    let off;
                    if (isKron) {
                        const nIdx = BigInt(localIdx + 1 + wId * this.M + tabIdx * 4096 + this._resetCount * 131);
                        const frac64 = ((nIdx * KRON64[4 + (localIdx & 3)]) ^ ((nIdx + 3n) * KRON64[4 + ((localIdx + 1) & 3)])) & 0xFFFFFFFFFFFFFFFFn;
                        off = -W_wild + ((frac64 * twoW) >> 64n);
                    } else if (isSobol) {
                        const rFrac = rev24(((localIdx + 1) ^ (seed & 0xFFFF)) & 0xFFFFFF);
                        off = -W_wild + ((rFrac * twoW) >> 24n);
                    } else {
                        const slot = BigInt(wildPerm.permute(localIdx));
                        const wJitSpan = (twoW / wildCountBig) > 1n ? (twoW / wildCountBig) : 1n;
                        const wJit = ((seedMix >> 5n) + BigInt(k) * 0x9E3779B9n) % wJitSpan;
                        off = -W_wild + ((slot * twoW) / wildCountBig) + wJit;
                    }
                    if (off < -W_wild) off = -W_wild;
                    if (off > W_wild) off = W_wild;
                    if (off % 2n !== 0n) off += (off > 0n ? -1n : 1n); // force even: required by Wild-even parity invariant
                    if (off === 0n) off = 2n;
                    for (let retry = 0; retry < 4; retry++) {
                        if (off === 0n) off += 2n;
                        const absOff = off > 0n ? off : -off;
                        const oJac = scalarMulJacBase(absOff);
                        const oySigned = off > 0n ? oJac[1] : modP(SECP_P - oJac[1]);
                        const jPt = jacAddMixed(oJac[0], oySigned, oJac[2], qShiftX, qShiftY);
                        if (jPt[2] !== 0n) {
                            this.initDist[k] = off;
                            initJac[k] = jPt;
                            break;
                        }
                        off += 2n;
                    }
                    if (!initJac[k]) {
                        this.initDist[k] = 0n;
                        initJac[k] = [qShiftX, qShiftY, 1n];
                    }
                }
                this.m64[(this.mem.KD_LO >> 3) + k] = 0n;
                this.m64[(this.mem.KD_HI >> 3) + k] = 0n;
            }

            // Precompute 1-Add Fast Teleport tables in the same batch inversion when Sniper-Net is active
            if (this.useSniper) {
                const TP_TAME_N = 32;
                const TP_WILD_N = 32;
                const TP_SHIFT_N = 32;
                const tpJac = [];
                this._tBaseOff = new Array(TP_TAME_N);
                this._wBaseOff = new Array(TP_WILD_N);
                this._shiftOff = new Array(TP_SHIFT_N);

                const signedJac = (s) => {
                    if (s === 0n) s = 1n;
                    const p = scalarMulJacBase(s > 0n ? s : -s);
                    return s > 0n ? p : [p[0], SECP_P - p[1], p[2]];
                };

                let tStart = -1, wStart = -1, sStart = -1;
                if (tameCount > 0) {
                    tStart = tpJac.length;
                    for (let i = 0; i < TP_TAME_N; i++) {
                        let to = -halfSpan + (this._nextTpRand64() % this.span);
                        if (to === 0n) to = 1n;
                        this._tBaseOff[i] = to;
                        tpJac.push(signedJac(to));
                    }
                }
                if (wildCount > 0) {
                    wStart = tpJac.length;
                    for (let i = 0; i < TP_WILD_N; i++) {
                        let wo = -W_wild + (this._nextTpRand64() % twoW);
                        if (wo === 0n) wo = 1n;
                        const wj = signedJac(wo);
                        let wpt = jacAddMixed(wj[0], wj[1], wj[2], qShiftX, qShiftY);
                        if (wpt[2] === 0n) {
                            wo += 1n;
                            const wj2 = signedJac(wo);
                            wpt = jacAddMixed(wj2[0], wj2[1], wj2[2], qShiftX, qShiftY);
                        }
                        this._wBaseOff[i] = wo;
                        tpJac.push(wpt);
                    }
                }
                sStart = tpJac.length;
                const shiftMax = (W_wild >> 4n) > 2n ? (W_wild >> 4n) : 2n;
                for (let i = 0; i < TP_SHIFT_N; i++) {
                    let so = -shiftMax + (this._nextTpRand64() % (2n * shiftMax));
                    if (so === 0n) so = BigInt(i + 1);
                    this._shiftOff[i] = so;
                    tpJac.push(signedJac(so));
                }

                const allAff = jacBatchToAffine(initJac.concat(tpJac));
                for (let k = 0; k < this.M; k++) {
                    const g = k >> 2;
                    const lane = k & 3;
                    write10x26Lane(this.m32, this.mem.KX + g * 160, lane, allAff[k][0]);
                    write10x26Lane(this.m32, this.mem.KY + g * 160, lane, allAff[k][1]);
                }
                this._tBasePts = tStart >= 0 ? allAff.slice(this.M + tStart, this.M + tStart + TP_TAME_N) : null;
                this._wBasePts = wStart >= 0 ? allAff.slice(this.M + wStart, this.M + wStart + TP_WILD_N) : null;
                this._shiftPts = allAff.slice(this.M + sStart, this.M + sStart + TP_SHIFT_N);
            } else {
                const allAff = jacBatchToAffine(initJac);
                for (let k = 0; k < this.M; k++) {
                    const g = k >> 2;
                    const lane = k & 3;
                    write10x26Lane(this.m32, this.mem.KX + g * 160, lane, allAff[k][0]);
                    write10x26Lane(this.m32, this.mem.KY + g * 160, lane, allAff[k][1]);
                }
                this._tBasePts = null;
                this._wBasePts = null;
                this._shiftPts = null;
            }
        }

        _fastTeleportLane(k) {
            const r = this._nextTpRand64();
            const b = Number((r >> 5n) & 31n);
            const sPt = this._shiftPts[b];
            const isWildLane = this.isWild[k] !== 0;
            const basePts = isWildLane ? this._wBasePts : this._tBasePts;
            const baseOff = isWildLane ? this._wBaseOff : this._tBaseOff;
            let a = Number(r & 31n);
            if (basePts[a][0] === sPt[0]) a = (a + 1) & 31;
            const bPt = basePts[a];
            const [px, py] = pointAddAffine(bPt[0], bPt[1], sPt[0], sPt[1]);
            const off = baseOff[a] + this._shiftOff[b];

            this.initDist[k] = off;
            this.m64[(this.mem.KD_LO >> 3) + k] = 0n;
            this.m64[(this.mem.KD_HI >> 3) + k] = 0n;
            this.m32[(this.mem.PREV1_X0 >> 2) + k] = 0;
            this.m32[(this.mem.PREV2_X0 >> 2) + k] = 0;
            this.m32[(this.mem.PREV3_X0 >> 2) + k] = 0;
            this.m32[(this.mem.FORCE_ESC >> 2) + k] = 0;
            this.m32[(this.mem.CROSS_STREAK >> 2) + k] = 0;
            this.m32[(this.mem.SELF_STREAK >> 2) + k] = 0;
            const g = k >> 2;
            const lane = k & 3;
            write10x26Lane(this.m32, this.mem.KX + g * 160, lane, px);
            write10x26Lane(this.m32, this.mem.KY + g * 160, lane, py);
        }

        updateRange(newMin, newMax, keepTraps = true, forceRecalibrate = false) {
            const s = parseRangeBig(newMin);
            const e = parseRangeBig(newMax);
            if (!forceRecalibrate && s === this.rangeMin && e === this.rangeMax) return;

            if (this.rangeMin !== undefined && this.rangeMax !== undefined && this.span > 0n) {
                const prevSum = this.rangeMin + this.rangeMax;
                if (!this._d4BoundsHistory.includes(prevSum)) {
                    this._d4BoundsHistory.push(prevSum);
                    if (this._d4BoundsHistory.length > 8) this._d4BoundsHistory.shift();
                }
                const prevMid = (this.rangeMin + this.rangeMax) >> 1n;
                if (!this._midHistory.includes(prevMid)) {
                    this._midHistory.push(prevMid);
                    if (this._midHistory.length > 8) this._midHistory.shift();
                }
            }

            this.rangeMin = s;
            this.rangeMax = e;
            if (s < this.baseMin) this.baseMin = s;
            if (e > this.baseMax) this.baseMax = e;
            this.span = (e >= s) ? (e - s + 1n) : 1n;
            this.sumBounds = this.rangeMin + this.rangeMax;
            this.mid = (this.rangeMin + this.rangeMax) >> 1n;
            if (this.options && this.options.baseStrategy) {
                this.baseStrategy = this.options.baseStrategy;
            }

            const targetNg = this._selectNumGroups();
            const targetSniper = this._shouldUseSniper();
            const ngChanged = (targetNg !== this.numGroups) || (targetSniper !== this.useSniper);
            if (ngChanged) this._bindWasm(targetNg, targetSniper);

            const prevSpan = this._lastCalibratedSpan || 0n;
            const spanDiff = (this.span >= prevSpan) ? (this.span - prevSpan) : (prevSpan - this.span);
            const spanChangedSignificantly = (prevSpan <= 0n) || (spanDiff * 16n > prevSpan);
            if (ngChanged || forceRecalibrate || spanChangedSignificantly || !this.jumpPts) {
                this._lastCalibratedSpan = this.span;
                this._calibrateJumpsAndDP();
            }
            this.resetWalk(keepTraps === null ? true : Boolean(keepTraps));
        }

        _pruneTraps(map) {
            const cap = this.trapCap || 1000000;
            if (!map || map.size <= cap) return;
            const pruneCount = Math.max(1, Math.floor(cap / 10));
            const it = map.keys();
            for (let i = 0; i < pruneCount; i++) {
                const next = it.next();
                if (next.done) break;
                map.delete(next.value);
            }
        }

        _readDpX(dpBase32) {
            let val = 0n;
            for (let l = 9; l >= 0; l--) {
                val = (val << (l === 9 ? 0n : 26n)) + BigInt(this.m32[dpBase32 + 6 + l] >>> 0);
            }
            return val >= SECP_P ? val - SECP_P : val;
        }

        _tryKey(cand) {
            const k = modN(cand);
            if (k === 0n) return false;
            const rMin = this.baseMin < this.rangeMin ? this.baseMin : this.rangeMin;
            const rMax = this.baseMax > this.rangeMax ? this.baseMax : this.rangeMax;
            if (k < rMin || k > rMax) return false;
            const [px, py] = scalarMul(k);
            if (px === this.targetX && py === this.targetY) {
                this.isSolved = true;
                this.solvedKey = k;
                return true;
            }
            return false;
        }

        _getMidList() {
            const list = [this.mid];
            for (let i = this._midHistory.length - 1; i >= 0; i--) {
                const m = this._midHistory[i];
                if (m !== this.mid) list.push(m);
            }
            return list;
        }

        _checkTameWild(tDistModN, wDistModN, tY = -1, wY = -1) {
            const mids = this._getMidList();
            for (let i = 0; i < mids.length; i++) {
                const m = mids[i];
                if (tY === -1 || wY === -1 || tY === wY) {
                    if (this._tryKey(m + tDistModN - wDistModN)) return true;
                }
                if (tY === -1 || wY === -1 || tY !== wY) {
                    if (this._tryKey(m - tDistModN - wDistModN)) return true;
                }
            }
            return false;
        }

        _checkWildWild(wADistModN, wBDistModN, yA = -1, yB = -1) {
            const mids = this._getMidList();
            for (let i = 0; i < mids.length; i++) {
                const m = mids[i];
                if (yA === -1 || yB === -1 || yA !== yB) {
                    if (this._tryKey(m + modHalfN(-wADistModN - wBDistModN))) return true;
                }
                if (yA === -1 || yB === -1) {
                    if (this._tryKey(m + modHalfN(wBDistModN - wADistModN))) return true;
                    if (this._tryKey(m + modHalfN(wADistModN - wBDistModN))) return true;
                    if (this._tryKey(m + modHalfN(wADistModN + wBDistModN))) return true;
                }
            }
            return false;
        }

        _handleTrap(dpKey, kind, storedDist, yBit = -1) {
            if (kind === 0) {
                const wVal = this.wildTraps.get(dpKey);
                if (wVal !== undefined) {
                    const wDist = typeof wVal === 'object' ? wVal.dist : wVal;
                    const wY = (typeof wVal === 'object' && wVal.yBit !== undefined) ? wVal.yBit : -1;
                    if (this._checkTameWild(storedDist, wDist, yBit, wY)) return true;
                }
                if (!this.tameTraps.has(dpKey)) {
                    this._pruneTraps(this.tameTraps);
                    this.tameTraps.set(dpKey, { dist: storedDist, yBit });
                    return 'NEW_TAME';
                }
                return false;
            }

            const tVal = this.tameTraps.get(dpKey);
            if (tVal !== undefined) {
                const tDist = typeof tVal === 'object' ? tVal.dist : tVal;
                const tY = (typeof tVal === 'object' && tVal.yBit !== undefined) ? tVal.yBit : -1;
                if (this._checkTameWild(tDist, storedDist, tY, yBit)) return true;
            }
            const prevW = this.wildTraps.get(dpKey);
            if (prevW !== undefined) {
                const pwDist = typeof prevW === 'object' ? prevW.dist : prevW;
                const pwY = (typeof prevW === 'object' && prevW.yBit !== undefined) ? prevW.yBit : -1;
                if (this._checkWildWild(storedDist, pwDist, yBit, pwY)) return true;
                return false;
            }
            this._pruneTraps(this.wildTraps);
            this.wildTraps.set(dpKey, { dist: storedDist, kind: 1, yBit });
            return 'NEW_WILD';
        }

        addRemoteTrap(pointKeyOrHex, herd, dist, branch = 0) {
            if (!pointKeyOrHex || dist === undefined || dist === null) return false;
            let keyBig;
            let yBit = -1;
            if (typeof pointKeyOrHex === 'bigint') {
                keyBig = pointKeyOrHex;
            } else {
                let key = String(pointKeyOrHex).trim().toLowerCase().replace(/^0x/i, '');
                if (key.length === 66 && (key.startsWith('02') || key.startsWith('03'))) {
                    yBit = key.startsWith('03') ? 1 : 0;
                    key = key.substring(2);
                } else if (key.length === 130 && key.startsWith('04')) {
                    key = key.substring(2, 66);
                }
                try { keyBig = BigInt('0x' + (key || '0')); } catch (_) { return false; }
            }
            let distBig;
            try {
                distBig = typeof dist === 'bigint' ? dist : BigInt('0x' + String(dist).trim().replace(/^0x/i, ''));
            } catch (_) {
                return false;
            }
            const dpKey = keyBig & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFn;
            if (herd === 'TAME') {
                return this._handleTrap(dpKey, 0, modN(distBig), yBit) === true;
            } else if (herd === 'WILD') {
                return this._handleTrap(dpKey, 1, modN(distBig), yBit) === true;
            }
            return false;
        }

        _foldAccumulatorsIfNeeded() {
            const posThresh = 1n << 60n;
            const negThresh = (1n << 64n) - (1n << 60n);
            for (let k = 0; k < this.M; k++) {
                const hi = this.m64[(this.mem.KD_HI >> 3) + k];
                if (hi >= posThresh && hi < negThresh) {
                    const lo = this.m64[(this.mem.KD_LO >> 3) + k];
                    this.initDist[k] += readSigned128(lo, hi);
                    this.m64[(this.mem.KD_LO >> 3) + k] = 0n;
                    this.m64[(this.mem.KD_HI >> 3) + k] = 0n;
                }
            }
        }

        _recordNewTrap(res, x, kind, storedDist, yBit) {
            if (res === 'NEW_TAME' || res === 'NEW_WILD') {
                const pKey = x.toString(16).padStart(64, '0');
                if (this.newTrapsToBroadcast.length >= 100000) this.newTrapsToBroadcast.splice(0, 10000);
                this.newTrapsToBroadcast.push({
                    pointKey: pKey,
                    pointXHex: pKey,
                    herd: kind === 0 ? 'TAME' : 'WILD',
                    dist: storedDist.toString(16),
                    branch: yBit >= 0 ? yBit : kind,
                    cellId: Number(x & 15n),
                });
            }
        }

        _sniperSprint(k) {
            const g = k >> 2;
            const lane = k & 3;
            let cx = read10x26LaneModP(this.m32, this.mem.KX, g, lane);
            let cy = read10x26LaneModP(this.m32, this.mem.KY, g, lane);
            let walked = readSigned128(this.m64[(this.mem.KD_LO >> 3) + k], this.m64[(this.mem.KD_HI >> 3) + k]);
            let p1 = this.m32[(this.mem.PREV1_X0 >> 2) + k] >>> 0;
            let p2 = this.m32[(this.mem.PREV2_X0 >> 2) + k] >>> 0;
            let p3 = this.m32[(this.mem.PREV3_X0 >> 2) + k] >>> 0;
            let forceEsc = this.m32[(this.mem.FORCE_ESC >> 2) + k] & 1;
            const kind = this.isWild[k];
            const jMask = this.mem.J_COUNT - 1;
            const jMaskBig = BigInt(jMask);

            const maxSprint = Math.min(1024, 3 * (1 << this.dpBits));
            let steps = 0;
            if ((cx & this.dpMaskBig) !== 0n) {
                while (steps < maxSprint) {
                    const curX0 = Number(cx & 0x3FFFFFFn);
                    let jIdx = Number((cx >> 26n) & jMaskBig);
                    if (forceEsc) {
                        jIdx = (jIdx + 1) & jMask;
                        forceEsc = 0;
                    }
                    const [jx, jyBase] = this.jumpPts[jIdx];
                    if (cx === jx) break;
                    const isOdd = (cy & 1n) === 1n;
                    const jy = isOdd ? (SECP_P - jyBase) : jyBase;
                    [cx, cy] = pointAddAffine(cx, cy, jx, jy);
                    walked += isOdd ? -this.jumpDists[jIdx] : this.jumpDists[jIdx];

                    const newX0 = Number(cx & 0x3FFFFFFn);
                    if (
                        newX0 === curX0 ||
                        (newX0 === p1 && newX0 < curX0) ||
                        (newX0 === p3 && newX0 < curX0 && newX0 < p1 && newX0 < p2)
                    ) {
                        forceEsc = 1;
                    }
                    p3 = p2; p2 = p1; p1 = curX0;
                    steps++;
                    if ((cx & this.dpMaskBig) === 0n) {
                        this.totalSteps += steps;
                        const yBit = Number(cy & 1n);
                        const dpKey = cx & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFn;
                        const storedDist = modN(this.initDist[k] + walked);
                        const res = this._handleTrap(dpKey, kind, storedDist, yBit);
                        if (res === true) {
                            this.sniperSprintsSolved++;
                            return steps;
                        }
                        this._recordNewTrap(res, cx, kind, storedDist, yBit);
                        break;
                    }
                }
                if (!this.isSolved && (cx & this.dpMaskBig) !== 0n) {
                    this.totalSteps += steps;
                }
            }
            this._fastTeleportLane(k);
            return -steps;
        }

        step(steps = 2048) {
            if (!this.isInitialized || !this.targetPoint) {
                return { status: 'ERROR', solvedKey: null, steps: this.totalSteps, stepsDelta: 0 };
            }
            if (this.isSolved && this.solvedKey) {
                return {
                    status: 'WIN',
                    solvedKey: this.solvedKey,
                    steps: this.totalSteps,
                    stepsDelta: 0,
                    trapCount: this.tameTraps.size + this.wildTraps.size,
                };
            }

            let remCycles = Math.max(1, Math.round((steps || this.M) / this.M));
            let doneSteps = 0;

            while (remCycles > 0) {
                const runC = Math.min(remCycles, this.chunkCycles);
                const dpCount = this.ex.kang_step_cycles(runC, this.dpMask32);
                const evCyc = this.m32[this.mem.EVENT_CYCLES >> 2] >>> 0;
                const cycDone = (evCyc > 0 && evCyc <= runC) ? evCyc : runC;
                const stepBatch = cycDone * this.M;
                this.totalSteps += stepBatch;
                doneSteps += stepBatch;
                remCycles -= cycDone;

                for (let i = 0; i < dpCount; i++) {
                    const baseByte = this.mem.DP_BUF + i * 64;
                    const b32 = baseByte >> 2;
                    const b64 = baseByte >> 3;
                    const kIdx = this.m32[b32] >>> 0;
                    const yBit = this.m32[b32 + 1] & 1;
                    const dLo = this.m64[b64 + 1];
                    const dHi = this.m64[b64 + 2];
                    const walked = readSigned128(dLo, dHi);
                    const x = this._readDpX(b32);
                    const dpKey = x & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFn;
                    const kind = this.isWild[kIdx];
                    const actualDist = this.initDist[kIdx] + walked;
                    const storedDist = modN(actualDist);

                    const res = this._handleTrap(dpKey, kind, storedDist, yBit);
                    if (res === true) {
                        this._foldAccumulatorsIfNeeded();
                        return {
                            status: 'WIN',
                            solvedKey: this.solvedKey,
                            steps: this.totalSteps,
                            stepsDelta: doneSteps,
                            trapCount: this.tameTraps.size + this.wildTraps.size,
                        };
                    }
                    this._recordNewTrap(res, x, kind, storedDist, yBit);
                }

                if (this.useSniper) {
                    const touched = new Set();
                    const sCnt = Math.min(64, this.m32[this.mem.SNIPER_CNT >> 2] >>> 0);
                    for (let i = 0; i < sCnt; i++) {
                        const kIdx = this.m32[(this.mem.SNIPER_BUF >> 2) + i * 2] >>> 0;
                        if (touched.has(kIdx)) continue;
                        touched.add(kIdx);
                        this.sniperEvents++;
                        const spRes = this._sniperSprint(kIdx);
                        doneSteps += Math.abs(spRes);
                        if (spRes > 0 && this.isSolved) {
                            this._foldAccumulatorsIfNeeded();
                            return {
                                status: 'WIN',
                                solvedKey: this.solvedKey,
                                steps: this.totalSteps,
                                stepsDelta: doneSteps,
                                trapCount: this.tameTraps.size + this.wildTraps.size,
                            };
                        }
                    }

                    const zCnt = Math.min(64, this.m32[this.mem.ZOMBIE_CNT >> 2] >>> 0);
                    for (let i = 0; i < zCnt; i++) {
                        const kIdx = this.m32[(this.mem.ZOMBIE_BUF >> 2) + i * 2] >>> 0;
                        if (touched.has(kIdx)) continue;
                        touched.add(kIdx);
                        this.zombieTeleports++;
                        this._fastTeleportLane(kIdx);
                    }

                    this._netPaintedSteps += stepBatch;
                    if (this._netPaintedSteps >= 2500000) {
                        this.m32.fill(0, this.mem.NET_BUF >> 2, (this.mem.NET_BUF + this.mem.NET_BYTES) >> 2);
                        this.m32.fill(0, this.mem.CROSS_STREAK >> 2, (this.mem.CROSS_STREAK >> 2) + this.M);
                        this.m32.fill(0, this.mem.SELF_STREAK >> 2, (this.mem.SELF_STREAK >> 2) + this.M);
                        this._netPaintedSteps = 0;
                    }
                }
            }

            this._foldAccumulatorsIfNeeded();
            const w0 = readSigned128(this.m64[this.mem.KD_LO >> 3], this.m64[this.mem.KD_HI >> 3]);
            const curD0 = modN(this.mid + this.initDist[0] + w0);
            const hasRealTame = (this.isWild && this.isWild[0] === 0 && curD0 >= this.rangeMin && curD0 <= this.rangeMax);

            return {
                status: 'STEP',
                solvedKey: null,
                lastKey: hasRealTame ? curD0.toString(16).padStart(64, '0') : '',
                steps: this.totalSteps,
                stepsDelta: doneSteps,
                trapCount: this.tameTraps.size + this.wildTraps.size,
            };
        }
    }

    const api = {
        SECP_P,
        SECP_N,
        GX,
        GY,
        SECP_BETA,
        SECP_BETA2,
        SECP_LAMBDA,
        SECP_LAMBDA2,
        RMD_H0,
        compileNovaModule,
        createNovaRunner,
        compileNovaKangarooModule,
        compileNovaCanonD2KangarooModule,
        compileNovaBsgsModule,
        NovaKangarooSimdEngine,
        FeistelBlockPermuter,
        pointAddAffine,
        scalarMul,
        scalarMulJacBase,
        jacAddMixed,
        jacBatchToAffine,
        computeHash160Bytes,
        computeHash160Hex,
        bigIntTo10x26,
        read10x26Lane,
        write10x26Lane,
        write10x26Splat,
        bigIntTo9x29,
        read9x29Lane,
        write9x29Lane,
        write9x29Splat,
    };

    global.NovaWasmEngine = api;
    global.NovaKangarooSimdEngine = NovaKangarooSimdEngine;
    global._NOVA_WASM_ENGINE_FACTORY = _novaWasmEngineFactory;
    if (typeof module !== 'undefined' && module.exports) {
        module.exports = api;
    }
})(typeof self !== 'undefined' ? self : (typeof window !== 'undefined' ? window : globalThis));
