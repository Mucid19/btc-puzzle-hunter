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

    const M26 = 0x3FFFFFF;
    const M22 = 0x03FFFFF;
    const TWO_P_LIMBS = [
        0x3FFFC2F * 2, 0x3FFFFBF * 2, 0x3FFFFFF * 2, 0x3FFFFFF * 2, 0x3FFFFFF * 2,
        0x3FFFFFF * 2, 0x3FFFFFF * 2, 0x3FFFFFF * 2, 0x3FFFFFF * 2, 0x03FFFFF * 2,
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
        i32Store(off = 0, align = 2) { this.code.push(0x36, align, ...uleb(off)); }
        i32Eqz() { this.code.push(0x45); }
        i32LtU() { this.code.push(0x49); }
        i32GeS() { this.code.push(0x4E); }
        i32Add() { this.code.push(0x6A); }
        i32Sub() { this.code.push(0x6B); }
        i32Mul() { this.code.push(0x6C); }
        i32And() { this.code.push(0x71); }
        i32Or() { this.code.push(0x72); }
        i32Shl() { this.code.push(0x74); }
        call(fnIdx) { this.code.push(0x10, ...uleb(fnIdx)); }
        ifVoid() { this.code.push(0x04, 0x40); }
        elseOp() { this.code.push(0x05); }
        blockVoid() { this.code.push(0x02, 0x40); }
        loopVoid() { this.code.push(0x03, 0x40); }
        brIf(depth) { this.code.push(0x0D, ...uleb(depth)); }
        end() { this.code.push(0x0B); }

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

    function getMemoryLayout(batchB) {
        ensure(batchB >= 16 && batchB <= 1024 && (batchB & (batchB - 1)) === 0, 'batchB must be power of 2 in [16..1024]');
        const FE4 = 160;
        let off = 0;
        const alloc = (bytes) => {
            const cur = (off + 15) & ~15;
            off = cur + bytes;
            return cur;
        };

        const ANCHOR_X = alloc(FE4);
        const ANCHOR_Y = alloc(FE4);
        const ADV_X = alloc(FE4);
        const ADV_Y = alloc(FE4);

        const SCR_DY = alloc(FE4);
        const SCR_LAM = alloc(FE4);
        const SCR_NX = alloc(FE4);
        const SCR_NY = alloc(FE4);
        const SCR_DX_ADV = alloc(FE4);
        const SCR_ACC_INV = alloc(FE4);
        const SCR_INV_DX = alloc(FE4);
        const SCR_ADV_INV = alloc(FE4);
        const SCR_DY_M = alloc(FE4);
        const SCR_LAM_M = alloc(FE4);
        const SCR_NX_M = alloc(FE4);
        const SCR_NY_M = alloc(FE4);
        const SCR_TMP0 = alloc(FE4);
        const SCR_TMP1 = alloc(FE4);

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

        const MATCH_BUF = alloc(4096);
        const GX_TABLE = alloc(batchB * 40);
        const GY_TABLE = alloc(batchB * 40);
        const DX_BUF = alloc((batchB + 1) * FE4);
        const PROD_BUF = alloc((batchB + 1) * FE4);
        const TOTAL_BYTES = off;

        return {
            batchB, FE4, ANCHOR_X, ANCHOR_Y, ADV_X, ADV_Y,
            SCR_DY, SCR_LAM, SCR_NX, SCR_NY, SCR_DX_ADV, SCR_ACC_INV,
            SCR_INV_DX, SCR_ADV_INV, SCR_DY_M, SCR_LAM_M, SCR_NX_M, SCR_NY_M,
            SCR_TMP0, SCR_TMP1,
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

    function createHashStream(fb, W, st, targetW2AdjLocal, temps) {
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

        const emitRmdOneSide = (j, isRight) => {
            const [a, b, c, d, e] = rmdRegs;
            const fnId = isRight ? (4 - Math.floor(j / 16)) : Math.floor(j / 16);
            const zIdx = isRight ? RMD_ZR[j] : RMD_ZL[j];
            const s = isRight ? RMD_SR[j] : RMD_SL[j];
            const kVal = isRight ? RMD_KR[Math.floor(j / 16)] : RMD_KL[Math.floor(j / 16)];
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
                    fb.vSplat32(kVal | 0);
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
            for (let j = 0; j < 77; j++) emitRmdOneSide(j, false);
            emitRol32Vec(fb, rmdRegs[1], 10);
            fb.localSet(eLeftSave);

            initRmdSide();
            for (let j = 0; j < 76; j++) emitRmdOneSide(j, true);

            fb.localGet(eLeftSave);
            emitRol32Vec(fb, rmdRegs[1], 10);
            fb.i32x4Add();
            fb.localGet(targetW2AdjLocal);
            fb.i32x4Eq();
            fb.i32x4Bitmask();
        };

        return { initSha, shaRound, finishShaToX, saveLeftAndRunRightAndFinish };
    }

    function buildHashCheck4() {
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
        const stream = createHashStream(fb, W, st, tgtVec, temps);
        stream.initSha();
        for (let t = 0; t < 64; t++) stream.shaRound(t);
        stream.finishShaToX();
        stream.saveLeftAndRunRightAndFinish();
        return fb.buildBody();
    }

    function buildHashCheck8() {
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
            const s = createHashStream(fb, W, st, tgtVec, temps);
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
                fb.localGet(mCount); fb.i32Const(256); fb.i32LtU();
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
                fb.localGet(mCount); fb.i32Const(256); fb.i32LtU();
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

    function compileNovaModule({ batchB = 256, dualStream = false } = {}) {
        const cache = global.__NOVA_WASM_MODULE_CACHE || (global.__NOVA_WASM_MODULE_CACHE = new Map());
        const cacheKey = `${batchB}|${dualStream ? 1 : 0}`;
        const mem = getMemoryLayout(batchB);
        if (cache.has(cacheKey)) {
            const cached = cache.get(cacheKey);
            return { module: cached.module, mem, wasmByteLength: cached.wasmByteLength };
        }

        const fnIdx = {
            fe_add4: 0, fe_sub4: 1, fe_norm4: 2, fe_mul4: 3, fe_sqr4: 4,
            fe_inv4: 5, hash_check4: 6, hash_check8: 7, sweep_batches: 8,
            ut_hash_check4: 9, ut_hash_check8: 10,
        };

        const types = [
            [0x60, 3, VALTYPE.i32, VALTYPE.i32, VALTYPE.i32, 0],
            [0x60, 2, VALTYPE.i32, VALTYPE.i32, 0],
            [0x60, 3, VALTYPE.i32, VALTYPE.v128, VALTYPE.i32, 1, VALTYPE.i32],
            [0x60, 5, VALTYPE.i32, VALTYPE.v128, VALTYPE.i32, VALTYPE.v128, VALTYPE.i32, 1, VALTYPE.i32],
            [0x60, 2, VALTYPE.i32, VALTYPE.i32, 1, VALTYPE.i32],
            [0x60, 3, VALTYPE.i32, VALTYPE.i32, VALTYPE.i32, 1, VALTYPE.i32],
            [0x60, 5, VALTYPE.i32, VALTYPE.i32, VALTYPE.i32, VALTYPE.i32, VALTYPE.i32, 1, VALTYPE.i32],
        ];
        const funcTypes = [0, 0, 1, 0, 1, 1, 2, 3, 4, 5, 6];

        const bodies = [
            buildFeAddSub(false),
            buildFeAddSub(true),
            buildFeNorm(),
            buildFeMul(),
            buildFeSqr(),
            buildFeInv(mem, fnIdx),
            buildHashCheck4(),
            buildHashCheck8(),
            buildSweepBatches(mem, fnIdx, dualStream),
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

    function createNovaRunner({ batchB = 256, dualStream = false } = {}) {
        const compiled = compileNovaModule({ batchB, dualStream });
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
            const lx = bigIntTo10x26(affTable[i][0]);
            const ly = bigIntTo10x26(affTable[i][1]);
            const bx = (mem.GX_TABLE + i * 40) >> 2;
            const by = (mem.GY_TABLE + i * 40) >> 2;
            for (let l = 0; l < 10; l++) {
                m32[bx + l] = lx[l];
                m32[by + l] = ly[l];
            }
        }

        const laneStride = 2 * batchB + 1;
        const batchStride = 4 * laneStride;
        const laneStridePt = scalarMul(BigInt(laneStride));
        const advPt = scalarMul(BigInt(batchStride));
        write10x26Splat(m32, mem.ADV_X, advPt[0]);
        write10x26Splat(m32, mem.ADV_Y, advPt[1]);

        let targetHex = null;
        let targetW2Adj = 0;
        let anchorStartKey = 0n;

        return {
            batchB,
            dualStream,
            laneStride,
            batchStride,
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
            setStartKey(startK) {
                anchorStartKey = BigInt(startK);
                const bBig = BigInt(batchB);
                const p0 = scalarMulJacBase(anchorStartKey + bBig);
                const p1 = jacAddMixed(p0[0], p0[1], p0[2], laneStridePt[0], laneStridePt[1]);
                const p2 = jacAddMixed(p1[0], p1[1], p1[2], laneStridePt[0], laneStridePt[1]);
                const p3 = jacAddMixed(p2[0], p2[1], p2[2], laneStridePt[0], laneStridePt[1]);
                const pts = jacBatchToAffine([p0, p1, p2, p3]);
                for (let lane = 0; lane < 4; lane++) {
                    write10x26Lane(m32, mem.ANCHOR_X, lane, pts[lane][0]);
                    write10x26Lane(m32, mem.ANCHOR_Y, lane, pts[lane][1]);
                }
            },
            scanBatches(nBatches, minK = 1n, maxK = SECP_N - 1n) {
                ensure(targetHex !== null, 'initTarget must be called before scanBatches');
                const matchCount = ex.sweep_batches(nBatches, targetW2Adj);
                const baseBatchStart = anchorStartKey;
                anchorStartKey += BigInt(nBatches) * BigInt(batchStride);
                let solvedKey = null;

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
                        if (signCode === 1) candK = centerK + BigInt(stepIdx);
                        else if (signCode === 2) candK = centerK - BigInt(stepIdx);

                        if (candK >= minK && candK <= maxK) {
                            if (computeHash160Hex(candK) === targetHex) {
                                solvedKey = candK;
                                break;
                            }
                        }
                    }
                }
                return {
                    keysChecked: nBatches * batchStride,
                    solvedKey,
                    matchCount,
                };
            },
        };
    }

    const api = {
        SECP_P,
        SECP_N,
        GX,
        GY,
        RMD_H0,
        compileNovaModule,
        createNovaRunner,
        FeistelBlockPermuter,
        pointAddAffine,
        scalarMul,
        computeHash160Bytes,
        computeHash160Hex,
        bigIntTo10x26,
        read10x26Lane,
        write10x26Lane,
    };

    global.NovaWasmEngine = api;
    global._NOVA_WASM_ENGINE_FACTORY = _novaWasmEngineFactory;
    if (typeof module !== 'undefined' && module.exports) {
        module.exports = api;
    }
})(typeof self !== 'undefined' ? self : (typeof window !== 'undefined' ? window : globalThis));
