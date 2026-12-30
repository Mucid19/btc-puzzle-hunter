(function (global) {
    'use strict';

    const SECP_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2Fn;
    const SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141n;
    const SECP_LAMBDA = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72n;
    const SECP_LAMBDA2 = (SECP_LAMBDA * SECP_LAMBDA) % SECP_N;
    const GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798n;
    const GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8n;

    const HALF_STEPS = 32; // 2-seviyeli checkpoint Montgomery P ± iG: 32 + 32 + 1 merkez = 65 anahtar/thread (64 thread x 65 = 4.160 anahtar için TEK fe_inv, 0 VGPR spill!)
    const STEPS_PER_THREAD = HALF_STEPS * 2 + 1; // 65
    const JUMP_SLOTS = HALF_STEPS + 1; // 0..31 = 1G..32G, slot 32 = keysPerDisp * G
    const MAX_BLOOM_HITS = 256; // Çoklu Bloom hit tamponu (tek-slot false-positive anahtar kaybını önler)
    const OUT_HIT_WORDS = 5 + MAX_BLOOM_HITS * 3; // 773 u32
    const OUT_HIT_BYTES = ((OUT_HIT_WORDS * 4 + 15) & ~15); // 3104 byte (16-byte hizalı)
    const MAX_THREADS = 65536;
    const INTENSITY_MAP = { LOW: 4096, MEDIUM: 8192, HIGH: 16384, ULTRA: 32768, MAX: 65536 };
    const DEFAULT_THREADS = 8192;
    const MAX_BATCH_DISPATCHES = 32; // Adaptive up to 32 dispatches per readback
    const BLOOM_WORDS = 524288; // 524288 * 32 = 2^24 bits (2 MB)
    const BLOOM_MASK = 0xFFFFFF;
    const KANG_PER_THREAD = 16; // 0-bariyer, 0-spill SoA çekirdeği: 128 workgroup x 64 thread x 16 = 131.072 kanguru!
    const KANG_STEPS_PER_DISPATCH = 128;
    const MAX_DP_OUT = 32768; // 131K kanguru & 128 adım/dispatch için genişletilmiş DP tamponu (~2.2 MB)

    function buildWgslSha256_33() {
        const K = [
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
        ];
        const H0 = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19];
        const rotr32 = (x, n) => ((x >>> n) | (x << (32 - n))) >>> 0;
        const s0_32 = (x) => (rotr32(x, 7) ^ rotr32(x, 18) ^ (x >>> 3)) >>> 0;
        const S0_32 = (x) => (rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22)) >>> 0;
        const S1_32 = (x) => (rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25)) >>> 0;
        const hex = (u) => '0x' + (u >>> 0).toString(16) + 'u';
        const s0_264Hex = hex(s0_32(264));

        const lines = [
            'fn sha256_33(prefixByte: u32, x: array<u32, 8>) -> array<u32, 8> {',
            '  var w0: u32 = (prefixByte << 24u) | (x[7] >> 8u);',
            '  var w1: u32 = ((x[7] & 0xFFu) << 24u) | (x[6] >> 8u);',
            '  var w2: u32 = ((x[6] & 0xFFu) << 24u) | (x[5] >> 8u);',
            '  var w3: u32 = ((x[5] & 0xFFu) << 24u) | (x[4] >> 8u);',
            '  var w4: u32 = ((x[4] & 0xFFu) << 24u) | (x[3] >> 8u);',
            '  var w5: u32 = ((x[3] & 0xFFu) << 24u) | (x[2] >> 8u);',
            '  var w6: u32 = ((x[2] & 0xFFu) << 24u) | (x[1] >> 8u);',
            '  var w7: u32 = ((x[1] & 0xFFu) << 24u) | (x[0] >> 8u);',
            '  var w8: u32 = ((x[0] & 0xFFu) << 24u) | 0x00800000u;',
            '  var w9: u32 = 0u; var w10: u32 = 0u; var w11: u32 = 0u; var w12: u32 = 0u; var w13: u32 = 0u; var w14: u32 = 0u; var w15: u32 = 264u;',
            `  var a: u32 = ${hex(H0[0])}; var b: u32 = ${hex(H0[1])}; var c: u32 = ${hex(H0[2])}; var d: u32 = ${hex(H0[3])};`,
            `  var e: u32 = ${hex(H0[4])}; var f: u32 = ${hex(H0[5])}; var g: u32 = ${hex(H0[6])}; var h: u32 = ${hex(H0[7])};`
        ];
        let v = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'];
        const s0Expr = (u) => `(rotr(${u}, 7u) ^ rotr(${u}, 18u) ^ (${u} >> 3u))`;
        const s1Expr = (u) => `(rotr(${u}, 17u) ^ rotr(${u}, 19u) ^ (${u} >> 10u))`;
        for (let i = 0; i < 64; i++) {
            const slot = i & 15;
            let wTerm = '';
            if (i <= 8) {
                wTerm = ` + w${i}`;
            } else if (i === 15) {
                wTerm = ' + 264u';
            } else if (i === 16) {
                lines.push(`  w0 = w0 + ${s0Expr('w1')};`);
                wTerm = ' + w0';
            } else if (i === 17) {
                lines.push(`  w1 = w1 + ${s0Expr('w2')} + 0x00a50000u;`);
                wTerm = ' + w1';
            } else if (i >= 18 && i <= 21) {
                const v15 = `w${(slot + 1) & 15}`;
                const v2 = `w${(slot + 14) & 15}`;
                lines.push(`  w${slot} = w${slot} + ${s0Expr(v15)} + ${s1Expr(v2)};`);
                wTerm = ` + w${slot}`;
            } else if (i === 22) {
                lines.push(`  w6 = w6 + ${s0Expr('w7')} + 264u + ${s1Expr('w4')};`);
                wTerm = ' + w6';
            } else if (i === 23) {
                lines.push(`  w7 = w7 + ${s0Expr('w8')} + w0 + ${s1Expr('w5')};`);
                wTerm = ' + w7';
            } else if (i === 24) {
                // w9 == 0 -> s0(w9) == 0
                lines.push(`  w8 = w8 + w1 + ${s1Expr('w6')};`);
                wTerm = ' + w8';
            } else if (i >= 25 && i <= 29) {
                // w[slot] == 0 and w[slot+1] == 0 -> s0(0) == 0
                const v7 = `w${(slot + 9) & 15}`;
                const v2 = `w${(slot + 14) & 15}`;
                lines.push(`  w${slot} = ${v7} + ${s1Expr(v2)};`);
                wTerm = ` + w${slot}`;
            } else if (i === 30) {
                // w14 == 0, w15 == 264u
                lines.push(`  w14 = ${s0_264Hex} + w7 + ${s1Expr('w12')};`);
                wTerm = ' + w14';
            } else if (i === 31) {
                lines.push(`  w15 = 264u + ${s0Expr('w0')} + w8 + ${s1Expr('w13')};`);
                wTerm = ' + w15';
            } else if (i >= 32) {
                const v15 = `w${(slot + 1) & 15}`;
                const v7 = `w${(slot + 9) & 15}`;
                const v2 = `w${(slot + 14) & 15}`;
                lines.push(`  { let u15 = ${v15}; let u2 = ${v2}; w${slot} = w${slot} + ${s0Expr('u15')} + ${v7} + ${s1Expr('u2')}; }`);
                wTerm = ` + w${slot}`;
            }
            const [A, B, C, D, E, F, G, H] = v;
            if (i === 0) {
                const ch0 = (H0[4] & H0[5]) ^ ((~H0[4]) & H0[6]);
                const maj0 = (H0[0] & H0[1]) ^ (H0[0] & H0[2]) ^ (H0[1] & H0[2]);
                const cT1 = (H0[7] + S1_32(H0[4]) + ch0 + K[0]) >>> 0;
                const cT2 = (S0_32(H0[0]) + maj0) >>> 0;
                lines.push(`  { let t1 = w0 + ${hex(cT1)}; ${D} = ${hex(H0[3])} + t1; ${H} = t1 + ${hex(cT2)}; }`);
            } else if (i === 1) {
                const hk1 = (H0[6] + K[1]) >>> 0;
                const chMask = (H0[4] ^ H0[5]) >>> 0;
                const majXor = (H0[0] ^ H0[1]) >>> 0;
                const majAnd = (H0[0] & H0[1]) >>> 0;
                lines.push(`  { let t1 = ${hex(hk1)} + (rotr(${E}, 6u) ^ rotr(${E}, 11u) ^ rotr(${E}, 25u)) + (${hex(H0[5])} ^ (${E} & ${hex(chMask)}))${wTerm}; let t2 = (rotr(${A}, 2u) ^ rotr(${A}, 13u) ^ rotr(${A}, 22u)) + ((${A} & ${hex(majXor)}) ^ ${hex(majAnd)}); ${D} = ${hex(H0[2])} + t1; ${H} = t1 + t2; }`);
            } else if (i === 2) {
                const hk2 = (H0[5] + K[2]) >>> 0;
                lines.push(`  { let t1 = ${hex(hk2)} + (rotr(${E}, 6u) ^ rotr(${E}, 11u) ^ rotr(${E}, 25u)) + (${G} ^ (${E} & (${F} ^ ${G})))${wTerm}; let t2 = (rotr(${A}, 2u) ^ rotr(${A}, 13u) ^ rotr(${A}, 22u)) + ((${A} & (${B} | ${C})) | (${B} & ${C})); ${D} = ${hex(H0[1])} + t1; ${H} = t1 + t2; }`);
            } else {
                const kHex = hex(K[i]);
                lines.push(`  { let t1 = ${H} + (rotr(${E}, 6u) ^ rotr(${E}, 11u) ^ rotr(${E}, 25u)) + (${G} ^ (${E} & (${F} ^ ${G}))) + ${kHex}${wTerm}; let t2 = (rotr(${A}, 2u) ^ rotr(${A}, 13u) ^ rotr(${A}, 22u)) + ((${A} & (${B} | ${C})) | (${B} & ${C})); ${D} = ${D} + t1; ${H} = t1 + t2; }`);
            }
            v = [H, A, B, C, D, E, F, G];
        }
        lines.push('  var out: array<u32, 8>;');
        lines.push('  out[0] = 0x6a09e667u + a; out[1] = 0xbb67ae85u + b; out[2] = 0x3c6ef372u + c; out[3] = 0xa54ff53au + d;');
        lines.push('  out[4] = 0x510e527fu + e; out[5] = 0x9b05688cu + f; out[6] = 0x1f83d9abu + g; out[7] = 0x5be0cd19u + h;');
        lines.push('  return out;');
        lines.push('}');
        return lines.join('\n');
    }

    function buildWgslSha256_65() {
        const K = [
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2
        ];
        const kList = K.map(u => '0x' + (u >>> 0).toString(16) + 'u').join(', ');
        return `var<private> SHA256_K65: array<u32, 64> = array<u32, 64>(${kList});

fn sha256_compress_blk(st: array<u32, 8>, wIn: array<u32, 16>) -> array<u32, 8> {
  var w: array<u32, 16> = wIn;
  var a: u32 = st[0]; var b: u32 = st[1]; var c: u32 = st[2]; var d: u32 = st[3];
  var e: u32 = st[4]; var f: u32 = st[5]; var g: u32 = st[6]; var h: u32 = st[7];
  for (var i: u32 = 0u; i < 64u; i = i + 1u) {
    let slot = i & 15u;
    var wi: u32 = w[slot];
    if (i >= 16u) {
      let u15 = w[(slot + 1u) & 15u];
      let u7 = w[(slot + 9u) & 15u];
      let u2 = w[(slot + 14u) & 15u];
      let s0 = rotr(u15, 7u) ^ rotr(u15, 18u) ^ (u15 >> 3u);
      let s1 = rotr(u2, 17u) ^ rotr(u2, 19u) ^ (u2 >> 10u);
      wi = wi + s0 + u7 + s1;
      w[slot] = wi;
    }
    let S1 = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
    let ch = (e & f) ^ ((~e) & g);
    let t1 = h + S1 + ch + SHA256_K65[i] + wi;
    let S0 = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
    let maj = (a & b) ^ (a & c) ^ (b & c);
    let t2 = S0 + maj;
    h = g; g = f; f = e; e = d + t1;
    d = c; c = b; b = a; a = t1 + t2;
  }
  var out: array<u32, 8>;
  out[0] = st[0] + a; out[1] = st[1] + b; out[2] = st[2] + c; out[3] = st[3] + d;
  out[4] = st[4] + e; out[5] = st[5] + f; out[6] = st[6] + g; out[7] = st[7] + h;
  return out;
}

fn sha256_65(x: array<u32, 8>, y: array<u32, 8>) -> array<u32, 8> {
  let h0 = array<u32, 8>(
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
  );
  var b1: array<u32, 16>;
  b1[0]  = 0x04000000u | (x[7] >> 8u);
  b1[1]  = ((x[7] & 0xFFu) << 24u) | (x[6] >> 8u);
  b1[2]  = ((x[6] & 0xFFu) << 24u) | (x[5] >> 8u);
  b1[3]  = ((x[5] & 0xFFu) << 24u) | (x[4] >> 8u);
  b1[4]  = ((x[4] & 0xFFu) << 24u) | (x[3] >> 8u);
  b1[5]  = ((x[3] & 0xFFu) << 24u) | (x[2] >> 8u);
  b1[6]  = ((x[2] & 0xFFu) << 24u) | (x[1] >> 8u);
  b1[7]  = ((x[1] & 0xFFu) << 24u) | (x[0] >> 8u);
  b1[8]  = ((x[0] & 0xFFu) << 24u) | (y[7] >> 8u);
  b1[9]  = ((y[7] & 0xFFu) << 24u) | (y[6] >> 8u);
  b1[10] = ((y[6] & 0xFFu) << 24u) | (y[5] >> 8u);
  b1[11] = ((y[5] & 0xFFu) << 24u) | (y[4] >> 8u);
  b1[12] = ((y[4] & 0xFFu) << 24u) | (y[3] >> 8u);
  b1[13] = ((y[3] & 0xFFu) << 24u) | (y[2] >> 8u);
  b1[14] = ((y[2] & 0xFFu) << 24u) | (y[1] >> 8u);
  b1[15] = ((y[1] & 0xFFu) << 24u) | (y[0] >> 8u);
  let mid = sha256_compress_blk(h0, b1);
  var b2: array<u32, 16>;
  b2[0] = ((y[0] & 0xFFu) << 24u) | 0x00800000u;
  for (var i: u32 = 1u; i < 15u; i = i + 1u) { b2[i] = 0u; }
  b2[15] = 520u;
  return sha256_compress_blk(mid, b2);
}`;
    }

    function buildWgslRipemd160(fastSingle = false) {
        const RL = [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8,3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12,1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2,4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13];
        const RR = [5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12,6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2,15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13,8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14,12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11];
        const SL = [11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8,7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12,11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5,11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12,9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6];
        const SR = [8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6,9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11,9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5,15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8,8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11];
        const KL = [0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E];
        const KR = [0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0x00000000];
        const rotl32 = (x, n) => ((x << n) | (x >>> (32 - n))) >>> 0;
        const hex = (u) => '0x' + (u >>> 0).toString(16) + 'u';
        const fExpr = (phase, B, C, D) => {
            if (phase === 0) return `(${B} ^ ${C} ^ ${D})`;
            if (phase === 1) return `(${D} ^ (${B} & (${C} ^ ${D})))`;
            if (phase === 2) return `((${B} | (~${C})) ^ ${D})`;
            if (phase === 3) return `(${C} ^ (${D} & (${B} ^ ${C})))`;
            return `(${B} ^ (${C} | (~${D})))`;
        };
        const xTerm = (idx, kVal) => {
            const xConst = (idx === 8) ? 0x00000080 : ((idx === 14) ? 256 : 0);
            const sumConst = (kVal + xConst) >>> 0;
            const xVar = (idx <= 7) ? ` + x${idx}` : '';
            const cStr = (sumConst !== 0) ? ` + ${hex(sumConst)}` : '';
            return `${xVar}${cStr}`;
        };
        const emitLeft = (j, L, omitRotC = false) => {
            const phase = j >> 4;
            const [A, B, C, D, E] = L;
            if (j === 0) {
                const c0 = (0x67452301 + (0xEFCDAB89 ^ 0x98BADCFE ^ 0x10325476)) >>> 0;
                const rotC = rotl32(0x98BADCFE, 10);
                return `  ${A} = rotl(${hex(c0)} + x0, 11u) + ${E}; ${C} = ${hex(rotC)};`;
            }
            const rotPart = omitRotC ? '' : ` ${C} = rotl(${C}, 10u);`;
            return `  ${A} = rotl(${A} + ${fExpr(phase, B, C, D)}${xTerm(RL[j], KL[phase])}, ${SL[j]}u) + ${E};${rotPart}`;
        };
        const emitRight = (j, R, omitRotC = false) => {
            const phase = j >> 4;
            const [A, B, C, D, E] = R;
            if (j === 0) {
                const c0 = (0x67452301 + (0xEFCDAB89 ^ (0x98BADCFE | (~0x10325476))) + KR[0]) >>> 0;
                const rotC = rotl32(0x98BADCFE, 10);
                return `  ${A} = rotl(${hex(c0)} + x5, 8u) + ${E}; ${C} = ${hex(rotC)};`;
            }
            const rotPart = omitRotC ? '' : ` ${C} = rotl(${C}, 10u);`;
            return `  ${A} = rotl(${A} + ${fExpr(4 - phase, B, C, D)}${xTerm(RR[j], KR[phase])}, ${SR[j]}u) + ${E};${rotPart}`;
        };
        const sig = fastSingle
            ? 'fn ripemd160_fast(sha: array<u32, 8>, tid: u32, stepVal: u32) {'
            : 'fn ripemd160_check(sha: array<u32, 8>, tid: u32, stepVal: u32, subKind: u32) {';
        const lines = [
            sig,
            '  let x0 = bswap32(sha[0]); let x1 = bswap32(sha[1]); let x2 = bswap32(sha[2]); let x3 = bswap32(sha[3]);',
            '  let x4 = bswap32(sha[4]); let x5 = bswap32(sha[5]); let x6 = bswap32(sha[6]); let x7 = bswap32(sha[7]);',
            '  var al: u32 = 0x67452301u; var bl: u32 = 0xEFCDAB89u; var cl: u32 = 0x98BADCFEu; var dl: u32 = 0x10325476u; var el: u32 = 0xC3D2E1F0u;',
            '  var ar: u32 = al; var br: u32 = bl; var cr: u32 = cl; var dr: u32 = dl; var er: u32 = el;'
        ];
        let L = ['al', 'bl', 'cl', 'dl', 'el'];
        let R = ['ar', 'br', 'cr', 'dr', 'er'];
        for (let j = 0; j < 75; j++) {
            lines.push(emitLeft(j, L));
            L = [L[4], L[0], L[1], L[2], L[3]];
            lines.push(emitRight(j, R));
            R = [R[4], R[0], R[1], R[2], R[3]];
        }
        // j=75 Left (normal), j=75 Right & j=76 Left (defer C = rotl(C, 10u) until after out2 early-abort check)
        lines.push(emitLeft(75, L));
        L = [L[4], L[0], L[1], L[2], L[3]];
        lines.push(emitRight(75, R, true));
        R = [R[4], R[0], R[1], R[2], R[3]];
        lines.push(emitLeft(76, L, true));
        L = [L[4], L[0], L[1], L[2], L[3]];
        if (fastSingle) {
            lines.push(`  if ((rotl(${L[1]}, 10u) + rotl(${R[1]}, 10u)) != params.target2Adj) { return; }`);
        } else {
            // Single-target Early-Abort at half-round 153 (out2): skips 7 rounds + deferred rotl + 4 output adds + 5 bswap32
            lines.push(`  if (params.bloomMask == 0u && ((rotl(${L[1]}, 10u) + rotl(${R[1]}, 10u)) != params.target2Adj)) { return; }`);
        }
        // Complete deferred C = rotl(C, 10u) from L76 (L[3]) and R75 (R[3]) on potential hit path
        lines.push(`  ${L[3]} = rotl(${L[3]}, 10u); ${R[3]} = rotl(${R[3]}, 10u);`);
        for (let j = 76; j <= 79; j++) {
            if (j >= 77) {
                lines.push(emitLeft(j, L));
                L = [L[4], L[0], L[1], L[2], L[3]];
            }
            lines.push(emitRight(j, R));
            R = [R[4], R[0], R[1], R[2], R[3]];
        }
        if (fastSingle) {
            lines.push(`  let out0 = bswap32(0xEFCDAB89u + ${L[2]} + ${R[3]});`);
            lines.push(`  let out1 = bswap32(0x98BADCFEu + ${L[3]} + ${R[4]});`);
            lines.push(`  let out2 = bswap32(0x10325476u + ${L[4]} + ${R[0]});`);
            lines.push(`  let out3 = bswap32(0xC3D2E1F0u + ${L[0]} + ${R[1]});`);
            lines.push(`  let out4 = bswap32(0x67452301u + ${L[1]} + ${R[2]});`);
            lines.push('  if (out0 == params.target0 && out1 == params.target1 && out2 == params.target2 && out3 == params.target3 && out4 == params.target4) {');
            lines.push('    if (atomicExchange(&outHit[0], 1u) == 0u) {');
            lines.push('      atomicStore(&outHit[1], tid);');
            lines.push('      atomicStore(&outHit[2], stepVal);');
            lines.push('      atomicStore(&outHit[3], params.dispatchIdx);');
            lines.push('    }');
            lines.push('  }');
        } else {
            lines.push('  var out: array<u32, 5>;');
            lines.push(`  out[0] = bswap32(0xEFCDAB89u + ${L[2]} + ${R[3]});`);
            lines.push(`  out[1] = bswap32(0x98BADCFEu + ${L[3]} + ${R[4]});`);
            lines.push(`  out[2] = bswap32(0x10325476u + ${L[4]} + ${R[0]});`);
            lines.push(`  out[3] = bswap32(0xC3D2E1F0u + ${L[0]} + ${R[1]});`);
            lines.push(`  out[4] = bswap32(0x67452301u + ${L[1]} + ${R[2]});`);
            lines.push('  check_h160(out, tid, stepVal, subKind);');
        }
        lines.push('}');
        return lines.join('\n');
    }

    function buildWgslFieldOps(includeMul32_64 = false) {
        const lines = [];
        lines.push(`fn fe_gte_p(a: ptr<function, array<u32, 8>>) -> bool {
  let hiAll = ((*a)[7] & (*a)[6] & (*a)[5] & (*a)[4] & (*a)[3] & (*a)[2]) == 0xFFFFFFFFu;
  let a1 = (*a)[1];
  return hiAll && (a1 == 0xFFFFFFFFu || (a1 == 0xFFFFFFFEu && (*a)[0] >= 0xFFFFFC2Fu));
}`);

        // Unrolled a - P = (a + 2^32 + 977) mod 2^256 (no getP branch!)
        lines.push(`fn fe_sub_p(a: ptr<function, array<u32, 8>>) {
  let s0 = (*a)[0] + 977u;
  var c: u32 = select(0u, 1u, s0 < 977u);
  (*a)[0] = s0;
  let s1a = (*a)[1] + 1u;
  let c1a = select(0u, 1u, s1a < 1u);
  let s1b = s1a + c;
  c = c1a + select(0u, 1u, s1b < c);
  (*a)[1] = s1b;
  let s2 = (*a)[2] + c; c = select(0u, 1u, s2 < c); (*a)[2] = s2;
  let s3 = (*a)[3] + c; c = select(0u, 1u, s3 < c); (*a)[3] = s3;
  let s4 = (*a)[4] + c; c = select(0u, 1u, s4 < c); (*a)[4] = s4;
  let s5 = (*a)[5] + c; c = select(0u, 1u, s5 < c); (*a)[5] = s5;
  let s6 = (*a)[6] + c; c = select(0u, 1u, s6 < c); (*a)[6] = s6;
  (*a)[7] = (*a)[7] + c;
}`);

        // Compact fe_sub: looped subtract + unrolled - (2^32 + 977) borrow fix
        lines.push(`fn fe_sub(a_in: array<u32, 8>, b_in: array<u32, 8>) -> array<u32, 8> {
  var a = a_in; var b = b_in;
  var r: array<u32, 8>;
  var borrow: u32 = 0u;
  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let s1 = a[i] - b[i];
    let b1 = select(0u, 1u, a[i] < b[i]);
    let s2 = s1 - borrow;
    let b2 = select(0u, 1u, s1 < borrow);
    r[i] = s2;
    borrow = b1 + b2;
  }
  if (borrow != 0u) {
    let d0 = r[0] - 977u; var pb: u32 = select(0u, 1u, r[0] < 977u); r[0] = d0;
    let d1a = r[1] - 1u; let pb1 = select(0u, 1u, r[1] < 1u); let d1b = d1a - pb; pb = pb1 + select(0u, 1u, d1a < pb); r[1] = d1b;
    let d2 = r[2] - pb; pb = select(0u, 1u, r[2] < pb); r[2] = d2;
    let d3 = r[3] - pb; pb = select(0u, 1u, r[3] < pb); r[3] = d3;
    let d4 = r[4] - pb; pb = select(0u, 1u, r[4] < pb); r[4] = d4;
    let d5 = r[5] - pb; pb = select(0u, 1u, r[5] < pb); r[5] = d5;
    let d6 = r[6] - pb; pb = select(0u, 1u, r[6] < pb); r[6] = d6;
    r[7] = r[7] - pb;
  }
  return r;
}`);

        // Compact fe_add: looped add + fast fe_sub_p
        lines.push(`fn fe_add(a_in: array<u32, 8>, b_in: array<u32, 8>) -> array<u32, 8> {
  var a = a_in; var b = b_in;
  var r: array<u32, 8>;
  var carry: u32 = 0u;
  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let s1 = a[i] + b[i];
    let c1 = select(0u, 1u, s1 < a[i]);
    let s2 = s1 + carry;
    let c2 = select(0u, 1u, s2 < s1);
    r[i] = s2;
    carry = c1 + c2;
  }
  if (carry != 0u || fe_gte_p(&r)) {
    fe_sub_p(&r);
  }
  return r;
}`);

        lines.push(`fn mul32_977(a: u32) -> vec2<u32> {
  let lo = (a & 0xFFFFu) * 977u;
  let hi = (a >> 16u) * 977u + (lo >> 16u);
  return vec2<u32>((lo & 0xFFFFu) | (hi << 16u), hi >> 16u);
}`);

        if (includeMul32_64) {
            lines.push(`fn mul32_64(a: u32, b: u32) -> vec2<u32> {
  let a0 = a & 0xFFFFu; let a1 = a >> 16u; let b0 = b & 0xFFFFu; let b1 = b >> 16u;
  let p00 = a0 * b0; let p01 = a0 * b1; let p10 = a1 * b0; let p11 = a1 * b1;
  let mid1 = p01 + (p00 >> 16u); let mid2 = mid1 + p10;
  let c_mid = select(0u, 1u, mid2 < mid1);
  return vec2<u32>((p00 & 0xFFFFu) | (mid2 << 16u), p11 + (mid2 >> 16u) + (c_mid << 16u));
}`);
        }

        // Compact looped 512 -> 256 reduction
        lines.push(`fn fe_reduce_512(t_in: array<u32, 16>) -> array<u32, 8> {
  var t = t_in;
  var r: array<u32, 8>;
  for (var i: u32 = 0u; i < 8u; i = i + 1u) { r[i] = t[i]; }
  var c977: u32 = 0u;
  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let p = mul32_977(t[8u + i]);
    let s1 = r[i] + p.x;
    let c1 = select(0u, 1u, s1 < r[i]);
    let s2 = s1 + c977;
    let c2 = select(0u, 1u, s2 < s1);
    r[i] = s2;
    c977 = p.y + c1 + c2;
  }
  var csh: u32 = 0u;
  for (var i: u32 = 1u; i < 8u; i = i + 1u) {
    let v = t[7u + i];
    let s1 = r[i] + v;
    let c1 = select(0u, 1u, s1 < r[i]);
    let s2 = s1 + csh;
    let c2 = select(0u, 1u, s2 < s1);
    r[i] = s2;
    csh = c1 + c2;
  }
  let top = c977 + csh;
  let ft = mul32_977(top);
  let f15 = mul32_977(t[15]);
  let s0 = r[0] + ft.x; var cy0 = select(0u, 1u, s0 < r[0]);
  let s0b = s0 + f15.x; cy0 = cy0 + select(0u, 1u, s0b < s0); r[0] = s0b;
  let add1 = ft.y + cy0; var cy1 = select(0u, 1u, add1 < ft.y);
  let add1b = add1 + top; cy1 = cy1 + select(0u, 1u, add1b < add1);
  let add1c = add1b + f15.y; cy1 = cy1 + select(0u, 1u, add1c < add1b);
  let add1d = add1c + t[15]; cy1 = cy1 + select(0u, 1u, add1d < add1c);
  let s1 = r[1] + add1d; cy1 = cy1 + select(0u, 1u, s1 < r[1]); r[1] = s1;
  var cy2 = cy1;
  for (var i: u32 = 2u; i < 8u; i = i + 1u) {
    let sn = r[i] + cy2;
    cy2 = select(0u, 1u, sn < r[i]);
    r[i] = sn;
  }
  if (cy2 != 0u) {
    let f2 = mul32_977(cy2);
    let sn0 = r[0] + f2.x; let c2b = select(0u, 1u, sn0 < r[0]); r[0] = sn0;
    let a1 = r[1] + f2.y; var c1w = select(0u, 1u, a1 < r[1]);
    let b1 = a1 + cy2; c1w = c1w + select(0u, 1u, b1 < a1);
    let d1 = b1 + c2b; c1w = c1w + select(0u, 1u, d1 < b1); r[1] = d1;
    for (var i: u32 = 2u; i < 8u; i = i + 1u) {
      let sn = r[i] + c1w;
      c1w = select(0u, 1u, sn < r[i]);
      r[i] = sn;
    }
  }
  if (fe_gte_p(&r)) { fe_sub_p(&r); }
  return r;
}`);

        // Compact hoisted-16-bit fe_mul (0 VGPR register spill, maksimum GPU SM doluluğu!)
        lines.push(`fn fe_mul(a_in: array<u32, 8>, b_in: array<u32, 8>) -> array<u32, 8> {
  var a = a_in; var b = b_in;
  var b0: array<u32, 8>; var b1: array<u32, 8>;
  for (var j: u32 = 0u; j < 8u; j = j + 1u) {
    let bj = b[j];
    b0[j] = bj & 0xFFFFu;
    b1[j] = bj >> 16u;
  }
  var t: array<u32, 16>;
  for (var k: u32 = 0u; k < 16u; k = k + 1u) { t[k] = 0u; }
  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    var carry: u32 = 0u;
    let ai = a[i];
    let a0 = ai & 0xFFFFu;
    let a1 = ai >> 16u;
    for (var j: u32 = 0u; j < 8u; j = j + 1u) {
      let b0j = b0[j]; let b1j = b1[j];
      let p00 = a0 * b0j; let p01 = a0 * b1j; let p10 = a1 * b0j; let p11 = a1 * b1j;
      let mid1 = p01 + (p00 >> 16u); let mid2 = mid1 + p10;
      let c_mid = select(0u, 1u, mid2 < mid1);
      let px = (p00 & 0xFFFFu) | (mid2 << 16u);
      let py = p11 + (mid2 >> 16u) + (c_mid << 16u);
      let s1 = t[i + j] + px;
      let c1 = select(0u, 1u, s1 < t[i + j]);
      let s2 = s1 + carry;
      let c2 = select(0u, 1u, s2 < s1);
      t[i + j] = s2;
      carry = py + c1 + c2;
    }
    t[i + 8u] = t[i + 8u] + carry;
  }
  return fe_reduce_512(t);
}`);

        // Compact hoisted-16-bit symmetric fe_sqr (36x32 muls instead of 64; 3 muls on diagonal)
        lines.push(`fn fe_sqr(a_in: array<u32, 8>) -> array<u32, 8> {
  var a = a_in;
  var a0: array<u32, 8>; var a1: array<u32, 8>;
  for (var k: u32 = 0u; k < 8u; k = k + 1u) {
    let ak = a[k];
    a0[k] = ak & 0xFFFFu;
    a1[k] = ak >> 16u;
  }
  var t: array<u32, 16>;
  for (var k: u32 = 0u; k < 16u; k = k + 1u) { t[k] = 0u; }
  for (var i: u32 = 0u; i < 7u; i = i + 1u) {
    var carry: u32 = 0u;
    let a0i = a0[i]; let a1i = a1[i];
    for (var j: u32 = i + 1u; j < 8u; j = j + 1u) {
      let a0j = a0[j]; let a1j = a1[j];
      let p00 = a0i * a0j; let p01 = a0i * a1j; let p10 = a1i * a0j; let p11 = a1i * a1j;
      let mid1 = p01 + (p00 >> 16u); let mid2 = mid1 + p10;
      let c_mid = select(0u, 1u, mid2 < mid1);
      let px = (p00 & 0xFFFFu) | (mid2 << 16u);
      let py = p11 + (mid2 >> 16u) + (c_mid << 16u);
      let s1 = t[i + j] + px;
      let c1 = select(0u, 1u, s1 < t[i + j]);
      let s2 = s1 + carry;
      let c2 = select(0u, 1u, s2 < s1);
      t[i + j] = s2;
      carry = py + c1 + c2;
    }
    var hc: u32 = carry;
    for (var k: u32 = i + 8u; k < 16u; k = k + 1u) {
      let sk = t[k] + hc;
      hc = select(0u, 1u, sk < t[k]);
      t[k] = sk;
    }
  }
  var dbl_c: u32 = 0u;
  for (var k: u32 = 1u; k < 16u; k = k + 1u) {
    let tk = t[k];
    t[k] = (tk << 1u) | dbl_c;
    dbl_c = tk >> 31u;
  }
  var sq_c: u32 = 0u;
  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let a0i = a0[i]; let a1i = a1[i];
    let p00 = a0i * a0i; let p01 = a0i * a1i; let p11 = a1i * a1i;
    let mid1 = p01 + (p00 >> 16u); let mid2 = mid1 + p01;
    let c_mid = select(0u, 1u, mid2 < mid1);
    let px = (p00 & 0xFFFFu) | (mid2 << 16u);
    let py = p11 + (mid2 >> 16u) + (c_mid << 16u);
    let k0 = 2u * i;
    let s0 = t[k0] + px;
    let c0 = select(0u, 1u, s0 < t[k0]);
    let s0b = s0 + sq_c;
    let c0b = select(0u, 1u, s0b < s0);
    t[k0] = s0b;
    let s1 = t[k0 + 1u] + py;
    let c1 = select(0u, 1u, s1 < t[k0 + 1u]);
    let s1b = s1 + c0 + c0b;
    let c1b = select(0u, 1u, s1b < s1);
    t[k0 + 1u] = s1b;
    sq_c = c1 + c1b;
  }
  return fe_reduce_512(t);
}`);

        lines.push(`fn fe_inv(x: array<u32, 8>) -> array<u32, 8> {
  var x2 = fe_mul(fe_sqr(x), x);
  var x3 = fe_mul(fe_sqr(x2), x);
  var x6 = x3;
  for (var i: u32 = 0u; i < 3u; i = i + 1u) { x6 = fe_sqr(x6); }
  x6 = fe_mul(x6, x3);
  var x9 = x6;
  for (var i: u32 = 0u; i < 3u; i = i + 1u) { x9 = fe_sqr(x9); }
  x9 = fe_mul(x9, x3);
  var x11 = x9;
  for (var i: u32 = 0u; i < 2u; i = i + 1u) { x11 = fe_sqr(x11); }
  x11 = fe_mul(x11, x2);
  var x22 = x11;
  for (var i: u32 = 0u; i < 11u; i = i + 1u) { x22 = fe_sqr(x22); }
  x22 = fe_mul(x22, x11);
  var x44 = x22;
  for (var i: u32 = 0u; i < 22u; i = i + 1u) { x44 = fe_sqr(x44); }
  x44 = fe_mul(x44, x22);
  var x88 = x44;
  for (var i: u32 = 0u; i < 44u; i = i + 1u) { x88 = fe_sqr(x88); }
  x88 = fe_mul(x88, x44);
  var x176 = x88;
  for (var i: u32 = 0u; i < 88u; i = i + 1u) { x176 = fe_sqr(x176); }
  x176 = fe_mul(x176, x88);
  var x220 = x176;
  for (var i: u32 = 0u; i < 44u; i = i + 1u) { x220 = fe_sqr(x220); }
  x220 = fe_mul(x220, x44);
  var x223 = x220;
  for (var i: u32 = 0u; i < 3u; i = i + 1u) { x223 = fe_sqr(x223); }
  x223 = fe_mul(x223, x3);

  var t = x223;
  for (var i: u32 = 0u; i < 23u; i = i + 1u) { t = fe_sqr(t); }
  t = fe_mul(t, x22);
  for (var i: u32 = 0u; i < 5u; i = i + 1u) { t = fe_sqr(t); }
  t = fe_mul(t, x);
  for (var i: u32 = 0u; i < 3u; i = i + 1u) { t = fe_sqr(t); }
  t = fe_mul(t, x2);
  for (var i: u32 = 0u; i < 2u; i = i + 1u) { t = fe_sqr(t); }
  t = fe_mul(t, x);
  return t;
}

fn fe_one() -> array<u32, 8> {
  var r: array<u32, 8>;
  r[0] = 1u; r[1] = 0u; r[2] = 0u; r[3] = 0u;
  r[4] = 0u; r[5] = 0u; r[6] = 0u; r[7] = 0u;
  return r;
}`);
        return lines.join('\n');
    }

    function buildWgslWorkgroupBatchInv8(prodVarName) {
        return `  wgOrig[lid] = ${prodVarName};
  wgProd[lid] = ${prodVarName};
  workgroupBarrier();

  if ((lid & 7u) == 0u) {
    let base = lid;
    var acc = wgProd[base];
    for (var k: u32 = 1u; k < 8u; k = k + 1u) {
      acc = fe_mul(acc, wgOrig[base + k]);
      wgProd[base + k] = acc;
    }
    wgChunk[lid >> 3u] = acc;
  }
  workgroupBarrier();

  if (lid == 0u) {
    var cp: array<array<u32, 8>, 8>;
    cp[0] = wgChunk[0];
    for (var c: u32 = 1u; c < 8u; c = c + 1u) {
      cp[c] = fe_mul(cp[c - 1u], wgChunk[c]);
    }
    var inv = fe_inv(cp[7]);
    for (var cc: i32 = 7; cc >= 1; cc = cc - 1) {
      let c = u32(cc);
      let origC = wgChunk[c];
      wgChunk[c] = fe_mul(inv, cp[c - 1u]);
      inv = fe_mul(inv, origC);
    }
    wgChunk[0] = inv;
  }
  workgroupBarrier();

  if ((lid & 7u) == 0u) {
    let base = lid;
    var inv = wgChunk[lid >> 3u];
    for (var kk: i32 = 7; kk >= 1; kk = kk - 1) {
      let k = u32(kk);
      let origK = wgOrig[base + k];
      wgProd[base + k] = fe_mul(inv, wgProd[base + k - 1u]);
      inv = fe_mul(inv, origK);
    }
    wgProd[base] = inv;
  }
  workgroupBarrier();`;
    }

    const WGSL_COMMON_PARAMS_AND_BINDINGS = `
struct Params {
  target0: u32,
  target1: u32,
  target2: u32,
  target3: u32,
  target4: u32,
  stepsPerThread: u32,
  numThreads: u32,
  dispatchIdx: u32,
  bloomMask: u32,
  useGlvSym: u32,
  target0Adj: u32,
  target2Adj: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read_write> ptX: array<u32>;
@group(0) @binding(2) var<storage, read_write> ptY: array<u32>;
@group(0) @binding(3) var<storage, read> jumpX: array<u32>;
@group(0) @binding(4) var<storage, read> jumpY: array<u32>;
@group(0) @binding(5) var<storage, read_write> outHit: array<atomic<u32>>;
`;

    const WGSL_KERNEL = WGSL_COMMON_PARAMS_AND_BINDINGS + `@group(0) @binding(6) var<storage, read> bloom: array<u32>;

` + buildWgslFieldOps(false) + `

fn rotr(x: u32, n: u32) -> u32 { return (x >> n) | (x << (32u - n)); }
fn rotl(x: u32, n: u32) -> u32 { return (x << n) | (x >> (32u - n)); }
fn bswap32(v: u32) -> u32 {
  return ((v & 0xFFu) << 24u) | ((v & 0xFF00u) << 8u) | ((v >> 8u) & 0xFF00u) | (v >> 24u);
}

` + buildWgslSha256_33() + '\n\n' + buildWgslRipemd160(false) + `

fn getBeta() -> array<u32, 8> {
  var b: array<u32, 8>;
  b[0] = 0x719501EEu; b[1] = 0xC1396C28u; b[2] = 0x12F58995u; b[3] = 0x9CF04975u;
  b[4] = 0xAC3434E9u; b[5] = 0x6E64479Eu; b[6] = 0x657C0710u; b[7] = 0x7AE96A2Bu;
  return b;
}

fn getBeta2() -> array<u32, 8> {
  var b: array<u32, 8>;
  b[0] = 0x8E6AFA40u; b[1] = 0x3EC693D6u; b[2] = 0xED0A766Au; b[3] = 0x630FB68Au;
  b[4] = 0x53CBCB16u; b[5] = 0x919BB861u; b[6] = 0x9A83F8EFu; b[7] = 0x851695D4u;
  return b;
}

fn check_h160(h160: array<u32, 5>, tid: u32, stepVal: u32, subKind: u32) {
  if (h160[0] == params.target0 && h160[1] == params.target1 && h160[2] == params.target2 && h160[3] == params.target3 && h160[4] == params.target4) {
    if (atomicExchange(&outHit[0], 1u) == 0u) {
      atomicStore(&outHit[1], tid);
      atomicStore(&outHit[2], (subKind << 16u) | stepVal);
      atomicStore(&outHit[3], params.dispatchIdx);
    }
    return;
  }
  if (params.bloomMask != 0u) {
    let b0 = (h160[0] ^ (h160[3] * 0x9E3779B1u)) & params.bloomMask;
    if ((bloom[b0 >> 5u] & (1u << (b0 & 31u))) != 0u) {
      let b1 = (h160[1] ^ (h160[4] * 0x85EBCA77u)) & params.bloomMask;
      if ((bloom[b1 >> 5u] & (1u << (b1 & 31u))) != 0u) {
        let b2 = ((h160[2] ^ h160[0]) * 0xC2B2AE3Du) & params.bloomMask;
        if ((bloom[b2 >> 5u] & (1u << (b2 & 31u))) != 0u) {
          let b3 = ((h160[3] ^ h160[1] ^ h160[4]) * 0x27D4EB2Fu) & params.bloomMask;
          if ((bloom[b3 >> 5u] & (1u << (b3 & 31u))) != 0u) {
            let bSlot = atomicAdd(&outHit[4], 1u);
            if (bSlot < ${MAX_BLOOM_HITS}u) {
              let ob = 5u + bSlot * 3u;
              atomicStore(&outHit[ob], tid);
              atomicStore(&outHit[ob + 1u], (subKind << 16u) | stepVal);
              atomicStore(&outHit[ob + 2u], params.dispatchIdx);
            }
          }
        }
      }
    }
  }
}

fn check_point(pfx: u32, px: array<u32, 8>, tid: u32, stepVal: u32) {
  ripemd160_check(sha256_33(pfx, px), tid, stepVal, 0u);
  if (params.useGlvSym != 0u) {
    ripemd160_check(sha256_33(pfx ^ 1u, px), tid, stepVal, 1u);
    let bx = fe_mul(px, getBeta());
    ripemd160_check(sha256_33(pfx, bx), tid, stepVal, 2u);
    ripemd160_check(sha256_33(pfx ^ 1u, bx), tid, stepVal, 3u);
    let b2x = fe_mul(px, getBeta2());
    ripemd160_check(sha256_33(pfx, b2x), tid, stepVal, 4u);
    ripemd160_check(sha256_33(pfx ^ 1u, b2x), tid, stepVal, 5u);
  }
}

var<workgroup> wgJumpX: array<array<u32, 8>, 33>;
var<workgroup> wgJumpY: array<array<u32, 8>, 33>;
var<workgroup> wgProd: array<array<u32, 8>, 64>;
var<workgroup> wgOrig: array<array<u32, 8>, 64>;
var<workgroup> wgChunk: array<array<u32, 8>, 8>; // Toplam 6.464 byte paylaşımlı SRAM: 64 thread (4.160 anahtar) için TEK fe_inv!

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lidVec: vec3<u32>) {
  let tid = gid.x;
  let lid = lidVec.x;
  let nThreads = params.numThreads;
  let isActive = tid < nThreads;
  let H = params.stepsPerThread; // HALF_STEPS = 32

  // 1. AŞAMA: 33 atlama noktasını (1G..32G + dispAdv) bir kez paylaşımlı SRAM'e yükle
  if (lid < 33u) {
    let jb = lid * 8u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
      wgJumpX[lid][i] = jumpX[jb + i];
      wgJumpY[lid][i] = jumpY[jb + i];
    }
  }
  workgroupBarrier();

  var cx: array<u32, 8>;
  var cy: array<u32, 8>;
  var cArr: array<array<u32, 8>, 8>;
  var dxH: array<u32, 8>;
  var dxHZero: bool = false;
  var totalProd = fe_one();

  if (isActive) {
    // SoA (Structure-of-Arrays) düzeni: komşu thread'ler ardışık bellek adreslerini okur (%100 coalesced)
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
      let idxSoA = i * nThreads + tid;
      cx[i] = ptX[idxSoA];
      cy[i] = ptY[idxSoA];
    }

    // Merkez nokta P = (anchorBase + tid*65 + 32)*G -> stepVal = H (32)
    check_point(select(2u, 3u, (cy[0] & 1u) == 1u), cx, tid, H);

    // 2-Seviyeli Checkpoint ileri Montgomery çarpımı (8 blok x 4 adım)
    var runProd = fe_one();
    for (var b: u32 = 0u; b < 8u; b = b + 1u) {
      let s0 = b * 4u;
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        var dx = fe_sub(wgJumpX[s0 + k], cx);
        let dxZero = (dx[0] | dx[1] | dx[2] | dx[3] | dx[4] | dx[5] | dx[6] | dx[7]) == 0u;
        if (dxZero) { dx[0] = 1u; }
        if (b == 0u && k == 0u) {
          runProd = dx;
        } else {
          runProd = fe_mul(runProd, dx);
        }
      }
      cArr[b] = runProd;
    }

    dxH = fe_sub(wgJumpX[32], cx);
    dxHZero = (dxH[0] | dxH[1] | dxH[2] | dxH[3] | dxH[4] | dxH[5] | dxH[6] | dxH[7]) == 0u;
    totalProd = cArr[7];
    if (!dxHZero) {
      totalProd = fe_mul(totalProd, dxH);
    }
  }

  // 2. AŞAMA: 64-Thread İşbirlikçi Batch Inversion (8 parça x 8 thread -> 4.160 anahtar için TEK fe_inv!)
` + buildWgslWorkgroupBatchInv8('totalProd') + `

  if (!isActive) { return; }

  var invAll = wgProd[lid];
  var nextX: array<u32, 8>;
  var nextY: array<u32, 8>;
  let jxH = wgJumpX[32];
  let jyH = wgJumpY[32];

  if (dxHZero) {
    let sameY = (cy[0] == jyH[0] && cy[1] == jyH[1] && cy[2] == jyH[2] && cy[3] == jyH[3] && cy[4] == jyH[4] && cy[5] == jyH[5] && cy[6] == jyH[6] && cy[7] == jyH[7]);
    if (sameY) {
      let twoY = fe_add(cy, cy);
      let x2 = fe_sqr(cx);
      let twoX2 = fe_add(x2, x2);
      let threeX2 = fe_add(twoX2, x2);
      let lamD = fe_mul(threeX2, fe_inv(twoY));
      nextX = fe_sub(fe_sub(fe_sqr(lamD), cx), cx);
      nextY = fe_sub(fe_mul(lamD, fe_sub(cx, nextX)), cy);
    } else {
      nextX = cx; nextY = cy;
    }
  } else {
    let invDxH = fe_mul(invAll, cArr[7]);
    invAll = fe_mul(invAll, dxH);
    let dyH = fe_sub(jyH, cy);
    let lamH = fe_mul(dyH, invDxH);
    nextX = fe_sub(fe_sub(fe_sqr(lamH), cx), jxH);
    nextY = fe_sub(fe_mul(lamH, fe_sub(cx, nextX)), cy);
  }

  // Erken ptX/ptY yazımı: geriye dönük hash döngüsü öncesi 16 VGPR serbest bırakır
  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let idxSoA = i * nThreads + tid;
    ptX[idxSoA] = nextX[i];
    ptY[idxSoA] = nextY[i];
  }

  // 3. AŞAMA: Kompakt 2-Seviyeli Checkpointed geriye doğru çözme (b = 7..0, k = 3..0) — simetrik P ± (s+1)G
  for (var bIdx: i32 = 7; bIdx >= 0; bIdx = bIdx - 1) {
    let b = u32(bIdx);
    let s0 = b * 4u;
    var dArr: array<array<u32, 8>, 4>;
    var mArr: array<array<u32, 8>, 4>;
    var zArr: array<bool, 4>;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
      var dk = fe_sub(wgJumpX[s0 + k], cx);
      let zk = (dk[0] | dk[1] | dk[2] | dk[3] | dk[4] | dk[5] | dk[6] | dk[7]) == 0u;
      zArr[k] = zk;
      if (zk) { dk[0] = 1u; }
      dArr[k] = dk;
      if (k == 0u) { mArr[0] = dk; } else { mArr[k] = fe_mul(mArr[k - 1u], dk); }
    }
    var blockInv: array<u32, 8>;
    if (b == 0u) {
      blockInv = invAll;
    } else {
      blockInv = fe_mul(invAll, cArr[b - 1u]);
      invAll = fe_mul(invAll, mArr[3]);
    }
    for (var kIdx: i32 = 3; kIdx >= 0; kIdx = kIdx - 1) {
      let k = u32(kIdx);
      let s = s0 + k;
      var invDx: array<u32, 8>;
      if (k == 0u) {
        invDx = blockInv;
      } else {
        invDx = fe_mul(blockInv, mArr[k - 1u]);
        blockInv = fe_mul(blockInv, dArr[k]);
      }
      if (zArr[k]) { continue; }
      let jx = wgJumpX[s];
      let jy = wgJumpY[s];
      let cxPlusJx = fe_add(cx, jx);

      let dyP = fe_sub(jy, cy);
      let lamP = fe_mul(dyP, invDx);
      let nxP = fe_sub(fe_sqr(lamP), cxPlusJx);
      let nyP = fe_sub(fe_mul(lamP, fe_sub(cx, nxP)), cy);
      check_point(select(2u, 3u, (nyP[0] & 1u) == 1u), nxP, tid, H + s + 1u);

      let dyM = fe_add(jy, cy);
      let lamM = fe_mul(dyM, invDx);
      let nxM = fe_sub(fe_sqr(lamM), cxPlusJx);
      let negNyM = fe_add(fe_mul(lamM, fe_sub(cx, nxM)), cy);
      check_point(select(3u, 2u, (negNyM[0] & 1u) == 1u), nxM, tid, H - 1u - s);
    }
  }
}
`;

    // Sıkıştırılmamış (65-bayt 0x04||X||Y) Hedefler İçin İzole Lazy Çekirdek (v167):
    // Ana WGSL_KERNEL'dan tamamen ayrı tutulduğundan sıkıştırılmış taramada 0 derleme / 0 VGPR ek yükü oluşturur.
    const WGSL_KERNEL_UNCOMPRESSED = WGSL_COMMON_PARAMS_AND_BINDINGS + `@group(0) @binding(6) var<storage, read> bloom: array<u32>;

` + buildWgslFieldOps(false) + `

fn rotr(x: u32, n: u32) -> u32 { return (x >> n) | (x << (32u - n)); }
fn rotl(x: u32, n: u32) -> u32 { return (x << n) | (x >> (32u - n)); }
fn bswap32(v: u32) -> u32 {
  return ((v & 0xFFu) << 24u) | ((v & 0xFF00u) << 8u) | ((v >> 8u) & 0xFF00u) | (v >> 24u);
}

` + buildWgslSha256_65() + '\n\n' + buildWgslRipemd160(false) + `

fn check_h160(h160: array<u32, 5>, tid: u32, stepVal: u32, subKind: u32) {
  if (h160[0] == params.target0 && h160[1] == params.target1 && h160[2] == params.target2 && h160[3] == params.target3 && h160[4] == params.target4) {
    if (atomicExchange(&outHit[0], 1u) == 0u) {
      atomicStore(&outHit[1], tid);
      atomicStore(&outHit[2], (subKind << 16u) | stepVal);
      atomicStore(&outHit[3], params.dispatchIdx);
    }
    return;
  }
  if (params.bloomMask != 0u) {
    let b0 = (h160[0] ^ (h160[3] * 0x9E3779B1u)) & params.bloomMask;
    if ((bloom[b0 >> 5u] & (1u << (b0 & 31u))) != 0u) {
      let b1 = (h160[1] ^ (h160[4] * 0x85EBCA77u)) & params.bloomMask;
      if ((bloom[b1 >> 5u] & (1u << (b1 & 31u))) != 0u) {
        let b2 = ((h160[2] ^ h160[0]) * 0xC2B2AE3Du) & params.bloomMask;
        if ((bloom[b2 >> 5u] & (1u << (b2 & 31u))) != 0u) {
          let b3 = ((h160[3] ^ h160[1] ^ h160[4]) * 0x27D4EB2Fu) & params.bloomMask;
          if ((bloom[b3 >> 5u] & (1u << (b3 & 31u))) != 0u) {
            let bSlot = atomicAdd(&outHit[4], 1u);
            if (bSlot < ${MAX_BLOOM_HITS}u) {
              let ob = 5u + bSlot * 3u;
              atomicStore(&outHit[ob], tid);
              atomicStore(&outHit[ob + 1u], (subKind << 16u) | stepVal);
              atomicStore(&outHit[ob + 2u], params.dispatchIdx);
            }
          }
        }
      }
    }
  }
}

fn fe_neg_y(y: array<u32, 8>) -> array<u32, 8> {
  let zp = array<u32, 8>(0xFFFFFC2Fu, 0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
  return fe_sub(zp, y);
}

var<workgroup> wgJumpX: array<array<u32, 8>, 33>;
var<workgroup> wgJumpY: array<array<u32, 8>, 33>;
var<workgroup> wgProd: array<array<u32, 8>, 64>;
var<workgroup> wgOrig: array<array<u32, 8>, 64>;
var<workgroup> wgChunk: array<array<u32, 8>, 8>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lidVec: vec3<u32>) {
  let tid = gid.x;
  let lid = lidVec.x;
  let nThreads = params.numThreads;
  let isActive = tid < nThreads;
  let H = params.stepsPerThread;

  if (lid < 33u) {
    let jb = lid * 8u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
      wgJumpX[lid][i] = jumpX[jb + i];
      wgJumpY[lid][i] = jumpY[jb + i];
    }
  }
  workgroupBarrier();

  var cx: array<u32, 8>;
  var cy: array<u32, 8>;
  var cArr: array<array<u32, 8>, 8>;
  var dxH: array<u32, 8>;
  var dxHZero: bool = false;
  var totalProd = fe_one();

  if (isActive) {
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
      let idxSoA = i * nThreads + tid;
      cx[i] = ptX[idxSoA];
      cy[i] = ptY[idxSoA];
    }
    ripemd160_check(sha256_65(cx, cy), tid, H, 0u);

    var runProd = fe_one();
    for (var b: u32 = 0u; b < 8u; b = b + 1u) {
      let s0 = b * 4u;
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        var dk = fe_sub(wgJumpX[s0 + k], cx);
        let zk = (dk[0] | dk[1] | dk[2] | dk[3] | dk[4] | dk[5] | dk[6] | dk[7]) == 0u;
        if (zk) { dk[0] = 1u; }
        runProd = fe_mul(runProd, dk);
      }
      cArr[b] = runProd;
    }
    dxH = fe_sub(wgJumpX[32], cx);
    dxHZero = (dxH[0] | dxH[1] | dxH[2] | dxH[3] | dxH[4] | dxH[5] | dxH[6] | dxH[7]) == 0u;
    if (dxHZero) { dxH[0] = 1u; }
    totalProd = fe_mul(runProd, dxH);
  }

` + buildWgslWorkgroupBatchInv8('totalProd') + `

  if (!isActive) { return; }

  var invAll = wgProd[lid];
  let jxH = wgJumpX[32];
  let jyH = wgJumpY[32];
  var nextX: array<u32, 8>;
  var nextY: array<u32, 8>;
  if (dxHZero) {
    let sameY = (cy[0] == jyH[0] && cy[1] == jyH[1] && cy[2] == jyH[2] && cy[3] == jyH[3] && cy[4] == jyH[4] && cy[5] == jyH[5] && cy[6] == jyH[6] && cy[7] == jyH[7]);
    if (sameY) {
      let twoY = fe_add(cy, cy);
      let x2 = fe_sqr(cx);
      let twoX2 = fe_add(x2, x2);
      let threeX2 = fe_add(twoX2, x2);
      let lamD = fe_mul(threeX2, fe_inv(twoY));
      nextX = fe_sub(fe_sub(fe_sqr(lamD), cx), cx);
      nextY = fe_sub(fe_mul(lamD, fe_sub(cx, nextX)), cy);
    } else {
      nextX = cx; nextY = cy;
    }
  } else {
    let invDxH = fe_mul(invAll, cArr[7]);
    invAll = fe_mul(invAll, dxH);
    let dyH = fe_sub(jyH, cy);
    let lamH = fe_mul(dyH, invDxH);
    nextX = fe_sub(fe_sub(fe_sqr(lamH), cx), jxH);
    nextY = fe_sub(fe_mul(lamH, fe_sub(cx, nextX)), cy);
  }

  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let idxSoA = i * nThreads + tid;
    ptX[idxSoA] = nextX[i];
    ptY[idxSoA] = nextY[i];
  }

  for (var bIdx: i32 = 7; bIdx >= 0; bIdx = bIdx - 1) {
    let b = u32(bIdx);
    let s0 = b * 4u;
    var dArr: array<array<u32, 8>, 4>;
    var mArr: array<array<u32, 8>, 4>;
    var zArr: array<bool, 4>;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
      var dk = fe_sub(wgJumpX[s0 + k], cx);
      let zk = (dk[0] | dk[1] | dk[2] | dk[3] | dk[4] | dk[5] | dk[6] | dk[7]) == 0u;
      zArr[k] = zk;
      if (zk) { dk[0] = 1u; }
      dArr[k] = dk;
      if (k == 0u) { mArr[0] = dk; } else { mArr[k] = fe_mul(mArr[k - 1u], dk); }
    }
    var blockInv: array<u32, 8>;
    if (b == 0u) {
      blockInv = invAll;
    } else {
      blockInv = fe_mul(invAll, cArr[b - 1u]);
      invAll = fe_mul(invAll, mArr[3]);
    }
    for (var kIdx: i32 = 3; kIdx >= 0; kIdx = kIdx - 1) {
      let k = u32(kIdx);
      let s = s0 + k;
      var invDx: array<u32, 8>;
      if (k == 0u) {
        invDx = blockInv;
      } else {
        invDx = fe_mul(blockInv, mArr[k - 1u]);
        blockInv = fe_mul(blockInv, dArr[k]);
      }
      if (zArr[k]) { continue; }
      let jx = wgJumpX[s];
      let jy = wgJumpY[s];
      let cxPlusJx = fe_add(cx, jx);

      let dyP = fe_sub(jy, cy);
      let lamP = fe_mul(dyP, invDx);
      let nxP = fe_sub(fe_sqr(lamP), cxPlusJx);
      let nyP = fe_sub(fe_mul(lamP, fe_sub(cx, nxP)), cy);
      ripemd160_check(sha256_65(nxP, nyP), tid, H + s + 1u, 0u);

      let dyM = fe_add(jy, cy);
      let lamM = fe_mul(dyM, invDx);
      let nxM = fe_sub(fe_sqr(lamM), cxPlusJx);
      let negNyM = fe_add(fe_mul(lamM, fe_sub(cx, nxM)), cy);
      ripemd160_check(sha256_65(nxM, fe_neg_y(negNyM)), tid, H - 1u - s, 0u);
    }
  }
}
`;

    // Hibrit BSGS Giant-Step Çekirdeği (v165):
    // - SHA-256 ve RIPEMD-160 YOK! Sadece EC P ± i·(S·G) + 256 KB L1 Bloom (3 hash, 0x1FFFFF mask)
    // - Aynı 64-thread 2-seviyeli checkpoint Montgomery (4.160 giant-step / fe_inv), aynı BindGroup düzeni
    const WGSL_BSGS_KERNEL = WGSL_COMMON_PARAMS_AND_BINDINGS + `@group(0) @binding(6) var<storage, read> bloom: array<u32>;

` + buildWgslFieldOps(false) + `

fn bsgs_emit_hit(tid: u32, stepVal: u32) {
  let bSlot = atomicAdd(&outHit[4], 1u);
  if (bSlot < ${MAX_BLOOM_HITS}u) {
    let ob = 5u + bSlot * 3u;
    atomicStore(&outHit[ob], tid);
    atomicStore(&outHit[ob + 1u], stepVal);
    atomicStore(&outHit[ob + 2u], params.dispatchIdx);
  }
}

fn bsgs_check_x(px: array<u32, 8>, tid: u32, stepVal: u32) {
  let lo32 = px[0];
  let hi32 = px[1];
  let isZero = (px[0] | px[1] | px[2] | px[3] | px[4] | px[5] | px[6] | px[7]) == 0u;
  if (isZero) {
    bsgs_emit_hit(tid, stepVal);
    return;
  }
  if (params.useGlvSym != 0u) {
    // Register-Blocked 4-Bit Bloom (2 MB, 0x7FFFF mask): TEK u32 okumayla %99.76 eleme (%0 yanlış negatif)
    let g1 = lo32 ^ (hi32 * 0x9E3779B1u);
    let g2 = hi32 ^ (lo32 * 0x85EBCA6Bu);
    let bmask = (1u << (g1 >> 27u)) | (1u << (g2 >> 27u)) | (1u << ((g2 >> 22u) & 31u)) | (1u << ((g1 >> 22u) & 31u));
    if ((bloom[g1 & params.bloomMask] & bmask) == bmask) {
      bsgs_emit_hit(tid, stepVal);
    }
    return;
  }
  let h1 = lo32 & 0x1FFFFFu;
  if ((bloom[h1 >> 5u] & (1u << (h1 & 31u))) != 0u) {
    let h2 = ((lo32 >> 11u) ^ (hi32 << 5u)) & 0x1FFFFFu;
    if ((bloom[h2 >> 5u] & (1u << (h2 & 31u))) != 0u) {
      let h3 = (((lo32 ^ hi32) * 0x9E3779B1u) >> 11u) & 0x1FFFFFu;
      if ((bloom[h3 >> 5u] & (1u << (h3 & 31u))) != 0u) {
        bsgs_emit_hit(tid, stepVal);
      }
    }
  }
}

var<workgroup> wgJumpX: array<array<u32, 8>, 33>;
var<workgroup> wgJumpY: array<array<u32, 8>, 33>;
var<workgroup> wgProd: array<array<u32, 8>, 64>;
var<workgroup> wgOrig: array<array<u32, 8>, 64>;
var<workgroup> wgChunk: array<array<u32, 8>, 8>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lidVec: vec3<u32>) {
  let tid = gid.x;
  let lid = lidVec.x;
  let nThreads = params.numThreads;
  let isActive = tid < nThreads;
  let H = params.stepsPerThread;

  if (lid < 33u) {
    let jb = lid * 8u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
      wgJumpX[lid][i] = jumpX[jb + i];
      wgJumpY[lid][i] = jumpY[jb + i];
    }
  }
  workgroupBarrier();

  var cx: array<u32, 8>;
  var cy: array<u32, 8>;
  var cArr: array<array<u32, 8>, 8>;
  var dxH: array<u32, 8>;
  var dxHZero: bool = false;
  var totalProd = fe_one();

  if (isActive) {
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
      let idxSoA = i * nThreads + tid;
      cx[i] = ptX[idxSoA];
      cy[i] = ptY[idxSoA];
    }
    bsgs_check_x(cx, tid, H);

    var runProd = fe_one();
    for (var b: u32 = 0u; b < 8u; b = b + 1u) {
      let s0 = b * 4u;
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        var dk = fe_sub(wgJumpX[s0 + k], cx);
        let zk = (dk[0] | dk[1] | dk[2] | dk[3] | dk[4] | dk[5] | dk[6] | dk[7]) == 0u;
        if (zk) { dk[0] = 1u; }
        runProd = fe_mul(runProd, dk);
      }
      cArr[b] = runProd;
    }
    dxH = fe_sub(wgJumpX[32], cx);
    dxHZero = (dxH[0] | dxH[1] | dxH[2] | dxH[3] | dxH[4] | dxH[5] | dxH[6] | dxH[7]) == 0u;
    if (dxHZero) { dxH[0] = 1u; }
    totalProd = fe_mul(runProd, dxH);
  }

` + buildWgslWorkgroupBatchInv8('totalProd') + `

  if (!isActive) { return; }

  var invAll = wgProd[lid];
  let jxH = wgJumpX[32];
  let jyH = wgJumpY[32];
  var nextX: array<u32, 8>;
  var nextY: array<u32, 8>;
  if (dxHZero) {
    let sameY = (cy[0] == jyH[0] && cy[1] == jyH[1] && cy[2] == jyH[2] && cy[3] == jyH[3] && cy[4] == jyH[4] && cy[5] == jyH[5] && cy[6] == jyH[6] && cy[7] == jyH[7]);
    if (sameY) {
      let twoY = fe_add(cy, cy);
      let x2 = fe_sqr(cx);
      let twoX2 = fe_add(x2, x2);
      let threeX2 = fe_add(twoX2, x2);
      let lamD = fe_mul(threeX2, fe_inv(twoY));
      nextX = fe_sub(fe_sub(fe_sqr(lamD), cx), cx);
      nextY = fe_sub(fe_mul(lamD, fe_sub(cx, nextX)), cy);
    } else {
      nextX = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
      nextY = array<u32, 8>(0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
    }
  } else {
    let invDxH = fe_mul(invAll, cArr[7]);
    invAll = fe_mul(invAll, dxH);
    let dyH = fe_sub(jyH, cy);
    let lamH = fe_mul(dyH, invDxH);
    nextX = fe_sub(fe_sub(fe_sqr(lamH), cx), jxH);
    nextY = fe_sub(fe_mul(lamH, fe_sub(cx, nextX)), cy);
  }

  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let idxSoA = i * nThreads + tid;
    ptX[idxSoA] = nextX[i];
    ptY[idxSoA] = nextY[i];
  }

  for (var bIdx: i32 = 7; bIdx >= 0; bIdx = bIdx - 1) {
    let b = u32(bIdx);
    let s0 = b * 4u;
    var dArr: array<array<u32, 8>, 4>;
    var mArr: array<array<u32, 8>, 4>;
    var zArr: array<bool, 4>;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
      var dk = fe_sub(wgJumpX[s0 + k], cx);
      let zk = (dk[0] | dk[1] | dk[2] | dk[3] | dk[4] | dk[5] | dk[6] | dk[7]) == 0u;
      zArr[k] = zk;
      if (zk) { dk[0] = 1u; }
      dArr[k] = dk;
      if (k == 0u) { mArr[0] = dk; } else { mArr[k] = fe_mul(mArr[k - 1u], dk); }
    }
    var blockInv: array<u32, 8>;
    if (b == 0u) {
      blockInv = invAll;
    } else {
      blockInv = fe_mul(invAll, cArr[b - 1u]);
      invAll = fe_mul(invAll, mArr[3]);
    }
    for (var kIdx: i32 = 3; kIdx >= 0; kIdx = kIdx - 1) {
      let k = u32(kIdx);
      let s = s0 + k;
      var invDx: array<u32, 8>;
      if (k == 0u) {
        invDx = blockInv;
      } else {
        invDx = fe_mul(blockInv, mArr[k - 1u]);
        blockInv = fe_mul(blockInv, dArr[k]);
      }
      if (zArr[k]) {
        // P.x == jump[s].x => P + jump[s] == O veya P - jump[s] == O (j = 0 tam eşleşme adayı!)
        bsgs_emit_hit(tid, H + s + 1u);
        bsgs_emit_hit(tid, H - 1u - s);
        continue;
      }
      let jx = wgJumpX[s];
      let jy = wgJumpY[s];
      let cxPlusJx = fe_add(cx, jx);

      let dyP = fe_sub(jy, cy);
      let lamP = fe_mul(dyP, invDx);
      let nxP = fe_sub(fe_sqr(lamP), cxPlusJx);
      bsgs_check_x(nxP, tid, H + s + 1u);

      let dyM = fe_add(jy, cy);
      let lamM = fe_mul(dyM, invDx);
      let nxM = fe_sub(fe_sqr(lamM), cxPlusJx);
      bsgs_check_x(nxM, tid, H - 1u - s);
    }
  }
}
`;

    // AMD Radeon RX 550 (GCN 4.0 Wave64) & Tek-Hedef (#71+) Kompakt Hızlı Yol Çekirdeği v151:
    // - 2-seviyeli checkpoint Montgomery (4.160 anahtar / fe_inv), sıfır VGPR artışı
    // - 8-chunk x 8-thread işbirlikçi indirgeme + 16-bit hoist fe_mul/simetrik fe_sqr
    // - RIPEMD-160 round-76 (out2) early-abort + SHA-256 t=0..2 folding, kompakt 3-çağrı-noktalı şader (~48 KB)
    const WGSL_KERNEL_FAST = WGSL_COMMON_PARAMS_AND_BINDINGS + `

` + buildWgslFieldOps(false) + `

fn rotr(x: u32, n: u32) -> u32 { return (x >> n) | (x << (32u - n)); }
fn rotl(x: u32, n: u32) -> u32 { return (x << n) | (x >> (32u - n)); }
fn bswap32(v: u32) -> u32 {
  return ((v & 0xFFu) << 24u) | ((v & 0xFF00u) << 8u) | ((v >> 8u) & 0xFF00u) | (v >> 24u);
}

` + buildWgslSha256_33() + '\n\n' + buildWgslRipemd160(true) + `

var<workgroup> wgJumpX: array<array<u32, 8>, 33>;
var<workgroup> wgJumpY: array<array<u32, 8>, 33>;
var<workgroup> wgProd: array<array<u32, 8>, 64>;
var<workgroup> wgOrig: array<array<u32, 8>, 64>;
var<workgroup> wgChunk: array<array<u32, 8>, 8>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lidVec: vec3<u32>) {
  let tid = gid.x;
  let lid = lidVec.x;
  let nThreads = params.numThreads;
  let isActive = tid < nThreads;
  let H = params.stepsPerThread;

  if (lid < 33u) {
    let jb = lid * 8u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
      wgJumpX[lid][i] = jumpX[jb + i];
      wgJumpY[lid][i] = jumpY[jb + i];
    }
  }
  workgroupBarrier();

  var cx: array<u32, 8>;
  var cy: array<u32, 8>;
  var cArr: array<array<u32, 8>, 8>;
  var dxH: array<u32, 8>;
  var totalProd = fe_one();

  if (isActive) {
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
      let idxSoA = i * nThreads + tid;
      cx[i] = ptX[idxSoA];
      cy[i] = ptY[idxSoA];
    }

    ripemd160_fast(sha256_33(select(2u, 3u, (cy[0] & 1u) == 1u), cx), tid, H);

    var runProd = fe_one();
    for (var b: u32 = 0u; b < 8u; b = b + 1u) {
      let s0 = b * 4u;
      for (var k: u32 = 0u; k < 4u; k = k + 1u) {
        let dx = fe_sub(wgJumpX[s0 + k], cx);
        if (b == 0u && k == 0u) {
          runProd = dx;
        } else {
          runProd = fe_mul(runProd, dx);
        }
      }
      cArr[b] = runProd;
    }

    dxH = fe_sub(wgJumpX[32], cx);
    totalProd = fe_mul(cArr[7], dxH);
  }

` + buildWgslWorkgroupBatchInv8('totalProd') + `

  if (!isActive) { return; }

  var invAll = wgProd[lid];
  let jxH = wgJumpX[32];
  let jyH = wgJumpY[32];
  let invDxH = fe_mul(invAll, cArr[7]);
  invAll = fe_mul(invAll, dxH);
  let dyH = fe_sub(jyH, cy);
  let lamH = fe_mul(dyH, invDxH);
  let nextX = fe_sub(fe_sub(fe_sqr(lamH), cx), jxH);
  let nextY = fe_sub(fe_mul(lamH, fe_sub(cx, nextX)), cy);

  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let idxSoA = i * nThreads + tid;
    ptX[idxSoA] = nextX[i];
    ptY[idxSoA] = nextY[i];
  }

  for (var bIdx: i32 = 7; bIdx >= 0; bIdx = bIdx - 1) {
    let b = u32(bIdx);
    let s0 = b * 4u;
    var dArr: array<array<u32, 8>, 4>;
    var mArr: array<array<u32, 8>, 4>;
    for (var k: u32 = 0u; k < 4u; k = k + 1u) {
      let dk = fe_sub(wgJumpX[s0 + k], cx);
      dArr[k] = dk;
      if (k == 0u) { mArr[0] = dk; } else { mArr[k] = fe_mul(mArr[k - 1u], dk); }
    }
    var blockInv: array<u32, 8>;
    if (b == 0u) {
      blockInv = invAll;
    } else {
      blockInv = fe_mul(invAll, cArr[b - 1u]);
      invAll = fe_mul(invAll, mArr[3]);
    }
    for (var kIdx: i32 = 3; kIdx >= 0; kIdx = kIdx - 1) {
      let k = u32(kIdx);
      let s = s0 + k;
      var invDx: array<u32, 8>;
      if (k == 0u) {
        invDx = blockInv;
      } else {
        invDx = fe_mul(blockInv, mArr[k - 1u]);
        blockInv = fe_mul(blockInv, dArr[k]);
      }
      let jx = wgJumpX[s];
      let jy = wgJumpY[s];
      let cxPlusJx = fe_add(cx, jx);

      let dyP = fe_sub(jy, cy);
      let lamP = fe_mul(dyP, invDx);
      let nxP = fe_sub(fe_sqr(lamP), cxPlusJx);
      let nyP = fe_sub(fe_mul(lamP, fe_sub(cx, nxP)), cy);
      ripemd160_fast(sha256_33(select(2u, 3u, (nyP[0] & 1u) == 1u), nxP), tid, H + s + 1u);

      let dyM = fe_add(jy, cy);
      let lamM = fe_mul(dyM, invDx);
      let nxM = fe_sub(fe_sqr(lamM), cxPlusJx);
      let negNyM = fe_add(fe_mul(lamM, fe_sub(cx, nxM)), cy);
      ripemd160_fast(sha256_33(select(3u, 2u, (negNyM[0] & 1u) == 1u), nxM), tid, H - 1u - s);
    }
  }
}
`;

    // Paralel GPU Çapa Doldurma Çekirdeği (v186): 65.536 thread çapasını JS yerine GPU'da <1 ms'de doldurur!
    const WGSL_ANCHOR_INIT = `
struct AnchorParams {
  numThreads: u32,
  pad0: u32,
  pad1: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> params: AnchorParams;
@group(0) @binding(1) var<storage, read> baseX: array<u32>;
@group(0) @binding(2) var<storage, read> baseY: array<u32>;
@group(0) @binding(3) var<storage, read> strideX: array<u32>;
@group(0) @binding(4) var<storage, read> strideY: array<u32>;
@group(0) @binding(5) var<storage, read_write> ptX: array<u32>;
@group(0) @binding(6) var<storage, read_write> ptY: array<u32>;

` + buildWgslFieldOps(false) + `

var<workgroup> wgProd: array<array<u32, 8>, 64>;
var<workgroup> wgOrig: array<array<u32, 8>, 64>;
var<workgroup> wgChunk: array<array<u32, 8>, 8>;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lidVec: vec3<u32>) {
  let tid = gid.x;
  let lid = lidVec.x;
  let nThreads = params.numThreads;
  let isActive = tid < nThreads;
  let ch = tid >> 8u;
  let off = tid & 255u;

  var bx: array<u32, 8>;
  var by: array<u32, 8>;
  var sx: array<u32, 8>;
  var sy: array<u32, 8>;
  var dxVal = fe_one();
  var isZeroDx: bool = false;

  if (isActive) {
    let bb = ch * 8u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
      bx[i] = baseX[bb + i];
      by[i] = baseY[bb + i];
    }
    if (off > 0u) {
      let sb = (off - 1u) * 8u;
      for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        sx[i] = strideX[sb + i];
        sy[i] = strideY[sb + i];
      }
      let dx = fe_sub(sx, bx);
      isZeroDx = (dx[0] | dx[1] | dx[2] | dx[3] | dx[4] | dx[5] | dx[6] | dx[7]) == 0u;
      if (!isZeroDx) {
        dxVal = dx;
      }
    }
  }

` + buildWgslWorkgroupBatchInv8('dxVal') + `

  if (!isActive) { return; }

  var outX: array<u32, 8>;
  var outY: array<u32, 8>;
  if (off == 0u) {
    outX = bx;
    outY = by;
  } else if (isZeroDx) {
    let sameY = (by[0] == sy[0] && by[1] == sy[1] && by[2] == sy[2] && by[3] == sy[3] && by[4] == sy[4] && by[5] == sy[5] && by[6] == sy[6] && by[7] == sy[7]);
    if (sameY) {
      let twoY = fe_add(by, by);
      let x2 = fe_sqr(bx);
      let twoX2 = fe_add(x2, x2);
      let threeX2 = fe_add(twoX2, x2);
      let lamD = fe_mul(threeX2, fe_inv(twoY));
      outX = fe_sub(fe_sub(fe_sqr(lamD), bx), bx);
      outY = fe_sub(fe_mul(lamD, fe_sub(bx, outX)), by);
    } else {
      outX = bx;
      outY = by;
    }
  } else {
    let invDx = wgProd[lid];
    let dy = fe_sub(sy, by);
    let lam = fe_mul(dy, invDx);
    outX = fe_sub(fe_sub(fe_sqr(lam), bx), sx);
    outY = fe_sub(fe_mul(lam, fe_sub(bx, outX)), by);
  }

  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    let idxSoA = i * nThreads + tid;
    ptX[idxSoA] = outX[i];
    ptY[idxSoA] = outY[i];
  }
}
`;

    const WGSL_KANGAROO_KERNEL = `
struct KangParams {
  numThreads: u32,
  stepsPerDispatch: u32,
  dpMaskLo: u32,
  dpMaskHi: u32,
  useSotaNeg: u32,
  useKronecker: u32,
  useD6Glv: u32,
  pad2: u32,
};

@group(0) @binding(0) var<uniform> params: KangParams;
@group(0) @binding(1) var<storage, read_write> kangX: array<u32>;
@group(0) @binding(2) var<storage, read_write> kangY: array<u32>;
@group(0) @binding(3) var<storage, read_write> kangDist: array<u32>;
@group(0) @binding(4) var<storage, read_write> kangHerd: array<u32>;
@group(0) @binding(5) var<storage, read> kJumpX: array<u32>;
@group(0) @binding(6) var<storage, read> kJumpY: array<u32>;
@group(0) @binding(7) var<storage, read> kJumpDist: array<u32>;
@group(0) @binding(8) var<storage, read_write> dpOut: array<atomic<u32>>;

` + buildWgslFieldOps(true) + `

var<workgroup> wgJumpX: array<array<u32, 8>, 64>;
var<workgroup> wgJumpY: array<array<u32, 8>, 64>; // Toplam 4.096 byte SRAM: döngüde 0 bariyer, 0 spill, 16 kanguru/thread!

fn kang_load_x(kid: u32, totalKangs: u32) -> array<u32, 8> {
  var r: array<u32, 8>;
  r[0] = kangX[kid];
  r[1] = kangX[totalKangs + kid];
  r[2] = kangX[2u * totalKangs + kid];
  r[3] = kangX[3u * totalKangs + kid];
  r[4] = kangX[4u * totalKangs + kid];
  r[5] = kangX[5u * totalKangs + kid];
  r[6] = kangX[6u * totalKangs + kid];
  r[7] = kangX[7u * totalKangs + kid];
  return r;
}

fn kang_load_y(kid: u32, totalKangs: u32) -> array<u32, 8> {
  var r: array<u32, 8>;
  r[0] = kangY[kid];
  r[1] = kangY[totalKangs + kid];
  r[2] = kangY[2u * totalKangs + kid];
  r[3] = kangY[3u * totalKangs + kid];
  r[4] = kangY[4u * totalKangs + kid];
  r[5] = kangY[5u * totalKangs + kid];
  r[6] = kangY[6u * totalKangs + kid];
  r[7] = kangY[7u * totalKangs + kid];
  return r;
}

fn kang_store_xy(kid: u32, totalKangs: u32, nx: array<u32, 8>, ny: array<u32, 8>) {
  kangX[kid] = nx[0]; kangY[kid] = ny[0];
  kangX[totalKangs + kid] = nx[1]; kangY[totalKangs + kid] = ny[1];
  kangX[2u * totalKangs + kid] = nx[2]; kangY[2u * totalKangs + kid] = ny[2];
  kangX[3u * totalKangs + kid] = nx[3]; kangY[3u * totalKangs + kid] = ny[3];
  kangX[4u * totalKangs + kid] = nx[4]; kangY[4u * totalKangs + kid] = ny[4];
  kangX[5u * totalKangs + kid] = nx[5]; kangY[5u * totalKangs + kid] = ny[5];
  kangX[6u * totalKangs + kid] = nx[6]; kangY[6u * totalKangs + kid] = ny[6];
  kangX[7u * totalKangs + kid] = nx[7]; kangY[7u * totalKangs + kid] = ny[7];
}

fn kang_get_beta() -> array<u32, 8> {
  var b: array<u32, 8>;
  b[0] = 0x719501EEu; b[1] = 0xC1396C28u; b[2] = 0x12F58995u; b[3] = 0x9CF04975u;
  b[4] = 0xAC3434E9u; b[5] = 0x6E64479Eu; b[6] = 0x657C0710u; b[7] = 0x7AE96A2Bu;
  return b;
}

fn kang_get_beta2() -> array<u32, 8> {
  var b: array<u32, 8>;
  b[0] = 0x8E6AFA40u; b[1] = 0x3EC693D6u; b[2] = 0xED0A766Au; b[3] = 0x630FB68Au;
  b[4] = 0x53CBCB16u; b[5] = 0x919BB861u; b[6] = 0x9A83F8EFu; b[7] = 0x851695D4u;
  return b;
}

fn kang_fe_lt(a: array<u32, 8>, b: array<u32, 8>) -> bool {
  if (a[7] != b[7]) { return a[7] < b[7]; }
  if (a[6] != b[6]) { return a[6] < b[6]; }
  if (a[5] != b[5]) { return a[5] < b[5]; }
  if (a[4] != b[4]) { return a[4] < b[4]; }
  if (a[3] != b[3]) { return a[3] < b[3]; }
  if (a[2] != b[2]) { return a[2] < b[2]; }
  if (a[1] != b[1]) { return a[1] < b[1]; }
  return a[0] < b[0];
}

fn kang_canon_x(x: array<u32, 8>) -> array<u32, 8> {
  var best = x;
  let x1 = fe_mul(x, kang_get_beta());
  if (kang_fe_lt(x1, best)) { best = x1; }
  let x2 = fe_mul(x, kang_get_beta2());
  if (kang_fe_lt(x2, best)) { best = x2; }
  return best;
}

fn kang_jump_idx_pt(px: array<u32, 8>) -> u32 {
  if (params.useD6Glv != 0u) {
    let cx = kang_canon_x(px);
    return cx[0] & 63u;
  }
  var ji: u32 = px[0] & 63u;
  if (params.useKronecker != 0u) {
    let kp = mul32_64(px[0], 0xF3BCC908u);
    let khi = kp.y + px[0] * 0x6A09E667u + px[1] * 0xF3BCC908u;
    ji = (khi >> 26u) & 63u;
  }
  return ji;
}

fn kang_is_zero(a: array<u32, 8>) -> bool {
  return (a[0] | a[1] | a[2] | a[3] | a[4] | a[5] | a[6] | a[7]) == 0u;
}

fn kang_update_dist(kid: u32, totalKangs: u32, jb: u32, isNeg: bool) {
  if (isNeg) {
    var bw: u32 = 0u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
      let idxSoA = i * totalKangs + kid;
      let cur = kangDist[idxSoA];
      let jdi = kJumpDist[jb + i];
      let s1 = cur - jdi; let b1 = select(0u, 1u, cur < jdi);
      let s2 = s1 - bw; let b2 = select(0u, 1u, s1 < bw);
      kangDist[idxSoA] = s2; bw = b1 + b2;
    }
  } else {
    var cy: u32 = 0u;
    for (var i: u32 = 0u; i < 8u; i = i + 1u) {
      let idxSoA = i * totalKangs + kid;
      let cur = kangDist[idxSoA];
      let jdi = kJumpDist[jb + i];
      let s1 = cur + jdi; let c1 = select(0u, 1u, s1 < cur);
      let s2 = s1 + cy; let c2 = select(0u, 1u, s2 < s1);
      kangDist[idxSoA] = s2; cy = c1 + c2;
    }
  }
}

fn kang_step_one(kid: u32, totalKangs: u32, invDx: array<u32, 8>, zp: array<u32, 8>) {
  let px = kang_load_x(kid, totalKangs);
  let py = kang_load_y(kid, totalKangs);
  let hState = kangHerd[kid];
  var ji = kang_jump_idx_pt(px);
  if (params.useSotaNeg != 0u && (hState & 0x80000000u) != 0u) {
    ji = (ji + 1u) & 63u;
  }
  let jx = wgJumpX[ji];
  let isNeg = (params.useSotaNeg != 0u) && ((py[0] & 1u) != 0u);
  var jy = wgJumpY[ji];
  if (isNeg) { jy = fe_sub(zp, jy); }
  let lam = fe_mul(fe_sub(jy, py), invDx);
  let nx = fe_sub(fe_sub(fe_sqr(lam), px), jx);
  let ny = fe_sub(fe_mul(lam, fe_sub(px, nx)), py);

  kang_store_xy(kid, totalKangs, nx, ny);
  kang_update_dist(kid, totalKangs, ji * 8u, isNeg);

  var dpX = nx;
  if (params.useD6Glv != 0u) { dpX = kang_canon_x(nx); }
  let dpLo = (dpX[0] >> 6u) | (dpX[1] << 26u);
  let dpHi = (dpX[1] >> 6u) | (dpX[2] << 26u);
  if ((dpLo & params.dpMaskLo) == 0u && (dpHi & params.dpMaskHi) == 0u) {
    let slot = atomicAdd(&dpOut[0], 1u);
    if (slot < ${MAX_DP_OUT}u) {
      let ob = 1u + slot * 17u;
      atomicStore(&dpOut[ob], select(hState, hState & 0x3Fu, params.useSotaNeg != 0u));
      for (var i: u32 = 0u; i < 8u; i = i + 1u) {
        atomicStore(&dpOut[ob + 1u + i], nx[i]);
        atomicStore(&dpOut[ob + 9u + i], kangDist[i * totalKangs + kid]);
      }
    }
  }

  // v245 2-Cycle + 4/6-Cycle Escape in ±J mode (0 extra VRAM, packs prev1/prev2/hist/esc in kangHerd[kid])
  if (params.useSotaNeg != 0u) {
    let nextJi = kang_jump_idx_pt(nx);
    let nextNeg = ny[0] & 1u;
    let curSym = (select(0u, 1u, isNeg) << 6u) | ji;
    let nxtSym = (nextNeg << 6u) | nextJi;
    let escNxtSym = (nextNeg << 6u) | ((nextJi + 1u) & 63u);
    let p1 = (hState >> 6u) & 0x7Fu;
    let p2 = (hState >> 13u) & 0x7Fu;
    let hist = (hState >> 20u) & 3u;
    let is2Cycle = (nxtSym == (curSym ^ 0x40u));
    let is4Cycle = (hist >= 2u) && (curSym == (p2 ^ 0x40u)) && (escNxtSym != (p1 ^ 0x40u)) && (escNxtSym != (curSym ^ 0x40u));
    let doEsc = select(0u, 1u, is2Cycle || is4Cycle);
    let newHist = select(1u, 2u, hist >= 1u);
    kangHerd[kid] = (doEsc << 31u) | (newHist << 20u) | (p1 << 13u) | (curSym << 6u) | (hState & 0x3Fu);
  }
}

fn kang_dx(kid: u32, totalKangs: u32) -> array<u32, 8> {
  let px = kang_load_x(kid, totalKangs);
  var ji = kang_jump_idx_pt(px);
  if (params.useSotaNeg != 0u && (kangHerd[kid] & 0x80000000u) != 0u) {
    ji = (ji + 1u) & 63u;
  }
  var dx = fe_sub(wgJumpX[ji], px);
  if (kang_is_zero(dx)) { dx = fe_one(); }
  return dx;
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lidVec: vec3<u32>) {
  let tid = gid.x;
  let lid = lidVec.x;
  let nThreads = params.numThreads;
  let totalKangs = nThreads * ${KANG_PER_THREAD}u;

  // 64 zıplama noktasını workgroup başına 1 kez paylaşımlı SRAM'e yükle (döngüde 0 bariyer!)
  let jbInit = lid * 8u;
  for (var i: u32 = 0u; i < 8u; i = i + 1u) {
    wgJumpX[lid][i] = kJumpX[jbInit + i];
    wgJumpY[lid][i] = kJumpY[jbInit + i];
  }
  workgroupBarrier();

  if (tid >= nThreads) { return; }

  let zp = array<u32, 8>(0xFFFFFC2Fu, 0xFFFFFFFEu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  for (var step: u32 = 0u; step < params.stepsPerDispatch; step = step + 1u) {
    // 1) 16 kanguru ileri geçiş (0 dinamik dizi, 0 register spill! Son 4'lü grup p0..p2 canlı kalır)
    var acc = fe_one();
    var cp0 = fe_one();
    var cp1 = fe_one();
    var cp2 = fe_one();
    var p0 = fe_one();
    var p1 = fe_one();
    var p2 = fe_one();
    var d12 = fe_one();
    var d13 = fe_one();
    var d14 = fe_one();
    var d15 = fe_one();

    for (var k: u32 = 0u; k < 12u; k = k + 1u) {
      let dx = kang_dx(k * nThreads + tid, totalKangs);
      acc = fe_mul(acc, dx);
      if (k == 3u)  { cp0 = acc; }
      if (k == 7u)  { cp1 = acc; }
      if (k == 11u) { cp2 = acc; }
    }
    d12 = kang_dx(12u * nThreads + tid, totalKangs); p0 = fe_mul(cp2, d12);
    d13 = kang_dx(13u * nThreads + tid, totalKangs); p1 = fe_mul(p0, d13);
    d14 = kang_dx(14u * nThreads + tid, totalKangs); p2 = fe_mul(p1, d14);
    d15 = kang_dx(15u * nThreads + tid, totalKangs); acc = fe_mul(p2, d15);

    // 2) Tüm 64 thread paralel tek fe_inv (0 barrier, 128 workgroup tam GPU doluluğu!)
    var inv = fe_inv(acc);

    // 3a) Son grup (15..12) anında açılım (ek okuma yok!)
    kang_step_one(15u * nThreads + tid, totalKangs, fe_mul(inv, p2), zp); inv = fe_mul(inv, d15);
    kang_step_one(14u * nThreads + tid, totalKangs, fe_mul(inv, p1), zp); inv = fe_mul(inv, d14);
    kang_step_one(13u * nThreads + tid, totalKangs, fe_mul(inv, p0), zp); inv = fe_mul(inv, d13);
    kang_step_one(12u * nThreads + tid, totalKangs, fe_mul(inv, cp2), zp); inv = fe_mul(inv, d12);

    // 3b) Kalan 3 grup (grp = 2, 1, 0) — tamamen açık 4'lü register açılımı (0 dinamik dizi!)
    for (var gInv: u32 = 0u; gInv < 3u; gInv = gInv + 1u) {
      let grp = 2u - gInv;
      let base = grp * 4u;
      var prevCp = fe_one();
      if (grp == 1u) { prevCp = cp0; }
      else if (grp == 2u) { prevCp = cp1; }

      let dx0 = kang_dx(base * nThreads + tid, totalKangs);
      let dx1 = kang_dx((base + 1u) * nThreads + tid, totalKangs);
      let dx2 = kang_dx((base + 2u) * nThreads + tid, totalKangs);
      let dx3 = kang_dx((base + 3u) * nThreads + tid, totalKangs);
      let q0 = fe_mul(prevCp, dx0);
      let q1 = fe_mul(q0, dx1);
      let q2 = fe_mul(q1, dx2);

      kang_step_one((base + 3u) * nThreads + tid, totalKangs, fe_mul(inv, q2), zp); inv = fe_mul(inv, dx3);
      kang_step_one((base + 2u) * nThreads + tid, totalKangs, fe_mul(inv, q1), zp); inv = fe_mul(inv, dx2);
      kang_step_one((base + 1u) * nThreads + tid, totalKangs, fe_mul(inv, q0), zp); inv = fe_mul(inv, dx1);
      kang_step_one(base * nThreads + tid, totalKangs, fe_mul(inv, prevCp), zp); inv = fe_mul(inv, dx0);
    }
  }
}
`;

    function modInv(a, p) {
        let t = 0n, newT = 1n;
        let r = p, newR = ((a % p) + p) % p;
        let tt = t, nt = newT, rr = r, nr = newR;
        while (nr !== 0n) {
            const q = rr / nr;
            const tmpT = tt - q * nt; tt = nt; nt = tmpT;
            const tmpR = rr - q * nr; rr = nr; nr = tmpR;
        }
        return tt < 0n ? tt + p : tt;
    }

    function pointAddAffine(x1, y1, x2, y2) {
        if (typeof RealPollardKangaroo !== 'undefined' && typeof RealPollardKangaroo.pointAddAffine === 'function') {
            return RealPollardKangaroo.pointAddAffine(x1, y1, x2, y2);
        }
        if (x1 === 0n && y1 === 0n) return [x2, y2];
        if (x2 === 0n && y2 === 0n) return [x1, y1];
        if (x1 === x2) {
            if (y1 !== y2) return [0n, 0n];
            const lam = (3n * x1 * x1 * modInv(2n * y1, SECP_P)) % SECP_P;
            const x3 = (lam * lam - 2n * x1 + 2n * SECP_P) % SECP_P;
            const y3 = (lam * (x1 - x3 + SECP_P) - y1 + SECP_P) % SECP_P;
            return [x3, y3];
        }
        const lam = ((y2 - y1 + SECP_P) * modInv((x2 - x1 + SECP_P) % SECP_P, SECP_P)) % SECP_P;
        const x3 = (lam * lam - x1 - x2 + 2n * SECP_P) % SECP_P;
        const y3 = (lam * (x1 - x3 + SECP_P) - y1 + SECP_P) % SECP_P;
        return [x3, y3];
    }

    function batchAdvancePoints(startPt, stepPt, count) {
        const out = new Array(count);
        if (count <= 0) return out;
        out[0] = [startPt[0], startPt[1]];
        if (count === 1) return out;

        const CHUNK = 128;
        const stepTable = new Array(CHUNK);
        let cur = [stepPt[0], stepPt[1]];
        for (let j = 0; j < CHUNK; j++) {
            stepTable[j] = cur;
            if (j < CHUNK - 1) cur = pointAddAffine(cur[0], cur[1], stepPt[0], stepPt[1]);
        }
        const step128 = stepTable[CHUNK - 1];
        const dx = new Array(CHUNK - 1);
        const c = new Array(CHUNK - 1);

        let base = [startPt[0], startPt[1]];
        let idx = 0;
        while (idx < count) {
            out[idx] = [base[0], base[1]];
            const rem = Math.min(CHUNK - 1, count - idx - 1);
            if (rem <= 0) break;

            let fallback = (base[0] === 0n && base[1] === 0n);
            if (!fallback) {
                for (let j = 0; j < rem; j++) {
                    const diff = (stepTable[j][0] - base[0] + SECP_P) % SECP_P;
                    if (diff === 0n) { fallback = true; break; }
                    dx[j] = diff;
                    c[j] = (j === 0) ? diff : (c[j - 1] * diff) % SECP_P;
                }
            }
            if (fallback) {
                let sCur = base;
                for (let j = 0; j < rem; j++) {
                    sCur = pointAddAffine(sCur[0], sCur[1], stepPt[0], stepPt[1]);
                    out[idx + 1 + j] = sCur;
                }
            } else {
                let invAll = modInv(c[rem - 1], SECP_P);
                const bx = base[0], by = base[1];
                for (let j = rem - 1; j >= 0; j--) {
                    const invDx = (j === 0) ? invAll : (invAll * c[j - 1]) % SECP_P;
                    if (j > 0) invAll = (invAll * dx[j]) % SECP_P;
                    const sx = stepTable[j][0], sy = stepTable[j][1];
                    const lam = ((sy - by + SECP_P) * invDx) % SECP_P;
                    const nx = (lam * lam - bx - sx + 2n * SECP_P) % SECP_P;
                    const ny = (lam * (bx - nx + SECP_P) - by + SECP_P) % SECP_P;
                    out[idx + 1 + j] = [nx, ny];
                }
            }
            idx += CHUNK;
            if (idx < count) {
                base = pointAddAffine(base[0], base[1], step128[0], step128[1]);
            }
        }
        return out;
    }

    function scalarMul(gx, gy, k) {
        let rx = null, ry = null, ax = gx, ay = gy, n = k;
        while (n > 0n) {
            if (n & 1n) {
                if (rx === null) { rx = ax; ry = ay; }
                else { const r = pointAddAffine(rx, ry, ax, ay); rx = r[0]; ry = r[1]; }
            }
            n >>= 1n;
            if (n > 0n) {
                const d = pointAddAffine(ax, ay, ax, ay);
                ax = d[0]; ay = d[1];
            }
        }
        return [rx, ry];
    }

    function bigIntToU32x8(val, arr, offset) {
        let v = val;
        for (let i = 0; i < 8; i++) {
            arr[offset + i] = Number(v & 0xFFFFFFFFn);
            v >>= 32n;
        }
    }

    function bigIntToU32x8SoA(v, arr, itemIdx, stride) {
        let x = v;
        for (let i = 0; i < 8; i++) {
            arr[i * stride + itemIdx] = Number(x & 0xFFFFFFFFn);
            x >>= 32n;
        }
    }

    function hash160HexToU32x5(hexStr) {
        const clean = (hexStr || '').replace(/^0x/i, '').padStart(40, '0');
        const out = new Uint32Array(5);
        for (let i = 0; i < 5; i++) {
            out[i] = parseInt(clean.slice(i * 8, i * 8 + 8), 16) >>> 0;
        }
        return out;
    }

    function randomBigIntInRange(minVal, maxVal) {
        if (maxVal <= minVal) return minVal;
        const span = maxVal - minVal;
        const bits = span.toString(2).length;
        const bytes = Math.ceil(bits / 8);
        const buf = new Uint8Array(bytes);
        while (true) {
            crypto.getRandomValues(buf);
            let r = 0n;
            for (let i = 0; i < bytes; i++) r = (r << 8n) | BigInt(buf[i]);
            const mask = (1n << BigInt(bits)) - 1n;
            r &= mask;
            if (r <= span) return minVal + r;
        }
    }

    const GPU_PHI64 = 0x9E3779B97F4A7C15n;
    const GPU_PLASTIC64 = 0xC13FA9A902A6328Fn;

    function gpuBigGcd(a, b) {
        let x = a < 0n ? -a : a;
        let y = b < 0n ? -b : b;
        while (y !== 0n) { const t = x % y; x = y; y = t; }
        return x;
    }

    function gpuCoprimeStride(numBlocks, frac64) {
        if (numBlocks <= 2n) return 1n;
        let s = ((numBlocks * frac64) >> 64n) | 1n;
        if (s >= numBlocks) s = (s % numBlocks) | 1n;
        if (s < 1n) s = 1n;
        for (let tries = 0; tries < 128; tries++) {
            if (gpuBigGcd(s, numBlocks) === 1n) return s;
            s += 2n;
            if (s >= numBlocks) s = 1n;
        }
        return 1n;
    }

    function resolveGpuAlgoMode(cfg) {
        const alg = (cfg && cfg.selectedAlgorithm) ? String(cfg.selectedAlgorithm) : 'AUTO';
        switch (alg) {
            case 'NOVA_V2_FEISTEL':
            case 'ALIGNED_PERM':
            case 'FEISTEL_PRP':
                return { mode: 'FEISTEL_PRP', label: 'Feistel-PRP Blok (P±iG)', isBlockJump: true, preferGlv: false };
            case 'STEINHAUS_PRIME_HILBERT':
                return { mode: 'STEINHAUS_WEYL', label: 'Steinhaus Altın Asal Blok (P±iG)', isBlockJump: true, preferGlv: false };
            case 'ROBERTS_R_SEQUENCE':
                return { mode: 'ROBERTS_PLASTIC', label: 'Plastik Oran R_d Blok (P±iG)', isBlockJump: true, preferGlv: false };
            case 'HULL_DOBELL_LCG':
                return { mode: 'HULL_DOBELL', label: 'Hull-Dobell LCG Blok (P±iG)', isBlockJump: true, preferGlv: false };
            case 'SEQ_BLOCK_JUMP':
                return { mode: 'BLOCK_JUMP', label: 'Asal Sıçramalı Blok (P±iG)', isBlockJump: true, preferGlv: false };
            case 'GLV_6X_BIDIR':
            case 'NOVA_ORBIT_D6':
                return { mode: 'GLV_6X', label: 'GLV-6x / D6 Blok (P±iG)', isBlockJump: true, preferGlv: true };
            case 'SEQUENTIAL':
            case 'SEQ_HASH160_PM':
            case 'NOVA_V2_SIMD':
                return { mode: 'SEQUENTIAL', label: 'Ardışık Dilim (P±iG)', isBlockJump: false, preferGlv: false };
            default:
                return { mode: 'FEISTEL_PRP', label: 'Oto Feistel-PRP Blok (P±iG)', isBlockJump: true, preferGlv: false };
        }
    }

    function computeGpuBlockIndex(algoMode, stepIdx, numBlocks, seed64) {
        if (numBlocks <= 1n) return 0n;
        const idx = ((stepIdx % numBlocks) + numBlocks) % numBlocks;
        if (algoMode === 'FEISTEL_PRP') {
            return gpuFeistelPermute(idx, numBlocks, seed64);
        }
        if (algoMode === 'STEINHAUS_WEYL' || algoMode === 'GLV_6X') {
            const stride = gpuCoprimeStride(numBlocks, GPU_PHI64);
            const off = seed64 % numBlocks;
            return (off + (idx * stride) % numBlocks) % numBlocks;
        }
        if (algoMode === 'ROBERTS_PLASTIC') {
            const stride = gpuCoprimeStride(numBlocks, GPU_PLASTIC64);
            const off = (seed64 ^ 0x517CC1B727220A95n) % numBlocks;
            return (off + (idx * stride) % numBlocks) % numBlocks;
        }
        if (algoMode === 'BLOCK_JUMP') {
            const stride = gpuCoprimeStride(numBlocks, 0x13B13B13B13B13B1n);
            const off = (seed64 ^ 0x94D049BB133111EBn) % numBlocks;
            return (off + (idx * stride) % numBlocks) % numBlocks;
        }
        if (algoMode === 'HULL_DOBELL') {
            const bits = BigInt(Math.max(2, (numBlocks - 1n).toString(2).length));
            const mask = (1n << bits) - 1n;
            const a = 0x5851F42D4C957F2Dn;
            const c = (seed64 | 1n) & mask;
            let x = (idx * a + c) & mask;
            for (let tries = 0; tries < 64 && x >= numBlocks; tries++) {
                x = (x * a + c) & mask;
            }
            return x < numBlocks ? x : (x % numBlocks);
        }
        return idx;
    }

    function isSolvedPuzzleIdWebGpu(idOrKey) {
        try {
            const raw = String(idOrKey || '').split('|')[0].trim();
            if (!raw || raw.toLowerCase() === 'ilave') return false;
            const pidNum = parseInt(raw, 10);
            if (!Number.isFinite(pidNum) || pidNum < 1) return false;
            if (typeof window !== 'undefined' && Array.isArray(window.ALL_PUZZLES)) {
                const pz = window.ALL_PUZZLES.find(p => Number(p.id) === pidNum);
                if (pz && String(pz.status || '').toUpperCase() === 'SOLVED') return true;
            }
            return (pidNum <= 70) || (pidNum <= 135 && pidNum % 5 === 0);
        } catch (_) {
            return false;
        }
    }

    // ==================== UNIFIED CPU+GPU WORK-STEALING COORDINATOR ====================
    // Tek atomik sayaç (nextSuperIdx) üzerinden GPU'ya tam süper-blok (268.4M anahtar),
    // CPU worker'lara ise CPU'ya ayrılmış süper-bloktan 1/16 dilimler (16.7M anahtar) dağıtır.
    // Matematiksel %0 çakışma + hız farkına göre otomatik yük dengeleme + localStorage kalıcılığı.
    class SiriusHybridWorkQueue {
        constructor(targetId, minK, maxK, cfg) {
            this.targetId = String(targetId || '0');
            this.persistAllowed = !isSolvedPuzzleIdWebGpu(this.targetId) && !(cfg && cfg.persistCkpt === false);
            this.minK = minK;
            this.maxK = maxK;
            this.rangeLen = maxK >= minK ? (maxK - minK + 1n) : 1n;
            const info = resolveGpuAlgoMode(cfg);
            this.algoMode = info.mode;
            this.algoLabel = info.label;
            this.subSlicesPerSuper = 4;
            this.cpuSliceKeys = 4194304n; // 2^22 (~4.19M anahtar)
            this.superBlockKeys = this.cpuSliceKeys * BigInt(this.subSlicesPerSuper); // 2^24 (~16.77M anahtar)
            this.numSuperBlocks = this.rangeLen / this.superBlockKeys;
            this.enabled = this.numSuperBlocks >= 2n;

            let seed64 = 0n;
            if (cfg && cfg.sessionSeedHex) {
                try { seed64 = BigInt('0x' + String(cfg.sessionSeedHex).replace(/[^0-9a-f]/gi, '').slice(-16).padStart(1, '0')); } catch (_) { seed64 = 0n; }
            }
            this.seed64 = seed64 ^ (minK & 0xFFFFFFFFFFFFFFFFn);
            this.storageKey = 'SIRIUS_HYBRID_QUEUE_V1';
            this.sig = this.targetId + '|' + minK.toString(16) + '|' + maxK.toString(16) + '|' + this.algoMode + '|16M';

            this.nextSuperIdx = 0n;
            this._gpuReportedCycle = 0n;
            this._cpuSuperMin = null;
            this._cpuSuperMax = null;
            this._cpuSubIdx = this.subSlicesPerSuper;
            this.gpuBlocks = 0;
            this.cpuSlices = 0;
            this._lastSaveMs = 0;
            this._load();
            if (this.numSuperBlocks > 0n && this.nextSuperIdx >= this.numSuperBlocks) {
                this._gpuReportedCycle = this.nextSuperIdx / this.numSuperBlocks;
            }
        }

        _load() {
            if (!this.persistAllowed) return;
            try {
                if (typeof localStorage === 'undefined') return;
                const raw = localStorage.getItem(this.storageKey);
                if (!raw) return;
                const doc = JSON.parse(raw);
                if (doc && doc.v === 1 && doc.m && doc.m[this.sig]) {
                    const entry = doc.m[this.sig];
                    if (entry && entry.idx !== undefined) {
                        const savedIdx = BigInt(entry.idx);
                        if (savedIdx >= 0n) this.nextSuperIdx = savedIdx;
                    }
                }
            } catch (_) {}
        }

        flush(force = false) {
            if (!this.persistAllowed) return;
            const now = Date.now();
            if (!force && (now - this._lastSaveMs) < 3000) return;
            this._lastSaveMs = now;
            try {
                if (typeof localStorage === 'undefined') return;
                let doc = { v: 1, m: {} };
                const raw = localStorage.getItem(this.storageKey);
                if (raw) {
                    const parsed = JSON.parse(raw);
                    if (parsed && parsed.v === 1 && parsed.m && typeof parsed.m === 'object') doc = parsed;
                }
                for (const k of Object.keys(doc.m)) {
                    if (isSolvedPuzzleIdWebGpu(k)) delete doc.m[k];
                }
                doc.m[this.sig] = { idx: this.nextSuperIdx.toString(), t: now };
                const keys = Object.keys(doc.m);
                if (keys.length > 64) {
                    keys.sort((a, b) => ((doc.m[a] && doc.m[a].t) || 0) - ((doc.m[b] && doc.m[b].t) || 0));
                    for (let i = 0; i < keys.length - 64; i++) delete doc.m[keys[i]];
                }
                localStorage.setItem(this.storageKey, JSON.stringify(doc));
            } catch (_) {}
        }

        _allocNextSuperBlock() {
            const seqIdx = this.nextSuperIdx;
            this.nextSuperIdx = seqIdx + 1n;
            const permB = computeGpuBlockIndex(this.algoMode, seqIdx, this.numSuperBlocks, this.seed64);
            const bMin = this.minK + permB * this.superBlockKeys;
            let bMax = bMin + this.superBlockKeys - 1n;
            if (bMax > this.maxK) bMax = this.maxK;
            this.flush(false);
            return { seqIdx, permB, minK: bMin, maxK: bMax };
        }

        claimGpuBlock() {
            if (!this.enabled) return null;
            const b = this._allocNextSuperBlock();
            this.gpuBlocks++;
            const newCycle = (this.numSuperBlocks > 0n) ? (this.nextSuperIdx / this.numSuperBlocks) : 0n;
            let wrapped = false;
            if (newCycle > this._gpuReportedCycle) {
                this._gpuReportedCycle = newCycle;
                wrapped = true;
            }
            return {
                minK: b.minK,
                maxK: b.maxK,
                minHex: b.minK.toString(16),
                maxHex: b.maxK.toString(16),
                superIdx: b.seqIdx,
                numSuperBlocks: this.numSuperBlocks,
                wrapped: wrapped,
                blockId: b.permB,
                size: b.maxK - b.minK + 1n
            };
        }

        getCycleProgress() {
            if (!this.enabled || this.numSuperBlocks <= 0n || this.nextSuperIdx <= 0n) return 0;
            const rem = this.nextSuperIdx % this.numSuperBlocks;
            if (rem === 0n) return 0.99;
            return Math.min(0.999, Math.max(0, Number((rem * 10000n) / this.numSuperBlocks) / 10000));
        }

        claimCpuSlice() {
            if (!this.enabled) return null;
            if (this._cpuSuperMin === null || this._cpuSubIdx >= this.subSlicesPerSuper) {
                const b = this._allocNextSuperBlock();
                this._cpuSuperMin = b.minK;
                this._cpuSuperMax = b.maxK;
                this._cpuSubIdx = 0;
            }
            const sub = BigInt(this._cpuSubIdx);
            this._cpuSubIdx++;
            const sMin = this._cpuSuperMin + sub * this.cpuSliceKeys;
            let sMax = sMin + this.cpuSliceKeys - 1n;
            if (sMax > this._cpuSuperMax) sMax = this._cpuSuperMax;
            this.cpuSlices++;
            return {
                minK: sMin,
                maxK: sMax,
                minHex: sMin.toString(16),
                maxHex: sMax.toString(16),
                size: sMax >= sMin ? (sMax - sMin + 1n) : 1n
            };
        }

        getStats() {
            return {
                enabled: this.enabled,
                algoMode: this.algoMode,
                algoLabel: this.algoLabel,
                gpuBlocks: this.gpuBlocks,
                cpuSlices: this.cpuSlices,
                nextSuperIdx: this.nextSuperIdx.toString(),
                totalSuperBlocks: this.numSuperBlocks.toString()
            };
        }
    }

    function gpuVanDerCorput32(n) {
        let x = (Number(n) >>> 0);
        let r = 0;
        for (let b = 0; b < 32; b++) {
            r = (r << 1) | (x & 1);
            x >>>= 1;
        }
        return (r >>> 0);
    }

    function gpuFeistelRoundF(val, rk, mask) {
        let z = (val ^ rk) & 0xFFFFFFFFFFFFFFFFn;
        z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & 0xFFFFFFFFFFFFFFFFn;
        z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & 0xFFFFFFFFFFFFFFFFn;
        return ((z ^ (z >> 31n)) & 0xFFFFFFFFFFFFFFFFn) & mask;
    }

    function gpuFeistelPermute(idx, B, seed64) {
        if (B <= 1n) return 0n;
        const bits = (B - 1n).toString(2).length;
        const halfBits = Math.max(1, Math.ceil(bits / 2));
        const halfMask = (1n << BigInt(halfBits)) - 1n;
        const hShift = BigInt(halfBits);
        const rk = [
            (seed64 ^ 0x6A09E667F3BCC908n) & 0xFFFFFFFFFFFFFFFFn,
            (seed64 ^ 0xBB67AE8584CAA73Bn) & 0xFFFFFFFFFFFFFFFFn,
            (seed64 ^ 0x3C6EF372FE94F82Bn) & 0xFFFFFFFFFFFFFFFFn,
            (seed64 ^ 0xA54FF53A5F1D36F1n) & 0xFFFFFFFFFFFFFFFFn
        ];
        let x = ((idx % B) + B) % B;
        do {
            let L = (x >> hShift) & halfMask, R = x & halfMask;
            for (let r = 0; r < 4; r++) {
                let f;
                if (halfBits <= 64) {
                    f = gpuFeistelRoundF(R, rk[r], halfMask);
                } else {
                    const lo = gpuFeistelRoundF(R & 0xFFFFFFFFFFFFFFFFn, rk[r], 0xFFFFFFFFFFFFFFFFn);
                    const hi = gpuFeistelRoundF(((R >> 64n) & 0xFFFFFFFFFFFFFFFFn) ^ lo, rk[r] ^ 0x9E3779B97F4A7C15n, 0xFFFFFFFFFFFFFFFFn);
                    f = ((hi << 64n) | lo) & halfMask;
                }
                const nL = R; R = L ^ f; L = nL;
            }
            x = (L << hShift) | R;
        } while (x >= B);
        return x;
    }

    function gpuRobertsR4Offset(idxBig, widthBig, seed64) {
        if (widthBig <= 1n) return 0n;
        const idx = Number((idxBig & 0x3FFFFFFFn) + 1n);
        const s0 = (Number(seed64 & 0xFFFFn) + 0.5) / 65536.0;
        const s1 = (Number((seed64 >> 16n) & 0xFFFFn) + 0.5) / 65536.0;
        const s2 = (Number((seed64 >> 32n) & 0xFFFFn) + 0.5) / 65536.0;
        const s3 = (Number((seed64 >> 48n) & 0xFFFFn) + 0.5) / 65536.0;
        const u0 = (s0 + idx * 0.8191725133961644) % 1.0;
        const u1 = (s1 + idx * 0.6710436067037893) % 1.0;
        const u2 = (s2 + idx * 0.5497004779019703) % 1.0;
        const u3 = (s3 + idx * 0.4502995220980297) % 1.0;
        const S32 = 4294967296.0;
        const f128 = (BigInt(Math.floor(u0 * S32)) << 96n)
            | (BigInt(Math.floor(u1 * S32)) << 64n)
            | (BigInt(Math.floor(u2 * S32)) << 32n)
            | BigInt(Math.floor(u3 * S32));
        return (f128 * widthBig) >> 128n;
    }

    function gpuFano7Offset(idxBig, widthBig, seed64) {
        if (widthBig <= 1n) return 0n;
        const idx = Number((idxBig & 0x3FFFFFFFn) + 1n);
        let h = (seed64 ^ 0x46414E4F37443135n ^ (BigInt(idx) * 0x9E3779B97F4A7C15n)) & 0xFFFFFFFFFFFFFFFFn;
        const S32 = 4294967296.0;
        const a7 = [0.91159234, 0.83100060, 0.75753378, 0.69056202, 0.62951105, 0.57385745, 0.52312406];
        const fanoTriples = [[0,1,3],[1,2,4],[2,3,5],[3,4,6],[4,5,0],[5,6,1],[6,0,2]];
        let f224 = 0n;
        for (let k = 0; k < 7; k++) {
            h = (h + 0x9E3779B97F4A7C15n) & 0xFFFFFFFFFFFFFFFFn;
            let z = h;
            z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & 0xFFFFFFFFFFFFFFFFn;
            z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & 0xFFFFFFFFFFFFFFFFn;
            z = (z ^ (z >> 31n)) & 0xFFFFFFFFFFFFFFFFn;
            const tr = fanoTriples[k];
            const aMix = (a7[tr[0]] + 0.5 * a7[tr[1]] + 0.25 * a7[tr[2]]) % 1.0;
            const u = ((Number(z & 0xFFFFFFFFn) / S32) + idx * aMix) % 1.0;
            f224 = (f224 << 32n) | BigInt(Math.floor(u * S32));
        }
        return (f224 * widthBig) >> 224n;
    }

    function gpuTwin26Offset(idxBig, widthBig, seed64) {
        if (widthBig <= 1n) return 0n;
        const idx = Number((idxBig & 0x3FFFFFFFn) + 1n);
        let h = (seed64 ^ 0x5457494E32364437n ^ (BigInt(idx) * 0x9E3779B97F4A7C15n)) & 0xFFFFFFFFFFFFFFFFn;
        const S32 = 4294967296.0;
        const phi26 = 1.0265048941462673;
        let f224 = 0n;
        for (let k = 0; k < 7; k++) {
            h = (h + 0x9E3779B97F4A7C15n) & 0xFFFFFFFFFFFFFFFFn;
            let z = h;
            z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & 0xFFFFFFFFFFFFFFFFn;
            z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & 0xFFFFFFFFFFFFFFFFn;
            z = (z ^ (z >> 31n)) & 0xFFFFFFFFFFFFFFFFn;
            const aMix = (Math.pow(phi26, -(20 + k)) + 0.5 * Math.pow(phi26, -(1 + ((k * 3) % 19))) + 0.25 * Math.pow(phi26, -(1 + ((k * 7 + 5) % 19)))) % 1.0;
            const u = ((Number(z & 0xFFFFFFFFn) / S32) + idx * aMix) % 1.0;
            f224 = (f224 << 32n) | BigInt(Math.floor(u * S32));
        }
        return (f224 * widthBig) >> 224n;
    }

    function gpuLee19Offset(idxBig, widthBig, seed64) {
        if (widthBig <= 1n) return 0n;
        const idx = Number((idxBig & 0x3FFFFFFFn) + 1n);
        let h = (seed64 ^ 0x4C45453139443339n ^ (BigInt(idx) * 0x9E3779B97F4A7C15n)) & 0xFFFFFFFFFFFFFFFFn;
        const S32 = 4294967296.0;
        const a19 = [0.9650705, 0.8988673, 0.8091234, 0.6798512];
        let f128 = 0n;
        for (let q = 0; q < 4; q++) {
            h = (h + 0x9E3779B97F4A7C15n) & 0xFFFFFFFFFFFFFFFFn;
            let z = h;
            z = ((z ^ (z >> 30n)) * 0xBF58476D1CE4E5B9n) & 0xFFFFFFFFFFFFFFFFn;
            z = ((z ^ (z >> 27n)) * 0x94D049BB133111EBn) & 0xFFFFFFFFFFFFFFFFn;
            z = (z ^ (z >> 31n)) & 0xFFFFFFFFFFFFFFFFn;
            const u = ((Number(z & 0xFFFFFFFFn) / S32) + idx * a19[q]) % 1.0;
            f128 = (f128 << 32n) | BigInt(Math.floor(u * S32));
        }
        return (f128 * widthBig) >> 128n;
    }

    function computeWebGpuAnchorBase(cfg, minK, maxK, keysPerDisp, isSmallRange, dynStepOpt = 0) {
        const rangeLen = maxK >= minK ? (maxK - minK + 1n) : 1n;
        const safeMaxK = (maxK >= minK && (maxK - minK) >= BigInt(keysPerDisp)) ? (maxK - BigInt(keysPerDisp)) : minK;
        const totalW = Math.max(1, Number((cfg && cfg.totalWorkers) || 1));
        const gpuSlot = BigInt(totalW);
        const totalSlots = gpuSlot + 1n;
        const stdStrat = (cfg && cfg.stdBaseStrategy) ? String(cfg.stdBaseStrategy) : 'START_0';
        const stdRatio = (cfg && typeof cfg.stdAlgorithmStartOffsetRatio === 'number') ? cfg.stdAlgorithmStartOffsetRatio : 0.0;
        const tabIdx = BigInt(Math.max(0, Number((cfg && cfg.tabIndex) || 0)));
        const totalTabs = BigInt(Math.max(1, Number((cfg && cfg.totalTabs) || 1)));
        const epoch = BigInt(Math.max(0, Number((cfg && cfg.seedEpoch) || 0)));

        let seed64 = 0n;
        if (cfg && cfg.sessionSeedHex) {
            try { seed64 = BigInt('0x' + String(cfg.sessionSeedHex).replace(/[^0-9a-f]/gi, '').slice(-16).padStart(1, '0')); } catch (_) { seed64 = 0n; }
        }

        let candidate = null;
        const selAlgo = (cfg && cfg.selectedAlgorithm) ? String(cfg.selectedAlgorithm) : '';
        const isDefaultStartStrat = (stdStrat === 'START_0' || !stdStrat);
        if ((stdStrat === 'TENSOR_4D' || stdRatio === -10.0) && !isSmallRange) {
            // 🧊🌌 v241 4B Roberts-R4 (phi_4^5 = phi_4 + 1) çok-ölçekli WebGPU çapa & makro-blok dağıtımı
            const blockSz = BigInt(Math.max(1, keysPerDisp)) * 16n;
            const numBlocks = rangeLen / blockSz;
            const r4Idx = (epoch * totalTabs * totalSlots) + (tabIdx * totalSlots) + gpuSlot + BigInt(Math.max(0, Number(dynStepOpt) || 0));
            const r4Seed = (seed64 ^ (minK & 0xFFFFFFFFFFFFFFFFn)) & 0xFFFFFFFFFFFFFFFFn;
            if (numBlocks >= 2n) {
                const blk = gpuRobertsR4Offset(r4Idx, numBlocks, r4Seed);
                candidate = minK + blk * blockSz;
            } else {
                candidate = minK + gpuRobertsR4Offset(r4Idx, rangeLen, r4Seed);
            }
        } else if ((stdStrat === 'FANO_7D' || stdRatio === -12.0) && !isSmallRange) {
            // 💠🌌 v253 7B Fano-R7 (PG(2,2) 7-üçlü) çok-ölçekli WebGPU çapa & makro-blok dağıtımı
            const blockSz = BigInt(Math.max(1, keysPerDisp)) * 16n;
            const numBlocks = rangeLen / blockSz;
            const fIdx = (epoch * totalTabs * totalSlots) + (tabIdx * totalSlots) + gpuSlot + BigInt(Math.max(0, Number(dynStepOpt) || 0));
            const fSeed = (seed64 ^ (minK & 0xFFFFFFFFFFFFFFFFn)) & 0xFFFFFFFFFFFFFFFFn;
            if (numBlocks >= 2n) {
                const blk = gpuFano7Offset(fIdx, numBlocks, fSeed);
                candidate = minK + blk * blockSz;
            } else {
                candidate = minK + gpuFano7Offset(fIdx, rangeLen, fSeed);
            }
        } else if ((stdStrat === 'TWIN_26D' || stdRatio === -13.0) && !isSmallRange) {
            // ♊🌌 v254 26B İkizkod (7+19 · CRT-133) çok-ölçekli WebGPU çapa & makro-blok dağıtımı
            const blockSz = BigInt(Math.max(1, keysPerDisp)) * 16n;
            const numBlocks = rangeLen / blockSz;
            const twIdx = (epoch * totalTabs * totalSlots) + (tabIdx * totalSlots) + gpuSlot + BigInt(Math.max(0, Number(dynStepOpt) || 0));
            const twSeed = (seed64 ^ (minK & 0xFFFFFFFFFFFFFFFFn)) & 0xFFFFFFFFFFFFFFFFn;
            if (numBlocks >= 2n) {
                const blk = gpuTwin26Offset(twIdx, numBlocks, twSeed);
                candidate = minK + blk * blockSz;
            } else {
                candidate = minK + gpuTwin26Offset(twIdx, rangeLen, twSeed);
            }
        } else if ((stdStrat === 'LEE_19D' || stdRatio === -11.0) && !isSmallRange) {
            // ✴️🌌 v242 19B Lee-Kafes çok-ölçekli WebGPU çapa & makro-blok dağıtımı
            const blockSz = BigInt(Math.max(1, keysPerDisp)) * 16n;
            const numBlocks = rangeLen / blockSz;
            const lIdx = (epoch * totalTabs * totalSlots) + (tabIdx * totalSlots) + gpuSlot + BigInt(Math.max(0, Number(dynStepOpt) || 0));
            const lSeed = (seed64 ^ (minK & 0xFFFFFFFFFFFFFFFFn)) & 0xFFFFFFFFFFFFFFFFn;
            if (numBlocks >= 2n) {
                const blk = gpuLee19Offset(lIdx, numBlocks, lSeed);
                candidate = minK + blk * blockSz;
            } else {
                candidate = minK + gpuLee19Offset(lIdx, rangeLen, lSeed);
            }
        } else if ((stdStrat === 'SEQ_BLOCK_PERM' || stdRatio === -8.0 || selAlgo === 'FEISTEL_PRP' || (isDefaultStartStrat && selAlgo === 'NOVA_V2_FEISTEL')) && !isSmallRange) {
            // 🔐⚡ WebGPU BLOK ARDIŞIK BİİJEKSİYON (FEISTEL-PRP / NOVA_V2_FEISTEL): Bloklar arası 4-tur Feistel permütasyonu (%0 tekrar)
            const blockSz = BigInt(Math.max(1, keysPerDisp)) * 16n;
            const numBlocks = rangeLen / blockSz;
            if (numBlocks >= 2n) {
                const idx = (epoch * totalTabs * totalSlots) + (tabIdx * totalSlots) + gpuSlot + BigInt(Math.max(0, Number(dynStepOpt) || 0));
                const permB = gpuFeistelPermute(idx, numBlocks, seed64 ^ (minK & 0xFFFFFFFFFFFFFFFFn));
                candidate = minK + permB * blockSz;
            }
        } else if (isDefaultStartStrat && !isSmallRange && (
            selAlgo === 'STEINHAUS_PRIME_HILBERT' || selAlgo === 'ROBERTS_R_SEQUENCE' ||
            selAlgo === 'HULL_DOBELL_LCG' || selAlgo === 'ALIGNED_PERM' ||
            selAlgo === 'SEQ_BLOCK_JUMP' || selAlgo === 'NOVA_ORBIT_D6'
        )) {
            const blockSz = BigInt(Math.max(1, keysPerDisp)) * 16n;
            const numBlocks = rangeLen / blockSz;
            if (numBlocks >= 2n) {
                const bIdx = (epoch * totalTabs * totalSlots) + (tabIdx * totalSlots) + gpuSlot + BigInt(Math.max(0, Number(dynStepOpt) || 0));
                let permB = 0n;
                if (selAlgo === 'STEINHAUS_PRIME_HILBERT' || selAlgo === 'NOVA_ORBIT_D6') {
                    // Steinhaus Altın-Oran Weyl dizisi (3-Mesafe Teoremi: minimum kör nokta)
                    const frac = (((bIdx + 1n) * GPU_PHI64) + seed64) & 0xFFFFFFFFFFFFFFFFn;
                    permB = (numBlocks * frac) >> 64n;
                } else if (selAlgo === 'ROBERTS_R_SEQUENCE') {
                    // Plastik Oran (1 / rho, rho ≈ 1.3247179572) harmonik Weyl dizisi
                    const PLASTIC_INV64 = 0xC13FA9A902A6328Fn;
                    const frac = (((bIdx + 1n) * PLASTIC_INV64) + seed64) & 0xFFFFFFFFFFFFFFFFn;
                    permB = (numBlocks * frac) >> 64n;
                } else if (selAlgo === 'HULL_DOBELL_LCG') {
                    // Hull-Dobell tam çevrim 64-bit LCG permütasyonu
                    const h = ((((bIdx ^ seed64) * 6364136223846793005n) + 1442695040888963407n) & 0xFFFFFFFFFFFFFFFFn);
                    permB = (numBlocks * h) >> 64n;
                } else if (selAlgo === 'ALIGNED_PERM') {
                    // Van der Corput bit-tersleme hizalı permütasyon
                    const vdc = BigInt(gpuVanDerCorput32(Number((bIdx & 0xFFFFFFFFn)) + 1));
                    permB = (numBlocks * vdc) >> 32n;
                } else {
                    // SEQ_BLOCK_JUMP: asal sıçramalı blok tarama
                    permB = ((bIdx * 2654435761n) + (seed64 % numBlocks)) % numBlocks;
                }
                candidate = minK + permB * blockSz;
            }
        }
        if (candidate !== null) {
            // Feistel-PRP çapa belirlendi
        } else if (stdStrat === 'DYNAMIC' || stdRatio === -7.0) {
            const dynSlots = totalTabs * totalSlots;
            const dynSlotIdx = tabIdx * totalSlots + gpuSlot;
            const stepBig = BigInt(Math.max(0, Number(dynStepOpt) || 0));
            const phase = Number(stepBig % 3n);
            const phaseCycle = stepBig / 3n;
            const globalRound = epoch + stepBig;
            if (phase === 0) {
                const vdcIdx = Number(((epoch + phaseCycle) * dynSlots + dynSlotIdx + 1n) & 0xFFFFFFFFn) || 1;
                const frac = BigInt(gpuVanDerCorput32(vdcIdx));
                candidate = minK + ((rangeLen * frac) >> 32n);
            } else if (phase === 1) {
                const wIdx = (epoch + phaseCycle) * dynSlots + dynSlotIdx + 1n;
                const frac = ((wIdx * GPU_PHI64) + (seed64 * 0xBF58476D1CE4E5B9n)) & 0xFFFFFFFFFFFFFFFFn;
                candidate = minK + ((rangeLen * frac) >> 64n);
            } else {
                const x = (seed64 ^ 0xD6E8FEB86659FD93n ^ (globalRound * GPU_PHI64) ^ ((dynSlotIdx + phaseCycle * totalSlots) * 0x94D049BB133111EBn)) & 0xFFFFFFFFFFFFFFFFn;
                const x2 = (x * 0xBF58476D1CE4E5B9n) & 0xFFFFFFFFFFFFFFFFn;
                const r128 = (x << 64n) | x2;
                candidate = minK + ((rangeLen * r128) >> 128n);
            }
        } else if (stdStrat === 'MSB9_EMP83' || stdRatio === -9.0) {
            // 🧬 83-Anahtar Ampirik Profili: Q10–Q90 (%13.7–%82.9) çekirdek bandı (%80) + tam uzay (%20) + MSB-9 (bit n-10 = 0) hizalama
            let h = (seed64 ^ 0x51A10583A9B7C3D1n ^ ((epoch + BigInt(Math.max(0, Number(dynStepOpt) || 0))) * GPU_PHI64) ^ ((tabIdx * totalSlots + gpuSlot) * 0x94D049BB133111EBn)) & 0xFFFFFFFFFFFFFFFFn;
            h = ((h ^ (h >> 30n)) * 0xBF58476D1CE4E5B9n) & 0xFFFFFFFFFFFFFFFFn;
            h = ((h ^ (h >> 27n)) * 0x94D049BB133111EBn) & 0xFFFFFFFFFFFFFFFFn;
            h = (h ^ (h >> 31n)) & 0xFFFFFFFFFFFFFFFFn;
            const inCore = (Number(h & 0xFFn) % 5) !== 0;
            const bandMinPpm = inCore ? 137000n : 0n;
            const bandSpanPpm = inCore ? 692000n : 1000000n;
            const fracPpm = bandMinPpm + ((h >> 8n) % bandSpanPpm);
            let cand = minK + ((rangeLen * fracPpm) / 1000000n) + ((h * ((rangeLen / 1000000n) || 1n)) >> 64n);
            if (cand > maxK) cand = maxK;
            const msbBit = maxK.toString(2).length - 1;
            if (msbBit >= 9) {
                const cleared = cand & ~(1n << BigInt(msbBit - 9));
                if (cleared >= minK && cleared <= maxK) cand = cleared;
            }
            candidate = cand;
        } else if (stdStrat === 'HEX_FREQ_FULL' || stdRatio === -3.0) {
            const x = (seed64 ^ 0xD6E8FEB86659FD93n ^ (epoch * GPU_PHI64) ^ (gpuSlot * 0x94D049BB133111EBn)) & 0xFFFFFFFFFFFFFFFFn;
            const x2 = (x * 0xBF58476D1CE4E5B9n) & 0xFFFFFFFFFFFFFFFFn;
            const r128 = (x << 64n) | x2;
            candidate = minK + ((rangeLen * r128) >> 128n);
        } else if (stdRatio > 0.0 && stdRatio < 1.0) {
            const ratioOff = (rangeLen * BigInt(Math.round(stdRatio * 1000000))) / 1000000n;
            const gpuSlice = (rangeLen / totalSlots) * gpuSlot;
            candidate = minK + ((ratioOff + gpuSlice) % rangeLen);
        }

        if (candidate === null) {
            if (isSmallRange) {
                const startAtMid = rangeLen > BigInt(keysPerDisp);
                candidate = startAtMid ? (minK + (rangeLen >> 1n)) : minK;
            } else {
                const sliceLen = rangeLen / totalSlots;
                const sliceMin = minK + sliceLen * gpuSlot;
                const sliceMax = (sliceMin + sliceLen - BigInt(keysPerDisp)) <= maxK ? (sliceMin + sliceLen - BigInt(keysPerDisp)) : safeMaxK;
                if (sliceMax >= sliceMin) {
                    const randOff = randomBigIntInRange(sliceMin, sliceMax);
                    const mixOff = seed64 > 0n ? ((seed64 ^ (epoch * GPU_PHI64)) % (sliceMax - sliceMin + 1n)) : 0n;
                    candidate = sliceMin + (((randOff - sliceMin) + mixOff) % (sliceMax - sliceMin + 1n));
                } else {
                    candidate = randomBigIntInRange(minK, safeMaxK);
                }
            }
        }

        if (candidate < minK) candidate = minK;
        if (candidate > safeMaxK) candidate = safeMaxK;
        return candidate;
    }

    function resolveWebGpuTargetCursor(cursorMap, tgtKey, cfg, minK, maxK, keysPerDisp, isSmallRange, isDynamicMode, gpuDynDwellMs, nowMs, sanitizeAnchorBase) {
        const saved = cursorMap ? cursorMap.get(tgtKey) : null;
        if (isDynamicMode) {
            const curDynStep = saved ? (saved.dynStep || 0) : 0;
            const curDynElapsed = saved ? (saved.dynElapsedMs || 0) : 0;
            if (saved && saved.anchorBase !== null && saved.anchorBase >= minK && saved.anchorBase <= maxK && curDynElapsed < gpuDynDwellMs) {
                return {
                    anchorBase: sanitizeAnchorBase(saved.anchorBase),
                    wrappedToStart: Boolean(saved.wrappedToStart),
                    startAtMid: Boolean(saved.startAtMid),
                    dynStep: curDynStep,
                    anchorStartMs: nowMs - curDynElapsed,
                    resumed: true
                };
            }
            const base = sanitizeAnchorBase(computeWebGpuAnchorBase(cfg, minK, maxK, keysPerDisp, isSmallRange, curDynStep));
            return {
                anchorBase: base,
                wrappedToStart: false,
                startAtMid: Boolean(isSmallRange && base > minK),
                dynStep: curDynStep,
                anchorStartMs: nowMs,
                resumed: false
            };
        }
        if (saved && saved.anchorBase !== null && saved.anchorBase >= minK && saved.anchorBase <= maxK) {
            return {
                anchorBase: sanitizeAnchorBase(saved.anchorBase),
                wrappedToStart: Boolean(saved.wrappedToStart),
                startAtMid: Boolean(saved.startAtMid),
                dynStep: 0,
                anchorStartMs: nowMs,
                resumed: true
            };
        }
        const base = sanitizeAnchorBase(computeWebGpuAnchorBase(cfg, minK, maxK, keysPerDisp, isSmallRange, 0));
        return {
            anchorBase: base,
            wrappedToStart: false,
            startAtMid: Boolean(isSmallRange && base > minK),
            dynStep: 0,
            anchorStartMs: nowMs,
            resumed: false
        };
    }

    function saveWebGpuTargetCursor(cursorMap, tgtKey, info) {
        if (!cursorMap) return;
        if (cursorMap.size >= 256) cursorMap.clear();
        if (info.hitDynDwell) {
            cursorMap.set(tgtKey, {
                anchorBase: null,
                wrappedToStart: false,
                startAtMid: false,
                dynStep: (info.dynStep || 0) + 1,
                dynElapsedMs: 0
            });
            return;
        }
        if (info.hitRangeEnd) {
            cursorMap.set(tgtKey, {
                anchorBase: info.isDynamicMode ? null : info.sanitizeAnchorBase(info.minK),
                wrappedToStart: false,
                startAtMid: false,
                dynStep: info.isDynamicMode ? ((info.dynStep || 0) + 1) : 0,
                dynElapsedMs: 0
            });
            return;
        }
        cursorMap.set(tgtKey, {
            anchorBase: info.sanitizeAnchorBase(info.anchorBase),
            wrappedToStart: Boolean(info.wrappedToStart),
            startAtMid: Boolean(info.startAtMid),
            dynStep: info.dynStep || 0,
            dynElapsedMs: Math.max(0, info.dynElapsedMs || 0)
        });
    }

    function resolveWebGpuScanPlan(cfg) {
        const customList = (cfg && Array.isArray(cfg.customHash160List)) ? cfg.customHash160List : [];
        const hasCustomBloom = customList.length > 0;
        let targets = [];
        if (cfg && cfg.isCircularMode && Array.isArray(cfg.unsolvedList) && cfg.unsolvedList.length > 0) {
            targets = cfg.unsolvedList.filter(p => p && (p.targetHash160 || hasCustomBloom));
        } else if (cfg && cfg.activeTarget && (cfg.activeTarget.targetHash160 || hasCustomBloom)) {
            targets = [cfg.activeTarget];
        }
        const unsolvedBloom = [];
        if (targets.length > 0 && cfg && Array.isArray(cfg.unsolvedList) && cfg.unsolvedList.length > 1) {
            const singleTargetOnly = (!cfg.isCircularMode && targets.length === 1);
            const activeTgt = singleTargetOnly ? targets[0] : null;
            const activeTgtUncomp = Boolean(activeTgt && activeTgt.isUncompressed);
            const activeTgtH160 = activeTgt ? String(activeTgt.targetHash160 || '').toLowerCase() : '';
            const activeMin = activeTgt ? BigInt('0x' + (activeTgt.start || '1').replace(/^0x/i, '')) : 0n;
            const activeMax = activeTgt ? BigInt('0x' + (activeTgt.end || '1').replace(/^0x/i, '')) : SECP_N;
            for (let ui = 0; ui < cfg.unsolvedList.length; ui++) {
                const up = cfg.unsolvedList[ui];
                if (!up || !up.targetHash160) continue;
                if (Boolean(up.isUncompressed) !== activeTgtUncomp) continue;
                if (singleTargetOnly) {
                    if (String(up.targetHash160).toLowerCase() === activeTgtH160) continue;
                    try {
                        const uStart = BigInt('0x' + (up.start || '1').replace(/^0x/i, ''));
                        const uEnd = BigInt('0x' + (up.end || '1').replace(/^0x/i, ''));
                        if (uEnd < activeMin || uStart > activeMax) continue;
                    } catch (_) {}
                }
                unsolvedBloom.push(up.targetHash160);
            }
        }
        const combinedBloomList = hasCustomBloom
            ? (unsolvedBloom.length > 0 ? customList.concat(unsolvedBloom) : customList)
            : unsolvedBloom;
        return { targets, customList, hasCustomBloom, unsolvedBloom, combinedBloomList };
    }

    function decodeWebGpuGlvSubKey(baseKey, subKind) {
        const baseMod = baseKey % SECP_N;
        if (subKind === 1) return baseMod === 0n ? 0n : (SECP_N - baseMod);
        if (subKind === 2) return (SECP_LAMBDA * baseMod) % SECP_N;
        if (subKind === 3) return SECP_N - ((SECP_LAMBDA * baseMod) % SECP_N);
        if (subKind === 4) return (SECP_LAMBDA2 * baseMod) % SECP_N;
        if (subKind === 5) return SECP_N - ((SECP_LAMBDA2 * baseMod) % SECP_N);
        return baseKey;
    }

    class SiriusWebGpuScanner {
        constructor() {
            this.device = null;
            this.pipe = null;
            this.pipeFast = null;
            this.adapterLabel = '';
            this.bg = null;
            this.pBuf = null;
            this.ptXBuf = null;
            this.ptYBuf = null;
            this.jXBuf = null;
            this.jYBuf = null;
            this.outBuf = null;
            this.readBuf = null;
            this.ptXArr = new Uint32Array(MAX_THREADS * 8);
            this.ptYArr = new Uint32Array(MAX_THREADS * 8);
            this.activeThreads = DEFAULT_THREADS;
            this.intensity = 'MEDIUM';
            this._lastKeysPerDisp = 0;
            this.strideTable = null; // 128 precomputed multiples of (64 * G)
            this.kangPipe = null;
            this.kangBg = null;
            this.kangPBuf = null;
            this.kangXBuf = null;
            this.kangYBuf = null;
            this.kangDistBuf = null;
            this.kangHerdBuf = null;
            this.kJumpXBuf = null;
            this.kJumpYBuf = null;
            this.kJumpDistBuf = null;
            this.dpOutBuf = null;
            this.dpReadBuf = null;
            this.ready = false;
            this.unavailable = false;
            this._initPromise = null;
            this._runPromise = null;
            this.running = false;
            this._sessionId = 0;
            this._adaptiveBatch = 2;
            this.statusText = 'Hazır';
            this.lastError = '';
            this.gpuSpeed = 0;
        }

        resetUnavailable() {
            this.unavailable = false;
            this._initPromise = null;
            this.lastError = '';
            this.statusText = 'Hazır';
        }

        setIntensity(level) {
            const key = String(level || 'MEDIUM').toUpperCase();
            if (INTENSITY_MAP[key]) {
                this.intensity = key;
                this.activeThreads = INTENSITY_MAP[key];
            }
            return this.activeThreads;
        }

        // Uyarlanır batch eşikleri (ms): batch süresi lowMs altındaysa dispatch sayısı artar, highMs üstündeyse yarıya iner.
        // Hızlı GPU'da lowMs'yi 30-40'a çıkarmak CPU-GPU eşitleme yükünü azaltabilir; çok yükseği ekranı kilitleyebilir (TDR).
        setBatchThresholds(lowMs, highMs) {
            let lo = Number(lowMs), hi = Number(highMs);
            if (!isFinite(lo) || !isFinite(hi)) return { low: this.batchLowMs || 22, high: this.batchHighMs || 55 };
            lo = Math.max(1, Math.min(120, lo));
            hi = Math.max(lo * 1.5, Math.min(250, hi));
            this.batchLowMs = lo;
            this.batchHighMs = hi;
            return { low: lo, high: hi };
        }

        // === Kalıcı GPU konumu (tekrarı önleme) ===
        // GPU'nun tamamlanan son batch'inin bitişi localStorage'a yazılır; yeniden başlatınca aynı çapadan tekrar tarama yapılmaz.
        _cursorEnsure() {
            if (this._cs) return this._cs;
            this._cs = { data: {}, dirty: false, last: 0 };
            try {
                const raw = localStorage.getItem('SIRIUS_GPU_CURSORS_V1');
                if (raw) {
                    const p = JSON.parse(raw);
                    if (p && p.v === 1 && p.d && typeof p.d === 'object') this._cs.data = p.d;
                }
            } catch (_) {}
            return this._cs;
        }

        _cursorLoadInto(map) {
            try {
                const cs = this._cursorEnsure();
                for (const k of Object.keys(cs.data)) {
                    const e = cs.data[k];
                    if (!e || typeof e.a !== 'string' || !/^[0-9a-f]{1,64}$/i.test(e.a)) continue;
                    map.set(k, { anchorBase: BigInt('0x' + e.a), wrappedToStart: !!e.w, startAtMid: !!e.m, dynStep: 0, dynElapsedMs: 0 });
                }
            } catch (_) {}
        }

        _cursorNote(key, base, wrapped, mid) {
            try {
                // Çözülmüş deneme bulmacalarını (#1-#70, #75, #80..#135) kalıcı kayda yazma
                if (isSolvedPuzzleIdWebGpu(key)) return;
                const cs = this._cursorEnsure();
                cs.data[key] = { a: base.toString(16), w: wrapped ? 1 : 0, m: mid ? 1 : 0, t: Date.now() };
                cs.dirty = true;
                this._cursorFlush(false);
            } catch (_) {}
        }

        _cursorFlush(force) {
            const cs = this._cs;
            if (!cs || !cs.dirty) return;
            const now = Date.now();
            if (!force && (now - cs.last) < 4000) return;
            cs.last = now;
            cs.dirty = false;
            try {
                for (const k of Object.keys(cs.data)) {
                    if (isSolvedPuzzleIdWebGpu(k)) delete cs.data[k];
                }
                const keys = Object.keys(cs.data);
                if (keys.length > 64) {
                    keys.sort((x, y) => ((cs.data[x] && cs.data[x].t) || 0) - ((cs.data[y] && cs.data[y].t) || 0));
                    for (let i = 0; i < keys.length - 64; i++) delete cs.data[keys[i]];
                }
                localStorage.setItem('SIRIUS_GPU_CURSORS_V1', JSON.stringify({ v: 1, d: cs.data }));
            } catch (_) {}
        }

        resetCursors() {
            this._cs = { data: {}, dirty: false, last: 0 };
            try { localStorage.removeItem('SIRIUS_GPU_CURSORS_V1'); } catch (_) {}
            try { localStorage.removeItem('SIRIUS_HYBRID_QUEUE_V1'); } catch (_) {}
            return 'GPU konum ve ortak kuyruk kaydı sıfırlandı.';
        }

        // GPU zaman damgası ölçümü (varsayılan kapalı). Açmak için: siriusWebGpu.setTimestamps(true) ve sayfayı yenile.
        setTimestamps(on) {
            try {
                if (on) localStorage.setItem('sirius_gpu_ts', '1'); else localStorage.removeItem('sirius_gpu_ts');
            } catch (_) {}
            return on ? 'Zaman damgası açıldı: sayfayı yenileyin (örnekleme her 32 batch).' : 'Zaman damgası kapatıldı: sayfayı yenileyin.';
        }

        // Tanılama: arayüz rozetinde ve konsolda siriusWebGpu.getDiagnostics() ile görülebilir.
        getDiagnostics() {
            return {
                yogunluk: this.intensity || 'MEDIUM',
                thread: this.activeThreads,
                dispatchBasinaAnahtar: this.activeThreads * STEPS_PER_THREAD,
                uyarlanirBatch: this._adaptiveBatch || 0,
                esikMs: { alt: this.batchLowMs || 22, ust: this.batchHighMs || 55 },
                gpuHizAnahtarSn: this.gpuSpeed || 0,
                kayitliGpuKonumu: (function (self) { try { return Object.keys(self._cursorEnsure().data).length; } catch (_) { return 0; } })(this),
                zamanDamgasiAcik: !!this._tsEnabled,
                zamanDamgasiDestegi: !!this._tsSupported,
                gpuBatchMs: this.gpuBatchMs || null,
                gpuDispatchBasinaMs: this.gpuMsPerDispatch || null,
                duvarSaatiBatchMs: this._lastWallDt || null,
                tahminiGpuMesgulYuzde: this.gpuBusyPct || null,
                glvDarAralikUyarisi: this.glvNarrowRangeWarning || null
            };
        }

        _tsPassWrites(isFirst, isLast) {
            if (!this._tsActive || !this._tsQuerySet) return undefined;
            const w = { querySet: this._tsQuerySet };
            if (isFirst) w.beginningOfPassWriteIndex = 0;
            if (isLast) w.endOfPassWriteIndex = 1;
            return (isFirst || isLast) ? w : undefined;
        }

        _tsResolve(enc) {
            if (!this._tsActive) return;
            try {
                enc.resolveQuerySet(this._tsQuerySet, 0, 2, this._tsResolveBuf, 0);
                enc.copyBufferToBuffer(this._tsResolveBuf, 0, this._tsReadBuf, 0, 16);
            } catch (_) { this._tsActive = false; this._tsSupported = false; }
        }

        _tsCollect(batchDispatches) {
            if (!this._tsActive) return;
            this._tsActive = false;
            this._tsBusy = true;
            const buf = this._tsReadBuf;
            if (!buf) { this._tsBusy = false; return; }
            try {
                buf.mapAsync(GPUMapMode.READ).then(() => {
                    try {
                        const a = new BigUint64Array(buf.getMappedRange().slice(0));
                        const ms = Number(a[1] - a[0]) / 1e6;
                        if (isFinite(ms) && ms > 0 && ms < 5000) {
                            this.gpuBatchMs = ms;
                            this.gpuMsPerDispatch = ms / Math.max(1, batchDispatches);
                            this._lastBatchGpuMs = ms;
                        }
                    } catch (_) {
                    } finally {
                        try { if (buf.mapState === 'mapped') buf.unmap(); } catch (_) {}
                        this._tsBusy = false;
                    }
                }).catch(() => { this._tsBusy = false; this._tsSupported = false; });
            } catch (_) { this._tsBusy = false; this._tsSupported = false; }
        }

        _syncDispAdv() {
            const kpd = this.activeThreads * STEPS_PER_THREAD;
            if (!this.device || !this.jXBuf || !this.jYBuf || this._lastKeysPerDisp === kpd) return;
            const dispAdv = scalarMul(GX, GY, BigInt(kpd));
            const x8 = new Uint32Array(8);
            const y8 = new Uint32Array(8);
            bigIntToU32x8(dispAdv[0], x8, 0);
            bigIntToU32x8(dispAdv[1], y8, 0);
            this.device.queue.writeBuffer(this.jXBuf, HALF_STEPS * 32, x8);
            this.device.queue.writeBuffer(this.jYBuf, HALF_STEPS * 32, y8);
            this._lastKeysPerDisp = kpd;
        }

        static isSupported() {
            return typeof navigator !== 'undefined' && Boolean(navigator.gpu);
        }

        async init() {
            if (this.ready) return true;
            if (this.unavailable) return false;
            if (this._initPromise) return this._initPromise;

            this._initPromise = (async () => {
                try {
                    if (!SiriusWebGpuScanner.isSupported()) {
                        this.unavailable = true;
                        this.statusText = 'Desteklenmiyor';
                        this.lastError = (typeof window !== 'undefined' && !window.isSecureContext)
                            ? 'Güvenli bağlam (http://localhost:8000 veya HTTPS) gerekli — file:// üzerinden WebGPU çalışmaz.'
                            : 'Tarayıcıda navigator.gpu (WebGPU) kapalı veya desteklenmiyor (Chrome/Edge önerilir).';
                        return false;
                    }
                    this.statusText = 'Başlatılıyor...';
                    let adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
                    if (!adapter) {
                        adapter = await navigator.gpu.requestAdapter();
                    }
                    if (!adapter) {
                        this.unavailable = true;
                        this.statusText = 'GPU Adaptörü Yok';
                        this.lastError = 'WebGPU adaptörü alınamadı (Tarayıcıda Donanım Hızlandırma kapalı veya GPU sürücüsü desteklemiyor).';
                        return false;
                    }
                    let device = null;
                    this._tsSupported = false;
                    this._tsEnabled = false;
                    try { this._tsEnabled = !!(typeof localStorage !== 'undefined' && localStorage.getItem('sirius_gpu_ts') === '1') || (typeof window !== 'undefined' && window.SIRIUS_GPU_TS === true); } catch (_) {}
                    try {
                        if (this._tsEnabled && adapter.features && adapter.features.has && adapter.features.has('timestamp-query')) {
                            device = await adapter.requestDevice({ requiredFeatures: ['timestamp-query'] });
                            this._tsSupported = true;
                        }
                    } catch (_) { device = null; this._tsSupported = false; }
                    if (!device) device = await adapter.requestDevice();
                    this.device = device;
                    this._intentionalDestroy = false;
                    device.lost.then((info) => {
                        const isDestroyed = (info && info.reason === 'destroyed') || this._intentionalDestroy;
                        this.ready = false;
                        this.running = false;
                        this.gpuSpeed = 0;
                        this._initPromise = null;
                        this._lastKeysPerDisp = 0;
                        this._lastBloomSig = null;
                        this.device = null;
                        this._pipeLayout = null;
                        this.pipe = null;
                        this.pipeFast = null;
                        this.pipeUncomp = null;
                        this._pipeFastFailed = false;
                        this.bsgsPipe = null;
                        this.kangPipe = null;
                        this.anchorPipe = null;
                        this.anchorBg = null;
                        this.bg = null;
                        this.kangBg = null;
                        if (isDestroyed) {
                            this.statusText = 'Hazır';
                            return;
                        }
                        console.warn('[WebGPU] Device lost:', info && info.message ? info.message : info);
                        this._deviceLostCount = (this._deviceLostCount || 0) + 1;
                        if (this._deviceLostCount <= 3) {
                            // Geçici TDR / sürücü sıfırlaması: yoğunluğu bir kademe düşürerek sayfa yenilemeden kurtarmaya izin ver
                            const levels = ['LOW', 'MEDIUM', 'HIGH', 'ULTRA', 'MAX'];
                            const curIdx = levels.indexOf(this.intensity || 'MEDIUM');
                            if (curIdx > 0) this.setIntensity(levels[curIdx - 1]);
                            this.unavailable = false;
                            this.statusText = `GPU Sıfırlandı (${this.intensity} ile yeniden denenebilir)`;
                        } else {
                            this.unavailable = true;
                            this.statusText = 'GPU Kaybedildi';
                        }
                    });

                    const bgl = device.createBindGroupLayout({
                        entries: [
                            { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform', hasDynamicOffset: true, minBindingSize: 48 } },
                            { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                            { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                            { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                            { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
                            { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
                            { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } }
                        ]
                    });
                    this._pipeLayout = device.createPipelineLayout({ bindGroupLayouts: [bgl] });
                    this._pipeFastFailed = false;

                    try {
                        const ai = adapter.info || (typeof adapter.requestAdapterInfo === 'function' ? await adapter.requestAdapterInfo() : null);
                        if (ai) {
                            this.adapterLabel = [ai.vendor, ai.architecture, ai.device, ai.description].filter(Boolean).join(' ').trim();
                        }
                    } catch (_) {}

                    // Precompute 1G .. 32G (HALF_STEPS), and slot 32 = (NUM_THREADS * STEPS_PER_THREAD) * G to advance to next dispatch
                    const jumpXArr = new Uint32Array(JUMP_SLOTS * 8);
                    const jumpYArr = new Uint32Array(JUMP_SLOTS * 8);
                    let cur = [GX, GY];
                    for (let s = 0; s < HALF_STEPS; s++) {
                        bigIntToU32x8(cur[0], jumpXArr, s * 8);
                        bigIntToU32x8(cur[1], jumpYArr, s * 8);
                        cur = pointAddAffine(cur[0], cur[1], GX, GY);
                    }
                    const dispAdv = scalarMul(GX, GY, BigInt(this.activeThreads * STEPS_PER_THREAD));
                    bigIntToU32x8(dispAdv[0], jumpXArr, HALF_STEPS * 8);
                    bigIntToU32x8(dispAdv[1], jumpYArr, HALF_STEPS * 8);
                    this._stdJumpXArr = jumpXArr;
                    this._stdJumpYArr = jumpYArr;
                    this._jBufIsBsgs = false;
                    this._lastKeysPerDisp = this.activeThreads * STEPS_PER_THREAD;

                    // Precompute strideTable[0..255] = (j+1) * (STEPS_PER_THREAD * G) for 2x faster Montgomery batch anchor init
                    const stride1 = scalarMul(GX, GY, BigInt(STEPS_PER_THREAD));
                    this.strideTable = new Array(256);
                    let sCur = stride1;
                    for (let j = 0; j < 256; j++) {
                        this.strideTable[j] = sCur;
                        if (j < 255) sCur = pointAddAffine(sCur[0], sCur[1], stride1[0], stride1[1]);
                    }

                    this._tsBusy = false; this._tsActive = false; this._tsQuerySet = null;
                    if (this._tsSupported) {
                        try {
                            this._tsQuerySet = device.createQuerySet({ type: 'timestamp', count: 2 });
                            this._tsResolveBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
                            this._tsReadBuf = device.createBuffer({ size: 16, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
                        } catch (_) { this._tsSupported = false; this._tsQuerySet = null; }
                    }
                    this.pBuf = device.createBuffer({ size: MAX_BATCH_DISPATCHES * 256, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
                    this.ptXBuf = device.createBuffer({ size: MAX_THREADS * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                    this.ptYBuf = device.createBuffer({ size: MAX_THREADS * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                    this.jXBuf = device.createBuffer({ size: jumpXArr.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                    this.jYBuf = device.createBuffer({ size: jumpYArr.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                    this.outBuf = device.createBuffer({ size: OUT_HIT_BYTES, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
                    this.readBuf = device.createBuffer({ size: OUT_HIT_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
                    this.readBuf2 = device.createBuffer({ size: OUT_HIT_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
                    this.bloomBuf = device.createBuffer({ size: BLOOM_WORDS * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });

                    device.queue.writeBuffer(this.jXBuf, 0, jumpXArr);
                    device.queue.writeBuffer(this.jYBuf, 0, jumpYArr);

                    this.bg = device.createBindGroup({
                        layout: bgl,
                        entries: [
                            { binding: 0, resource: { buffer: this.pBuf, offset: 0, size: 48 } },
                            { binding: 1, resource: { buffer: this.ptXBuf } },
                            { binding: 2, resource: { buffer: this.ptYBuf } },
                            { binding: 3, resource: { buffer: this.jXBuf } },
                            { binding: 4, resource: { buffer: this.jYBuf } },
                            { binding: 5, resource: { buffer: this.outBuf } },
                            { binding: 6, resource: { buffer: this.bloomBuf } }
                        ]
                    });

                    this.ready = true;
                    this.lastError = '';
                    this.statusText = 'Hazır';
                    return true;
                } catch (e) {
                    console.warn('[WebGPU] Init failed, falling back to CPU:', e);
                    this.unavailable = true;
                    this.statusText = 'Hata';
                    this.lastError = 'WebGPU Başlatma Hatası: ' + (e && e.message ? e.message : String(e));
                    return false;
                }
            })();

            return this._initPromise;
        }

        // === İSTEĞE BAĞLI (LAZY) SHADER DERLEME: Başlatma süresini 4x-5x kısaltır ===
        async _ensureStdPipe() {
            if (this.pipe) return this.pipe;
            if (!this.device || !this._pipeLayout) return null;
            this.statusText = 'Shader Derleniyor...';
            const mod = this.device.createShaderModule({ code: WGSL_KERNEL });
            const info = await mod.getCompilationInfo();
            const errs = info.messages.filter(m => m.type === 'error');
            if (errs.length > 0) {
                const wgslLines = WGSL_KERNEL.split('\n');
                const errMsg = errs.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join(' | ');
                const firstLn = errs[0] && errs[0].lineNum > 0 ? (wgslLines[errs[0].lineNum - 1] || '').trim() : '';
                console.error('[WebGPU] WGSL Compilation Error:', errMsg, firstLn ? `| Line: ${firstLn}` : '');
                this.unavailable = true;
                this.statusText = 'Shader Hatası';
                this.lastError = 'WGSL Derleme Hatası: ' + errMsg + (firstLn ? ` [${firstLn}]` : '');
                return null;
            }
            this.pipe = await this.device.createComputePipelineAsync({
                layout: this._pipeLayout,
                compute: { module: mod, entryPoint: 'main' }
            });
            return this.pipe;
        }

        async _ensureFastPipe() {
            if (this.pipeFast) return this.pipeFast;
            if (this._pipeFastFailed || !this.device || !this._pipeLayout) return null;
            this.statusText = 'Hızlı Shader Derleniyor...';
            try {
                const fastMod = this.device.createShaderModule({ code: WGSL_KERNEL_FAST });
                const fastInfo = await fastMod.getCompilationInfo();
                const fastErrs = fastInfo.messages.filter(m => m.type === 'error');
                if (fastErrs.length === 0) {
                    this.pipeFast = await this.device.createComputePipelineAsync({
                        layout: this._pipeLayout,
                        compute: { module: fastMod, entryPoint: 'main' }
                    });
                    return this.pipeFast;
                }
                console.warn('[WebGPU Fast-Path] WGSL warning/error, falling back to standard shader:', fastErrs.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join(' | '));
            } catch (fe) {
                console.warn('[WebGPU Fast-Path] Pipeline skipped:', fe);
            }
            this._pipeFastFailed = true;
            this.pipeFast = null;
            return null;
        }

        async _ensureUncompPipe() {
            if (this.pipeUncomp) return this.pipeUncomp;
            if (!this.device || !this._pipeLayout) return null;
            this.statusText = 'Uncompressed Shader Derleniyor...';
            try {
                const uMod = this.device.createShaderModule({ code: WGSL_KERNEL_UNCOMPRESSED });
                const uInfo = await uMod.getCompilationInfo();
                const uErrs = uInfo.messages.filter(m => m.type === 'error');
                if (uErrs.length === 0) {
                    this.pipeUncomp = await this.device.createComputePipelineAsync({
                        layout: this._pipeLayout,
                        compute: { module: uMod, entryPoint: 'main' }
                    });
                    return this.pipeUncomp;
                }
                console.warn('[WebGPU Uncompressed] WGSL error:', uErrs.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join(' | '));
            } catch (ue) {
                console.warn('[WebGPU Uncompressed] Pipeline skipped:', ue);
            }
            this.pipeUncomp = null;
            return null;
        }

        async _ensureBsgsPipe() {
            if (this.bsgsPipe) return this.bsgsPipe;
            if (!this.device || !this._pipeLayout) return null;
            this.statusText = 'BSGS Shader Derleniyor...';
            try {
                const bsgsMod = this.device.createShaderModule({ code: WGSL_BSGS_KERNEL });
                const bsgsInfo = await bsgsMod.getCompilationInfo();
                const bsgsErrs = bsgsInfo.messages.filter(m => m.type === 'error');
                if (bsgsErrs.length === 0) {
                    this.bsgsPipe = await this.device.createComputePipelineAsync({
                        layout: this._pipeLayout,
                        compute: { module: bsgsMod, entryPoint: 'main' }
                    });
                    return this.bsgsPipe;
                }
                console.warn('[WebGPU BSGS] WGSL compilation error:', bsgsErrs.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join(' | '));
            } catch (be) {
                console.warn('[WebGPU BSGS] Pipeline skipped:', be);
            }
            this.bsgsPipe = null;
            return null;
        }

        async _ensureKangPipe() {
            if (this.kangPipe && this.kangBg) return this.kangPipe;
            if (!this.device) return null;
            this.statusText = 'Kangaroo Shader Derleniyor...';
            const kMod = this.device.createShaderModule({ code: WGSL_KANGAROO_KERNEL });
            const kInfo = await kMod.getCompilationInfo();
            const kErrs = kInfo.messages.filter(m => m.type === 'error');
            if (kErrs.length > 0) {
                const kErrMsg = kErrs.map(m => `${m.lineNum}:${m.linePos} ${m.message}`).join(' | ');
                console.error('[WebGPU Kangaroo] WGSL Compilation Error:', kErrMsg);
                this.lastKangarooError = 'WGSL Kangaroo Derleme Hatası: ' + kErrMsg;
                return null;
            }
            this.kangPipe = await this.device.createComputePipelineAsync({
                layout: 'auto',
                compute: { module: kMod, entryPoint: 'main' }
            });
            const maxKangs = 131072;
            if (!this.kangPBuf) {
                this.kangPBuf = this.device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
                this.kangXBuf = this.device.createBuffer({ size: maxKangs * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                this.kangYBuf = this.device.createBuffer({ size: maxKangs * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                this.kangDistBuf = this.device.createBuffer({ size: maxKangs * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                this.kangHerdBuf = this.device.createBuffer({ size: maxKangs * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                this.kJumpXBuf = this.device.createBuffer({ size: 64 * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                this.kJumpYBuf = this.device.createBuffer({ size: 64 * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                this.kJumpDistBuf = this.device.createBuffer({ size: 64 * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                const dpBytes = (1 + MAX_DP_OUT * 17) * 4;
                this.dpOutBuf = this.device.createBuffer({ size: dpBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST });
                this.dpReadBuf = this.device.createBuffer({ size: dpBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
                this.dpReadBuf2 = this.device.createBuffer({ size: dpBytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
            }
            this.kangBg = this.device.createBindGroup({
                layout: this.kangPipe.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: this.kangPBuf } },
                    { binding: 1, resource: { buffer: this.kangXBuf } },
                    { binding: 2, resource: { buffer: this.kangYBuf } },
                    { binding: 3, resource: { buffer: this.kangDistBuf } },
                    { binding: 4, resource: { buffer: this.kangHerdBuf } },
                    { binding: 5, resource: { buffer: this.kJumpXBuf } },
                    { binding: 6, resource: { buffer: this.kJumpYBuf } },
                    { binding: 7, resource: { buffer: this.kJumpDistBuf } },
                    { binding: 8, resource: { buffer: this.dpOutBuf } }
                ]
            });
            return this.kangPipe;
        }

        _uploadBloom(hash160List) {
            if (!Array.isArray(hash160List) || hash160List.length === 0) return false;
            let h = 2166136261 >>> 0;
            for (let i = 0; i < hash160List.length; i++) {
                const s = hash160List[i];
                if (typeof s === 'string' && s.length >= 8) {
                    h = Math.imul(h ^ (parseInt(s.slice(0, 8), 16) >>> 0), 16777619) >>> 0;
                    h = Math.imul(h ^ (parseInt(s.slice(-8), 16) >>> 0), 16777619) >>> 0;
                }
            }
            const sig = hash160List.length + ':' + h.toString(16);
            if (this._lastBloomSig === sig) return true;
            const arr = new Uint32Array(BLOOM_WORDS);
            for (let i = 0; i < hash160List.length; i++) {
                const w = hash160HexToU32x5(hash160List[i]);
                const b0 = (w[0] ^ Math.imul(w[3], 0x9E3779B1)) & BLOOM_MASK;
                const b1 = (w[1] ^ Math.imul(w[4], 0x85EBCA77)) & BLOOM_MASK;
                const b2 = Math.imul((w[2] ^ w[0]), 0xC2B2AE3D) & BLOOM_MASK;
                const b3 = Math.imul((w[3] ^ w[1] ^ w[4]), 0x27D4EB2F) & BLOOM_MASK;
                arr[b0 >>> 5] |= (1 << (b0 & 31));
                arr[b1 >>> 5] |= (1 << (b1 & 31));
                arr[b2 >>> 5] |= (1 << (b2 & 31));
                arr[b3 >>> 5] |= (1 << (b3 & 31));
            }
            this.device.queue.writeBuffer(this.bloomBuf, 0, arr);
            this._lastBloomSig = sig;
            return true;
        }

        async _ensureAnchorPipe() {
            if (this.anchorPipe) return this.anchorPipe;
            if (!this.device || typeof this.device.createShaderModule !== 'function' || !this.strideTable || this.strideTable.length < 256) return null;
            const mod = this.device.createShaderModule({ code: WGSL_ANCHOR_INIT });
            const info = await mod.getCompilationInfo();
            const errs = info.messages.filter(m => m.type === 'error');
            if (errs.length > 0) {
                console.warn('[WebGPU] WGSL_ANCHOR_INIT derleme hatası (JS yedek kullanılacak):', errs.map(e => e.message).join('; '));
                return null;
            }
            this.anchorPipe = await this.device.createComputePipelineAsync({
                layout: 'auto',
                compute: { module: mod, entryPoint: 'main' }
            });
            const maxChunks = Math.ceil(MAX_THREADS / 256);
            if (!this.ancPBuf) {
                this.ancPBuf = this.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
                this.ancBaseXBuf = this.device.createBuffer({ size: maxChunks * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                this.ancBaseYBuf = this.device.createBuffer({ size: maxChunks * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                this.ancStrideXBuf = this.device.createBuffer({ size: 255 * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                this.ancStrideYBuf = this.device.createBuffer({ size: 255 * 32, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
                const sxArr = new Uint32Array(255 * 8);
                const syArr = new Uint32Array(255 * 8);
                for (let j = 0; j < 255; j++) {
                    bigIntToU32x8(this.strideTable[j][0], sxArr, j * 8);
                    bigIntToU32x8(this.strideTable[j][1], syArr, j * 8);
                }
                this.device.queue.writeBuffer(this.ancStrideXBuf, 0, sxArr);
                this.device.queue.writeBuffer(this.ancStrideYBuf, 0, syArr);
            }
            this.anchorBg = this.device.createBindGroup({
                layout: this.anchorPipe.getBindGroupLayout(0),
                entries: [
                    { binding: 0, resource: { buffer: this.ancPBuf } },
                    { binding: 1, resource: { buffer: this.ancBaseXBuf } },
                    { binding: 2, resource: { buffer: this.ancBaseYBuf } },
                    { binding: 3, resource: { buffer: this.ancStrideXBuf } },
                    { binding: 4, resource: { buffer: this.ancStrideYBuf } },
                    { binding: 5, resource: { buffer: this.ptXBuf } },
                    { binding: 6, resource: { buffer: this.ptYBuf } }
                ]
            });
            return this.anchorPipe;
        }

        async _fillAnchors(startKey, numThreads, sessionId) {
            const CHUNK = (this.strideTable && this.strideTable.length) ? this.strideTable.length : 256;
            // Çift yönlü P ± iG için her thread penceresinin merkezine (startKey + HALF_STEPS) hizala
            let basePt = scalarMul(GX, GY, startKey + BigInt(HALF_STEPS));
            const numChunks = numThreads / CHUNK;

            // 🚀 GPU Paralel Çapa Doldurma (<1 ms): 16k-65k nokta yerine JS'te yalnızca 64-256 blok tabanı hesaplanır!
            if (CHUNK === 256 && this.device && typeof this.device.createCommandEncoder === 'function' && this.ptXBuf && this.ptYBuf) {
                try {
                    const aPipe = await this._ensureAnchorPipe();
                    if (!this.running || (sessionId !== undefined && sessionId !== this._sessionId)) return false;
                    if (aPipe && this.anchorBg) {
                        const chunkBases = batchAdvancePoints(basePt, this.strideTable[255], numChunks);
                        const bxArr = new Uint32Array(numChunks * 8);
                        const byArr = new Uint32Array(numChunks * 8);
                        for (let ch = 0; ch < numChunks; ch++) {
                            bigIntToU32x8(chunkBases[ch][0], bxArr, ch * 8);
                            bigIntToU32x8(chunkBases[ch][1], byArr, ch * 8);
                        }
                        this.device.queue.writeBuffer(this.ancPBuf, 0, new Uint32Array([numThreads, 0, 0, 0]));
                        this.device.queue.writeBuffer(this.ancBaseXBuf, 0, bxArr);
                        this.device.queue.writeBuffer(this.ancBaseYBuf, 0, byArr);
                        const enc = this.device.createCommandEncoder();
                        const pass = enc.beginComputePass();
                        pass.setPipeline(aPipe);
                        pass.setBindGroup(0, this.anchorBg);
                        pass.dispatchWorkgroups(Math.ceil(numThreads / 64));
                        pass.end();
                        this.device.queue.submit([enc.finish()]);
                        return true;
                    }
                } catch (e) {
                    console.warn('[WebGPU] GPU _fillAnchors yedek JS yoluna düştü:', e && e.message ? e.message : e);
                }
            }

            const dx = new Array(CHUNK);
            const c = new Array(CHUNK);
            let lastYieldMs = (typeof performance !== 'undefined' && performance.now) ? performance.now() : 0;

            for (let ch = 0; ch < numChunks; ch++) {
                const tBase = ch * CHUNK;
                bigIntToU32x8SoA(basePt[0], this.ptXArr, tBase, numThreads);
                bigIntToU32x8SoA(basePt[1], this.ptYArr, tBase, numThreads);

                // Batch-invert (strideTable[j].x - basePt.x) for j = 0 .. CHUNK-1 (127 nokta + sonraki basePt tek modInv ile!)
                let fallback = false;
                for (let j = 0; j < CHUNK; j++) {
                    const diff = (this.strideTable[j][0] - basePt[0] + SECP_P) % SECP_P;
                    if (diff === 0n) { fallback = true; break; }
                    dx[j] = diff;
                    c[j] = (j === 0) ? diff : (c[j - 1] * diff) % SECP_P;
                }

                if (fallback) {
                    for (let j = 0; j < CHUNK - 1; j++) {
                        const pt = pointAddAffine(basePt[0], basePt[1], this.strideTable[j][0], this.strideTable[j][1]);
                        bigIntToU32x8SoA(pt[0], this.ptXArr, tBase + 1 + j, numThreads);
                        bigIntToU32x8SoA(pt[1], this.ptYArr, tBase + 1 + j, numThreads);
                    }
                    basePt = pointAddAffine(basePt[0], basePt[1], this.strideTable[CHUNK - 1][0], this.strideTable[CHUNK - 1][1]);
                } else {
                    let invAll = modInv(c[CHUNK - 1], SECP_P);
                    const bx = basePt[0], by = basePt[1];
                    let nextBasePt = basePt;
                    for (let j = CHUNK - 1; j >= 0; j--) {
                        const invDx = (j === 0) ? invAll : (invAll * c[j - 1]) % SECP_P;
                        if (j > 0) invAll = (invAll * dx[j]) % SECP_P;

                        const sx = this.strideTable[j][0], sy = this.strideTable[j][1];
                        const lam = ((sy - by + SECP_P) * invDx) % SECP_P;
                        const nx = (lam * lam - bx - sx + 2n * SECP_P) % SECP_P;
                        const ny = (lam * (bx - nx + SECP_P) - by + SECP_P) % SECP_P;
                        if (j === CHUNK - 1) {
                            nextBasePt = [nx, ny];
                        } else {
                            bigIntToU32x8SoA(nx, this.ptXArr, tBase + 1 + j, numThreads);
                            bigIntToU32x8SoA(ny, this.ptYArr, tBase + 1 + j, numThreads);
                        }
                    }
                    basePt = nextBasePt;
                }

                // ULTRA/MAX yoğunlukta UI donmasını önlemek için >16ms'de bir olay döngüsüne nefes ver
                if (ch + 1 < numChunks && typeof performance !== 'undefined' && performance.now) {
                    const nowMs = performance.now();
                    if (nowMs - lastYieldMs >= 16) {
                        await new Promise(r => setTimeout(r, 0));
                        if (!this.running || (sessionId !== undefined && sessionId !== this._sessionId)) return false;
                        lastYieldMs = performance.now();
                    }
                }
            }

            if (!this.running || (sessionId !== undefined && sessionId !== this._sessionId)) return false;
            this.device.queue.writeBuffer(this.ptXBuf, 0, this.ptXArr, 0, numThreads * 8);
            this.device.queue.writeBuffer(this.ptYBuf, 0, this.ptYArr, 0, numThreads * 8);
            return true;
        }

        stop() {
            try { this._cursorFlush(true); } catch (_) {}
            this.running = false;
            this._sessionId++;
            this.gpuSpeed = 0;
            if (this.ready) this.statusText = 'Hazır';
        }

        async start(cfg, callbacks) {
            this.stop();
            const mySession = ++this._sessionId;
            this.running = true;
            this.wrapCount = 0;
            this.statusText = 'Aktif';

            // Wait for any in-flight mapAsync/unmap from the previous session to settle
            const prevRun = this._runPromise;
            if (prevRun) {
                try { await prevRun; } catch (_) {}
            }
            if (!this.running || mySession !== this._sessionId) return;

            const runTask = (async () => {
                try {
                    const ok = await this.init();
                    if (!ok || !this.running || mySession !== this._sessionId) return;

                    // Build target list (supports compressed Hash160 targets AND Bloom-only #ilave custom pools)
                    const plan = resolveWebGpuScanPlan(cfg);
                    const targets = plan.targets;
                    if (targets.length === 0) {
                        return;
                    }

                    // Çoklu-Hedef Bloom: Özel havuz + çözülmemiş tüm bulmacalar (O(N/K) sıfır ekstra EC/Hash maliyeti!)
                    const hasCustomBloom = plan.hasCustomBloom;
                    const combinedBloomList = plan.combinedBloomList;
                    const hasBloom = Boolean(combinedBloomList.length > 0 && this._uploadBloom(combinedBloomList));
                    const bloomMaskVal = hasBloom ? BLOOM_MASK : 0;
                    // GLV 6x: özel Bloom havuzunda zaten açıktı; artık kullanıcı algoSelect'ten
                    // GLV_6X_BIDIR'i seçtiğinde TEK hedefli (Bloom'suz) taramada da açılıyor —
                    // çekirdek bunu zaten destekliyordu (check_point/getBeta/getBeta2), sadece bu
                    // koşulun arkasında kilitliydi. target0..target4 GLV ile değişmediği için tam
                    // hedef eşleşmesi (hasBloom=false) durumunda da doğru çalışır.
                    const useGlvSymVal = (hasCustomBloom || cfg.selectedAlgorithm === 'GLV_6X_BIDIR') ? 1 : 0;
                    const useOrbitD6Val = (cfg && cfg.selectedAlgorithm === 'NOVA_ORBIT_D6') ? 1 : 0;
                    const effectiveGlvBit = (useGlvSymVal || useOrbitD6Val) ? 1 : 0;

                    if (this._jBufIsBsgs && this._stdJumpXArr && this._stdJumpYArr) {
                        this.device.queue.writeBuffer(this.jXBuf, 0, this._stdJumpXArr);
                        this.device.queue.writeBuffer(this.jYBuf, 0, this._stdJumpYArr);
                        this._jBufIsBsgs = false;
                        this._lastKeysPerDisp = 0;
                    }
                    const numThreads = this.activeThreads || DEFAULT_THREADS;
                    const keysPerDisp = numThreads * STEPS_PER_THREAD;
                    this._syncDispAdv();

                    let targetIdx = 0;
                    const allowPersistCursor = !(cfg && cfg.persistCkpt === false);
                    const targetCursorMap = new Map();
                    const targetScannedMap = new Map();
                    const targetRangeLenMap = new Map();
                    const wrappedTargetsSet = new Set();
                    if (allowPersistCursor) {
                        this._cursorLoadInto(targetCursorMap); // önceki oturumlardan kayıtlı GPU konumları
                    }
                    if (!this._pageHideBound && typeof window !== 'undefined' && window.addEventListener) {
                        this._pageHideBound = true;
                        window.addEventListener('pagehide', () => { try { this._cursorFlush(true); } catch (_) {} });
                        window.addEventListener('beforeunload', () => { try { this._cursorFlush(true); } catch (_) {} });
                    }
                    const paramBatchArr = new Uint32Array(MAX_BATCH_DISPATCHES * 64); // 256-byte hizalı dinamik uniform slotları
                    const zeroHit = new Uint32Array(5); // outHit[0..3] (tam eşleşme) + outHit[4] (Bloom hit sayacı)
                    const wgCount = Math.ceil(numThreads / 64); // @workgroup_size(64) 64-thread işbirlikçi Montgomery (4160 anahtar için TEK fe_inv!)
                    this.glvNarrowRangeWarning = null;
                    let glvNarrowWarnLogged = false;
                    const isAutoAlgoMode = Boolean(cfg && cfg.selectedAlgorithm === 'AUTO');
                    const gpuAutoAlgoList = (cfg && Array.isArray(cfg.autoAlgoList) && cfg.autoAlgoList.length > 0)
                        ? cfg.autoAlgoList
                        : ['STEINHAUS_PRIME_HILBERT', 'SEQ_BLOCK_JUMP', 'NOVA_V2_SIMD', 'NOVA_V2_FEISTEL', 'NOVA_ORBIT_D6', 'GLV_6X_BIDIR', 'ALIGNED_PERM', 'ROBERTS_R_SEQUENCE', 'HULL_DOBELL_LCG'];
                    let gpuAutoIdx = 0;
                    const multiPuzzleSliceMs = Math.max(500, Number(cfg && cfg.multiPuzzleSwitchMs) || 1000);
                    let targetSliceStartMs = performance.now();
                    this.activeAlgo = isAutoAlgoMode ? gpuAutoAlgoList[0] : ((cfg && cfg.selectedAlgorithm) ? String(cfg.selectedAlgorithm) : 'AUTO');

                    this.statusText = 'Aktif';

                    while (this.running && mySession === this._sessionId) {
                        const curGpuAlgo = isAutoAlgoMode
                            ? gpuAutoAlgoList[gpuAutoIdx % gpuAutoAlgoList.length]
                            : ((cfg && cfg.selectedAlgorithm) ? String(cfg.selectedAlgorithm) : 'AUTO');
                        this.activeAlgo = curGpuAlgo;
                        const iterCfg = isAutoAlgoMode ? Object.assign({}, cfg, { selectedAlgorithm: curGpuAlgo }) : cfg;
                        const curTgtSlot = targetIdx % targets.length;
                        if (targets.length > 1 && wrappedTargetsSet.size > 0 && wrappedTargetsSet.size < targets.length && wrappedTargetsSet.has(curTgtSlot)) {
                            targetIdx++;
                            continue;
                        }
                        const tgt = targets[curTgtSlot];
                        this.activeTargetId = (tgt && tgt.id !== undefined) ? tgt.id : null;
                        this.activeTargetCount = targets.length;
                        let tStart = BigInt('0x' + (tgt.start || '1').replace(/^0x/i, ''));
                        let tEnd = BigInt('0x' + (tgt.end || '1').replace(/^0x/i, ''));
                        if (!cfg.isCircularMode && targets.length === 1) {
                            if (cfg.isDualSliderActive && cfg.sliderMinHex && cfg.sliderMaxHex) {
                                const sMin = BigInt('0x' + String(cfg.sliderMinHex).replace(/^0x/i, ''));
                                const sMax = BigInt('0x' + String(cfg.sliderMaxHex).replace(/^0x/i, ''));
                                if (sMin > tStart) tStart = sMin;
                                if (sMax < tEnd) tEnd = sMax;
                            }
                            if (cfg.activeRangeMode === 'HEX' && cfg.userHexStart && cfg.userHexEnd) {
                                const hMin = BigInt('0x' + String(cfg.userHexStart).replace(/^0x/i, ''));
                                const hMax = BigInt('0x' + String(cfg.userHexEnd).replace(/^0x/i, ''));
                                if (hMin > tStart) tStart = hMin;
                                if (hMax < tEnd) tEnd = hMax;
                            }
                        } else if (cfg.isDualSliderActive && tEnd > tStart) {
                            const minStep = (typeof cfg.sliderMinStep === 'number' && cfg.sliderMinStep > 0) ? BigInt(Math.round(cfg.sliderMinStep)) : 0n;
                            const maxStep = (typeof cfg.sliderMaxStep === 'number' && cfg.sliderMaxStep < 1000000000000) ? BigInt(Math.round(cfg.sliderMaxStep)) : 1000000000000n;
                            const sHex = cfg.sliderMinHex ? BigInt('0x' + String(cfg.sliderMinHex).replace(/^0x/i, '')) : null;
                            const eHex = cfg.sliderMaxHex ? BigInt('0x' + String(cfg.sliderMaxHex).replace(/^0x/i, '')) : null;
                            const microSpan = (sHex !== null && eHex !== null && eHex > sHex) ? (eHex - sHex) : 0n;
                            if (sHex !== null && eHex !== null && sHex >= tStart && eHex <= tEnd && eHex > sHex) {
                                tStart = sHex;
                                tEnd = eHex;
                            } else if (minStep > 0n || maxStep < 1000000000000n) {
                                const spanAll = tEnd - tStart;
                                let sMin = tStart + (spanAll * minStep) / 1000000000000n;
                                let sMax = tStart + (spanAll * maxStep) / 1000000000000n;
                                if (sMax <= sMin || (maxStep - minStep <= 1n && microSpan > 0n && microSpan < (sMax - sMin))) {
                                    if (microSpan > 0n) {
                                        sMax = (sMin + microSpan <= tEnd) ? (sMin + microSpan) : tEnd;
                                        if (sMax <= sMin) sMin = (sMax > tStart + microSpan) ? (sMax - microSpan) : tStart;
                                    } else {
                                        sMax = (sMin + 1n <= tEnd) ? (sMin + 1n) : tEnd;
                                    }
                                }
                                if (sMax > sMin) {
                                    tStart = sMin;
                                    tEnd = sMax;
                                }
                            }
                        }
                        if (cfg && cfg.isSpaceCropped && !tgt.alreadyCropped && tEnd > tStart) {
                            const cMinPct = Math.max(0, Math.min(99.9, Number(cfg.spaceCropMinPct || 0)));
                            const cMaxPct = Math.max(cMinPct + 0.01, Math.min(100, Number(cfg.spaceCropMaxPct != null ? cfg.spaceCropMaxPct : 100)));
                            if (cMinPct > 0 || cMaxPct < 100) {
                                const fullSpan = tEnd - tStart;
                                const newStart = tStart + (fullSpan * BigInt(Math.round(cMinPct * 10000))) / 1000000n;
                                const newEnd = tStart + (fullSpan * BigInt(Math.round(cMaxPct * 10000))) / 1000000n;
                                if (newEnd > newStart) { tStart = newStart; tEnd = newEnd; }
                            }
                        }
                        let minK = tStart < 1n ? 1n : tStart;
                        let maxK = tEnd >= SECP_N ? (SECP_N - 1n) : (tEnd < minK ? minK : tEnd);
                        const hasQueueClaim = Boolean(callbacks && typeof callbacks.claimBlock === 'function' && targets.length === 1);
                        let claimedBlock = null;
                        if (hasQueueClaim) {
                            claimedBlock = callbacks.claimBlock();
                            if (claimedBlock && claimedBlock.minK >= minK && claimedBlock.maxK <= maxK && claimedBlock.maxK >= claimedBlock.minK) {
                                minK = claimedBlock.minK;
                                maxK = claimedBlock.maxK;
                            } else {
                                claimedBlock = null;
                            }
                        }
                        const rangeLen = maxK >= minK ? (maxK - minK + 1n) : 1n;
                        if (maxK < BigInt(STEPS_PER_THREAD)) {
                            // Tiny keys < 65 (e.g. Puzzles #1-#6) are solved instantaneously on CPU and would hit dx==0 in batch jump table
                            if (targets.length > 1) {
                                this._tinySkipCount = (this._tinySkipCount || 0) + 1;
                                if (this._tinySkipCount >= targets.length) return;
                                targetIdx++;
                                continue;
                            }
                            return;
                        }
                        this._tinySkipCount = 0;
                        const hasExactTarget = Boolean(tgt.targetHash160 && String(tgt.targetHash160).trim().length === 40);
                        const hWords = hasExactTarget ? hash160HexToU32x5(tgt.targetHash160) : new Uint32Array([0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF]);

                        // Disjoint WebGPU anchor synchronized with CPU focus/seeding (never overlaps worker #0 at minK)
                        const isSmallRange = !claimedBlock && (rangeLen <= 268435456n);
                        const isSmallDynRange = rangeLen <= 67108864n;
                        const isDynamicMode = Boolean(cfg && (cfg.stdBaseStrategy === 'DYNAMIC' || cfg.stdAlgorithmStartOffsetRatio === -7.0));
                        const sanitizeAnchorBase = (base) => {
                            let b = base;
                            if (b < 1n) {
                                b = 1n;
                            }
                            if (b > maxK) b = maxK;
                            return b;
                        };
                        const stratTag = (cfg && cfg.stdBaseStrategy) ? String(cfg.stdBaseStrategy) : 'START_0';
                        const rawAlgoInfo = resolveGpuAlgoMode(iterCfg);
                        const algoInfo = (isAutoAlgoMode && !rawAlgoInfo.isBlockJump)
                            ? { mode: 'FEISTEL_PRP', label: 'Oto Feistel-PRP Blok (P±iG)', isBlockJump: true, preferGlv: false }
                            : rawAlgoInfo;
                        // AUTO modunda algoritma döndüğünde imlecin başa sıfırlanmasını önlemek için sabit 'AUTO' anahtarı kullan
                        const algoTag = isAutoAlgoMode ? 'AUTO' : algoInfo.mode;
                        const tgtCursorKey = String(tgt.id) + '|' + minK.toString(16) + '|' + maxK.toString(16) + '|' + stratTag + '|' + algoTag;
                        const savedForDwell = targetCursorMap.get(tgtCursorKey);
                        const savedDynStep = savedForDwell ? (savedForDwell.dynStep || 0) : 0;
                        const useAlgoBlockJump = Boolean(algoInfo.isBlockJump && !isSmallRange && !isDynamicMode);
                        const ALGO_BLOCK_DISPATCHES = 32;
                        const algoBlockSz = BigInt(keysPerDisp) * BigInt(ALGO_BLOCK_DISPATCHES);
                        const algoNumBlocks = useAlgoBlockJump ? (rangeLen / algoBlockSz) : 0n;
                        const activeAlgoBlockJump = Boolean(useAlgoBlockJump && algoNumBlocks >= 2n);
                        let gpuDynDwellMs = 15000;
                        if (isDynamicMode) {
                            const dMode = (cfg && cfg.seedDynamicIntervalMode) ? String(cfg.seedDynamicIntervalMode) : 'AUTO';
                            const dCfgMs = (cfg && typeof cfg.seedDynamicIntervalMs === 'number') ? cfg.seedDynamicIntervalMs : 0;
                            if (dMode !== 'AUTO' && dCfgMs > 0) {
                                gpuDynDwellMs = Math.max(2000, dCfgMs);
                            } else {
                                const rBits = rangeLen > 0n ? rangeLen.toString(2).length : 1;
                                const gRate = Math.max(500000, this.gpuSpeed || 5000000);
                                const targetGpuKeys = rBits <= 52 ? 40000000 : (rBits <= 72 ? 80000000 : 120000000);
                                const waves = [0.75, 1.0, 1.25, 1.5];
                                gpuDynDwellMs = Math.max(6000, Math.min(30000, Math.round(((targetGpuKeys * waves[savedDynStep & 3]) / gRate) * 1000)));
                            }
                        }
                        const nowGpuMs = performance.now();
                        const resolvedGpu = claimedBlock
                            ? { anchorBase: sanitizeAnchorBase(claimedBlock.minK), wrappedToStart: false, startAtMid: false, dynStep: 0, anchorStartMs: nowGpuMs, resumed: true }
                            : resolveWebGpuTargetCursor(
                                targetCursorMap, tgtCursorKey, iterCfg, minK, maxK, keysPerDisp,
                                isSmallRange, isDynamicMode, gpuDynDwellMs, nowGpuMs, sanitizeAnchorBase
                            );
                        let anchorBase = resolvedGpu.anchorBase;
                        let curAlgoStep = savedForDwell ? (savedForDwell.algoStep || 0) : 0;
                        if (activeAlgoBlockJump && !resolvedGpu.resumed) {
                            let seed64 = 0n;
                            if (cfg && cfg.sessionSeedHex) {
                                try { seed64 = BigInt('0x' + String(cfg.sessionSeedHex).replace(/[^0-9a-f]/gi, '').slice(-16).padStart(1, '0')); } catch (_) { seed64 = 0n; }
                            }
                            const tabIdx = BigInt(Math.max(0, Number((cfg && cfg.tabIndex) || 0)));
                            const epoch = BigInt(Math.max(0, Number((cfg && cfg.seedEpoch) || 0)));
                            const stepIdx = BigInt(curAlgoStep) + (algoNumBlocks >> 1n) + (tabIdx * 17n) + (epoch * 131n);
                            const permB = computeGpuBlockIndex(algoInfo.mode, stepIdx, algoNumBlocks, seed64 ^ (minK & 0xFFFFFFFFFFFFFFFFn));
                            anchorBase = sanitizeAnchorBase(minK + permB * algoBlockSz);
                        } else if (!resolvedGpu.resumed && !isSmallRange && rangeLen > BigInt(keysPerDisp) * 4n) {
                            // İlk başlangıçta CPU (alt yarı / minK) ile çakışmayı önlemek için GPU'yu üst yarıya (~%61.8 altın oran) hizala
                            const half = minK + (rangeLen >> 1n);
                            if (anchorBase < half) {
                                const phiOff = (rangeLen * 0x9E3779B97F4A7C15n) >> 64n;
                                let shifted = half + (phiOff % (rangeLen >> 1n));
                                if (shifted > maxK) shifted = half;
                                anchorBase = sanitizeAnchorBase(shifted);
                            }
                        }
                        const startAtMid = resolvedGpu.startAtMid;
                        let wrappedToStart = resolvedGpu.wrappedToStart;
                        const curDynStep = resolvedGpu.dynStep;
                        const dynAnchorStartMs = resolvedGpu.anchorStartMs;
                        const sliceStartMs = nowGpuMs;

                        const isUncompressedTarget = Boolean(tgt && tgt.isUncompressed);
                        const isWideGlvRange = hasCustomBloom || rangeLen >= (SECP_N >> 2n);
                        // Dar aralıkta (<254-bit, özel Bloom havuzu yokken) GLV 6x'in 5 simetri dalı 256-bit uzaya taşar;
                        // boşa 5× SHA256+RIPEMD160 hesaplayıp hızlı çekirdeği kapatmak yerine otomatik 1× hızlı çekirdek çalıştır.
                        const activeGlvBit = (effectiveGlvBit && isWideGlvRange) ? 1 : 0;
                        if (effectiveGlvBit && !isWideGlvRange) {
                            this.glvNarrowRangeWarning = 'GLV_6X_BIDIR / NOVA_ORBIT_D6 dar aralıkta (<254-bit) 5 simetri dalı aralık dışı kaldığı için otomatik 1× hızlı çekirdek (WGSL_KERNEL_FAST) modunda çalışıyor.';
                            if (!glvNarrowWarnLogged) {
                                glvNarrowWarnLogged = true;
                                console.info('[WebGPU]', this.glvNarrowRangeWarning);
                            }
                        } else {
                            this.glvNarrowRangeWarning = null;
                        }

                        if (!(await this._fillAnchors(anchorBase, numThreads, mySession))) return;
                        let dispatchesSinceReanchor = 0;
                        const MAX_DISPATCHES_PER_ANCHOR = isSmallRange
                            ? (Math.ceil(Number(rangeLen) / keysPerDisp) + 2)
                            : (activeAlgoBlockJump ? ALGO_BLOCK_DISPATCHES : 4096);
                        const readBufs = [this.readBuf, this.readBuf2 || this.readBuf];
                        const useDoubleBuf = Boolean(this.readBuf2);

                        const bswap32 = (v) => (((v & 0xFF) << 24) | ((v & 0xFF00) << 8) | ((v >>> 8) & 0xFF00) | (v >>> 24)) >>> 0;
                        const target0Adj = (bswap32(hWords[0]) - 0xEFCDAB89) >>> 0;
                        const target2Adj = (bswap32(hWords[2]) - 0x10325476) >>> 0;
                        let hasOverlappingTarget = false;
                        if (!hasCustomBloom && hasBloom && cfg && Array.isArray(cfg.unsolvedList) && cfg.unsolvedList.length > 1) {
                            const curH160 = String(tgt.targetHash160 || '').toLowerCase();
                            for (let oi = 0; oi < cfg.unsolvedList.length; oi++) {
                                const ot = cfg.unsolvedList[oi];
                                if (!ot || !ot.targetHash160) continue;
                                if (String(ot.targetHash160).toLowerCase() === curH160) continue;
                                if (Boolean(ot.isUncompressed) !== isUncompressedTarget) continue;
                                try {
                                    const os = BigInt('0x' + String(ot.start || '1').replace(/^0x/i, ''));
                                    const oe = BigInt('0x' + String(ot.end || '1').replace(/^0x/i, ''));
                                    if (oe >= minK && os <= maxK) { hasOverlappingTarget = true; break; }
                                } catch (_) {}
                            }
                        }
                        const activeHasBloom = hasCustomBloom || (hasBloom && hasOverlappingTarget);
                        const activeBloomMask = activeHasBloom ? BLOOM_MASK : 0;
                        const wantFastPipe = (!isUncompressedTarget && !activeHasBloom && !activeGlvBit && minK >= 16777216n && maxK < (SECP_N - 16777216n));
                        let activePipe = null;
                        if (isUncompressedTarget) {
                            activePipe = await this._ensureUncompPipe();
                        } else if (wantFastPipe) {
                            activePipe = await this._ensureFastPipe();
                        }
                        if (!activePipe && !isUncompressedTarget) {
                            activePipe = await this._ensureStdPipe();
                        }
                        if (!activePipe || !this.running || mySession !== this._sessionId) return;
                        this.statusText = 'Aktif';

                        const submitGpuBatch = (bufIdx, bAnchor, bDispatches) => {
                            const t0 = performance.now();
                            this.device.queue.writeBuffer(this.outBuf, 0, zeroHit);
                            for (let d = 0; d < bDispatches; d++) {
                                const base = d * 64;
                                paramBatchArr[base] = hWords[0];
                                paramBatchArr[base + 1] = hWords[1];
                                paramBatchArr[base + 2] = hWords[2];
                                paramBatchArr[base + 3] = hWords[3];
                                paramBatchArr[base + 4] = hWords[4];
                                paramBatchArr[base + 5] = HALF_STEPS;
                                paramBatchArr[base + 6] = numThreads;
                                paramBatchArr[base + 7] = d;
                                paramBatchArr[base + 8] = activeBloomMask;
                                paramBatchArr[base + 9] = activeGlvBit;
                                paramBatchArr[base + 10] = target0Adj;
                                paramBatchArr[base + 11] = target2Adj;
                            }
                            // Tek writeBuffer + Tek CommandEncoder + Tek queue.submit (16x sürücü ek yükünü ortadan kaldırır)
                            this.device.queue.writeBuffer(this.pBuf, 0, paramBatchArr, 0, bDispatches * 64);
                            const enc = this.device.createCommandEncoder();
                            // Zaman damgası: varsayılan KAPALI (ek yük); açıksa her 32 batch'te bir örneklenir
                            this._tsCounter = ((this._tsCounter | 0) + 1) | 0;
                            this._tsActive = !!(this._tsEnabled && this._tsSupported && this._tsQuerySet && !this._tsBusy && (this._tsCounter % 32 === 0));
                            // Tek ComputePass + Tek setPipeline ile tüm batch dispatch'leri (32x pass/pipeline ek yükünü ortadan kaldırır)
                            const tsw = this._tsPassWrites(true, true);
                            const pass = tsw ? enc.beginComputePass({ timestampWrites: tsw }) : enc.beginComputePass();
                            pass.setPipeline(activePipe);
                            for (let d = 0; d < bDispatches; d++) {
                                pass.setBindGroup(0, this.bg, [d * 256]);
                                pass.dispatchWorkgroups(wgCount);
                            }
                            pass.end();
                            enc.copyBufferToBuffer(this.outBuf, 0, readBufs[bufIdx], 0, OUT_HIT_BYTES);
                            this._tsResolve(enc);
                            this.device.queue.submit([enc.finish()]);
                            this._tsCollect(bDispatches);
                            const mapPromise = readBufs[bufIdx].mapAsync(GPUMapMode.READ);
                            return { bufIdx, mapPromise, batchAnchor: bAnchor, batchDispatches: bDispatches, batchKeys: bDispatches * keysPerDisp, t0 };
                        };

                        const calcBatchDispatches = (curBase) => {
                            const targetBatch = Math.min(MAX_BATCH_DISPATCHES, Math.max(1, this._adaptiveBatch || 2));
                            return (isSmallRange || claimedBlock)
                                ? Math.min(targetBatch, Math.max(1, Math.ceil(Number(maxK - curBase + 1n) / keysPerDisp)))
                                : targetBatch;
                        };
                        if (!claimedBlock) {
                            targetRangeLenMap.set(curTgtSlot, rangeLen);
                        }
                        let curTargetScanned = claimedBlock ? 0n : (targetScannedMap.get(curTgtSlot) || 0n);

                        let pending = null;
                        let inflightNext = null;
                        let lastBatchEndMs = performance.now();
                        try {
                        while (this.running && mySession === this._sessionId) {
                            if (!pending) {
                                lastBatchEndMs = performance.now();
                                const bDisp = calcBatchDispatches(anchorBase);
                                pending = submitGpuBatch(0, anchorBase, bDisp);
                                anchorBase += BigInt(pending.batchKeys);
                                dispatchesSinceReanchor += bDisp;
                            }

                            // Çift Tamponlama (Pipelining): GPU bir sonraki batch'i işlerken CPU mevcut batch'i okur!
                            let nextPending = null;
                            const preCheckNow = performance.now();
                            const willFinishTargetOnPending = Boolean(!claimedBlock && (curTargetScanned + BigInt(pending.batchKeys)) >= rangeLen);
                            const canPipelineNext = useDoubleBuf && this.running && mySession === this._sessionId
                                && anchorBase <= maxK
                                && !willFinishTargetOnPending
                                && dispatchesSinceReanchor < MAX_DISPATCHES_PER_ANCHOR
                                && !(targets.length > 1 && (preCheckNow - targetSliceStartMs) >= multiPuzzleSliceMs)
                                && !(isDynamicMode && !isSmallDynRange && (preCheckNow - dynAnchorStartMs) >= gpuDynDwellMs)
                                && !(isAutoAlgoMode && targets.length === 1 && !isDynamicMode && !isSmallDynRange && (preCheckNow - sliceStartMs) >= 15000);
                            if (canPipelineNext) {
                                const nextDisp = calcBatchDispatches(anchorBase);
                                nextPending = submitGpuBatch(1 - pending.bufIdx, anchorBase, nextDisp);
                                nextPending.mapPromise.catch(() => {});
                                inflightNext = nextPending;
                                anchorBase += BigInt(nextPending.batchKeys);
                                dispatchesSinceReanchor += nextDisp;
                            }

                            await pending.mapPromise;
                            const curBuf = readBufs[pending.bufIdx];
                            if (!this.running || mySession !== this._sessionId) {
                                try { curBuf.unmap(); } catch (_) {}
                                if (nextPending) { inflightNext = null; try { await nextPending.mapPromise; readBufs[nextPending.bufIdx].unmap(); } catch (_) {} }
                                return;
                            }
                            // Sıfır-kopya (zero-copy) okuma: eşleşme yoksa ArrayBuffer ayırmadan doğrudan unmap() yap
                            const mappedView = new Uint32Array(curBuf.getMappedRange());
                            const hasExactHit = (mappedView[0] === 1 && hasExactTarget);
                            const bloomHitCount = mappedView[4] >>> 0;
                            const hit = (hasExactHit || bloomHitCount > 0) ? mappedView.slice(0) : null;
                            curBuf.unmap();
                            const batchEndNow = performance.now();
                            const dt = Math.max(0.1, batchEndNow - lastBatchEndMs);
                            lastBatchEndMs = batchEndNow;
                            const batchAnchor = pending.batchAnchor;
                            const batchKeys = pending.batchKeys;
                            const effCheckedKeys = activeGlvBit ? (batchKeys * 6) : batchKeys;
                            if (dt > 0) {
                                this.gpuSpeed = Math.round(effCheckedKeys / (dt / 1000));
                                this._lastWallDt = dt;
                                if (this._lastBatchGpuMs) this.gpuBusyPct = Math.min(100, Math.round(100 * this._lastBatchGpuMs / dt));
                                if (!isSmallRange) {
                                    const _lowMs = this.batchLowMs || 22, _highMs = this.batchHighMs || 55;
                                    if (dt < _lowMs && this._adaptiveBatch < MAX_BATCH_DISPATCHES) {
                                        this._adaptiveBatch = Math.min(MAX_BATCH_DISPATCHES, this._adaptiveBatch + 1);
                                    } else if (dt > _highMs && this._adaptiveBatch > 1) {
                                        this._adaptiveBatch = Math.max(1, this._adaptiveBatch >> 1);
                                    }
                                }
                            }

                            if (hit) {
                                const decodeHitKey = (hTid, hPacked, hDisp) => {
                                    const stepVal = hPacked & 0xFFFF;
                                    const subKind = (hPacked >>> 16) & 0xFFFF;
                                    const baseKey = batchAnchor + BigInt(hDisp) * BigInt(keysPerDisp) + BigInt(hTid) * BigInt(STEPS_PER_THREAD) + BigInt(stepVal);
                                    return { foundKey: decodeWebGpuGlvSubKey(baseKey, subKind), subKind };
                                };

                                if (hasExactHit) {
                                    const { foundKey, subKind } = decodeHitKey(hit[1], hit[2], hit[3]);
                                    if (foundKey >= 1n && foundKey < SECP_N && (subKind !== 0 || (foundKey >= minK && foundKey <= maxK))) {
                                        if (nextPending) { inflightNext = null; try { await nextPending.mapPromise; readBufs[nextPending.bufIdx].unmap(); } catch (_) {} }
                                        this.stop();
                                        if (callbacks && typeof callbacks.onWin === 'function') {
                                            callbacks.onWin(foundKey, tgt, this.activeAlgo);
                                        }
                                        return;
                                    }
                                }
                                if (bloomHitCount > 0 && callbacks && typeof callbacks.onBloomHit === 'function') {
                                    const bCount = Math.min(MAX_BLOOM_HITS, bloomHitCount);
                                    for (let b = 0; b < bCount; b++) {
                                        const ob = 5 + b * 3;
                                        const { foundKey } = decodeHitKey(hit[ob], hit[ob + 1], hit[ob + 2]);
                                        if (callbacks.onBloomHit(foundKey, this.activeAlgo)) {
                                            if (nextPending) { inflightNext = null; try { await nextPending.mapPromise; readBufs[nextPending.bufIdx].unmap(); } catch (_) {} }
                                            this.stop();
                                            return;
                                        }
                                    }
                                }
                            }

                            const lastKey = batchAnchor + BigInt(batchKeys - 1);
                            let rangeProgFrac = 0;
                            if (claimedBlock) {
                                const nSup = claimedBlock.numSuperBlocks || 1n;
                                const supRem = claimedBlock.superIdx % nSup;
                                const inBlk = rangeLen > 0n ? Math.min(1, Number(((batchAnchor - minK + BigInt(batchKeys)) * 1000n) / rangeLen) / 1000) : 1;
                                const baseFrac = claimedBlock.wrapped
                                    ? Math.max(0.95, Number(((nSup - 1n) * 10000n) / nSup) / 10000)
                                    : (Number((supRem * 10000n) / nSup) / 10000);
                                const stepFrac = (nSup <= 1000000000n) ? (inBlk / Number(nSup)) : 0;
                                rangeProgFrac = Math.min(0.999, Math.max(0, baseFrac + stepFrac));
                            } else {
                                curTargetScanned += BigInt(batchKeys);
                                targetScannedMap.set(curTgtSlot, curTargetScanned);
                                let sumFrac = 0;
                                const tTotal = Math.max(1, targets.length);
                                for (let ti = 0; ti < tTotal; ti++) {
                                    if (wrappedTargetsSet.has(ti)) {
                                        sumFrac += 1.0;
                                    } else {
                                        const sc = targetScannedMap.get(ti) || 0n;
                                        const rl = targetRangeLenMap.get(ti) || 0n;
                                        if (sc > 0n && rl > 0n) {
                                            sumFrac += Math.min(1.0, Number((sc * 10000n) / rl) / 10000);
                                        }
                                    }
                                }
                                rangeProgFrac = Math.min(0.999, Math.max(0, sumFrac / tTotal));
                            }
                            this.rangeProgress = rangeProgFrac;
                            if (callbacks && typeof callbacks.onProgress === 'function') {
                                callbacks.onProgress(effCheckedKeys, lastKey > maxK ? maxK : lastKey, this.gpuSpeed, rangeProgFrac);
                            }

                            // Tamamlanan batch'in bitişini kalıcı kaydet (ortak kuyruk, oto-zıplama, dinamik mod ve küçük aralıklar hariç)
                            if (allowPersistCursor && !claimedBlock && !isDynamicMode && !isSmallRange) {
                                let _nb = batchAnchor + BigInt(batchKeys);
                                if (_nb > maxK) _nb = maxK;
                                this._cursorNote(tgtCursorKey, _nb, wrappedToStart, startAtMid);
                            }

                            pending = nextPending;
                            inflightNext = null;

                            if (!pending) {
                                const checkNowMs = performance.now();
                                const hitRangeEnd = anchorBase > maxK;
                                const hitTargetDone = (!claimedBlock && curTargetScanned >= rangeLen) || (claimedBlock && hitRangeEnd && Boolean(claimedBlock.wrapped));
                                if (!hitTargetDone && isSmallRange && hitRangeEnd && startAtMid && !wrappedToStart) {
                                    wrappedToStart = true;
                                    anchorBase = sanitizeAnchorBase(minK);
                                    if (!(await this._fillAnchors(anchorBase, numThreads, mySession))) return;
                                } else {
                                    const hitReanchor = dispatchesSinceReanchor >= MAX_DISPATCHES_PER_ANCHOR;
                                    const hitSliceSwitch = (targets.length > 1 && (checkNowMs - targetSliceStartMs) >= multiPuzzleSliceMs);
                                    const hitDynDwell = Boolean(isDynamicMode && !isSmallDynRange && (checkNowMs - dynAnchorStartMs) >= gpuDynDwellMs);
                                    const hitAutoRotate = Boolean(isAutoAlgoMode && targets.length === 1 && !isDynamicMode && !isSmallDynRange && (checkNowMs - sliceStartMs) >= 15000);
                                    if (hitTargetDone || hitRangeEnd || hitReanchor || hitSliceSwitch || hitDynDwell || hitAutoRotate) {
                                        if (hitTargetDone) {
                                            if (claimedBlock) {
                                                this.wrapCount = (this.wrapCount || 0) + 1;
                                                if (callbacks && typeof callbacks.onRangeWrap === 'function') {
                                                    try { callbacks.onRangeWrap(this.wrapCount, tgt); } catch (_) {}
                                                }
                                            } else {
                                                targetScannedMap.set(curTgtSlot, 0n);
                                                wrappedTargetsSet.add(curTgtSlot);
                                                if (wrappedTargetsSet.size >= targets.length) {
                                                    wrappedTargetsSet.clear();
                                                    this.wrapCount = (this.wrapCount || 0) + 1;
                                                    if (callbacks && typeof callbacks.onRangeWrap === 'function') {
                                                        try { callbacks.onRangeWrap(this.wrapCount, tgt); } catch (_) {}
                                                    }
                                                }
                                            }
                                        }
                                        if (!this.running || mySession !== this._sessionId) return;
                                        if (claimedBlock) {
                                            // Ortak CPU+GPU kuyruğu: mevcut süper-blok bitti, dış döngüde sıradaki bloğu çek
                                        } else if (activeAlgoBlockJump && (hitReanchor || hitRangeEnd || hitTargetDone)) {
                                            targetCursorMap.set(tgtCursorKey, {
                                                anchorBase: null,
                                                wrappedToStart: false,
                                                startAtMid: false,
                                                dynStep: curDynStep,
                                                dynElapsedMs: 0,
                                                algoStep: curAlgoStep + 1
                                            });
                                        } else {
                                            saveWebGpuTargetCursor(targetCursorMap, tgtCursorKey, {
                                                anchorBase,
                                                wrappedToStart,
                                                startAtMid,
                                                minK,
                                                isDynamicMode,
                                                dynStep: curDynStep,
                                                dynElapsedMs: checkNowMs - dynAnchorStartMs,
                                                hitDynDwell,
                                                hitRangeEnd,
                                                sanitizeAnchorBase
                                            });
                                        }
                                        if (targets.length > 1 && (hitSliceSwitch || hitRangeEnd || hitTargetDone)) {
                                            targetIdx++;
                                            targetSliceStartMs = checkNowMs;
                                        }
                                        if (isAutoAlgoMode) gpuAutoIdx++;
                                        break; // Re-anchor (or switch puzzle/algo)
                                    }
                                }
                            }
                            if (dt >= 60) {
                                await new Promise(r => setTimeout(r, 0));
                            }
                        }
                        } finally {
                            if (inflightNext) {
                                const p = inflightNext;
                                inflightNext = null;
                                try { await p.mapPromise; } catch (_) {}
                                try {
                                    const b = readBufs[p.bufIdx];
                                    if (b && b.mapState === 'mapped') b.unmap();
                                } catch (_) {}
                            }
                        }
                    }
                } catch (err) {
                    console.warn('[WebGPU] Run loop error:', err);
                } finally {
                    try {
                        if (this.readBuf && this.readBuf.mapState === 'mapped') this.readBuf.unmap();
                        if (this.readBuf2 && this.readBuf2.mapState === 'mapped') this.readBuf2.unmap();
                    } catch (_) {}
                    if (mySession === this._sessionId) {
                        this.running = false;
                        this.gpuSpeed = 0;
                        this.activeTargetId = null;
                        this.activeTargetCount = 0;
                        if (this.ready) this.statusText = 'Hazır';
                    }
                }
            })();
            this._runPromise = runTask;
            await runTask;
        }

        async startKangaroo(kangEngine, callbacks) {
            if (!kangEngine || !kangEngine.targetPoint || !kangEngine.jumps || kangEngine.jumps.length < 64) return;
            this.stop();
            const mySession = ++this._sessionId;
            this.running = true;
            this.statusText = 'Kangaroo Aktif';

            const prevRun = this._runPromise;
            if (prevRun) {
                try { await prevRun; } catch (_) {}
            }
            if (!this.running || mySession !== this._sessionId) return;

            const runTask = (async () => {
                try {
                    const ok = await this.init();
                    if (!ok || !this.running || mySession !== this._sessionId) return;
                    const kPipe = await this._ensureKangPipe();
                    if (!kPipe || !this.running || mySession !== this._sessionId) return;
                    this.statusText = 'Kangaroo Aktif';

                    const maxKangs = 131072;
                    const kThreads = Math.min(Math.floor(maxKangs / KANG_PER_THREAD), Math.max(1024, (this.activeThreads || DEFAULT_THREADS) >> 1));
                    const totalKangs = kThreads * KANG_PER_THREAD;

                    // Upload 64 jump points & distances from RealPollardKangaroo
                    const jxArr = new Uint32Array(64 * 8);
                    const jyArr = new Uint32Array(64 * 8);
                    const jdArr = new Uint32Array(64 * 8);
                    for (let i = 0; i < 64; i++) {
                        bigIntToU32x8(kangEngine.jumpX[i], jxArr, i * 8);
                        bigIntToU32x8(kangEngine.jumpY[i], jyArr, i * 8);
                        bigIntToU32x8(kangEngine.jumps[i], jdArr, i * 8);
                    }
                    this.device.queue.writeBuffer(this.kJumpXBuf, 0, jxArr);
                    this.device.queue.writeBuffer(this.kJumpYBuf, 0, jyArr);
                    this.device.queue.writeBuffer(this.kJumpDistBuf, 0, jdArr);

                    // Initialize GPU kangaroos: 3-Herd SOTA+ (1/3 Tame + 1/3 Wild1 (+Q') + 1/3 Wild2 (-Q')) or VOW-GPR3K
                    const kxArr = new Uint32Array(totalKangs * 8);
                    const kyArr = new Uint32Array(totalKangs * 8);
                    const kdArr = new Uint32Array(totalKangs * 8);
                    const khArr = new Uint32Array(totalKangs);
                    const tX = BigInt('0x' + kangEngine.targetPoint.getX().toString(16));
                    const tY = BigInt('0x' + kangEngine.targetPoint.getY().toString(16));
                    const span = kangEngine.span > 0n ? kangEngine.span : 1n;
                    const halfSpan = span >> 1n;
                    // SOTA 3-Sürü (1.36√N) + Kanonik ±P Negasyon: Q' = Q - mid·G otomatik merkezleme (NovaKangarooSimdEngine ile %100 ortak tuzak uzayı!)
                    if (span > 16n && kangEngine && kangEngine.isSotaNeg !== false && (!kangEngine._sotaQPrime || kangEngine._sotaQPrime[0] === 0n)) {
                        const mid = (kangEngine.rangeMin + kangEngine.rangeMax) >> 1n;
                        if (mid > 0n && mid < SECP_N) {
                            const midPt = scalarMul(GX, GY, mid);
                            const qp = pointAddAffine(tX, tY, midPt[0], SECP_P - midPt[1]);
                            if (qp && qp[0] !== 0n) {
                                kangEngine.isSotaNeg = true;
                                kangEngine._sotaQPrime = qp;
                                kangEngine._sotaMid = mid;
                            }
                        }
                    }
                    const isSotaNegInit = Boolean(kangEngine && kangEngine.isSotaNeg && kangEngine._sotaQPrime && kangEngine._sotaQPrime[0] !== 0n);

                    if (isSotaNegInit) {
                        const tameCount = Math.floor(totalKangs / 3);
                        const wildCount = totalKangs - tameCount;
                        const w1Count = wildCount >> 1;
                        let w2Count = wildCount - w1Count;
                        const tSpread = halfSpan > 1n ? halfSpan : 1n;
                        const tStep = (tSpread / BigInt(Math.max(1, tameCount))) || 1n;
                        const tStepPt = scalarMul(GX, GY, tStep % SECP_N || 1n);
                        const sotaBaseOff = (typeof kangEngine._resolveTameBaseOffset === 'function') ? kangEngine._resolveTameBaseOffset(tSpread, 0x475055n) : 0n;
                        let tameD = ((tStep + sotaBaseOff) % SECP_N) || 1n;
                        let tamePt = scalarMul(GX, GY, tameD);

                        const qBase1 = kangEngine._sotaQPrime;
                        const qBase2 = [qBase1[0], SECP_P - qBase1[1]];
                        const wSpread = (span >> 4n) > BigInt(wildCount) ? (span >> 4n) : (span > 4n ? (span >> 2n) : 1n);
                        const wStep = (wSpread / BigInt(Math.max(1, wildCount))) || 1n;
                        const wStepPt = scalarMul(GX, GY, wStep % SECP_N || 1n);
                        let w1D = wStep, w1Pt = pointAddAffine(qBase1[0], qBase1[1], wStepPt[0], wStepPt[1]);
                        if (w1Pt[0] === 0n && w1Pt[1] === 0n) { w1D = (w1D + wStep) % SECP_N || 1n; w1Pt = wStepPt; }
                        let w2D = wStep, w2Pt = pointAddAffine(qBase2[0], qBase2[1], wStepPt[0], wStepPt[1]);
                        if (w2Pt[0] === 0n && w2Pt[1] === 0n) { w2D = (w2D + wStep) % SECP_N || 1n; w2Pt = wStepPt; }

                        const tamePts = batchAdvancePoints(tamePt, tStepPt, tameCount);
                        const w1Pts = batchAdvancePoints(w1Pt, wStepPt, w1Count);
                        const w2Pts = batchAdvancePoints(w2Pt, wStepPt, w2Count);
                        let tIdx = 0, w1Idx = 0, w2Idx = 0;

                        for (let k = 0; k < totalKangs; k++) {
                            let pick = k % 3;
                            if ((pick === 0 && tIdx >= tameCount) || (pick === 1 && w1Idx >= w1Count) || (pick === 2 && w2Idx >= w2Count)) {
                                if (w1Idx < w1Count) pick = 1;
                                else if (w2Idx < w2Count) pick = 2;
                                else pick = 0;
                            }
                            if (pick === 0) {
                                khArr[k] = 0;
                                const pt = tamePts[tIdx++];
                                bigIntToU32x8SoA(pt[0], kxArr, k, totalKangs);
                                bigIntToU32x8SoA(pt[1], kyArr, k, totalKangs);
                                bigIntToU32x8SoA(tameD, kdArr, k, totalKangs);
                                tameD = (tameD + tStep) % SECP_N || 1n;
                            } else if (pick === 1) {
                                khArr[k] = 1;
                                const pt = w1Pts[w1Idx++];
                                bigIntToU32x8SoA(pt[0], kxArr, k, totalKangs);
                                bigIntToU32x8SoA(pt[1], kyArr, k, totalKangs);
                                bigIntToU32x8SoA(w1D, kdArr, k, totalKangs);
                                w1D = (w1D + wStep) % SECP_N || 1n;
                            } else {
                                khArr[k] = 1;
                                const pt = w2Pts[w2Idx++];
                                bigIntToU32x8SoA(pt[0], kxArr, k, totalKangs);
                                bigIntToU32x8SoA(pt[1], kyArr, k, totalKangs);
                                bigIntToU32x8SoA(w2D, kdArr, k, totalKangs);
                                w2D = (w2D + wStep) % SECP_N || 1n;
                            }
                        }
                    } else {
                        const halfKangs = totalKangs >> 1;
                        const quarterKangs = halfKangs >> 1;
                        const tameCount = totalKangs - halfKangs;
                        const w1Count = quarterKangs;
                        const w2Count = halfKangs - quarterKangs;
                        const tSpread = (span / 20n) > BigInt(halfKangs) ? (span / 20n) : span;
                        const tStep = (tSpread / BigInt(Math.max(1, halfKangs))) || 1n;
                        const tameSpanTotal = tStep * BigInt(Math.max(1, halfKangs));
                        const tameOff = (typeof kangEngine._resolveTameBaseOffset === 'function')
                            ? kangEngine._resolveTameBaseOffset(span, 0x475055n)
                            : halfSpan;
                        const maxStartOff = span > tameSpanTotal ? (span - tameSpanTotal) : 0n;
                        let tameAnchorOff = (kangEngine.baseStrategy === 'CENTER')
                            ? (tameOff > (tameSpanTotal >> 1n) ? (tameOff - (tameSpanTotal >> 1n)) : 0n)
                            : tameOff;
                        if (tameAnchorOff > maxStartOff) tameAnchorOff = maxStartOff;
                        const tStart = kangEngine.rangeMin + tameAnchorOff;
                        const tStepPt = scalarMul(GX, GY, tStep % SECP_N || 1n);
                        let tameD = (tStart % SECP_N) || 1n;
                        let tamePt = scalarMul(GX, GY, tameD);

                        const sumBounds = kangEngine.rangeMin + kangEngine.rangeMax;
                        const qBase1 = [tX, tY];
                        let qRefl = qBase1;
                        let hasDistinctRefl = false;
                        if (span > 4n && sumBounds > 0n && sumBounds < SECP_N) {
                            const sumPt = scalarMul(GX, GY, sumBounds);
                            qRefl = pointAddAffine(sumPt[0], sumPt[1], tX, SECP_P - tY);
                            hasDistinctRefl = true;
                        }
                        const wSpread = (span / 50n) > BigInt(halfKangs) ? (span / 50n) : (span > 4n ? (span >> 2n) : 1n);
                        const wStep = (wSpread / BigInt(Math.max(1, halfKangs))) || 1n;
                        const wStepPt = scalarMul(GX, GY, wStep % SECP_N || 1n);
                        let w1D = wStep, w1Pt = pointAddAffine(qBase1[0], qBase1[1], wStepPt[0], wStepPt[1]);
                        let w2D, w2Pt;
                        if (hasDistinctRefl) {
                            w2D = wStep;
                            w2Pt = pointAddAffine(qRefl[0], qRefl[1], wStepPt[0], wStepPt[1]);
                        } else {
                            w2D = (wStep * BigInt(quarterKangs + 1)) % SECP_N || 1n;
                            const w2OffPt = scalarMul(GX, GY, w2D);
                            w2Pt = pointAddAffine(qBase1[0], qBase1[1], w2OffPt[0], w2OffPt[1]);
                        }

                        const tamePts = batchAdvancePoints(tamePt, tStepPt, tameCount);
                        const w1Pts = batchAdvancePoints(w1Pt, wStepPt, w1Count);
                        const w2Pts = batchAdvancePoints(w2Pt, wStepPt, w2Count);
                        let tIdx = 0, w1Idx = 0, w2Idx = 0;

                        for (let k = 0; k < totalKangs; k++) {
                            const isWild = (k & 1) === 1;
                            khArr[k] = isWild ? 1 : 0;
                            if (!isWild) {
                                const pt = tamePts[tIdx++];
                                bigIntToU32x8SoA(pt[0], kxArr, k, totalKangs);
                                bigIntToU32x8SoA(pt[1], kyArr, k, totalKangs);
                                bigIntToU32x8SoA(tameD, kdArr, k, totalKangs);
                                tameD = (tameD + tStep) % SECP_N || 1n;
                            } else if (w1Idx < w1Count) {
                                const pt = w1Pts[w1Idx++];
                                bigIntToU32x8SoA(pt[0], kxArr, k, totalKangs);
                                bigIntToU32x8SoA(pt[1], kyArr, k, totalKangs);
                                bigIntToU32x8SoA(w1D, kdArr, k, totalKangs);
                                w1D = (w1D + wStep) % SECP_N || 1n;
                            } else {
                                const pt = w2Pts[w2Idx++];
                                bigIntToU32x8SoA(pt[0], kxArr, k, totalKangs);
                                bigIntToU32x8SoA(pt[1], kyArr, k, totalKangs);
                                bigIntToU32x8SoA(w2D, kdArr, k, totalKangs);
                                w2D = (w2D + wStep) % SECP_N || 1n;
                            }
                        }
                    }
                    this.device.queue.writeBuffer(this.kangXBuf, 0, kxArr);
                    this.device.queue.writeBuffer(this.kangYBuf, 0, kyArr);
                    this.device.queue.writeBuffer(this.kangDistBuf, 0, kdArr);
                    this.device.queue.writeBuffer(this.kangHerdBuf, 0, khArr);

                    const isSotaNeg = Boolean(kangEngine && kangEngine.isSotaNeg && kangEngine._sotaQPrime && kangEngine._sotaQPrime[0] !== 0n);
                    const isKronecker = Boolean(kangEngine && (kangEngine.isKroneckerLattice || (kangEngine.options && kangEngine.options.herdMode === 'KRONECKER_LATTICE')));
                    const dpMask = kangEngine.dpMask || 0xFFn;
                    const dpMaskLo = Number(dpMask & 0xFFFFFFFFn) >>> 0;
                    const dpMaskHi = Number((dpMask >> 32n) & 0xFFFFFFFFn) >>> 0;
                    const dpBitsEst = Math.max(1, kangEngine.dpBits || dpMask.toString(2).length);
                    const expectedDpsPerStep = totalKangs / Math.pow(2, dpBitsEst);
                    const effStepsPerDisp = Math.max(1, Math.min(KANG_STEPS_PER_DISPATCH, Math.floor((MAX_DP_OUT * 0.5) / Math.max(1, expectedDpsPerStep))));
                    const kParam = new Uint32Array([kThreads, effStepsPerDisp, dpMaskLo, dpMaskHi, isSotaNeg ? 1 : 0, isKronecker ? 1 : 0, 0, 0]);
                    this.device.queue.writeBuffer(this.kangPBuf, 0, kParam);

                    const zeroCount = new Uint32Array([0]);
                    const wgCount = Math.ceil(kThreads / 64);
                    const dpBytes = (1 + MAX_DP_OUT * 17) * 4;
                    const stepsPerDisp = totalKangs * effStepsPerDisp;
                    const dpReadBufs = [this.dpReadBuf, this.dpReadBuf2 || this.dpReadBuf];
                    const useDpDoubleBuf = Boolean(this.dpReadBuf2);

                    const submitKangDisp = (bufIdx) => {
                        this.device.queue.writeBuffer(this.dpOutBuf, 0, zeroCount);
                        const enc = this.device.createCommandEncoder();
                        const pass = enc.beginComputePass();
                        pass.setPipeline(this.kangPipe);
                        pass.setBindGroup(0, this.kangBg);
                        pass.dispatchWorkgroups(wgCount);
                        pass.end();
                        enc.copyBufferToBuffer(this.dpOutBuf, 0, dpReadBufs[bufIdx], 0, dpBytes);
                        this.device.queue.submit([enc.finish()]);
                        const mapPromise = dpReadBufs[bufIdx].mapAsync(GPUMapMode.READ);
                        return { bufIdx, mapPromise };
                    };

                    this.statusText = 'Kangaroo Aktif';

                    let pendingDp = null;
                    let inflightDp = null;
                    let lastDpEndMs = performance.now();
                    try {
                    while (this.running && mySession === this._sessionId && !kangEngine.isSolved) {
                        if (!pendingDp) {
                            lastDpEndMs = performance.now();
                            pendingDp = submitKangDisp(0);
                        }

                        // Çift Tamponlama (Pipelining): GPU sonraki dispatch'i işlerken CPU DP'leri okur!
                        let nextDp = null;
                        if (useDpDoubleBuf && this.running && mySession === this._sessionId && !kangEngine.isSolved) {
                            nextDp = submitKangDisp(1 - pendingDp.bufIdx);
                            nextDp.mapPromise.catch(() => {});
                            inflightDp = nextDp;
                        }

                        await pendingDp.mapPromise;
                        const curBuf = dpReadBufs[pendingDp.bufIdx];
                        if (!this.running || mySession !== this._sessionId) {
                            try { curBuf.unmap(); } catch (_) {}
                            if (nextDp) { inflightDp = null; try { await nextDp.mapPromise; dpReadBufs[nextDp.bufIdx].unmap(); } catch (_) {} }
                            return;
                        }
                        // Zero-copy okuma: tüm 1.1 MB tamponu .slice(0) ile klonlamadan yalnızca count kadar DP işle
                        const out = new Uint32Array(curBuf.getMappedRange());
                        const count = Math.min(MAX_DP_OUT, out[0]);
                        for (let idx = 0; idx < count; idx++) {
                            const ob = 1 + idx * 17;
                            const herdStr = out[ob] === 1 ? 'WILD' : 'TAME';
                            let xBig = 0n, dBig = 0n;
                            for (let w = 7; w >= 0; w--) {
                                xBig = (xBig << 32n) | BigInt(out[ob + 1 + w]);
                                dBig = (dBig << 32n) | BigInt(out[ob + 9 + w]);
                            }
                            if (isSotaNeg && (dBig >> 255n) === 1n) {
                                dBig = dBig - (1n << 256n); // 2's complement işaretli SOTA-Negasyon mesafesi
                            }
                            if (callbacks && typeof callbacks.onTrap === 'function') {
                                callbacks.onTrap(xBig, herdStr, dBig, 0);
                            }
                            if (kangEngine.isSolved) break;
                        }
                        curBuf.unmap();

                        const nowDpMs = performance.now();
                        const dt = Math.max(0.1, nowDpMs - lastDpEndMs);
                        lastDpEndMs = nowDpMs;
                        if (dt > 0) this.gpuSpeed = Math.round(stepsPerDisp / (dt / 1000));

                        if (callbacks && typeof callbacks.onProgress === 'function') {
                            callbacks.onProgress(stepsPerDisp, this.gpuSpeed);
                        }
                        if (kangEngine.isSolved) {
                            if (nextDp) { inflightDp = null; try { await nextDp.mapPromise; dpReadBufs[nextDp.bufIdx].unmap(); } catch (_) {} }
                            this.stop();
                            return;
                        }
                        pendingDp = nextDp;
                        inflightDp = null;
                        if (dt >= 50) await new Promise(r => setTimeout(r, 0));
                    }
                    } finally {
                        if (inflightDp) {
                            const p = inflightDp;
                            inflightDp = null;
                            try { await p.mapPromise; } catch (_) {}
                            try {
                                const b = dpReadBufs[p.bufIdx];
                                if (b && b.mapState === 'mapped') b.unmap();
                            } catch (_) {}
                        }
                    }
                } catch (err) {
                    console.warn('[WebGPU Kangaroo] Run loop error:', err);
                } finally {
                    try {
                        if (this.dpReadBuf && this.dpReadBuf.mapState === 'mapped') this.dpReadBuf.unmap();
                        if (this.dpReadBuf2 && this.dpReadBuf2.mapState === 'mapped') this.dpReadBuf2.unmap();
                    } catch (_) {}
                    if (mySession === this._sessionId) {
                        this.running = false;
                        this.gpuSpeed = 0;
                        this.activeTargetId = null;
                        this.activeTargetCount = 0;
                        if (this.ready) this.statusText = 'Hazır';
                    }
                }
            })();
            this._runPromise = runTask;
            await runTask;
        }

        // === HİBRİT WEBGPU BSGS + BLOOM (v165) ===
        // Baby-Table L1 Bloom (256 KB) GPU VRAM'e yüklenir; Giant-Step (Q - g*S*G) 64-thread Montgomery ile GPU'da taranır.
        async startBsgs(bsgsEngine, callbacks) {
            this.stop();
            const mySession = ++this._sessionId;
            this.running = true;
            this.statusText = 'BSGS GPU Hazırlanıyor...';

            const prevRun = this._runPromise;
            if (prevRun) {
                try { await prevRun; } catch (_) {}
            }
            if (!this.running || mySession !== this._sessionId) return;

            const runTask = (async () => {
                try {
                    const ok = await this.init();
                    if (!ok || !this.running || mySession !== this._sessionId) return;
                    const bPipe = await this._ensureBsgsPipe();
                    if (!bPipe || !this.running || mySession !== this._sessionId) {
                        if (this.ready && !bPipe) this.statusText = 'BSGS Şader Yok';
                        return;
                    }
                    if (!bsgsEngine || !bsgsEngine.isInitialized || !bsgsEngine.targetPoint || !bsgsEngine.bloom) return;

                    const [Qx, Qy] = bsgsEngine.targetPoint;
                    const M = BigInt(bsgsEngine.M);
                    const S = BigInt(bsgsEngine.S);
                    const totalGiants = (bsgsEngine.span + S - 1n) / S + 1n;

                    // 1. Baby-Table Bloom filtresini GPU bloomBuf'a yükle (2 MB Register-Blocked 4-Bit veya 256 KB 3-Hash)
                    const useRegBloom4 = Boolean(bsgsEngine.gpuBloom4 && bsgsEngine.gpuBloom4.length === BLOOM_WORDS);
                    const bsgsBloomMask = useRegBloom4 ? 0x7FFFF : 0x1FFFFF;
                    this.device.queue.writeBuffer(this.bloomBuf, 0, useRegBloom4 ? bsgsEngine.gpuBloom4 : bsgsEngine.bloom);
                    this._lastBloomSig = null;

                    // 2. Thread sayısını toplam giant-step sayısına göre seç (gereksiz boş thread olmasın)
                    const maxT = this.activeThreads || DEFAULT_THREADS;
                    let numThreads = maxT;
                    const neededThreads = Number(totalGiants > 1000000000n ? 1000000000n : ((totalGiants + BigInt(STEPS_PER_THREAD) - 1n) / BigInt(STEPS_PER_THREAD)));
                    if (neededThreads < numThreads) {
                        numThreads = Math.max(64, Math.ceil(neededThreads / 64) * 64);
                    }
                    const giantsPerDisp = numThreads * STEPS_PER_THREAD;
                    const wgCount = Math.ceil(numThreads / 64);

                    // 3. jumpX/jumpY = -(s+1)*S*G (s=0..31) ve slot 32 = -giantsPerDisp*S*G
                    const negSG = (() => {
                        const [sx, sy] = scalarMul(GX, GY, S);
                        return [sx, sy === 0n ? 0n : (SECP_P - sy)];
                    })();
                    const bsgsJX = new Uint32Array(JUMP_SLOTS * 8);
                    const bsgsJY = new Uint32Array(JUMP_SLOTS * 8);
                    let curJ = negSG;
                    for (let s = 0; s < HALF_STEPS; s++) {
                        bigIntToU32x8(curJ[0], bsgsJX, s * 8);
                        bigIntToU32x8(curJ[1], bsgsJY, s * 8);
                        if (s + 1 < HALF_STEPS) curJ = pointAddAffine(curJ[0], curJ[1], negSG[0], negSG[1]);
                    }
                    const dispStepPt = scalarMul(GX, GY, (BigInt(giantsPerDisp) * S) % SECP_N);
                    const negDispY = dispStepPt[1] === 0n ? 0n : (SECP_P - dispStepPt[1]);
                    bigIntToU32x8(dispStepPt[0], bsgsJX, HALF_STEPS * 8);
                    bigIntToU32x8(negDispY, bsgsJY, HALF_STEPS * 8);
                    this.device.queue.writeBuffer(this.jXBuf, 0, bsgsJX);
                    this.device.queue.writeBuffer(this.jYBuf, 0, bsgsJY);
                    this._jBufIsBsgs = true;
                    this._lastKeysPerDisp = 0;

                    // 4. Başlangıç giant-step merkez noktalarını (Q - (baseGiant + tid*65 + 32)*S*G) doldur
                    // GPU dilimi: CPU worker'larla çakışmaması için büyük aralıklarda üst yarıdan başlar, sonra başa sarar.
                    let giantBase = (totalGiants > BigInt(giantsPerDisp) * 4n) ? (totalGiants >> 1n) : 0n;
                    let wrapped = false;
                    const negStridePt = scalarMul(GX, GY, (BigInt(STEPS_PER_THREAD) * S) % SECP_N);
                    const negStride = [negStridePt[0], negStridePt[1] === 0n ? 0n : (SECP_P - negStridePt[1])];

                    const fillBsgsAnchors = async (gStart) => {
                        const center0Scalar = (bsgsEngine.rangeMin + M + (gStart + BigInt(HALF_STEPS)) * S) % SECP_N;
                        const [c0x, c0y] = scalarMul(GX, GY, center0Scalar);
                        const pt0 = (Qx === c0x && Qy === c0y)
                            ? [0n, 0n]
                            : pointAddAffine(Qx, Qy, c0x, c0y === 0n ? 0n : (SECP_P - c0y));
                        // Seri 128-elemanlı stride tablosuyla hızlı Montgomery dolum
                        const CHUNK = 128;
                        const sTab = new Array(CHUNK);
                        let sc = negStride;
                        for (let j = 0; j < CHUNK; j++) {
                            sTab[j] = sc;
                            if (j + 1 < CHUNK) sc = pointAddAffine(sc[0], sc[1], negStride[0], negStride[1]);
                        }
                        let basePt = pt0;
                        const dx = new Array(CHUNK);
                        const c = new Array(CHUNK);
                        let lastYield = performance.now();
                        const numChunks = Math.ceil(numThreads / CHUNK);
                        for (let ch = 0; ch < numChunks; ch++) {
                            const tBase = ch * CHUNK;
                            const cnt = Math.min(CHUNK, numThreads - tBase);
                            bigIntToU32x8SoA(basePt[0], this.ptXArr, tBase, numThreads);
                            bigIntToU32x8SoA(basePt[1], this.ptYArr, tBase, numThreads);
                            let fallback = (basePt[0] === 0n && basePt[1] === 0n);
                            if (!fallback) {
                                for (let j = 0; j < CHUNK; j++) {
                                    const diff = (sTab[j][0] - basePt[0] + SECP_P) % SECP_P;
                                    if (diff === 0n) { fallback = true; break; }
                                    dx[j] = diff;
                                    c[j] = (j === 0) ? diff : (c[j - 1] * diff) % SECP_P;
                                }
                            }
                            if (fallback) {
                                for (let j = 0; j < cnt - 1; j++) {
                                    const pt = pointAddAffine(basePt[0], basePt[1], sTab[j][0], sTab[j][1]);
                                    bigIntToU32x8SoA(pt[0], this.ptXArr, tBase + 1 + j, numThreads);
                                    bigIntToU32x8SoA(pt[1], this.ptYArr, tBase + 1 + j, numThreads);
                                }
                                basePt = pointAddAffine(basePt[0], basePt[1], sTab[CHUNK - 1][0], sTab[CHUNK - 1][1]);
                            } else {
                                let invAll = modInv(c[CHUNK - 1], SECP_P);
                                const bx = basePt[0], by = basePt[1];
                                let nextBase = basePt;
                                for (let j = CHUNK - 1; j >= 0; j--) {
                                    const invDx = (j === 0) ? invAll : (invAll * c[j - 1]) % SECP_P;
                                    if (j > 0) invAll = (invAll * dx[j]) % SECP_P;
                                    const sx = sTab[j][0], sy = sTab[j][1];
                                    const lam = ((sy - by + SECP_P) * invDx) % SECP_P;
                                    const nx = (lam * lam - bx - sx + 2n * SECP_P) % SECP_P;
                                    const ny = (lam * (bx - nx + SECP_P) - by + SECP_P) % SECP_P;
                                    if (j === CHUNK - 1) {
                                        nextBase = [nx, ny];
                                    } else if (1 + j < cnt) {
                                        bigIntToU32x8SoA(nx, this.ptXArr, tBase + 1 + j, numThreads);
                                        bigIntToU32x8SoA(ny, this.ptYArr, tBase + 1 + j, numThreads);
                                    }
                                }
                                basePt = nextBase;
                            }
                            if (ch + 1 < numChunks && (performance.now() - lastYield) >= 16) {
                                await new Promise(r => setTimeout(r, 0));
                                if (!this.running || mySession !== this._sessionId) return false;
                                lastYield = performance.now();
                            }
                        }
                        if (!this.running || mySession !== this._sessionId) return false;
                        this.device.queue.writeBuffer(this.ptXBuf, 0, this.ptXArr, 0, numThreads * 8);
                        this.device.queue.writeBuffer(this.ptYBuf, 0, this.ptYArr, 0, numThreads * 8);
                        return true;
                    };

                    if (!(await fillBsgsAnchors(giantBase))) return;
                    const paramBatchArr = new Uint32Array(MAX_BATCH_DISPATCHES * 64);
                    const zeroHit = new Uint32Array(5);
                    const readBufs = [this.readBuf, this.readBuf2 || this.readBuf];
                    const useDoubleBuf = Boolean(this.readBuf2);
                    this.statusText = 'BSGS GPU Aktif';

                    const submitBsgsBatch = (bufIdx, gAnchor, bDispatches) => {
                        this.device.queue.writeBuffer(this.outBuf, 0, zeroHit);
                        for (let d = 0; d < bDispatches; d++) {
                            const base = d * 64;
                            paramBatchArr[base + 5] = HALF_STEPS;
                            paramBatchArr[base + 6] = numThreads;
                            paramBatchArr[base + 7] = d;
                            paramBatchArr[base + 8] = bsgsBloomMask;
                            paramBatchArr[base + 9] = useRegBloom4 ? 1 : 0;
                        }
                        this.device.queue.writeBuffer(this.pBuf, 0, paramBatchArr, 0, bDispatches * 64);
                        const enc = this.device.createCommandEncoder();
                        const pass = enc.beginComputePass();
                        pass.setPipeline(this.bsgsPipe);
                        for (let d = 0; d < bDispatches; d++) {
                            pass.setBindGroup(0, this.bg, [d * 256]);
                            pass.dispatchWorkgroups(wgCount);
                        }
                        pass.end();
                        enc.copyBufferToBuffer(this.outBuf, 0, readBufs[bufIdx], 0, OUT_HIT_BYTES);
                        this.device.queue.submit([enc.finish()]);
                        const mapPromise = readBufs[bufIdx].mapAsync(GPUMapMode.READ);
                        return { bufIdx, mapPromise, gAnchor, batchGiants: bDispatches * giantsPerDisp };
                    };

                    let pending = null;
                    let inflightNext = null;
                    let lastMs = performance.now();
                    let bsgsBatch = Math.min(MAX_BATCH_DISPATCHES, Math.max(2, this._adaptiveBatch || 4));
                    const fastScalarMul = (typeof NovaWasmEngine !== 'undefined' && NovaWasmEngine && typeof NovaWasmEngine.scalarMul === 'function')
                        ? (k) => NovaWasmEngine.scalarMul(k)
                        : (k) => scalarMul(GX, GY, k);
                    try {
                        while (this.running && mySession === this._sessionId && !bsgsEngine.isSolved) {
                            const bDisp = bsgsBatch;
                            if (!pending) {
                                lastMs = performance.now();
                                pending = submitBsgsBatch(0, giantBase, bDisp);
                                giantBase += BigInt(pending.batchGiants);
                            }
                            let nextPending = null;
                            if (useDoubleBuf && this.running && mySession === this._sessionId && giantBase < totalGiants) {
                                nextPending = submitBsgsBatch(1 - pending.bufIdx, giantBase, bDisp);
                                nextPending.mapPromise.catch(() => {});
                                inflightNext = nextPending;
                                giantBase += BigInt(nextPending.batchGiants);
                            }
                            await pending.mapPromise;
                            const curBuf = readBufs[pending.bufIdx];
                            if (!this.running || mySession !== this._sessionId) {
                                try { curBuf.unmap(); } catch (_) {}
                                return;
                            }
                            const view = new Uint32Array(curBuf.getMappedRange());
                            const rawHitCount = view[4] >>> 0;
                            const bCount = Math.min(MAX_BLOOM_HITS, rawHitCount);
                            const hitsCopy = bCount > 0 ? view.slice(5, 5 + bCount * 3) : null;
                            curBuf.unmap();
                            const nowMs = performance.now();
                            const dt = Math.max(0.1, nowMs - lastMs);
                            lastMs = nowMs;
                            // Uyarlanır BSGS batch boyutu: SHA-256/RIPEMD-160 olmadığı için 32 dispatch'e kadar ölçeklenir (2x-4x hız)
                            const _lowMs = this.batchLowMs || 22, _highMs = this.batchHighMs || 55;
                            if (dt < _lowMs && bsgsBatch < MAX_BATCH_DISPATCHES) {
                                bsgsBatch = Math.min(MAX_BATCH_DISPATCHES, bsgsBatch + 2);
                            } else if (dt > _highMs && bsgsBatch > 1) {
                                bsgsBatch = Math.max(1, bsgsBatch >> 1);
                            }
                            // Her Giant-Step, Baby-Table (-M..+M) sayesinde S = 2*M anahtarı kapsar
                            const effKeys = pending.batchGiants * Number(S > 1000000000n ? 1000000000n : S);
                            this.gpuSpeed = Math.round(pending.batchGiants / (dt / 1000));

                            if (hitsCopy) {
                                for (let b = 0; b < bCount; b++) {
                                    const ob = b * 3;
                                    const hTid = hitsCopy[ob], hStep = hitsCopy[ob + 1], hDisp = hitsCopy[ob + 2];
                                    const gIdx = pending.gAnchor + BigInt(hDisp) * BigInt(giantsPerDisp) + BigInt(hTid) * BigInt(STEPS_PER_THREAD) + BigInt(hStep);
                                    if (gIdx > totalGiants) continue;
                                    const centerScalar = bsgsEngine.rangeMin + M + gIdx * S;
                                    const [cx, cy] = fastScalarMul(centerScalar % SECP_N);
                                    const candX = (Qx === cx && Qy === cy)
                                        ? 0n
                                        : pointAddAffine(Qx, Qy, cx, cy === 0n ? 0n : (SECP_P - cy))[0];
                                    if (bsgsEngine._checkPoint(candX, centerScalar) && bsgsEngine.isSolved && bsgsEngine.solvedKey) {
                                        if (nextPending) { inflightNext = null; try { await nextPending.mapPromise; readBufs[nextPending.bufIdx].unmap(); } catch (_) {} }
                                        this.stop();
                                        if (callbacks && typeof callbacks.onWin === 'function') {
                                            callbacks.onWin(bsgsEngine.solvedKey);
                                        }
                                        return;
                                    }
                                }
                            }
                            if (callbacks && typeof callbacks.onProgress === 'function') {
                                callbacks.onProgress(pending.batchGiants, effKeys, this.gpuSpeed);
                            }
                            pending = nextPending;
                            inflightNext = null;

                            if (!pending && giantBase >= totalGiants) {
                                if (!wrapped) {
                                    wrapped = true;
                                    giantBase = 0n;
                                    if (!(await fillBsgsAnchors(giantBase))) return;
                                } else {
                                    break;
                                }
                            }
                            if (dt >= 50) await new Promise(r => setTimeout(r, 0));
                        }
                    } finally {
                        if (inflightNext) {
                            const p = inflightNext;
                            inflightNext = null;
                            try { await p.mapPromise; } catch (_) {}
                            try { const b = readBufs[p.bufIdx]; if (b && b.mapState === 'mapped') b.unmap(); } catch (_) {}
                        }
                    }
                } catch (err) {
                    console.warn('[WebGPU BSGS] Run loop error:', err);
                    this.lastError = 'BSGS GPU Hatası: ' + ((err && err.message) ? err.message : String(err));
                } finally {
                    try {
                        if (this.readBuf && this.readBuf.mapState === 'mapped') this.readBuf.unmap();
                        if (this.readBuf2 && this.readBuf2.mapState === 'mapped') this.readBuf2.unmap();
                    } catch (_) {}
                    if (mySession === this._sessionId) {
                        this.running = false;
                        this.gpuSpeed = 0;
                        this.activeTargetId = null;
                        this.activeTargetCount = 0;
                        if (this.ready) this.statusText = 'Hazır';
                    }
                }
            })();
            this._runPromise = runTask;
            await runTask;
        }

        // === WEBGPU ÇOKLU-HEDEF PARALEL POLLARD'S RHO (v165) ===
        // Mevcut WGSL_KANGAROO_KERNEL (64-thread Montgomery + DP çıkışı) üzerinde tüm hedefler için paralel r-adding yürüyüşü.
        async startMultiTargetRho(rhoEngine, callbacks) {
            this.stop();
            const mySession = ++this._sessionId;
            this.running = true;
            this.statusText = 'Rho GPU Hazırlanıyor...';

            const prevRun = this._runPromise;
            if (prevRun) {
                try { await prevRun; } catch (_) {}
            }
            if (!this.running || mySession !== this._sessionId) return;

            const runTask = (async () => {
                try {
                    const ok = await this.init();
                    if (!ok || !this.running || mySession !== this._sessionId) return;
                    const rPipe = await this._ensureKangPipe();
                    if (!rPipe || !this.running || mySession !== this._sessionId) return;
                    if (!rhoEngine || !rhoEngine.isInitialized || !Array.isArray(rhoEngine.targets) || rhoEngine.targets.length === 0) return;

                    // 1. Teske adım tablosunu (R = 32 veya 64) 64-slotlu kJump tamponlarına yükle
                    const R = rhoEngine.R || rhoEngine.stepX.length;
                    const kjX = new Uint32Array(64 * 8);
                    const kjY = new Uint32Array(64 * 8);
                    const kjD = new Uint32Array(64 * 8);
                    for (let j = 0; j < 64; j++) {
                        const srcIdx = j % R;
                        bigIntToU32x8(rhoEngine.stepX[srcIdx], kjX, j * 8);
                        bigIntToU32x8(rhoEngine.stepY[srcIdx], kjY, j * 8);
                        bigIntToU32x8(rhoEngine.stepA[srcIdx], kjD, j * 8);
                    }
                    this.device.queue.writeBuffer(this.kJumpXBuf, 0, kjX);
                    this.device.queue.writeBuffer(this.kJumpYBuf, 0, kjY);
                    this.device.queue.writeBuffer(this.kJumpDistBuf, 0, kjD);

                    // 2. Yoğunluğa göre GPU Rho yürüyücü sayısını belirle
                    const inten = this.intensity || 'MEDIUM';
                    const kThreads = inten === 'LOW' ? 512 : (inten === 'HIGH' ? 2048 : (inten === 'ULTRA' ? 4096 : (inten === 'MAX' ? 8192 : 1024)));
                    const totalWalkers = kThreads * KANG_PER_THREAD;
                    const stepsPerDispatch = 64;

                    const kxArr = new Uint32Array(totalWalkers * 8);
                    const kyArr = new Uint32Array(totalWalkers * 8);
                    const kdArr = new Uint32Array(totalWalkers * 8);
                    const khArr = new Uint32Array(totalWalkers);

                    const targets = rhoEngine.targets;
                    const nT = targets.length;
                    const randSeed = BigInt(Math.floor(Math.random() * 0xFFFFFFFF)) ^ 0xA5A55A5AA5A55A5An;
                    const incStep = (BigInt(rhoEngine.stepA[0] || 1n) + 17n) % SECP_N || 1n;
                    const incPt = scalarMul(GX, GY, incStep);

                    // Her hedef için Tame (b=0) ve Wild (b=1) yürüyücülerini batchAdvancePoints(startPt, stepPt, count) ile %100 kesin üret
                    const perTarget = Math.floor(totalWalkers / nT);
                    let wCursor = 0;
                    for (let ti = 0; ti < nT; ti++) {
                        const t = targets[ti];
                        const countForT = (ti === nT - 1) ? (totalWalkers - wCursor) : perTarget;
                        if (countForT <= 0) continue;
                        const tameCnt = countForT >> 1;
                        const wildCnt = countForT - tameCnt;
                        const sp = t.max > t.min ? (t.max - t.min) : 1n;
                        const s0 = (t.min + ((randSeed * BigInt(ti + 1) * 0x9E3779B97F4A7C15n) % (sp > 0n ? sp : 1n))) % SECP_N;
                        let tameD = s0 === 0n ? 1n : s0;
                        const tameStartPt = scalarMul(GX, GY, tameD);
                        let wildD = (((randSeed ^ BigInt(ti * 1337 + 7)) % (sp > 0n ? sp : 1n)) % SECP_N) || 1n;
                        const wildOffPt = scalarMul(GX, GY, wildD);
                        const wildStartPt = pointAddAffine(t.x, t.y, wildOffPt[0], wildOffPt[1]);

                        if (tameCnt > 0) {
                            const tamePts = batchAdvancePoints(tameStartPt, incPt, tameCnt);
                            for (let k = 0; k < tameCnt; k++) {
                                const pt = tamePts[k];
                                bigIntToU32x8SoA(pt[0], kxArr, wCursor, totalWalkers);
                                bigIntToU32x8SoA(pt[1], kyArr, wCursor, totalWalkers);
                                bigIntToU32x8SoA(tameD, kdArr, wCursor, totalWalkers);
                                khArr[wCursor] = (ti & 0xFFFF) >>> 0; // b = 0
                                tameD = (tameD + incStep) % SECP_N;
                                wCursor++;
                            }
                        }
                        if (wildCnt > 0) {
                            const wildPts = batchAdvancePoints(wildStartPt, incPt, wildCnt);
                            for (let k = 0; k < wildCnt; k++) {
                                const pt = wildPts[k];
                                bigIntToU32x8SoA(pt[0], kxArr, wCursor, totalWalkers);
                                bigIntToU32x8SoA(pt[1], kyArr, wCursor, totalWalkers);
                                bigIntToU32x8SoA(wildD, kdArr, wCursor, totalWalkers);
                                khArr[wCursor] = ((1 << 16) | (ti & 0xFFFF)) >>> 0; // b = 1
                                wildD = (wildD + incStep) % SECP_N;
                                wCursor++;
                            }
                        }
                    }

                    this.device.queue.writeBuffer(this.kangXBuf, 0, kxArr);
                    this.device.queue.writeBuffer(this.kangYBuf, 0, kyArr);
                    this.device.queue.writeBuffer(this.kangDistBuf, 0, kdArr);
                    this.device.queue.writeBuffer(this.kangHerdBuf, 0, khArr);

                    const dpMask = BigInt(rhoEngine.dpMask || 0xFFn);
                    const dpMaskLo = Number(dpMask & 0xFFFFFFFFn) >>> 0;
                    const dpMaskHi = Number((dpMask >> 32n) & 0xFFFFFFFFn) >>> 0;
                    // DP tampon taşmasını önlemek ve büyük aralıklarda 2x hızlanmak için adım sayısını dpBits'e göre otomatik kalibre et
                    const dpBitsEst = Math.max(1, rhoEngine.dpBits || dpMask.toString(2).length);
                    const expectedDpsPerStep = totalWalkers / Math.pow(2, dpBitsEst);
                    const effStepsPerDisp = Math.max(1, Math.min(KANG_STEPS_PER_DISPATCH, Math.floor((MAX_DP_OUT * 0.5) / Math.max(1, expectedDpsPerStep))));
                    const kangParams = new Uint32Array([kThreads, effStepsPerDisp, dpMaskLo, dpMaskHi, 0, 0, 1, 0]);
                    this.device.queue.writeBuffer(this.kangPBuf, 0, kangParams);

                    const zeroDp = new Uint32Array([0]);
                    const dpBytes = (1 + MAX_DP_OUT * 17) * 4;
                    const wgCount = Math.ceil(kThreads / 64);
                    const stepsPerBatch = totalWalkers * effStepsPerDisp;
                    const dpReadBufs = [this.dpReadBuf, this.dpReadBuf2 || this.dpReadBuf];
                    const useDoubleBuf = Boolean(this.dpReadBuf2);

                    const submitRhoBatch = (bufIdx) => {
                        this.device.queue.writeBuffer(this.dpOutBuf, 0, zeroDp);
                        const enc = this.device.createCommandEncoder();
                        const pass = enc.beginComputePass();
                        pass.setPipeline(this.kangPipe);
                        pass.setBindGroup(0, this.kangBg);
                        pass.dispatchWorkgroups(wgCount);
                        pass.end();
                        enc.copyBufferToBuffer(this.dpOutBuf, 0, dpReadBufs[bufIdx], 0, dpBytes);
                        this.device.queue.submit([enc.finish()]);
                        return { bufIdx, mapPromise: dpReadBufs[bufIdx].mapAsync(GPUMapMode.READ) };
                    };

                    this.statusText = 'Rho GPU Aktif';
                    let pendingDp = null;
                    let inflightDp = null;
                    let lastMs = performance.now();
                    try {
                        while (this.running && mySession === this._sessionId && !rhoEngine.isSolved) {
                            if (!pendingDp) {
                                lastMs = performance.now();
                                pendingDp = submitRhoBatch(0);
                            }
                            let nextDp = null;
                            if (useDoubleBuf && this.running && mySession === this._sessionId) {
                                nextDp = submitRhoBatch(1 - pendingDp.bufIdx);
                                nextDp.mapPromise.catch(() => {});
                                inflightDp = nextDp;
                            }
                            await pendingDp.mapPromise;
                            const curBuf = dpReadBufs[pendingDp.bufIdx];
                            if (!this.running || mySession !== this._sessionId) {
                                try { curBuf.unmap(); } catch (_) {}
                                return;
                            }
                            // Zero-copy okuma: 2.2 MB tamponu klonlamadan yalnızca dpCount kadar DP işle
                            const view = new Uint32Array(curBuf.getMappedRange());
                            const dpCount = Math.min(MAX_DP_OUT, view[0]);
                            const trapsToRelay = [];
                            let solvedNow = false;
                            for (let s = 0; s < dpCount; s++) {
                                const ob = 1 + s * 17;
                                const packed = view[ob] >>> 0;
                                const bVal = (packed >>> 16) & 1;
                                const tIdx = packed & 0xFFFF;
                                const xBig = u32x8ToBigInt(view, ob + 1);
                                const aBig = u32x8ToBigInt(view, ob + 9) % SECP_N;
                                // D6 GLV 6-Katlı Bölüm Uzayı (min(x, βx, β²x) + br): CPU MultiTargetRho ile %100 ortak tuzak uzayı!
                                let dpKey = xBig;
                                let brVal = 0;
                                if (typeof rhoEngine._canonGLV === 'function') {
                                    const [cX, br] = rhoEngine._canonGLV(xBig);
                                    dpKey = cX & 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFn;
                                    brVal = br;
                                }
                                if (rhoEngine.addRemoteTrap(dpKey, { a: aBig, b: bVal, tIdx, br: brVal })) {
                                    solvedNow = true;
                                    break;
                                }
                                if (trapsToRelay.length < 512) {
                                    trapsToRelay.push({ dpKeyHex: dpKey.toString(16), aHex: aBig.toString(16), b: bVal, tIdx, br: brVal });
                                }
                            }
                            curBuf.unmap();
                            const nowMs = performance.now();
                            const dt = Math.max(0.1, nowMs - lastMs);
                            lastMs = nowMs;
                            this.gpuSpeed = Math.round(stepsPerBatch / (dt / 1000));

                            if (solvedNow) {
                                if (nextDp) { inflightDp = null; try { await nextDp.mapPromise; dpReadBufs[nextDp.bufIdx].unmap(); } catch (_) {} }
                                this.stop();
                                if (callbacks && typeof callbacks.onWin === 'function') {
                                    callbacks.onWin(rhoEngine.solvedKey, rhoEngine.solvedTarget);
                                }
                                return;
                            }
                            if (trapsToRelay.length > 0 && callbacks && typeof callbacks.onTraps === 'function') {
                                callbacks.onTraps(trapsToRelay);
                            }
                            if (callbacks && typeof callbacks.onProgress === 'function') {
                                callbacks.onProgress(stepsPerBatch, this.gpuSpeed);
                            }
                            pendingDp = nextDp;
                            inflightDp = null;
                            if (dt >= 50) await new Promise(r => setTimeout(r, 0));
                        }
                    } finally {
                        if (inflightDp) {
                            const p = inflightDp;
                            inflightDp = null;
                            try { await p.mapPromise; } catch (_) {}
                            try { const b = dpReadBufs[p.bufIdx]; if (b && b.mapState === 'mapped') b.unmap(); } catch (_) {}
                        }
                    }
                } catch (err) {
                    console.warn('[WebGPU Rho] Run loop error:', err);
                    this.lastError = 'Rho GPU Hatası: ' + ((err && err.message) ? err.message : String(err));
                } finally {
                    try {
                        if (this.dpReadBuf && this.dpReadBuf.mapState === 'mapped') this.dpReadBuf.unmap();
                        if (this.dpReadBuf2 && this.dpReadBuf2.mapState === 'mapped') this.dpReadBuf2.unmap();
                    } catch (_) {}
                    if (mySession === this._sessionId) {
                        this.running = false;
                        this.gpuSpeed = 0;
                        this.activeTargetId = null;
                        this.activeTargetCount = 0;
                        if (this.ready) this.statusText = 'Hazır';
                    }
                }
            })();
            this._runPromise = runTask;
            await runTask;
        }

        destroy() {
            this.stop();
            const bufs = [
                'pBuf', 'ptXBuf', 'ptYBuf', 'jXBuf', 'jYBuf', 'outBuf', 'readBuf', 'readBuf2', 'bloomBuf',
                '_tsResolveBuf', '_tsReadBuf',
                'kangPBuf', 'kangXBuf', 'kangYBuf', 'kangDistBuf', 'kangHerdBuf',
                'kJumpXBuf', 'kJumpYBuf', 'kJumpDistBuf', 'dpOutBuf', 'dpReadBuf', 'dpReadBuf2',
                'ancPBuf', 'ancBaseXBuf', 'ancBaseYBuf', 'ancStrideXBuf', 'ancStrideYBuf'
            ];
            for (const name of bufs) {
                if (this[name]) {
                    try { this[name].destroy(); } catch (_) {}
                    this[name] = null;
                }
            }
            if (this._tsQuerySet) {
                try { this._tsQuerySet.destroy(); } catch (_) {}
                this._tsQuerySet = null;
            }
            this._tsBusy = false;
            this._tsActive = false;
            if (this.device) {
                this._intentionalDestroy = true;
                try { this.device.destroy(); } catch (_) {}
            }
            this.ready = false;
            this._initPromise = null;
            this._lastKeysPerDisp = 0;
            this._lastBloomSig = null;
            this._pipeLayout = null;
            this.pipe = null;
            this.pipeFast = null;
            this.pipeUncomp = null;
            this._pipeFastFailed = false;
            this.bsgsPipe = null;
            this.kangPipe = null;
            this.anchorPipe = null;
            this.anchorBg = null;
            this.bg = null;
            this.kangBg = null;
            this.device = null;
        }
    }

    global.SiriusWebGpuSeedHelper = {
        computeWebGpuAnchorBase, gpuVanDerCorput32, resolveWebGpuTargetCursor, saveWebGpuTargetCursor,
        resolveWebGpuScanPlan, decodeWebGpuGlvSubKey,
        batchAdvancePoints, pointAddAffine, scalarMul, modInv,
        HALF_STEPS, STEPS_PER_THREAD, MAX_THREADS, INTENSITY_MAP,
        hash160HexToU32x5,
        getWgslShaders: () => ({ WGSL_KERNEL, WGSL_KERNEL_FAST, WGSL_KERNEL_UNCOMPRESSED, WGSL_ANCHOR_INIT, WGSL_KANGAROO_KERNEL, WGSL_BSGS_KERNEL })
    };
    global.SiriusHybridWorkQueue = SiriusHybridWorkQueue;
    global.SiriusWebGpuScanner = SiriusWebGpuScanner;
    global.siriusWebGpu = new SiriusWebGpuScanner();
})(typeof window !== 'undefined' ? window : globalThis);
