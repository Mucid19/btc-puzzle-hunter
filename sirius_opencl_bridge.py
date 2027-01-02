#!/usr/bin/env python3
"""
sirius_opencl_bridge.py — SiriuS Native 64-Bit OpenCL GPU Bridge + Local HTTP Server
Zero external dependencies (Python 3.12 stdlib + Windows OpenCL.dll via ctypes).
Runs native 64-bit ulong + mul_hi secp256k1 P±iG + SHA-256 + RIPEMD-160 on AMD/NVIDIA/Intel GPUs.
"""
import atexit
import base64
import ctypes
from ctypes import (
    c_int, c_uint, c_int32, c_uint8, c_uint32, c_uint64, c_size_t, c_void_p, c_char_p,
    POINTER, byref, create_string_buffer
)
import hashlib
import http.server
import json
import math
import os
import re
import socketserver
import struct
import sys
import tempfile
import threading
import time
import urllib.parse

SECP_P = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEFFFFFC2F
SECP_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141
SECP_BETA = 0x7AE96A2B657C07106E64479EAC3434E99CF0497512F58995C1396C28719501EE
SECP_BETA2 = (SECP_BETA * SECP_BETA) % SECP_P
SECP_LAMBDA = 0x5363AD4CC05C30E0A5261C028812645A122E22EA20816678DF02967C1B23BD72
SECP_LAMBDA2 = (SECP_LAMBDA * SECP_LAMBDA) % SECP_N
GX = 0x79BE667EF9DCBBAC55A06295CE870B07029BFCDB2DCE28D959F2815B16F81798
GY = 0x483ADA7726A3C4655DA4FBFC0E1108A8FD17B448A68554199C47D08FFB10D4B8

HALF_STEPS = 32
STEPS_PER_THREAD = HALF_STEPS * 2 + 1  # 65 keys/thread (4,160 keys per fe_inv in Wave64!)
JUMP_SLOTS = HALF_STEPS + 1            # 33 slots: 0..31 = 1G..32G, slot 32 = keysPerDisp * G
POLARIS_HALF_MAX = 512                 # v238 4-Stage Zero-Spill Polaris Engine: up to 1,025 keys/thread (16KB K-cache resonance, 0B spill!)
KANG_PER_THREAD = 16
MAX_DP_OUT = 32768
MAX_BSGS_HITS = 256
MAX_S4_CANDS = 512                     # v252 Zero-Call Polaris-S4 candidate + sentinel-4 buffer (11 uint32/entry -> 22.5 KB)
S4_CAND_WORDS = 1 + MAX_S4_CANDS * 11
BLOOM_WORDS = 524288                   # 2 MB Register-Blocked 4-Bit Bloom (mask 0x7FFFF)

def parse_pubkey_hex(hex_str):
    h = str(hex_str or "").strip().lower().replace("0x", "")
    if len(h) == 66 and h[:2] in ("02", "03"):
        x = int(h[2:], 16)
        rhs = (pow(x, 3, SECP_P) + 7) % SECP_P
        y = pow(rhs, (SECP_P + 1) // 4, SECP_P)
        if (y * y) % SECP_P != rhs:
            return None
        if (y & 1) != (int(h[:2], 16) & 1):
            y = SECP_P - y
        return (x, y)
    if len(h) == 130 and h[:2] == "04":
        return (int(h[2:66], 16), int(h[66:], 16))
    return None

def canon_glv_py(x):
    x1 = (x * SECP_BETA) % SECP_P
    x2 = (x * SECP_BETA2) % SECP_P
    best, br = x, 0
    if x1 < best:
        best, br = x1, 1
    if x2 < best:
        best, br = x2, 2
    return best, br

# ==================== PURE PYTHON SECP256K1 HOST MATH (JACOBIAN + 4-BIT WINDOWED G) ====================
def pt_add(p1, p2):
    if p1 is None:
        return p2
    if p2 is None:
        return p1
    x1, y1 = p1
    x2, y2 = p2
    if x1 == x2:
        if y1 != y2 or y1 == 0:
            return None
        lam = (3 * x1 * x1 * pow((2 * y1) % SECP_P, -1, SECP_P)) % SECP_P
    else:
        lam = ((y2 - y1) * pow((x2 - x1) % SECP_P, -1, SECP_P)) % SECP_P
    x3 = (lam * lam - x1 - x2) % SECP_P
    y3 = (lam * (x1 - x3) - y1) % SECP_P
    return (x3, y3)

def _jac_double(p):
    if p is None:
        return None
    x1, y1, z1 = p
    if y1 == 0 or z1 == 0:
        return None
    P = SECP_P
    a = (x1 * x1) % P
    b = (y1 * y1) % P
    c = (b * b) % P
    t = x1 + b
    d = (2 * (t * t - a - c)) % P
    e = (3 * a) % P
    x3 = (e * e - 2 * d) % P
    y3 = (e * (d - x3) - 8 * c) % P
    z3 = (2 * y1 * z1) % P
    return (x3, y3, z3)

def _jac_add_aff(p, q):
    if q is None:
        return p
    x2, y2 = q
    if p is None:
        return (x2, y2, 1)
    x1, y1, z1 = p
    if z1 == 0:
        return (x2, y2, 1)
    P = SECP_P
    z1z1 = (z1 * z1) % P
    u2 = (x2 * z1z1) % P
    s2 = (y2 * z1 * z1z1) % P
    h = (u2 - x1) % P
    r = (s2 - y1) % P
    if h == 0:
        return _jac_double(p) if r == 0 else None
    hh = (h * h) % P
    hhh = (h * hh) % P
    v = (x1 * hh) % P
    x3 = (r * r - hhh - 2 * v) % P
    y3 = (r * (v - x3) - y1 * hhh) % P
    z3 = (z1 * h) % P
    return (x3, y3, z3)

_G_WIN4 = None
def _get_g_win4():
    global _G_WIN4
    if _G_WIN4 is not None:
        return _G_WIN4
    tbl = []
    base = (GX, GY)
    for _ in range(64):
        row = [None] * 16
        cur = base
        for d in range(1, 16):
            row[d] = cur
            cur = pt_add(cur, base)
        tbl.append(row)
        base = cur  # 16 * base
    _G_WIN4 = tbl
    return tbl

def scalar_mul(k, pt=(GX, GY)):
    k = k % SECP_N
    if k == 0 or pt is None:
        return None
    P = SECP_P
    if pt[0] == GX and pt[1] == GY:
        tbl = _get_g_win4()
        res = None
        w = 0
        while k:
            d = k & 15
            if d:
                res = _jac_add_aff(res, tbl[w][d])
            k >>= 4
            w += 1
    else:
        res = None
        for b in range(k.bit_length() - 1, -1, -1):
            res = _jac_double(res)
            if (k >> b) & 1:
                res = _jac_add_aff(res, pt)
    if res is None or res[2] == 0:
        return None
    zi = pow(res[2], -1, P)
    zi2 = (zi * zi) % P
    return ((res[0] * zi2) % P, (res[1] * zi2 * zi) % P)

def batch_advance_points(start_pt, step_pt, count):
    out = [None] * count
    if count <= 0:
        return out
    out[0] = start_pt
    if count == 1:
        return out
    CHUNK = 512
    step_tbl = [None] * CHUNK
    cur = step_pt
    for j in range(CHUNK):
        step_tbl[j] = cur
        if j < CHUNK - 1:
            cur = pt_add(cur, step_pt)
    step128 = step_tbl[CHUNK - 1]
    base = start_pt
    idx = 0
    while idx < count:
        out[idx] = base
        rem = min(CHUNK - 1, count - idx - 1)
        if rem <= 0:
            break
        dx = [0] * rem
        c = [0] * rem
        fallback = base is None
        if not fallback:
            bx, by = base
            for j in range(rem):
                d = (step_tbl[j][0] - bx) % SECP_P
                if d == 0:
                    fallback = True
                    break
                dx[j] = d
                c[j] = d if j == 0 else (c[j - 1] * d) % SECP_P
        if fallback:
            s_cur = base
            for j in range(rem):
                s_cur = pt_add(s_cur, step_pt)
                out[idx + 1 + j] = s_cur
        else:
            inv_all = pow(c[rem - 1], SECP_P - 2, SECP_P)
            bx, by = base
            for j in range(rem - 1, -1, -1):
                inv_dx = inv_all if j == 0 else (inv_all * c[j - 1]) % SECP_P
                if j > 0:
                    inv_all = (inv_all * dx[j]) % SECP_P
                sx, sy = step_tbl[j]
                lam = ((sy - by) * inv_dx) % SECP_P
                nx = (lam * lam - bx - sx) % SECP_P
                ny = (lam * (bx - nx) - by) % SECP_P
                out[idx + 1 + j] = (nx, ny)
        idx += CHUNK
        if idx < count:
            base = pt_add(base, step128)
    return out

def batch_add_pairs(pts_a, pts_b):
    """Montgomery-batched affine EC point addition: adds len(pts_a) pairs with ONE modular inversion (~8ms for 4,096 pairs)."""
    n = len(pts_a)
    out = [None] * n
    if n == 0:
        return out
    CHUNK = 1024
    idx = 0
    while idx < n:
        end = min(n, idx + CHUNK)
        m = end - idx
        dx = [0] * m
        c = [0] * m
        ok = True
        for j in range(m):
            pa = pts_a[idx + j]
            pb = pts_b[idx + j]
            if pa is None or pb is None:
                ok = False
                break
            d = (pb[0] - pa[0]) % SECP_P
            if d == 0:
                ok = False
                break
            dx[j] = d
            c[j] = d if j == 0 else (c[j - 1] * d) % SECP_P
        if not ok:
            for j in range(m):
                out[idx + j] = pt_add(pts_a[idx + j], pts_b[idx + j])
        else:
            inv_all = pow(c[m - 1], SECP_P - 2, SECP_P)
            for j in range(m - 1, -1, -1):
                inv_d = inv_all if j == 0 else (inv_all * c[j - 1]) % SECP_P
                if j > 0:
                    inv_all = (inv_all * dx[j]) % SECP_P
                ax, ay = pts_a[idx + j]
                bx, by = pts_b[idx + j]
                lam = ((by - ay) * inv_d) % SECP_P
                nx = (lam * lam - ax - bx) % SECP_P
                ny = (lam * (ax - nx) - ay) % SECP_P
                out[idx + j] = (nx, ny)
        idx = end
    return out

_NIB_G_TBL = None
def batch_scalar_mul(scalars):
    """Fast Montgomery-batched 4-bit windowed scalar_mul for arbitrary batches of 256-bit scalars (~80x faster than scalar_mul loop!)."""
    global _NIB_G_TBL
    n = len(scalars)
    if n == 0:
        return []
    if _NIB_G_TBL is None:
        tbl = []
        base = (GX, GY)
        for _ in range(64):
            row = [None] * 16
            cur = None
            for d in range(1, 16):
                cur = base if d == 1 else pt_add(cur, base)
                row[d] = cur
            tbl.append(row)
            # base *= 16
            for _ in range(4):
                base = pt_add(base, base)
        _NIB_G_TBL = tbl
    scs = [int(s) % SECP_N for s in scalars]
    max_nib = max((s.bit_length() + 3) // 4 for s in scs)
    acc = [None] * n
    for pos in range(max_nib):
        shift = pos * 4
        row = _NIB_G_TBL[pos]
        idxs = []
        pa = []
        pb = []
        for i in range(n):
            d = (scs[i] >> shift) & 0xF
            if d:
                if acc[i] is None:
                    acc[i] = row[d]
                else:
                    idxs.append(i)
                    pa.append(acc[i])
                    pb.append(row[d])
        if idxs:
            sums = batch_add_pairs(pa, pb)
            for j, i in enumerate(idxs):
                acc[i] = sums[j]
    return acc

def int_to_u32x8(val):
    return tuple((val >> (32 * i)) & 0xFFFFFFFF for i in range(8))

def hash160_hex_to_u32x5(h_hex):
    h = h_hex.strip().lower().replace("0x", "").zfill(40)[:40]
    return tuple(int(h[i * 8:(i + 1) * 8], 16) for i in range(5))

def bswap32(v):
    return (((v & 0xFF) << 24) | ((v & 0xFF00) << 8) | ((v >> 8) & 0xFF00) | ((v >> 24) & 0xFF)) & 0xFFFFFFFF

# ==================== PURE-PYTHON BASE58CHECK + BECH32 DECODER (23,667 EMBEDDED WALLET POOL) ====================
_B58_ALPH = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B58_MAP = {ch: i for i, ch in enumerate(_B58_ALPH)}
_BECH32_ALPH = "qpzry9x8gf2tvdw0s3jn54khce6mua7l"
_BECH32_MAP = {ch: i for i, ch in enumerate(_BECH32_ALPH)}
_BECH32_GEN = (0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3)

def _bech32_polymod(values):
    chk = 1
    for v in values:
        b = chk >> 25
        chk = ((chk & 0x1FFFFFF) << 5) ^ v
        for i in range(5):
            if (b >> i) & 1:
                chk ^= _BECH32_GEN[i]
    return chk

def decode_btc_address_h160(addr):
    """Decodes 1... (P2PKH), 3... (P2SH), or bc1q... (SegWit v0 P2WPKH) to (kind, 40-char hex) or (None, None)."""
    s = str(addr or "").strip()
    if not s:
        return None, None
    c0 = s[0]
    if c0 in ("1", "3"):
        n = 0
        for ch in s:
            v = _B58_MAP.get(ch)
            if v is None:
                return None, None
            n = n * 58 + v
        lead = 0
        for ch in s:
            if ch == "1":
                lead += 1
            else:
                break
        body = n.to_bytes((n.bit_length() + 7) // 8, "big") if n else b""
        raw = (b"\x00" * lead) + body
        if len(raw) != 25:
            return None, None
        chk = hashlib.sha256(hashlib.sha256(raw[:21]).digest()).digest()[:4]
        if chk != raw[21:]:
            return None, None
        if raw[0] == 0x00:
            return "p2pkh", raw[1:21].hex()
        if raw[0] == 0x05:
            return "p2sh", raw[1:21].hex()
        return None, None
    low = s.lower()
    if low.startswith("bc1q") and (s == low or s == s.upper()):
        pos = low.rfind("1")
        if pos != 2 or pos + 7 > len(low):
            return None, None
        data = []
        for ch in low[pos + 1:]:
            v = _BECH32_MAP.get(ch)
            if v is None:
                return None, None
            data.append(v)
        hrp_exp = [ord("b") >> 5, ord("c") >> 5, 0, ord("b") & 31, ord("c") & 31]
        if _bech32_polymod(hrp_exp + data) != 1:
            return None, None
        if data[0] != 0:
            return None, None
        acc = 0
        bits = 0
        out = bytearray()
        for v in data[1:-6]:
            acc = (acc << 5) | v
            bits += 5
            while bits >= 8:
                bits -= 8
                out.append((acc >> bits) & 0xFF)
        if bits >= 5 or ((acc << (8 - bits)) & 0xFF) != 0:
            return None, None
        if len(out) == 20:
            return "p2wpkh", bytes(out).hex()
    return None, None


# ==================== ALGORİTMA BLOK PERMÜTASYONU & BAŞLATMA TOHUMLARI (UI %100 PARİTE) ====================
OCL_PHI64 = 0x9E3779B97F4A7C15
OCL_PLASTIC64 = 0xC13FA9A902A6328F
MASK64 = 0xFFFFFFFFFFFFFFFF

# ==================== 4D HYPERCUBE TENSOR-LATTICE + CRT x ROBERTS-R4 KRONECKER ENGINE (v239) ====================
OCL_PHI4 = 1.1673039782614187  # Real root of x^5 = x + 1 (4D Generalized Golden Ratio)
OCL_ALPHA4 = (
    OCL_PHI4 ** -1,
    OCL_PHI4 ** -2,
    OCL_PHI4 ** -3,
    OCL_PHI4 ** -4,
)


def _t4d_nearest_coprime_down(n, others, min_val=1):
    v = max(min_val, int(n))
    while v > min_val and any(math.gcd(v, o) != 1 for o in others):
        v -= 1
    return v


def _t4d_coprime_stride(mod, alpha):
    if mod <= 1:
        return 1
    target = max(1, min(mod - 1, int(round(mod * alpha))))
    if math.gcd(target, mod) == 1:
        return target
    for d in range(1, mod):
        if target + d < mod and math.gcd(target + d, mod) == 1:
            return target + d
        if target - d >= 1 and math.gcd(target - d, mod) == 1:
            return target - d
    return 1


def _t4d_build_micro_tile(dims=(9, 7, 5, 3)):
    radii = tuple(d // 2 for d in dims)
    pos_vecs = []
    for d3 in range(-radii[3], radii[3] + 1):
        for d2 in range(-radii[2], radii[2] + 1):
            for d1 in range(-radii[1], radii[1] + 1):
                for d0 in range(-radii[0], radii[0] + 1):
                    if (d3, d2, d1, d0) > (0, 0, 0, 0):
                        pos_vecs.append((d0, d1, d2, d3))
    return pos_vecs, radii


def _t4d_factor_threads(num_threads):
    presets = {
        73728: (16, 16, 16, 18),
        55296: (16, 16, 12, 18),
        36864: (16, 16, 12, 12),
        18432: (16, 12, 12, 8),
        9216:  (12, 12, 8, 8),
        4096:  (8, 8, 8, 8),
        2048:  (8, 8, 8, 4),
        1024:  (8, 8, 4, 4),
        512:   (8, 4, 4, 4),
        256:   (4, 4, 4, 4),
    }
    if num_threads in presets:
        return presets[num_threads]
    rem = max(1, int(num_threads))
    dims = [1, 1, 1, 1]
    for p in (2, 3, 5, 7):
        while rem % p == 0:
            idx = min(range(4), key=lambda i: dims[i])
            dims[idx] *= p
            rem //= p
    dims[0] *= rem
    dims.sort(reverse=True)
    return tuple(dims)


# ==================== HEX-MASK: HARİÇ TUTULAN HANELER ====================
MASK_EXCL_LOW_CAP_NIBS = 6  # Hariç-tutma aktifken GPU doğrusal bloğu en çok 6 nibble (16,7M anahtar): üst jokerler hariç-tutma farkındalıklı


def _mask_excl_digits(cfg):
    """cfg['excludeHex'] -> {0..15} kümesi. Ayraç (virgül/boşluk) serbest, tekrarlar yok sayılır."""
    out = set()
    for ch in str(cfg.get("excludeHex") or "").lower():
        if ch in "0123456789abcdef":
            out.add(int(ch, 16))
    return out


class Hypercube4DTensorPlan:
    """True 4-Dimensional Tensor-Lattice EC Search Plan (v239):
    - Micro (inside every GPU thread): Centered 4D hyper-tile (9x7x5x3 = 945, H=472) across 4 orthogonal bit-scales.
    - Meso (across GPU threads): 4D thread hyper-grid (e.g. 16x16x16x18 = 73,728 -> 144x112x80x54 = 69.67M keys/disp).
    - Macro (across slabs): Pairwise-coprime CRT x Roberts-R4 (phi_4^5 = phi_4 + 1) Kronecker torus (0% overlap, O(1) state).
    """
    def __init__(self, min_k, max_k, num_threads, tile_dims=(9, 7, 5, 3), slab_disps=16):
        self.min_k = int(min_k)
        self.max_k = int(max_k)
        self.span = self.max_k - self.min_k + 1
        self.num_threads = int(num_threads)
        self.tile_dims = tuple(tile_dims)
        self.pos_vecs, self.radii = _t4d_build_micro_tile(self.tile_dims)
        self.H = len(self.pos_vecs)
        self.steps_per_thread = self.H * 2 + 1
        self.t_dims = _t4d_factor_threads(self.num_threads)
        self.blk_dims = tuple(self.t_dims[r] * self.tile_dims[r] for r in range(4))
        self.kpd = self.num_threads * self.steps_per_thread

        self.slab_disps = max(1, int(slab_disps))
        while self.slab_disps > 1 and (self.kpd * self.slab_disps * 8 > self.span):
            self.slab_disps //= 2
        unit_dims = (self.blk_dims[0] * self.slab_disps, self.blk_dims[1], self.blk_dims[2], self.blk_dims[3])
        unit_vol = unit_dims[0] * unit_dims[1] * unit_dims[2] * unit_dims[3]
        if unit_vol > self.span:
            raise ValueError("Span smaller than one 4D hyper-block")

        max_macro = self.span // unit_vol
        root4 = max(1, int(self.span ** 0.25))
        g_est = [max(1, max(unit_dims[r], root4) // unit_dims[r]) for r in range(4)]
        while g_est[0] * g_est[1] * g_est[2] * g_est[3] > max_macro:
            i_max = max(range(4), key=lambda i: g_est[i])
            if g_est[i_max] <= 1:
                break
            g_est[i_max] = max(1, (g_est[i_max] * 98) // 100 if g_est[i_max] > 100 else g_est[i_max] - 1)
        for r in (3, 2, 1, 0):
            prod_o = 1
            for j in range(4):
                if j != r:
                    prod_o *= g_est[j]
            g_est[r] = max(1, max_macro // prod_o)

        G = [1, 1, 1, 1]
        chosen = []
        for r in sorted(range(4), key=lambda i: g_est[i]):
            gr = _t4d_nearest_coprime_down(g_est[r], chosen, min_val=1)
            G[r] = gr
            chosen.append(gr)
        r_big = max(range(4), key=lambda i: G[i])
        prod_o = 1
        for j in range(4):
            if j != r_big:
                prod_o *= G[j]
        G[r_big] = _t4d_nearest_coprime_down(max(1, max_macro // prod_o), [G[j] for j in range(4) if j != r_big], min_val=1)
        self.G = tuple(G)
        self.macro_cells = G[0] * G[1] * G[2] * G[3]
        self.unit_dims = unit_dims
        self.L = tuple(unit_dims[r] * self.G[r] for r in range(4))
        self.B = (1, self.L[0], self.L[0] * self.L[1], self.L[0] * self.L[1] * self.L[2])
        self.covered_keys = self.L[0] * self.L[1] * self.L[2] * self.L[3]
        self.S = tuple(_t4d_coprime_stride(self.G[r], OCL_ALPHA4[r]) for r in range(4))
        self.jump_deltas = [
            d0 * self.B[0] + d1 * self.B[1] + d2 * self.B[2] + d3 * self.B[3]
            for (d0, d1, d2, d3) in self.pos_vecs
        ]
        self.disp_adv_delta = self.blk_dims[0] * self.B[0]
        self.tile_center_off = sum(self.radii[r] * self.B[r] for r in range(4))

    def macro_coords(self, step_t, seed64=0):
        offs = (seed64 & 0xFFFF, (seed64 >> 16) & 0xFFFF, (seed64 >> 32) & 0xFFFF, (seed64 >> 48) & 0xFFFF)
        return tuple((offs[r] + step_t * self.S[r]) % self.G[r] for r in range(4))

    def macro_anchor(self, step_t, seed64=0):
        q = self.macro_coords(step_t, seed64)
        return self.min_k + self.tile_center_off + sum(q[r] * self.unit_dims[r] * self.B[r] for r in range(4))

    def thread_offset(self, tid):
        t0 = tid % self.t_dims[0]
        r1 = tid // self.t_dims[0]
        t1 = r1 % self.t_dims[1]
        r2 = r1 // self.t_dims[1]
        t2 = r2 % self.t_dims[2]
        t3 = r2 // self.t_dims[2]
        return (
            t0 * self.tile_dims[0] * self.B[0]
            + t1 * self.tile_dims[1] * self.B[1]
            + t2 * self.tile_dims[2] * self.B[2]
            + t3 * self.tile_dims[3] * self.B[3]
        )

    def decode_key(self, base_anchor, disp_idx, tid, step_idx):
        if step_idx == self.H:
            micro = 0
        elif step_idx > self.H:
            micro = self.jump_deltas[step_idx - self.H - 1]
        else:
            micro = -self.jump_deltas[self.H - 1 - step_idx]
        return base_anchor + disp_idx * self.disp_adv_delta + self.thread_offset(tid) + micro

    def locate_step(self, target_k, seed64=0):
        rel = target_k - self.min_k
        if rel < 0 or rel >= self.covered_keys:
            return 0
        c0 = rel % self.L[0]; r1 = rel // self.L[0]
        c1 = r1 % self.L[1];  r2 = r1 // self.L[1]
        c2 = r2 % self.L[2];  c3 = r2 // self.L[2]
        q = (c0 // self.unit_dims[0], c1 // self.unit_dims[1], c2 // self.unit_dims[2], c3 // self.unit_dims[3])
        offs = (seed64 & 0xFFFF, (seed64 >> 16) & 0xFFFF, (seed64 >> 32) & 0xFFFF, (seed64 >> 48) & 0xFFFF)
        rems = [((q[r] - offs[r]) * pow(self.S[r], -1, self.G[r])) % self.G[r] for r in range(4)]
        step_t = 0
        m_tot = self.macro_cells
        for r in range(4):
            mi = m_tot // self.G[r]
            inv_i = pow(mi, -1, self.G[r]) if self.G[r] > 1 else 0
            step_t = (step_t + rems[r] * mi * inv_i) % m_tot
        return step_t


def _r4_multiscale_offset(idx, width, seed64):
    """Maps 4D Roberts-R4 (phi_4^5 = phi_4 + 1) torus point to a multi-scale offset in [0, width)."""
    if width <= 1:
        return 0
    s0 = ((seed64 & 0xFFFF) + 0.5) / 65536.0
    s1 = (((seed64 >> 16) & 0xFFFF) + 0.5) / 65536.0
    s2 = (((seed64 >> 32) & 0xFFFF) + 0.5) / 65536.0
    s3 = (((seed64 >> 48) & 0xFFFF) + 0.5) / 65536.0
    u0 = (s0 + idx * OCL_ALPHA4[0]) % 1.0
    u1 = (s1 + idx * OCL_ALPHA4[1]) % 1.0
    u2 = (s2 + idx * OCL_ALPHA4[2]) % 1.0
    u3 = (s3 + idx * OCL_ALPHA4[3]) % 1.0
    scale48 = 1 << 48
    f192 = (
        (int(u0 * scale48) << 144)
        | (int(u1 * scale48) << 96)
        | (int(u2 * scale48) << 48)
        | int(u3 * scale48)
    )
    return (f192 * width) >> 192


def build_4d_tensor_points(base_pt, plan, scalar_mult=1):
    """Builds all num_threads 4D thread-grid EC points via 2 Montgomery batch inversions (T0*T1 x T2*T3).
    scalar_mult=1 for Standard 4D key space (+k*G); scalar_mult=-S for Mega-BSGS 4D giant space (-g*S*G).
    """
    t0, t1, t2, t3 = plan.t_dims
    P = SECP_P
    sm = int(scalar_mult)

    def axis_pts(count, step_scalar):
        if count <= 1:
            return [None]
        sc = (step_scalar * sm) % SECP_N
        if sc == 0:
            return [None] * count
        sp = scalar_mul(sc)
        pts = [None, sp]
        cur = sp
        for _ in range(2, count):
            cur = pt_add(cur, sp)
            pts.append(cur)
        return pts

    def batch_sum_grid(pts_a, pts_b):
        na, nb = len(pts_a), len(pts_b)
        out = [None] * (na * nb)
        pairs = []
        for ib, pb in enumerate(pts_b):
            for ia, pa in enumerate(pts_a):
                idx = ib * na + ia
                if pa is None:
                    out[idx] = pb
                elif pb is None:
                    out[idx] = pa
                elif pa[0] == pb[0]:
                    out[idx] = pt_add(pa, pb)
                else:
                    pairs.append((idx, pa, pb))
        if pairs:
            dxs = [(pb[0] - pa[0]) % P for _, pa, pb in pairs]
            prods = [0] * len(dxs)
            acc = 1
            for i, dx in enumerate(dxs):
                acc = (acc * dx) % P
                prods[i] = acc
            inv_all = pow(acc, P - 2, P)
            for i in range(len(pairs) - 1, -1, -1):
                inv_dx = (inv_all * prods[i - 1]) % P if i > 0 else inv_all
                inv_all = (inv_all * dxs[i]) % P
                idx, (x1, y1), (x2, y2) = pairs[i]
                lam = ((y2 - y1) * inv_dx) % P
                nx = (lam * lam - x1 - x2) % P
                ny = (lam * (x1 - nx) - y1) % P
                out[idx] = (nx, ny)
        return out

    a0 = axis_pts(t0, plan.tile_dims[0] * plan.B[0])
    a1 = axis_pts(t1, plan.tile_dims[1] * plan.B[1])
    a2 = axis_pts(t2, plan.tile_dims[2] * plan.B[2])
    a3 = axis_pts(t3, plan.tile_dims[3] * plan.B[3])
    a0_b = [base_pt if p is None else pt_add(base_pt, p) for p in a0]
    p01 = batch_sum_grid(a0_b, a1)
    p23 = batch_sum_grid(a2, a3)
    return batch_sum_grid(p01, p23)


def _select_4d_tensor_geometry(min_k, max_k, max_threads, max_half):
    """Selects optimal 4D micro-tile & 4D thread grid that fit inside span and GPU VRAM."""
    span = max_k - min_k + 1
    tile_candidates = []
    if max_half >= 472:
        tile_candidates.append((9, 7, 5, 3))  # 945 pts/thread, H=472 (15.1 KB K-cache!)
    if max_half >= 187:
        tile_candidates.append((5, 5, 5, 3))  # 375 pts/thread, H=187 (optimal isotropic Mega-BSGS 4D!)
    if max_half >= 157:
        tile_candidates.append((7, 5, 3, 3))  # 315 pts/thread, H=157
    if max_half >= 40:
        tile_candidates.append((3, 3, 3, 3))  # 81 pts/thread, H=40
    thread_ladder = [t for t in (max_threads, 55296, 36864, 18432, 9216, 4096, 2048, 1024, 512, 256, 128, 64) if t <= max_threads]
    seen_t = []
    for t in thread_ladder:
        if t >= 64 and t not in seen_t:
            seen_t.append(t)
    slab_pref = 16 if span >= (1 << 36) else (4 if span >= (1 << 31) else 2)
    for t_dims in tile_candidates:
        vol_t = t_dims[0] * t_dims[1] * t_dims[2] * t_dims[3]
        for nt in seen_t:
            if nt * vol_t * 2 <= span:
                try:
                    return Hypercube4DTensorPlan(min_k, max_k, nt, tile_dims=t_dims, slab_disps=slab_pref)
                except ValueError:
                    continue
    return None


# ==================== 7D FANO-OCTONION STAR & TENSOR-HYBRID ENGINES (Lambda_15 + S_{7,1} + PG(2,2) + R_7, v253) ====================
OCL_PHI7 = 1.0969815577985598  # Positive root of phi_7^8 = phi_7 + 1
OCL_ALPHA7 = tuple(OCL_PHI7 ** (-k) for k in range(1, 8))


def _fano7_multiscale_offset(idx, width, seed64):
    """224-bit (7x32b) Fano-Plane PG(2,2) triple-mixed Roberts-R7 multiscale offset in [0, width)."""
    if width <= 1:
        return 0
    h = (int(seed64) ^ 0x46414E4F37443135 ^ ((int(idx) + 1) * 0x9E3779B97F4A7C15)) & MASK64
    scale32 = 1 << 32
    u = [0.0] * 7
    for k in range(7):
        h = (h + 0x9E3779B97F4A7C15) & MASK64
        z = h
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z = (z ^ (z >> 31)) & MASK64
        u[k] = (((z & 0xFFFFFFFF) / float(scale32)) + (int(idx) + 1) * OCL_ALPHA7[k]) % 1.0
    # Mix along the 7 cyclic Fano triples L_j = {j, (j+1)%7, (j+3)%7} (preserves uniform torus measure)
    f224 = 0
    for j in range(7):
        vj = (u[j] + u[(j + 1) % 7] + u[(j + 3) % 7]) % 1.0
        f224 = (f224 << 32) | int(vj * scale32)
    return (f224 * width) >> 224


def ocl_fano7_block_permute(step_idx, num_blocks, seed64):
    """Exact 0%-overlap 7D Fano-interleaved Feistel bijection over [0, num_blocks - 1]."""
    nb = int(num_blocks)
    if nb <= 1:
        return 0
    idx = int(step_idx) % nb
    s64 = (int(seed64) ^ 0x46414E4F37443135) & MASK64
    fp = ocl_feistel_permute(idx, nb, s64)
    stride = _t4d_coprime_stride(nb, 7.0 / 15.0)
    off = s64 % nb
    return (off + fp * stride) % nb


class Fano7DStarPlan:
    """7-Dimensional Fano-Octonion Cross-Polytope Star Plan (v253 Option A — Lambda_15 + S_{7,1}):
    - 7 logarithmic strides B_1..B_7 with B_k == k (mod 15) span 7 orthogonal bit-scales (exact 10b/axis on #71!).
    - Stacking (2*stack_radius + 1) symmetric Fano-7D stars per thread (67x15=1005, H=502 <= 512 -> 98.1% K-cache fill
      for Standard; 25x15=375, H=187 <= 192 -> 97.4% fill for Mega-BSGS) yields 100% distinct jump offsets with 0% overlap!
    """
    def __init__(self, min_k, max_k, num_threads, stack_radius=33, slab_disps=16, overhang_div=64, allow_neg_centers=False):
        self.min_k = int(min_k)
        self.max_k = int(max_k)
        self.span = max(1, self.max_k - self.min_k + 1)
        self.num_threads = int(num_threads)
        self.d = 7
        self.M_mod = 15
        self.stack_radius = int(stack_radius)
        self.stack_len = 2 * self.stack_radius + 1
        self.steps_per_thread = self.stack_len * self.M_mod
        self.H = (self.steps_per_thread - 1) // 2
        self.kpd = self.num_threads * self.steps_per_thread

        max_b = max(self.M_mod * 20, self.span // max(4, int(overhang_div)))
        if (not allow_neg_centers) and self.min_k > self.M_mod * 20:
            max_b = min(max_b, max(self.M_mod * 20, self.min_k // 2))
        strides = []
        prev = 0
        for k in range(1, self.d + 1):
            if k == 1:
                raw = 1
            else:
                frac = (k - 1) / float(self.d - 1)
                raw = int(round(max_b ** frac))
            cand = max(raw, prev + 1)
            diff = (k - (cand % self.M_mod)) % self.M_mod
            b_k = cand + diff
            strides.append(b_k)
            prev = b_k
        self.B = tuple(strides)
        self.max_B = self.B[-1]

        all_offs = []
        for j in range(-self.stack_radius, self.stack_radius + 1):
            bj = j * self.M_mod
            all_offs.append(bj)
            for b_k in self.B:
                all_offs.append(bj + b_k)
                all_offs.append(bj - b_k)
        self.jump_deltas = sorted(v for v in all_offs if v > 0)
        self.thread_stride = self.steps_per_thread
        self.disp_adv_delta = self.kpd

        self.m_min = (self.min_k - self.max_B) // self.M_mod
        self.m_max = (self.max_k + self.max_B + self.M_mod - 1) // self.M_mod
        self.total_centers = max(1, self.m_max - self.m_min + 1)
        self.slab_disps = max(1, int(slab_disps))
        while self.slab_disps > 1 and (self.num_threads * self.stack_len * self.slab_disps * 2 > self.total_centers):
            self.slab_disps //= 2
        self.blk_centers = self.num_threads * self.stack_len * self.slab_disps
        self.num_blks = max(1, (self.total_centers + self.blk_centers - 1) // self.blk_centers)

    def block_anchor(self, blk_idx):
        b = int(blk_idx) % self.num_blks
        return (self.m_min + b * self.blk_centers + self.stack_radius) * self.M_mod

    def decode_key(self, base_anchor, disp_idx, tid, step_idx):
        if step_idx == self.H:
            micro = 0
        elif step_idx > self.H:
            micro = self.jump_deltas[step_idx - self.H - 1]
        else:
            micro = -self.jump_deltas[self.H - 1 - step_idx]
        return base_anchor + disp_idx * self.disp_adv_delta + tid * self.thread_stride + micro

    def locate_key(self, target_k):
        r = target_k % self.M_mod
        if r == 0:
            arm_k, s_off = 0, 0
        elif r <= self.d:
            arm_k, s_off = r, self.B[r - 1]
        else:
            kn = self.M_mod - r
            arm_k, s_off = -kn, -self.B[kn - 1]
        c_key = target_k - s_off
        return c_key // self.M_mod, arm_k, c_key

    def locate_block(self, target_k):
        cm, _, _ = self.locate_key(target_k)
        return max(0, min(self.num_blks - 1, (cm - self.m_min) // self.blk_centers))


def _select_7d_fano_star_geometry(min_k, max_k, max_threads, max_half, allow_neg_centers=False):
    """Selects optimal 7D Fano-Star stack_radius & thread count for span and GPU VRAM."""
    span = max_k - min_k + 1
    if max_half < 7 or span < 64 * 15:
        return None
    rad_candidates = []
    if max_half >= 502:
        rad_candidates.append(33)  # 67 x 15 = 1,005, H=502 (98.1% K-Cache resonance!)
    if max_half >= 187:
        rad_candidates.append(12)  # 25 x 15 = 375, H=187 (97.4% for 536M Mega-BSGS!)
    if max_half >= 142:
        rad_candidates.append(9)   # 19 x 15 = 285, H=142
    if max_half >= 67:
        rad_candidates.append(4)   # 9 x 15 = 135, H=67
    if max_half >= 22:
        rad_candidates.append(1)   # 3 x 15 = 45, H=22
    rad_candidates.append(0)       # 1 x 15 = 15, H=7
    thread_ladder = [t for t in (max_threads, 55296, 36864, 27648, 18432, 9216, 4096, 2048, 1024, 512, 256, 128, 64) if t <= max_threads]
    seen_t = []
    for t in thread_ladder:
        if t >= 64 and t not in seen_t:
            seen_t.append(t)
    slab_pref = 16 if span >= (1 << 36) else (4 if span >= (1 << 30) else 1)
    for sr in rad_candidates:
        stp = (2 * sr + 1) * 15
        for nt in seen_t:
            if nt * stp <= span:
                return Fano7DStarPlan(min_k, max_k, nt, stack_radius=sr, slab_disps=slab_pref, allow_neg_centers=allow_neg_centers)
    return Fano7DStarPlan(min_k, max_k, 64, stack_radius=0, slab_disps=1, allow_neg_centers=allow_neg_centers)


def _factor_7d_threads(num_threads):
    """Exact 7D thread hyper-grid factorization (55,296 = 4^4 * 6^3 exact RX 580 24w/CU resonance!)."""
    preset = {
        55296: (4, 4, 4, 4, 6, 6, 6),
        36864: (4, 4, 4, 4, 6, 6, 4),
        27648: (4, 4, 4, 4, 6, 6, 3),
        18432: (4, 4, 4, 4, 6, 4, 3),
        9216:  (4, 4, 4, 4, 3, 4, 3),
        4096:  (4, 4, 4, 4, 4, 2, 2),
        2048:  (4, 4, 4, 4, 2, 2, 2),
        1024:  (4, 4, 4, 2, 2, 2, 2),
        512:   (4, 4, 2, 2, 2, 2, 2),
        256:   (4, 2, 2, 2, 2, 2, 2),
        128:   (2, 2, 2, 2, 2, 2, 2),
        64:    (2, 2, 2, 2, 2, 2, 1),
    }
    if num_threads in preset:
        return preset[num_threads]
    dims = [1] * 7
    rem = int(num_threads)
    for p in (2, 3, 5, 7, 11, 13):
        while rem % p == 0:
            i_min = min(range(7), key=lambda i: dims[i])
            dims[i_min] *= p
            rem //= p
    if rem > 1:
        i_min = min(range(7), key=lambda i: dims[i])
        dims[i_min] *= rem
    dims.sort()
    return tuple(dims)


class Fano7DTensorPlan:
    """7-Dimensional Fano-Tensor Hybrid Plan (v253 Option C — Lambda_15 + S_{7,1} x 4^4*6^3 7D Hyper-Grid x PG(2,2) Fano-R7 Torus):
    - Inner layer: 7D Fano Cross-Polytope Star S_{7,1} (67x15 = 1,005 keys/thread, H=502) probing 7 log-scales inside every thread.
    - Middle layer: Exact 7D thread hyper-grid (4x4x4x4x6x6x6 = 55,296 on RX 580 24w/CU) over Lambda_15 center space.
    - Outer layer: Exact 0%-overlap 7D macro-torus with per-axis coprime Roberts-R7 strides + invertible Fano PG(2,2) cyclic {1,3} shear
      + 100.000% complete tail sweep over remaining Lambda_15 centers!
    """
    def __init__(self, min_k, max_k, num_threads, stack_radius=33, slab_disps=16, overhang_div=64):
        self.min_k = int(min_k)
        self.max_k = int(max_k)
        self.span = max(1, self.max_k - self.min_k + 1)
        self.num_threads = int(num_threads)
        self.t_dims = _factor_7d_threads(self.num_threads)
        self.d = 7
        self.M_mod = 15
        self.stack_radius = int(stack_radius)
        self.stack_len = 2 * self.stack_radius + 1
        self.steps_per_thread = self.stack_len * self.M_mod
        self.H = (self.steps_per_thread - 1) // 2
        self.kpd = self.num_threads * self.steps_per_thread

        max_b = max(self.M_mod * 20, self.span // max(4, int(overhang_div)))
        if self.min_k > self.M_mod * 20:
            max_b = min(max_b, max(self.M_mod * 20, self.min_k // 2))
        strides = []
        prev = 0
        for k in range(1, self.d + 1):
            raw = 1 if k == 1 else int(round(max_b ** ((k - 1) / float(self.d - 1))))
            cand = max(raw, prev + 1)
            b_k = cand + ((k - (cand % self.M_mod)) % self.M_mod)
            strides.append(b_k)
            prev = b_k
        self.B = tuple(strides)
        self.max_B = self.B[-1]

        all_offs = []
        for j in range(-self.stack_radius, self.stack_radius + 1):
            bj = j * self.M_mod
            all_offs.append(bj)
            for b_k in self.B:
                all_offs.append(bj + b_k)
                all_offs.append(bj - b_k)
        self.jump_deltas = sorted(v for v in all_offs if v > 0)

        self.m_min = (self.min_k - self.max_B) // self.M_mod
        self.m_max = (self.max_k + self.max_B + self.M_mod - 1) // self.M_mod
        self.total_centers = max(1, self.m_max - self.m_min + 1)
        self.slab_disps = max(1, int(slab_disps))
        while self.slab_disps > 1 and (self.num_threads * self.stack_len * self.slab_disps * 2 > self.total_centers):
            self.slab_disps //= 2
        self.D = (self.stack_len * self.t_dims[0] * self.slab_disps,) + self.t_dims[1:]
        self.slab_centers = self.stack_len * self.num_threads * self.slab_disps
        macro_cap = self.total_centers // self.slab_centers
        if macro_cap < 1:
            raise ValueError("Span too small for 7D Fano-Tensor slab")

        # Balanced 7D macro-grid G[0..6] with prod(G) <= macro_cap
        g_base = max(1, int(macro_cap ** (1.0 / 7.0)))
        while (g_base + 1) ** 7 <= macro_cap:
            g_base += 1
        while g_base > 1 and (g_base ** 7) > macro_cap:
            g_base -= 1
        G = [g_base] * 7
        prod_g = g_base ** 7
        # Greedily grow axes to maximize covered volume (keeps tail tiny!)
        for _ in range(64):
            progressed = False
            for a in range(7):
                if (prod_g // G[a]) * (G[a] + 1) <= macro_cap:
                    prod_g = (prod_g // G[a]) * (G[a] + 1)
                    G[a] += 1
                    progressed = True
            if not progressed:
                break
        self.G = tuple(G)
        self.macro_cells = prod_g
        self.covered_centers = self.macro_cells * self.slab_centers
        self.tail_m_start = self.m_min + self.covered_centers

        # Center-space strides W[0..6] in Lambda_15
        W = [1] * 7
        for a in range(1, 7):
            W[a] = W[a - 1] * self.G[a - 1] * self.D[a - 1]
        self.W = tuple(W)
        self.disp_adv_c = self.stack_len * self.t_dims[0]
        self.disp_adv_delta = self.M_mod * self.disp_adv_c
        self.thread_key_steps = (self.M_mod * self.stack_len,) + tuple(self.M_mod * self.W[a] for a in range(1, 7))
        self.axis_strides = tuple(_t4d_coprime_stride(self.G[a], OCL_ALPHA7[a]) for a in range(7))

    def _seed_offsets(self, seed64):
        s64 = (int(seed64) ^ 0x46414E4F3744544E) & MASK64
        offs = []
        for a in range(7):
            offs.append(((s64 >> ((a * 9) % 56)) ^ (a * 0x9E3779B9)) % self.G[a])
        return offs

    def step_to_coords(self, step_idx, seed64):
        flat = ocl_fano7_block_permute(step_idx, self.macro_cells, seed64)
        rem = flat
        r = [0] * 7
        for a in range(7):
            r[a] = rem % self.G[a]
            rem //= self.G[a]
        offs = self._seed_offsets(seed64)
        q = [(offs[a] + r[a] * self.axis_strides[a]) % self.G[a] for a in range(7)]
        # Invertible lower-triangular Fano PG(2,2) cyclic {1,3} shear (det == 1, 0% overlap!)
        g = [0] * 7
        g[0] = q[0]
        g[1] = (q[1] + g[0]) % self.G[1]
        g[2] = (q[2] + g[1]) % self.G[2]
        g[3] = (q[3] + g[0] + g[2]) % self.G[3]
        g[4] = (q[4] + g[1] + g[3]) % self.G[4]
        g[5] = (q[5] + g[2] + g[4]) % self.G[5]
        g[6] = (q[6] + g[0] + g[3] + g[5]) % self.G[6]
        return tuple(g)

    def coords_to_step(self, g, seed64):
        q = [0] * 7
        q[0] = g[0] % self.G[0]
        q[1] = (g[1] - g[0]) % self.G[1]
        q[2] = (g[2] - g[1]) % self.G[2]
        q[3] = (g[3] - g[0] - g[2]) % self.G[3]
        q[4] = (g[4] - g[1] - g[3]) % self.G[4]
        q[5] = (g[5] - g[2] - g[4]) % self.G[5]
        q[6] = (g[6] - g[0] - g[3] - g[5]) % self.G[6]
        offs = self._seed_offsets(seed64)
        r = [0] * 7
        for a in range(7):
            inv_s = pow(self.axis_strides[a], -1, self.G[a]) if self.G[a] > 1 else 0
            r[a] = ((q[a] - offs[a]) * inv_s) % self.G[a]
        flat = 0
        mult = 1
        for a in range(7):
            flat += r[a] * mult
            mult *= self.G[a]
        # Invert ocl_fano7_block_permute(step, M, seed64) -> flat
        nb = self.macro_cells
        if nb <= 1:
            return 0
        s64 = (int(seed64) ^ 0x46414E4F37443135) & MASK64
        st = _t4d_coprime_stride(nb, 7.0 / 15.0)
        off = s64 % nb
        fp_target = ((flat - off) * pow(st, -1, nb)) % nb
        # Invert 4-round Feistel over [0, nb-1]
        bits = (nb - 1).bit_length()
        half_bits = max(1, (bits + 1) // 2)
        half_mask = (1 << half_bits) - 1
        rk = [
            (s64 ^ 0x6A09E667F3BCC908) & MASK64,
            (s64 ^ 0xBB67AE8584CAA73B) & MASK64,
            (s64 ^ 0x3C6EF372FE94F82B) & MASK64,
            (s64 ^ 0xA54FF53A5F1D36F1) & MASK64,
        ]
        x = fp_target
        while True:
            L = (x >> half_bits) & half_mask
            R = x & half_mask
            for rnd in range(3, -1, -1):
                if half_bits <= 64:
                    f = ocl_feistel_f(L, rk[rnd], half_mask)
                else:
                    lo = ocl_feistel_f(L & MASK64, rk[rnd], MASK64)
                    hi = ocl_feistel_f(((L >> 64) & MASK64) ^ lo, rk[rnd] ^ OCL_PHI64, MASK64)
                    f = ((hi << 64) | lo) & half_mask
                L, R = R ^ f, L
            x = (L << half_bits) | R
            if x < nb:
                return x

    def macro_anchor(self, step_idx, seed64):
        g = self.step_to_coords(step_idx, seed64)
        m_slab = self.m_min + self.stack_radius
        for a in range(7):
            m_slab += (g[a] * self.D[a]) * self.W[a]
        return m_slab * self.M_mod

    def decode_key(self, slab_anchor, disp_idx, tid, step_idx):
        rem = int(tid)
        u0 = rem % self.t_dims[0]; rem //= self.t_dims[0]
        c_off = (int(disp_idx) * self.t_dims[0] + u0) * self.stack_len
        for a in range(1, 7):
            ua = rem % self.t_dims[a]; rem //= self.t_dims[a]
            c_off += ua * self.W[a]
        if step_idx == self.H:
            micro = 0
        elif step_idx > self.H:
            micro = self.jump_deltas[step_idx - self.H - 1]
        else:
            micro = -self.jump_deltas[self.H - 1 - step_idx]
        return slab_anchor + self.M_mod * c_off + micro

    def locate_step(self, target_k, seed64):
        r = target_k % self.M_mod
        s_off = 0 if r == 0 else (self.B[r - 1] if r <= self.d else -self.B[self.M_mod - r - 1])
        cm = (target_k - s_off) // self.M_mod
        rel = cm - self.m_min
        if rel < 0 or rel >= self.covered_centers:
            return 0
        g = [0] * 7
        for a in range(6, -1, -1):
            coord_a = rel // self.W[a]
            rel %= self.W[a]
            g[a] = min(self.G[a] - 1, coord_a // self.D[a])
        return self.coords_to_step(tuple(g), seed64)


def build_7d_tensor_points(base_pt, plan):
    """Builds all num_threads 7D Fano-Tensor thread-grid EC points in O(1) Montgomery batch inversions (~35ms for 55,296 threads!)."""
    P = SECP_P

    def axis_pts(count, step_scalar):
        if count <= 1:
            return [None]
        sc = step_scalar % SECP_N
        if sc == 0:
            return [None] * count
        sp = scalar_mul(sc)
        pts = [None, sp]
        cur = sp
        for _ in range(2, count):
            cur = pt_add(cur, sp)
            pts.append(cur)
        return pts

    def batch_sum_grid(pts_a, pts_b):
        na, nb = len(pts_a), len(pts_b)
        out = [None] * (na * nb)
        pairs = []
        for ib, pb in enumerate(pts_b):
            for ia, pa in enumerate(pts_a):
                idx = ib * na + ia
                if pa is None:
                    out[idx] = pb
                elif pb is None:
                    out[idx] = pa
                elif pa[0] == pb[0]:
                    out[idx] = pt_add(pa, pb)
                else:
                    pairs.append((idx, pa, pb))
        if pairs:
            dxs = [(pb[0] - pa[0]) % P for _, pa, pb in pairs]
            prods = [0] * len(dxs)
            acc = 1
            for i, dx in enumerate(dxs):
                acc = (acc * dx) % P
                prods[i] = acc
            inv_all = pow(acc, P - 2, P)
            for i in range(len(pairs) - 1, -1, -1):
                inv_dx = (inv_all * prods[i - 1]) % P if i > 0 else inv_all
                inv_all = (inv_all * dxs[i]) % P
                idx, (x1, y1), (x2, y2) = pairs[i]
                lam = ((y2 - y1) * inv_dx) % P
                nx = (lam * lam - x1 - x2) % P
                ny = (lam * (x1 - nx) - y1) % P
                out[idx] = (nx, ny)
        return out

    ax = [axis_pts(plan.t_dims[a], plan.thread_key_steps[a]) for a in range(7)]
    a0_b = [base_pt if p is None else pt_add(base_pt, p) for p in ax[0]]
    p01 = batch_sum_grid(a0_b, ax[1])
    p23 = batch_sum_grid(ax[2], ax[3])
    p0123 = batch_sum_grid(p01, p23)
    p45 = batch_sum_grid(ax[4], ax[5])
    p456 = batch_sum_grid(p45, ax[6])
    return batch_sum_grid(p0123, p456)


def _select_7d_fano_tensor_geometry(min_k, max_k, max_threads, max_half):
    """Selects optimal 7D Fano-Tensor Hybrid geometry (55,296 = 4^4*6^3, H=502) that fits inside span & VRAM."""
    span = max_k - min_k + 1
    if max_half < 7 or span < 64 * 15 * 2:
        return None
    rad_candidates = []
    if max_half >= 502:
        rad_candidates.append(33)  # 67x15 = 1,005, H=502 (98.1% K-Cache!)
    if max_half >= 187:
        rad_candidates.append(12)  # 25x15 = 375, H=187
    if max_half >= 67:
        rad_candidates.append(4)   # 9x15 = 135, H=67
    if max_half >= 22:
        rad_candidates.append(1)   # 3x15 = 45, H=22
    rad_candidates.append(0)       # 1x15 = 15, H=7
    thread_ladder = [t for t in (max_threads, 55296, 36864, 27648, 18432, 9216, 4096, 2048, 1024, 512, 256, 128, 64) if t <= max_threads]
    seen_t = []
    for t in thread_ladder:
        if t >= 64 and t not in seen_t:
            seen_t.append(t)
    slab_pref = 16 if span >= (1 << 36) else (4 if span >= (1 << 30) else 1)
    for sr in rad_candidates:
        stp = (2 * sr + 1) * 15
        for nt in seen_t:
            if nt * stp * 2 <= span:
                try:
                    return Fano7DTensorPlan(min_k, max_k, nt, stack_radius=sr, slab_disps=slab_pref)
                except ValueError:
                    continue
    return None


# ==================== 19D LEE CROSS-POLYTOPE LATTICE ENGINE (Lambda_39 + S_{19,1}, v242) ====================
OCL_PHI19 = 1.0361937000604056  # Positive root of phi_19^20 = phi_19 + 1
OCL_ALPHA19 = tuple(OCL_PHI19 ** (-k) for k in range(1, 20))


def _lee19_multiscale_offset(idx, width, seed64):
    """Scrambled 19-scale Lee-Lattice offset in [0, width) avoiding 19D diagonal aliasing."""
    if width <= 1:
        return 0
    # SplitMix64 Cranley-Patterson scrambling across 4 independent 48-bit words modulated by 19D phi_19 harmonics
    h = (int(seed64) ^ 0x4C45453139443339 ^ ((int(idx) + 1) * 0x9E3779B97F4A7C15)) & MASK64
    scale48 = 1 << 48
    f192 = 0
    for q in range(4):
        h = (h + 0x9E3779B97F4A7C15) & MASK64
        z = h
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z = (z ^ (z >> 31)) & MASK64
        a_sum = OCL_ALPHA19[(q * 5) % 19] + OCL_ALPHA19[(q * 5 + 2) % 19]
        u = (((z & 0xFFFFFFFFFFFF) / float(scale48)) + int(idx) * a_sum) % 1.0
        f192 = (f192 << 48) | int(u * scale48)
    return (f192 * width) >> 192


def ocl_lee19_block_permute(step_idx, num_blocks, seed64):
    """Exact 0%-overlap 19D Lee-interleaved Feistel bijection over [0, num_blocks - 1]."""
    nb = int(num_blocks)
    if nb <= 1:
        return 0
    idx = int(step_idx) % nb
    s64 = (int(seed64) ^ 0x4C45453139443339) & MASK64
    fp = ocl_feistel_permute(idx, nb, s64)
    stride = _t4d_coprime_stride(nb, 19.0 / 39.0)
    off = s64 % nb
    return (off + fp * stride) % nb


class Lee19DLatticePlan:
    """19-Dimensional Lee Cross-Polytope Lattice Plan (v242 — Lambda_39 + S_{19,1}):
    - 19 log-spaced strides B_1..B_19 with B_k == k (mod 39) span 19 orthogonal bit-scales simultaneously.
    - Stacking (2*stack_radius + 1) symmetric Lee centers per thread (25x39=975, H=487 <= 512 for Standard;
      9x39=351, H=175 <= 192 for Mega-BSGS) yields 100% distinct symmetric jump offsets with 0% overlap!
    """
    def __init__(self, min_k, max_k, num_threads, stack_radius=12, slab_disps=16, overhang_div=64, allow_neg_centers=False):
        self.min_k = int(min_k)
        self.max_k = int(max_k)
        self.span = max(1, self.max_k - self.min_k + 1)
        self.num_threads = int(num_threads)
        self.d = 19
        self.M_mod = 39
        self.stack_radius = int(stack_radius)
        self.stack_len = 2 * self.stack_radius + 1
        self.steps_per_thread = self.stack_len * self.M_mod
        self.H = (self.steps_per_thread - 1) // 2
        self.kpd = self.num_threads * self.steps_per_thread

        max_b = max(self.M_mod * 20, self.span // max(4, int(overhang_div)))
        if (not allow_neg_centers) and self.min_k > self.M_mod * 20:
            max_b = min(max_b, max(self.M_mod * 20, self.min_k // 2))
        strides = []
        prev = 0
        for k in range(1, self.d + 1):
            if k == 1:
                raw = 1
            else:
                frac = (k - 1) / float(self.d - 1)
                raw = int(round(max_b ** frac))
            cand = max(raw, prev + 1)
            diff = (k - (cand % self.M_mod)) % self.M_mod
            b_k = cand + diff
            strides.append(b_k)
            prev = b_k
        self.B = tuple(strides)
        self.max_B = self.B[-1]

        all_offs = []
        for j in range(-self.stack_radius, self.stack_radius + 1):
            bj = j * self.M_mod
            all_offs.append(bj)
            for b_k in self.B:
                all_offs.append(bj + b_k)
                all_offs.append(bj - b_k)
        self.jump_deltas = sorted(v for v in all_offs if v > 0)
        self.thread_stride = self.steps_per_thread
        self.disp_adv_delta = self.kpd

        self.m_min = (self.min_k - self.max_B) // self.M_mod
        self.m_max = (self.max_k + self.max_B + self.M_mod - 1) // self.M_mod
        self.total_centers = max(1, self.m_max - self.m_min + 1)
        self.slab_disps = max(1, int(slab_disps))
        while self.slab_disps > 1 and (self.num_threads * self.stack_len * self.slab_disps * 2 > self.total_centers):
            self.slab_disps //= 2
        self.blk_centers = self.num_threads * self.stack_len * self.slab_disps
        self.num_blks = max(1, (self.total_centers + self.blk_centers - 1) // self.blk_centers)

    def block_anchor(self, blk_idx):
        b = int(blk_idx) % self.num_blks
        return (self.m_min + b * self.blk_centers + self.stack_radius) * self.M_mod

    def decode_key(self, base_anchor, disp_idx, tid, step_idx):
        if step_idx == self.H:
            micro = 0
        elif step_idx > self.H:
            micro = self.jump_deltas[step_idx - self.H - 1]
        else:
            micro = -self.jump_deltas[self.H - 1 - step_idx]
        return base_anchor + disp_idx * self.disp_adv_delta + tid * self.thread_stride + micro

    def locate_key(self, target_k):
        r = target_k % self.M_mod
        if r == 0:
            arm_k, s_off = 0, 0
        elif r <= self.d:
            arm_k, s_off = r, self.B[r - 1]
        else:
            kn = self.M_mod - r
            arm_k, s_off = -kn, -self.B[kn - 1]
        c_key = target_k - s_off
        return c_key // self.M_mod, arm_k, c_key

    def locate_block(self, target_k):
        cm, _, _ = self.locate_key(target_k)
        return max(0, min(self.num_blks - 1, (cm - self.m_min) // self.blk_centers))


def _select_19d_lee_geometry(min_k, max_k, max_threads, max_half, allow_neg_centers=False):
    """Selects optimal 19D Lee-Star stack_radius & thread count for span and GPU VRAM."""
    span = max_k - min_k + 1
    if max_half < 19 or span < 64 * 39:
        return None
    rad_candidates = []
    if max_half >= 487:
        rad_candidates.append(12)  # 25 x 39 = 975, H=487 (15.6 KB < 16 KB K-Cache!)
    if max_half >= 175:
        rad_candidates.append(4)   # 9 x 39 = 351, H=175 (optimal for 536M Mega-BSGS!)
    if max_half >= 136:
        rad_candidates.append(3)   # 7 x 39 = 273, H=136
    if max_half >= 58:
        rad_candidates.append(1)   # 3 x 39 = 117, H=58
    rad_candidates.append(0)       # 1 x 39 = 39, H=19
    thread_ladder = [t for t in (max_threads, 55296, 36864, 18432, 9216, 4096, 2048, 1024, 512, 256, 128, 64) if t <= max_threads]
    seen_t = []
    for t in thread_ladder:
        if t >= 64 and t not in seen_t:
            seen_t.append(t)
    slab_pref = 16 if span >= (1 << 36) else (4 if span >= (1 << 30) else 1)
    for sr in rad_candidates:
        stp = (2 * sr + 1) * 39
        for nt in seen_t:
            if nt * stp <= span:
                return Lee19DLatticePlan(min_k, max_k, nt, stack_radius=sr, slab_disps=slab_pref, allow_neg_centers=allow_neg_centers)
    return Lee19DLatticePlan(min_k, max_k, 64, stack_radius=0, slab_disps=1, allow_neg_centers=allow_neg_centers)


# ==================== 26D TWIN-CODE (7+19) CROSS-POLYTOPE & CRT-133 ENGINE (Lambda_53 + S_{26,1}, v254) ====================
OCL_PHI26 = 1.0265048941462673  # Positive real root of phi_26^27 = phi_26 + 1
OCL_ALPHA26 = tuple(OCL_PHI26 ** (-k) for k in range(1, 27))


def _twin26_multiscale_offset(idx, width, seed64):
    """Scrambled 224-bit 26D Twin-Code (7+19) offset in [0, width) coupling mod-7 and mod-19 harmonics (CRT-133)."""
    if width <= 1:
        return 0
    h = (int(seed64) ^ 0x5457494E32364437 ^ ((int(idx) + 1) * 0x9E3779B97F4A7C15)) & MASK64
    scale32 = 1 << 32
    f224 = 0
    for k in range(7):
        h = (h + 0x9E3779B97F4A7C15) & MASK64
        z = h
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        z = (z ^ (z >> 31)) & MASK64
        # Dual-lock coupling: 7 macro slopes (indices 19..25) locked with 19 meso/micro slopes (indices 0..18)
        a_mix = (OCL_ALPHA26[19 + k] + 0.5 * OCL_ALPHA26[(k * 3) % 19] + 0.25 * OCL_ALPHA26[(k * 7 + 5) % 19]) % 1.0
        u = (((z & 0xFFFFFFFF) / float(scale32)) + (int(idx) + 1) * a_mix) % 1.0
        f224 = (f224 << 32) | int(u * scale32)
    return (f224 * width) >> 224


def ocl_twin26_block_permute(step_idx, num_blocks, seed64):
    """Exact 0%-overlap Dual-Modulus (7, 19) CRT (Z/133Z ~= Z/7Z x Z/19Z) + 4-Round Feistel bijection over [0, num_blocks-1]."""
    nb = int(num_blocks)
    if nb <= 1:
        return 0
    idx = int(step_idx) % nb
    s64 = (int(seed64) ^ 0x5457494E32364437) & MASK64
    fp = ocl_feistel_permute(idx, nb, s64)
    q = nb // 133
    m133 = q * 133
    if q >= 1 and fp < m133:
        blk133 = fp // 133
        rem133 = fp % 133
        # Exact CRT decomposition Z/133Z <-> Z/7Z x Z/19Z (57 == 1 mod 7, 0 mod 19; 77 == 1 mod 19, 0 mod 7)
        r7 = rem133 % 7
        r19 = rem133 % 19
        r7_p = (r7 * 3 + (s64 % 7)) % 7
        r19_p = (r19 * 7 + ((s64 >> 8) % 19)) % 19
        rem133_p = (r7_p * 57 + r19_p * 77) % 133
        st_q = _t4d_coprime_stride(q, 19.0 / 53.0) if q > 1 else 1
        blk133_p = (((s64 >> 16) % q) + blk133 * st_q) % q
        out = blk133_p * 133 + rem133_p
    else:
        out = fp
    st_g = _t4d_coprime_stride(nb, 53.0 / 133.0)
    off_g = (s64 >> 24) % nb
    return (off_g + out * st_g) % nb


class Twin26DCodePlan:
    """26-Dimensional Twin-Code (7+19) Cross-Polytope Star Plan (v254 — Lambda_53 + S_{26,1}):
    - 26 log-spaced strides B_1..B_26 (19 fine/meso + 7 macro scales) with B_k == k (mod 53, prime!) span 26 orthogonal scales.
    - Standard: 19 stacked stars -> 19 x 53 = 1,007 keys/thread (H = 503 <= 512, 98.24% K-Cache record!).
    - Mega-BSGS: 7 stacked stars ->  7 x 53 =   371 steps/thread (H = 185 <= 192, 96.4% K-Cache!).
    - Exact 0% overlap and 100.000% coverage over [min_k, max_k] with CRT-133 macro-block bijection!
    """
    def __init__(self, min_k, max_k, num_threads, stack_radius=9, slab_disps=16, overhang_div=64, allow_neg_centers=False):
        self.min_k = int(min_k)
        self.max_k = int(max_k)
        self.span = max(1, self.max_k - self.min_k + 1)
        self.num_threads = int(num_threads)
        self.d = 26
        self.M_mod = 53
        self.stack_radius = int(stack_radius)
        self.stack_len = 2 * self.stack_radius + 1
        self.steps_per_thread = self.stack_len * self.M_mod
        self.H = (self.steps_per_thread - 1) // 2
        self.kpd = self.num_threads * self.steps_per_thread

        max_b = max(self.M_mod * 20, self.span // max(4, int(overhang_div)))
        if (not allow_neg_centers) and self.min_k > self.M_mod * 20:
            max_b = min(max_b, max(self.M_mod * 20, self.min_k // 2))
        strides = []
        prev = 0
        for k in range(1, self.d + 1):
            if k == 1:
                raw = 1
            else:
                frac = (k - 1) / float(self.d - 1)
                raw = int(round(max_b ** frac))
            cand = max(raw, prev + 1)
            diff = (k - (cand % self.M_mod)) % self.M_mod
            b_k = cand + diff
            strides.append(b_k)
            prev = b_k
        self.B = tuple(strides)
        self.max_B = self.B[-1]

        all_offs = []
        for j in range(-self.stack_radius, self.stack_radius + 1):
            bj = j * self.M_mod
            all_offs.append(bj)
            for b_k in self.B:
                all_offs.append(bj + b_k)
                all_offs.append(bj - b_k)
        self.jump_deltas = sorted(v for v in all_offs if v > 0)
        self.thread_stride = self.steps_per_thread
        self.disp_adv_delta = self.kpd

        self.m_min = (self.min_k - self.max_B) // self.M_mod
        self.m_max = (self.max_k + self.max_B + self.M_mod - 1) // self.M_mod
        self.total_centers = max(1, self.m_max - self.m_min + 1)
        self.slab_disps = max(1, int(slab_disps))
        while self.slab_disps > 1 and (self.num_threads * self.stack_len * self.slab_disps * 2 > self.total_centers):
            self.slab_disps //= 2
        self.blk_centers = self.num_threads * self.stack_len * self.slab_disps
        self.num_blks = max(1, (self.total_centers + self.blk_centers - 1) // self.blk_centers)

    def block_anchor(self, blk_idx):
        b = int(blk_idx) % self.num_blks
        return (self.m_min + b * self.blk_centers + self.stack_radius) * self.M_mod

    def decode_key(self, base_anchor, disp_idx, tid, step_idx):
        if step_idx == self.H:
            micro = 0
        elif step_idx > self.H:
            micro = self.jump_deltas[step_idx - self.H - 1]
        else:
            micro = -self.jump_deltas[self.H - 1 - step_idx]
        return base_anchor + disp_idx * self.disp_adv_delta + tid * self.thread_stride + micro

    def locate_key(self, target_k):
        r = target_k % self.M_mod
        if r == 0:
            arm_k, s_off = 0, 0
        elif r <= self.d:
            arm_k, s_off = r, self.B[r - 1]
        else:
            kn = self.M_mod - r
            arm_k, s_off = -kn, -self.B[kn - 1]
        c_key = target_k - s_off
        return c_key // self.M_mod, arm_k, c_key

    def locate_block(self, target_k):
        cm, _, _ = self.locate_key(target_k)
        return max(0, min(self.num_blks - 1, (cm - self.m_min) // self.blk_centers))


def _select_26d_twin_geometry(min_k, max_k, max_threads, max_half, allow_neg_centers=False):
    """Selects optimal 26D Twin-Code (7+19) stack_radius & thread count: 19x53=1007 (Std), 7x53=371 (BSGS)."""
    span = max_k - min_k + 1
    if max_half < 26 or span < 64 * 53:
        return None
    rad_candidates = []
    if max_half >= 503:
        rad_candidates.append(9)   # 19 x 53 = 1,007, H=503 (98.24% K-Cache record!)
    if max_half >= 185:
        rad_candidates.append(3)   #  7 x 53 =   371, H=185 (96.4% for 536M Mega-BSGS!)
    if max_half >= 132:
        rad_candidates.append(2)   #  5 x 53 =   265, H=132
    if max_half >= 79:
        rad_candidates.append(1)   #  3 x 53 =   159, H=79
    rad_candidates.append(0)       #  1 x 53 =    53, H=26
    thread_ladder = [t for t in (max_threads, 55296, 36864, 27648, 18432, 9216, 4096, 2048, 1024, 512, 256, 128, 64) if t <= max_threads]
    seen_t = []
    for t in thread_ladder:
        if t >= 64 and t not in seen_t:
            seen_t.append(t)
    slab_pref = 16 if span >= (1 << 36) else (4 if span >= (1 << 30) else 1)
    for sr in rad_candidates:
        stp = (2 * sr + 1) * 53
        for nt in seen_t:
            if nt * stp <= span:
                return Twin26DCodePlan(min_k, max_k, nt, stack_radius=sr, slab_disps=slab_pref, allow_neg_centers=allow_neg_centers)
    return Twin26DCodePlan(min_k, max_k, 64, stack_radius=0, slab_disps=1, allow_neg_centers=allow_neg_centers)


def ocl_vdc32(n):
    x = int(n) & 0xFFFFFFFF
    r = 0
    for _ in range(32):
        r = (r << 1) | (x & 1)
        x >>= 1
    return r

def ocl_feistel_f(val, rk, mask):
    z = (val ^ rk) & MASK64
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return ((z ^ (z >> 31)) & MASK64) & mask

def ocl_feistel_permute(idx, num_blocks, seed64):
    if num_blocks <= 1:
        return 0
    bits = (num_blocks - 1).bit_length()
    half_bits = max(1, (bits + 1) // 2)
    half_mask = (1 << half_bits) - 1
    rk = [
        (seed64 ^ 0x6A09E667F3BCC908) & MASK64,
        (seed64 ^ 0xBB67AE8584CAA73B) & MASK64,
        (seed64 ^ 0x3C6EF372FE94F82B) & MASK64,
        (seed64 ^ 0xA54FF53A5F1D36F1) & MASK64,
    ]
    x = idx % num_blocks
    while True:
        L = (x >> half_bits) & half_mask
        R = x & half_mask
        for r in range(4):
            if half_bits <= 64:
                f = ocl_feistel_f(R, rk[r], half_mask)
            else:
                lo = ocl_feistel_f(R & MASK64, rk[r], MASK64)
                hi = ocl_feistel_f(((R >> 64) & MASK64) ^ lo, rk[r] ^ OCL_PHI64, MASK64)
                f = ((hi << 64) | lo) & half_mask
            L, R = R, L ^ f
        x = (L << half_bits) | R
        if x < num_blocks:
            return x

def ocl_gcd(a, b):
    while b:
        a, b = b, a % b
    return a

def ocl_coprime_stride(num_blocks, frac64):
    if num_blocks <= 2:
        return 1
    s = ((num_blocks * frac64) >> 64) | 1
    if s >= num_blocks:
        s = (s % num_blocks) | 1
    if s < 1:
        s = 1
    for _ in range(128):
        if ocl_gcd(s, num_blocks) == 1:
            return s
        s += 2
        if s >= num_blocks:
            s = 1
    return 1

def ocl_resolve_algo_mode(alg):
    a = str(alg or "AUTO")
    if a in ("NOVA_V2_FEISTEL", "ALIGNED_PERM", "FEISTEL_PRP"):
        return ("FEISTEL_PRP", True)
    if a in ("STEINHAUS_PRIME_HILBERT", "GLV_6X_BIDIR", "NOVA_ORBIT_D6"):
        return ("STEINHAUS_WEYL", True)
    if a == "ROBERTS_R_SEQUENCE":
        return ("ROBERTS_PLASTIC", True)
    if a == "HULL_DOBELL_LCG":
        return ("HULL_DOBELL", True)
    if a == "SEQ_BLOCK_JUMP":
        return ("BLOCK_JUMP", True)
    if a == "MULTI_EQUAL_SWEEP":
        return ("MULTI_EQUAL", True)
    if a in ("SEQUENTIAL", "SEQ_HASH160_PM", "NOVA_V2_SIMD"):
        return ("SEQUENTIAL", False)
    return ("FEISTEL_PRP", True)

_T4D_BLK_PLAN_CACHE = {}

def _isqrt4_int(n):
    if n <= 1:
        return max(0, int(n))
    x = 1 << ((n.bit_length() + 3) // 4)
    while True:
        x_next = (3 * x + n // (x * x * x)) >> 2
        if x_next >= x:
            return x
        x = x_next

def _t4d_block_plan(num_blocks):
    """Caches pairwise-coprime 4D CRT dimensions G=(G0,G1,G2,G3) and Roberts-R4 strides S for any num_blocks."""
    nb = int(num_blocks)
    cached = _T4D_BLK_PLAN_CACHE.get(nb)
    if cached is not None:
        return cached
    if nb < 30:
        G = (nb, 1, 1, 1)
        S = (_t4d_coprime_stride(nb, OCL_ALPHA4[0]), 1, 1, 1)
        m_tot = nb
        tail_s = 1
    else:
        r4 = max(2, _isqrt4_int(nb))
        g_list = []
        for _ in range(3):
            gr = _t4d_nearest_coprime_down(r4, g_list, min_val=1)
            g_list.append(gr)
        p3 = g_list[0] * g_list[1] * g_list[2]
        g3 = _t4d_nearest_coprime_down(max(1, nb // p3), g_list, min_val=1)
        g_list.append(g3)
        G = tuple(g_list)
        S = tuple(_t4d_coprime_stride(G[r], OCL_ALPHA4[r]) for r in range(4))
        m_tot = G[0] * G[1] * G[2] * G[3]
        rem = nb - m_tot
        tail_s = _t4d_coprime_stride(rem, OCL_ALPHA4[0]) if rem > 1 else 1
    plan = (G, S, m_tot, tail_s)
    if len(_T4D_BLK_PLAN_CACHE) >= 128:
        _T4D_BLK_PLAN_CACHE.clear()
    _T4D_BLK_PLAN_CACHE[nb] = plan
    return plan

def ocl_tensor4d_block_permute(step_idx, num_blocks, seed64):
    """Exact 0%-overlap 4D CRT x Roberts-R4 block bijection over [0, num_blocks - 1] (including 100% tail)."""
    nb = int(num_blocks)
    if nb <= 1:
        return 0
    idx = int(step_idx) % nb
    G, S, m_tot, tail_s = _t4d_block_plan(nb)
    s64 = int(seed64) & MASK64
    o0 = s64 & 0xFFFF
    o1 = (s64 >> 16) & 0xFFFF
    o2 = (s64 >> 32) & 0xFFFF
    o3 = (s64 >> 48) & 0xFFFF
    if idx < m_tot:
        q0 = (o0 + idx * S[0]) % G[0]
        q1 = (o1 + idx * S[1]) % G[1]
        q2 = (o2 + idx * S[2]) % G[2]
        q3 = (o3 + idx * S[3]) % G[3]
        return q0 + G[0] * (q1 + G[1] * (q2 + G[2] * q3))
    rem = nb - m_tot
    t_tail = idx - m_tot
    return m_tot + ((o0 + t_tail * tail_s) % rem)

def ocl_compute_block_index(mode, step_idx, num_blocks, seed64):
    if num_blocks <= 1:
        return 0
    idx = step_idx % num_blocks
    if mode == "TENSOR_4D":
        return ocl_tensor4d_block_permute(idx, num_blocks, seed64)
    if mode == "FANO_7D":
        return ocl_fano7_block_permute(idx, num_blocks, seed64)
    if mode == "LEE_19D":
        return ocl_lee19_block_permute(idx, num_blocks, seed64)
    if mode == "TWIN_26D":
        return ocl_twin26_block_permute(idx, num_blocks, seed64)
    if mode == "FEISTEL_PRP":
        return ocl_feistel_permute(idx, num_blocks, seed64)
    if mode in ("STEINHAUS_WEYL", "STEINHAUS_PRIME_HILBERT", "MULTI_EQUAL"):
        stride = ocl_coprime_stride(num_blocks, OCL_PHI64)
        return ((seed64 % num_blocks) + (idx * stride)) % num_blocks
    if mode == "ROBERTS_PLASTIC":
        stride = ocl_coprime_stride(num_blocks, OCL_PLASTIC64)
        return (((seed64 ^ 0x517CC1B727220A95) % num_blocks) + (idx * stride)) % num_blocks
    if mode == "BLOCK_JUMP":
        stride = ocl_coprime_stride(num_blocks, 0x13B13B13B13B13B1)
        return (((seed64 ^ 0x94D049BB133111EB) % num_blocks) + (idx * stride)) % num_blocks
    if mode == "HULL_DOBELL":
        bits = max(2, (num_blocks - 1).bit_length())
        mask = (1 << bits) - 1
        a = 0x5851F42D4C957F2D
        c = (seed64 | 1) & mask
        x = (idx * a + c) & mask
        for _ in range(64):
            if x < num_blocks:
                return x
            x = (x * a + c) & mask
        return x % num_blocks
    return idx

def ocl_compute_seed_anchor(cfg, min_k, max_k, kpd, dyn_step=0):
    range_len = max(1, max_k - min_k + 1)
    safe_max = max_k - kpd if (max_k - min_k) >= kpd else min_k
    strat = str(cfg.get("stdBaseStrategy") or "START_0")
    ratio = float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0)
    epoch = max(0, int(cfg.get("seedEpoch") or 0))
    seed_hex = str(cfg.get("sessionSeedHex") or "").strip().lower()
    try:
        seed64 = int(seed_hex[-16:] or "0", 16) & MASK64
    except Exception:
        seed64 = int.from_bytes(os.urandom(8), "big")
    cand = None

    if strat == "DYNAMIC" or ratio == -7.0:
        phase = dyn_step % 3
        cycle = dyn_step // 3
        if phase == 0:
            frac = ocl_vdc32((epoch + cycle) * 17 + dyn_step + 1)
            cand = min_k + ((range_len * frac) >> 32)
        elif phase == 1:
            frac = (((epoch + cycle + 1) * OCL_PHI64) + (seed64 * 0xBF58476D1CE4E5B9)) & MASK64
            cand = min_k + ((range_len * frac) >> 64)
        else:
            r128 = int.from_bytes(os.urandom(16), "big")
            cand = min_k + ((range_len * r128) >> 128)
    elif strat == "MSB9_EMP83" or ratio == -9.0:
        h = (seed64 ^ 0x51A10583A9B7C3D1 ^ ((epoch + dyn_step) * OCL_PHI64)) & MASK64
        h = ((h ^ (h >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        h = ((h ^ (h >> 27)) * 0x94D049BB133111EB) & MASK64
        h = (h ^ (h >> 31)) & MASK64
        in_core = ((h & 0xFF) % 5) != 0
        bmin, bspan = (137000, 692000) if in_core else (0, 1000000)
        frac_ppm = bmin + ((h >> 8) % bspan)
        cand = min(max_k, min_k + (range_len * frac_ppm) // 1000000)
        msb_bit = max_k.bit_length() - 1
        if msb_bit >= 9:
            clr = cand & ~(1 << (msb_bit - 9))
            if min_k <= clr <= max_k:
                cand = clr
    elif strat == "TENSOR_4D" or ratio == -10.0:
        cand = min_k + _r4_multiscale_offset(epoch + dyn_step + 1, range_len, seed64 ^ (min_k & MASK64))
    elif strat == "FANO_7D" or ratio == -12.0:
        cand = min_k + _fano7_multiscale_offset(epoch + dyn_step + 1, range_len, seed64 ^ (min_k & MASK64))
    elif strat == "LEE_19D" or ratio == -11.0:
        cand = min_k + _lee19_multiscale_offset(epoch + dyn_step + 1, range_len, seed64 ^ (min_k & MASK64))
    elif strat == "TWIN_26D" or ratio == -13.0:
        cand = min_k + _twin26_multiscale_offset(epoch + dyn_step + 1, range_len, seed64 ^ (min_k & MASK64))
    elif strat == "HEX_FREQ_FULL" or ratio == -3.0:
        r128 = int.from_bytes(os.urandom(16), "big")
        cand = min_k + ((range_len * r128) >> 128)
    elif strat == "START_0" and ratio == 0.0:
        cand = min_k
    elif 0.0 < ratio < 1.0:
        cand = min_k + (range_len * int(round(ratio * 1000000))) // 1000000
    elif strat == "SEQ_BLOCK_PERM" or ratio == -8.0:
        blk_sz = max(1, kpd * 16)
        n_blks = range_len // blk_sz
        if n_blks >= 2:
            pb = ocl_feistel_permute(epoch + dyn_step, n_blks, seed64 ^ (min_k & MASK64))
            cand = min_k + pb * blk_sz

    if cand is None:
        if range_len > kpd * 4:
            half = min_k + (range_len >> 1)
            phi_off = (range_len * OCL_PHI64) >> 64
            cand = half + (phi_off % max(1, range_len >> 1))
            if cand > max_k:
                cand = half
        else:
            cand = min_k
    return max(min_k, min(safe_max, cand))


def _build_zf_rmd160_ocl():
    """v238 Exact compile-time zero-folded + GCN4 bitselect(-1u,b,c) + L0/L1/R0/R1 const-folded RIPEMD-160 OpenCL helpers (0B spill)."""
    rl = (0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15, 7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8,
          3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12, 1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2,
          4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13)
    rr = (5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12, 6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2,
          15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13, 8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14,
          12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11)
    sl = (11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8, 7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12,
          11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5, 11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12,
          9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6)
    sr = (8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6, 9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11,
          9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5, 15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8,
          8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11)
    kl = (0x00000000, 0x5A827999, 0x6ED9EBA1, 0x8F1BBCDC, 0xA953FD4E)
    kr = (0x50A28BE6, 0x5C4DD124, 0x6D703EF3, 0x7A6D76E9, 0x00000000)
    # GCN4 v_bfi_b32: bitselect(0xFFFFFFFFu, b, c) == (b | (~c)) -> 1 op instead of v_not + v_or!
    fl = ("(bl^cl^dl)", "bitselect(dl,cl,bl)", "(bitselect(0xFFFFFFFFu,bl,cl)^dl)", "bitselect(cl,bl,dl)", "(bl^bitselect(0xFFFFFFFFu,cl,dl))")
    fr = ("(br^bitselect(0xFFFFFFFFu,cr,dr))", "bitselect(cr,br,dr)", "(bitselect(0xFFFFFFFFu,br,cr)^dr)", "bitselect(dr,cr,br)", "(br^cr^dr)")

    def _rotl32(v, n): return ((v << n) | (v >> (32 - n))) & 0xFFFFFFFF
    rc0_r10 = _rotl32(0x98BADCFE, 10)
    c1_r10 = _rotl32(0xEFCDAB89, 10)
    rmd_l0_c = (0x67452301 + (0xEFCDAB89 ^ 0x98BADCFE ^ 0x10325476)) & 0xFFFFFFFF
    rmd_r0_c = (0x67452301 + (0xEFCDAB89 ^ (0x98BADCFE | (~0x10325476 & 0xFFFFFFFF))) + 0x50A28BE6) & 0xFFFFFFFF
    l1_cd_xor = 0xEFCDAB89 ^ rc0_r10
    r1_cd_orn = 0xEFCDAB89 | (~rc0_r10 & 0xFFFFFFFF)
    r1_ak256 = (0xC3D2E1F0 + 0x50A28BE6 + 256) & 0xFFFFFFFF

    def _step(side, j, use_c01=True):
        blk = j >> 4
        if side == "L":
            idx, s, k, f = rl[j], sl[j], kl[blk], fl[blk]
            a, b, c, d, e = "al", "bl", "cl", "dl", "el"
        else:
            idx, s, k, f = rr[j], sr[j], kr[blk], fr[blk]
            a, b, c, d, e = "ar", "br", "cr", "dr", "er"
        if use_c01 and j == 0:
            if side == "L":
                return f"{{ {b}=rotl32(0x{rmd_l0_c:08x}u+x0,11u)+0xC3D2E1F0u; }}"
            return f"{{ {b}=rotl32(0x{rmd_r0_c:08x}u+x5,8u)+0xC3D2E1F0u; }}"
        if use_c01 and j == 1:
            if side == "L":
                return f"{{ uint t=rotl32(0xC3D2E1F0u+({b}^0x{l1_cd_xor:08x}u)+x1,14u)+0x10325476u; {a}=0x10325476u; {e}=0x{rc0_r10:08x}u; {d}=0x{c1_r10:08x}u; {c}={b}; {b}=t; }}"
            return f"{{ uint t=rotl32(0x{r1_ak256:08x}u+({b}^0x{r1_cd_orn:08x}u),9u)+0x10325476u; {a}=0x10325476u; {e}=0x{rc0_r10:08x}u; {d}=0x{c1_r10:08x}u; {c}={b}; {b}=t; }}"
        if idx < 8:
            m, kc = f"+x{idx}", k
        elif idx == 8:
            m, kc = "", (k + 0x80) & 0xFFFFFFFF
        elif idx == 14:
            m, kc = "", (k + 256) & 0xFFFFFFFF
        else:
            m, kc = "", k
        ks = f"+0x{kc:08x}u" if kc else ""
        return f"{{ uint t=rotl32({a}+{f}{m}{ks},{s}u)+{e}; {a}={e}; {e}={d}; {d}=rotl32({c},10u); {c}={b}; {b}=t; }}"

    body75 = "\n".join(_step("L", j) + "\n" + _step("R", j) for j in range(75))
    body76 = body75 + "\n" + _step("L", 75) + "\n" + _step("R", 75)
    l76 = _step("L", 76)
    s75_76_defer = (
        _step("L", 75) + "\n"
        + _step("R", 75).replace("dr=rotl32(cr,10u);", "") + "\n"
        + _step("L", 76).replace("dl=rotl32(cl,10u);", "")
    )
    tail = _step("R", 76) + "\n" + "\n".join(_step("L", j) + "\n" + _step("R", j) for j in range(77, 80))
    full_L = "\n".join(_step("L", j, use_c01=False) for j in range(80))
    full_R = "\n".join(_step("R", j, use_c01=False) for j in range(80))
    init_hdr = (
        "    uint x0=bswap32(sha[0]), x1=bswap32(sha[1]), x2=bswap32(sha[2]), x3=bswap32(sha[3]);\n"
        "    uint x4=bswap32(sha[4]), x5=bswap32(sha[5]), x6=bswap32(sha[6]), x7=bswap32(sha[7]);\n"
        "    uint al=0u, bl=0u, cl=0u, dl=0u, el=0u, ar=0u, br=0u, cr=0u, dr=0u, er=0u;\n"
    )
    bloom_tail = (
        "    uint out0 = bswap32(0xEFCDAB89u + cl + dr);\n"
        "    uint out1 = bswap32(0x98BADCFEu + dl + er);\n"
        "    uint out2 = bswap32(0x10325476u + el + ar);\n"
        "    uint g1 = out0 ^ (out1 * 0x9E3779B1u);\n"
        "    uint g2 = out1 ^ (out2 * 0x85EBCA6Bu);\n"
        "    uint m1 = (1u << (g1 >> 27u)) | (1u << ((g1 >> 22u) & 31u)) | (1u << ((g2 >> 17u) & 31u));\n"
        "    if ((bloom[g1 & 0x7FFFFu] & m1) == m1) {\n"
        "        uint m2 = (1u << (g2 >> 27u)) | (1u << ((g2 >> 22u) & 31u)) | (1u << ((g1 >> 17u) & 31u));\n"
        "        if ((bloom[g2 & 0x7FFFFu] & m2) == m2) {\n"
        "            uint slot = atomic_inc(&outHit[0]);\n"
        "            if (slot < 256u) { uint ob = 1u + slot * 3u; outHit[ob]=tid; outHit[ob+1u]=stepVal; outHit[ob+2u]=dispIdx; }\n"
        "        }\n"
        "    }\n"
    )
    return (
        "__constant uint RMD_KL5[5] = { 0x00000000u, 0x5A827999u, 0x6ED9EBA1u, 0x8F1BBCDCu, 0xA953FD4Eu };\n"
        "__constant uint RMD_KR5[5] = { 0x50A28BE6u, 0x5C4DD124u, 0x6D703EF3u, 0x7A6D76E9u, 0x00000000u };\n"
        "__attribute__((noinline))\n"
        "void rmd160_zf_verify_cold(\n"
        "    uint x0, uint x1, uint x2, uint x3, uint x4, uint x5, uint x6, uint x7,\n"
        "    const uint target0, const uint target1, const uint target2, const uint target3, const uint target4,\n"
        "    uint tid, uint stepVal, uint dispIdx, __global volatile uint* outHit\n"
        ") {\n"
        "    uint al=0x67452301u, bl=0xEFCDAB89u, cl=0x98BADCFEu, dl=0x10325476u, el=0xC3D2E1F0u;\n"
        "    uint ar=al, br=bl, cr=cl, dr=dl, er=el;\n"
        "    for (int j = 0; j < 80; j++) {\n"
        "        int blk = j >> 4;\n"
        "        uint rl_i = (uint)RMD_RL[j];\n"
        "        uint ml = (rl_i==0u)?x0:((rl_i==1u)?x1:((rl_i==2u)?x2:((rl_i==3u)?x3:((rl_i==4u)?x4:((rl_i==5u)?x5:((rl_i==6u)?x6:((rl_i==7u)?x7:((rl_i==8u)?0x80u:((rl_i==14u)?256u:0u)))))))));\n"
        "        uint fl = (blk == 0) ? (bl^cl^dl) : ((blk == 1) ? bitselect(dl,cl,bl) : ((blk == 2) ? (bitselect(0xFFFFFFFFu,bl,cl)^dl) : ((blk == 3) ? bitselect(cl,bl,dl) : (bl^bitselect(0xFFFFFFFFu,cl,dl)))));\n"
        "        uint tl = rotl32(al + fl + ml + RMD_KL5[blk], (uint)RMD_SL[j]) + el;\n"
        "        al = el; el = dl; dl = rotl32(cl, 10u); cl = bl; bl = tl;\n"
        "        uint rr_i = (uint)RMD_RR[j];\n"
        "        uint mr = (rr_i==0u)?x0:((rr_i==1u)?x1:((rr_i==2u)?x2:((rr_i==3u)?x3:((rr_i==4u)?x4:((rr_i==5u)?x5:((rr_i==6u)?x6:((rr_i==7u)?x7:((rr_i==8u)?0x80u:((rr_i==14u)?256u:0u)))))))));\n"
        "        uint fr = (blk == 0) ? (br^bitselect(0xFFFFFFFFu,cr,dr)) : ((blk == 1) ? bitselect(cr,br,dr) : ((blk == 2) ? (bitselect(0xFFFFFFFFu,br,cr)^dr) : ((blk == 3) ? bitselect(dr,cr,br) : (br^cr^dr))));\n"
        "        uint tr = rotl32(ar + fr + mr + RMD_KR5[blk], (uint)RMD_SR[j]) + er;\n"
        "        ar = er; er = dr; dr = rotl32(cr, 10u); cr = br; br = tr;\n"
        "    }\n"
        "    uint out0 = bswap32(0xEFCDAB89u + cl + dr);\n"
        "    uint out1 = bswap32(0x98BADCFEu + dl + er);\n"
        "    uint out2 = bswap32(0x10325476u + el + ar);\n"
        "    uint out3 = bswap32(0xC3D2E1F0u + al + br);\n"
        "    uint out4 = bswap32(0x67452301u + bl + cr);\n"
        "    if (out0 == target0 && out1 == target1 && out2 == target2 && out3 == target3 && out4 == target4) {\n"
        "        if (atomic_xchg(&outHit[0], 1u) == 0u) { outHit[1]=tid; outHit[2]=stepVal; outHit[3]=dispIdx; }\n"
        "    }\n}\n\n"
        + "inline void rmd160_zf_single(const uint sha[8], const uint target0, const uint target1, const uint target2, const uint target3, const uint target4, const uint target2Adj, uint tid, uint stepVal, uint dispIdx, __global volatile uint* outHit) {\n"
        + init_hdr + body75 + "\n" + s75_76_defer + "\n"
        + "    if ((rotl32(bl, 10u) + rotl32(br, 10u)) == target2Adj) {\n"
        + "        rmd160_zf_verify_cold(x0,x1,x2,x3,x4,x5,x6,x7, target0,target1,target2,target3,target4, tid,stepVal,dispIdx,outHit);\n"
        + "    }\n}\n\n"
        + "// v252 Zero-Call single-target RIPEMD-160 (0 noinline calls -> +21.6% Stage-4 on RX 580, 0B spill!)\n"
        + "inline void rmd160_zf_single_nc(const uint sha[8], const uint target2Adj, uint tid, uint stepVal, uint dispIdx, __global volatile uint* candOut) {\n"
        + init_hdr + body75 + "\n" + s75_76_defer + "\n"
        + "    if ((rotl32(bl, 10u) + rotl32(br, 10u)) == target2Adj) {\n"
        + "        uint slot = atomic_inc(&candOut[0]);\n"
        + "        if (slot < 512u) {\n"
        + "            uint ob = 1u + slot * 11u;\n"
        + "            candOut[ob + 8u] = tid; candOut[ob + 9u] = stepVal | 0x80000000u; candOut[ob + 10u] = dispIdx;\n"
        + "        }\n"
        + "    }\n}\n\n"
        + "inline void rmd160_zf_chain(const uint sha[8], __constant const uint* chainMask, __global const uint* bloom, uint tid, uint stepVal, uint dispIdx, __global volatile uint* outHit) {\n"
        + init_hdr + body76 + "\n" + l76 + "\n"
        + "    uint v2 = rotl32(bl, 10u) + rotl32(br, 10u);\n"
        + "    if ((chainMask[v2 & 2047u] & (1u << ((v2 >> 11u) & 31u))) == 0u) return;\n"
        + tail + "\n" + bloom_tail + "}\n\n"
        + "inline void rmd160_zf_chain_exact(const uint sha[8], __constant const uint* chainMask, __constant const uint* chainH160, uint numTargets, uint tid, uint stepVal, uint dispIdx, __global volatile uint* outHit) {\n"
        + init_hdr + body76 + "\n" + l76 + "\n"
        + "    uint v2 = rotl32(bl, 10u) + rotl32(br, 10u);\n"
        + "    if ((chainMask[v2 & 2047u] & (1u << ((v2 >> 11u) & 31u))) == 0u) return;\n"
        + tail + "\n"
        + "    uint out0 = bswap32(0xEFCDAB89u + cl + dr);\n"
        + "    uint out1 = bswap32(0x98BADCFEu + dl + er);\n"
        + "    uint out2 = bswap32(0x10325476u + el + ar);\n"
        + "    uint out3 = bswap32(0xC3D2E1F0u + al + br);\n"
        + "    uint out4 = bswap32(0x67452301u + bl + cr);\n"
        + "    for (uint ti = 0u; ti < numTargets; ti++) {\n"
        + "        uint ob = ti * 5u;\n"
        + "        if (out0 == chainH160[ob] && out1 == chainH160[ob + 1u] && out2 == chainH160[ob + 2u] && out3 == chainH160[ob + 3u] && out4 == chainH160[ob + 4u]) {\n"
        + "            if (atomic_xchg(&outHit[0], 1u) == 0u) { outHit[1]=tid; outHit[2]=stepVal; outHit[3]=dispIdx; }\n"
        + "            return;\n"
        + "        }\n"
        + "    }\n}\n\n"
        + "inline void rmd160_zf_bloom(const uint sha[8], __global const uint* bloom, uint tid, uint stepVal, uint dispIdx, __global volatile uint* outHit) {\n"
        + init_hdr + body76 + "\n" + l76 + "\n" + tail + "\n" + bloom_tail + "}\n"
    )

# ==================== NATIVE 64-BIT OPENCL C KERNEL (GCN 4.0 WAVE64 / RX 580) ====================
OPENCL_KERNEL_SRC = r"""
#define P0 0xFFFFFC2Fu
#define P1 0xFFFFFFFEu

typedef struct {
    uint v[8];
} fe;

inline fe fe_one(void) {
    fe r;
    r.v[0] = 1u; r.v[1] = 0u; r.v[2] = 0u; r.v[3] = 0u;
    r.v[4] = 0u; r.v[5] = 0u; r.v[6] = 0u; r.v[7] = 0u;
    return r;
}

inline int fe_gte_p(const fe a) {
    uint hiAll = a.v[7] & a.v[6] & a.v[5] & a.v[4] & a.v[3] & a.v[2];
    return (hiAll == 0xFFFFFFFFu) && (a.v[1] == 0xFFFFFFFFu || (a.v[1] == P1 && a.v[0] >= P0));
}

inline fe fe_sub_p(fe a) {
    ulong s = (ulong)a.v[0] + 977UL; a.v[0] = (uint)s; ulong c = s >> 32;
    s = (ulong)a.v[1] + 1UL + c;     a.v[1] = (uint)s; c = s >> 32;
    #pragma unroll
    for (int i = 2; i < 8; i++) {
        s = (ulong)a.v[i] + c; a.v[i] = (uint)s; c = s >> 32;
    }
    return a;
}

inline fe fe_add(const fe a, const fe b) {
    fe r;
    ulong c = 0UL;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        ulong s = (ulong)a.v[i] + (ulong)b.v[i] + c;
        r.v[i] = (uint)s;
        c = s >> 32;
    }
    if (c || fe_gte_p(r)) r = fe_sub_p(r);
    return r;
}

inline fe fe_sub(const fe a, const fe b) {
    fe r;
    long bw = 0L;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        long d = (long)a.v[i] - (long)b.v[i] - bw;
        r.v[i] = (uint)d;
        bw = (d < 0L) ? 1L : 0L;
    }
    if (bw) {
        long d = (long)r.v[0] - 977L; r.v[0] = (uint)d; long pb = (d < 0L) ? 1L : 0L;
        d = (long)r.v[1] - 1L - pb;   r.v[1] = (uint)d; pb = (d < 0L) ? 1L : 0L;
        #pragma unroll
        for (int i = 2; i < 8; i++) {
            d = (long)r.v[i] - pb; r.v[i] = (uint)d; pb = (d < 0L) ? 1L : 0L;
        }
    }
    return r;
}

inline fe fe_reduce_512(const uint t[16]) {
    uint r[8];
    ulong cy = 0UL;
    // r = t[0..7] + 977 * t[8..15] + (t[8..15] << 32)
    ulong s0 = (ulong)t[0] + (ulong)t[8] * 977UL;
    r[0] = (uint)s0; cy = s0 >> 32;
    #pragma unroll
    for (int i = 1; i < 8; i++) {
        ulong s = (ulong)t[i] + (ulong)t[8 + i] * 977UL + (ulong)t[7 + i] + cy;
        r[i] = (uint)s;
        cy = s >> 32;
    }
    // Top carry: t[15] (shifted by 256+32 = 288) + cy (at 256)
    ulong hi = (ulong)t[15] + cy; // up to ~979
    ulong f0 = (ulong)r[0] + hi * 977UL;
    r[0] = (uint)f0; ulong c = f0 >> 32;
    ulong f1 = (ulong)r[1] + hi + c;
    r[1] = (uint)f1; c = f1 >> 32;
    #pragma unroll
    for (int i = 2; i < 8; i++) {
        ulong f = (ulong)r[i] + c;
        r[i] = (uint)f;
        c = f >> 32;
    }
    if (c) {
        ulong g0 = (ulong)r[0] + 977UL; r[0] = (uint)g0; c = g0 >> 32;
        ulong g1 = (ulong)r[1] + 1UL + c; r[1] = (uint)g1; c = g1 >> 32;
        #pragma unroll
        for (int i = 2; i < 8; i++) {
            ulong g = (ulong)r[i] + c; r[i] = (uint)g; c = g >> 32;
        }
    }
    fe res;
    #pragma unroll
    for (int i = 0; i < 8; i++) res.v[i] = r[i];
    if (fe_gte_p(res)) res = fe_sub_p(res);
    return res;
}

inline fe fe_mul(const fe a, const fe b) {
    uint t[16] = {0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u,0u};
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        ulong carry = 0UL;
        ulong ai = (ulong)a.v[i];
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            ulong prod = ai * (ulong)b.v[j] + (ulong)t[i + j] + carry;
            t[i + j] = (uint)prod;
            carry = prod >> 32;
        }
        t[i + 8] = (uint)carry;
    }
    return fe_reduce_512(t);
}

inline fe fe_sqr(const fe a) {
    return fe_mul(a, a);
}

fe fe_inv(const fe x) {
    fe x2 = fe_mul(fe_mul(x, x), x);
    fe x3 = fe_mul(fe_mul(x2, x2), x);
    fe x6 = x3; for (int i = 0; i < 3; i++) x6 = fe_mul(x6, x6); x6 = fe_mul(x6, x3);
    fe x9 = x6; for (int i = 0; i < 3; i++) x9 = fe_mul(x9, x9); x9 = fe_mul(x9, x3);
    fe x11 = x9; for (int i = 0; i < 2; i++) x11 = fe_mul(x11, x11); x11 = fe_mul(x11, x2);
    fe x22 = x11; for (int i = 0; i < 11; i++) x22 = fe_mul(x22, x22); x22 = fe_mul(x22, x11);
    fe x44 = x22; for (int i = 0; i < 22; i++) x44 = fe_mul(x44, x44); x44 = fe_mul(x44, x22);
    fe x88 = x44; for (int i = 0; i < 44; i++) x88 = fe_mul(x88, x88); x88 = fe_mul(x88, x44);
    fe x176 = x88; for (int i = 0; i < 88; i++) x176 = fe_mul(x176, x176); x176 = fe_mul(x176, x88);
    fe x220 = x176; for (int i = 0; i < 44; i++) x220 = fe_mul(x220, x220); x220 = fe_mul(x220, x44);
    fe x223 = x220; for (int i = 0; i < 3; i++) x223 = fe_mul(x223, x223); x223 = fe_mul(x223, x3);
    fe t = x223;
    for (int i = 0; i < 23; i++) t = fe_mul(t, t); t = fe_mul(t, x22);
    for (int i = 0; i < 5; i++) t = fe_mul(t, t); t = fe_mul(t, x);
    for (int i = 0; i < 3; i++) t = fe_mul(t, t); t = fe_mul(t, x2);
    for (int i = 0; i < 2; i++) t = fe_mul(t, t); t = fe_mul(t, x);
    return t;
}

inline fe fe_get_beta(void) {
    fe b;
    b.v[0] = 0x719501EEu; b.v[1] = 0xC1396C28u; b.v[2] = 0x12F58995u; b.v[3] = 0x9CF04975u;
    b.v[4] = 0xAC3434E9u; b.v[5] = 0x6E64479Eu; b.v[6] = 0x657C0710u; b.v[7] = 0x7AE96A2Bu;
    return b;
}

inline fe fe_get_beta2(void) {
    fe b;
    b.v[0] = 0x8E6AFA40u; b.v[1] = 0x3EC693D6u; b.v[2] = 0xED0A766Au; b.v[3] = 0x630FB68Au;
    b.v[4] = 0x53CBCB16u; b.v[5] = 0x919BB861u; b.v[6] = 0x9A83F8EFu; b.v[7] = 0x851695D4u;
    return b;
}

inline uint rotr32(uint x, uint n) { return rotate(x, 32u - n); }
inline uint rotl32(uint x, uint n) { return rotate(x, n); }
inline uint bswap32(uint v) {
    return bitselect(rotate(v, 24u), rotate(v, 8u), 0x00FF00FFu);
}

__constant uint SHA_K[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

inline void sha256_33(uint pfx, const fe x, uint out[8]) {
    uint x0 = x.v[0], x1 = x.v[1], x2 = x.v[2], x3 = x.v[3];
    uint x4 = x.v[4], x5 = x.v[5], x6 = x.v[6], x7 = x.v[7];

    uint w[16];
    w[0] = (pfx << 24u) | (x7 >> 8u);
    w[1] = (x7 << 24u) | (x6 >> 8u);
    w[2] = (x6 << 24u) | (x5 >> 8u);
    w[3] = (x5 << 24u) | (x4 >> 8u);
    w[4] = (x4 << 24u) | (x3 >> 8u);
    w[5] = (x3 << 24u) | (x2 >> 8u);
    w[6] = (x2 << 24u) | (x1 >> 8u);
    w[7] = (x1 << 24u) | (x0 >> 8u);
    w[8] = (x0 << 24u) | 0x00800000u;

    // v238 Round 0 compile-time constant-folded (saves ~15 VALU ops/key!)
    uint t1_0 = 0xf377ed68u + w[0];
    uint a = t1_0 + 0x08909ae5u;
    uint b = 0x6a09e667u, c = 0xbb67ae85u, d = 0x3c6ef372u;
    uint e = 0xa54ff53au + t1_0;
    uint f = 0x510e527fu, g = 0x9b05688cu, h = 0x1f83d9abu;

    // v238 Round 1 constant-folded (Maj(a, a0, b0) = 1 v_bfi_b32!)
    {
        uint S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint ch = bitselect(0x9b05688cu, 0x510e527fu, e);
        uint t1 = 0x90bb1e3cu + S1 + ch + w[1];
        uint S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint maj = bitselect(0x6a09e667u, a, 0xd16e48e2u);
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + S0 + maj;
    }

    #define SHA_RND(K_VAL, W_VAL) do { \
        uint S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u); \
        uint ch = bitselect(g, f, e); \
        uint t1 = h + S1 + ch + (K_VAL) + (W_VAL); \
        uint S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u); \
        uint maj = bitselect(a, c, a ^ b); \
        uint t2 = S0 + maj; \
        h = g; g = f; f = e; e = d + t1; \
        d = c; c = b; b = a; a = t1 + t2; \
    } while (0)

    #define SHA_RND_HK(HK_VAL, W_VAL) do { \
        uint S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u); \
        uint ch = bitselect(g, f, e); \
        uint t1 = (HK_VAL) + S1 + ch + (W_VAL); \
        uint S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u); \
        uint maj = bitselect(a, c, a ^ b); \
        uint t2 = S0 + maj; \
        h = g; g = f; f = e; e = d + t1; \
        d = c; c = b; b = a; a = t1 + t2; \
    } while (0)

    #define SHA_RND_ZERO(K_VAL) do { \
        uint S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u); \
        uint ch = bitselect(g, f, e); \
        uint t1 = h + S1 + ch + (K_VAL); \
        uint S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u); \
        uint maj = bitselect(a, c, a ^ b); \
        uint t2 = S0 + maj; \
        h = g; g = f; f = e; e = d + t1; \
        d = c; c = b; b = a; a = t1 + t2; \
    } while (0)

    // Rounds 2..3 (h+K const-folded), 4..8 (active), 9..14 (zero-folded), 15 (264 folded)
    SHA_RND_HK(0x50c6645bu, w[2]);
    SHA_RND_HK(0x3ac42e24u, w[3]);
    #pragma unroll
    for (int i = 4; i < 9; i++) { SHA_RND(SHA_K[i], w[i]); }
    #pragma unroll
    for (int i = 9; i < 15; i++) { SHA_RND_ZERO(SHA_K[i]); }
    SHA_RND_ZERO(0xc19bf27cu);

    // Round 16 (zero-folded: w[9]==0, w[14]==0)
    {
        uint v15 = w[1];
        w[0] = w[0] + (rotr32(v15, 7u) ^ rotr32(v15, 18u) ^ (v15 >> 3u));
        SHA_RND(SHA_K[16], w[0]);
    }
    // Round 17 (zero/const-folded: w[10]==0, s1(264u)==0x00a50000u)
    {
        uint v15 = w[2];
        w[1] = w[1] + (rotr32(v15, 7u) ^ rotr32(v15, 18u) ^ (v15 >> 3u)) + 0x00a50000u;
        SHA_RND(SHA_K[17], w[1]);
    }
    // Rounds 18..21 (v7 = w[11..14] == 0)
    #pragma unroll
    for (int i = 18; i < 22; i++) {
        int s = i & 15;
        uint v15 = w[(s + 1) & 15];
        uint v2  = w[(s + 14) & 15];
        uint s0 = rotr32(v15, 7u) ^ rotr32(v15, 18u) ^ (v15 >> 3u);
        uint s1 = rotr32(v2, 17u) ^ rotr32(v2, 19u) ^ (v2 >> 10u);
        uint wi = w[s] + s0 + s1;
        w[s] = wi;
        SHA_RND(SHA_K[i], wi);
    }
    // Round 22 (v7 = w[15] == 264u)
    {
        uint v15 = w[7], v2 = w[4];
        uint s0 = rotr32(v15, 7u) ^ rotr32(v15, 18u) ^ (v15 >> 3u);
        uint s1 = rotr32(v2, 17u) ^ rotr32(v2, 19u) ^ (v2 >> 10u);
        w[6] = w[6] + s0 + 264u + s1;
        SHA_RND(SHA_K[22], w[6]);
    }
    // Round 23 (normal)
    {
        uint v15 = w[8], v7 = w[0], v2 = w[5];
        uint s0 = rotr32(v15, 7u) ^ rotr32(v15, 18u) ^ (v15 >> 3u);
        uint s1 = rotr32(v2, 17u) ^ rotr32(v2, 19u) ^ (v2 >> 10u);
        w[7] = w[7] + s0 + v7 + s1;
        SHA_RND(SHA_K[23], w[7]);
    }
    // Round 24 (v15 = w[9] == 0 -> s0 == 0)
    {
        uint v7 = w[1], v2 = w[6];
        uint s1 = rotr32(v2, 17u) ^ rotr32(v2, 19u) ^ (v2 >> 10u);
        w[8] = w[8] + v7 + s1;
        SHA_RND(SHA_K[24], w[8]);
    }
    // Rounds 25..29 (w[9..13] == 0 and v15 = w[10..14] == 0 -> w[s]=0, s0=0)
    #pragma unroll
    for (int i = 25; i < 30; i++) {
        int s = i & 15;
        uint v7 = w[(s + 9) & 15];
        uint v2 = w[(s + 14) & 15];
        uint s1 = rotr32(v2, 17u) ^ rotr32(v2, 19u) ^ (v2 >> 10u);
        uint wi = v7 + s1;
        w[s] = wi;
        SHA_RND(SHA_K[i], wi);
    }
    // Round 30 (w[14]==0, v15=w[15]==264u -> s0(264u)=0x10420023u)
    {
        uint v7 = w[7], v2 = w[12];
        uint s1 = rotr32(v2, 17u) ^ rotr32(v2, 19u) ^ (v2 >> 10u);
        w[14] = 0x10420023u + v7 + s1;
        SHA_RND(SHA_K[30], w[14]);
    }
    // Round 31 (w[15]==264u)
    {
        uint v15 = w[0], v7 = w[8], v2 = w[13];
        uint s0 = rotr32(v15, 7u) ^ rotr32(v15, 18u) ^ (v15 >> 3u);
        uint s1 = rotr32(v2, 17u) ^ rotr32(v2, 19u) ^ (v2 >> 10u);
        w[15] = 264u + s0 + v7 + s1;
        SHA_RND(SHA_K[31], w[15]);
    }
    // Rounds 32..63
    #pragma unroll
    for (int i = 32; i < 64; i++) {
        int s = i & 15;
        uint v15 = w[(s + 1) & 15];
        uint v7  = w[(s + 9) & 15];
        uint v2  = w[(s + 14) & 15];
        uint s0 = rotr32(v15, 7u) ^ rotr32(v15, 18u) ^ (v15 >> 3u);
        uint s1 = rotr32(v2, 17u) ^ rotr32(v2, 19u) ^ (v2 >> 10u);
        uint wi = w[s] + s0 + v7 + s1;
        w[s] = wi;
        SHA_RND(SHA_K[i], wi);
    }
    #undef SHA_RND
    #undef SHA_RND_HK
    #undef SHA_RND_ZERO

    out[0] = a + 0x6a09e667u; out[1] = b + 0xbb67ae85u;
    out[2] = c + 0x3c6ef372u; out[3] = d + 0xa54ff53au;
    out[4] = e + 0x510e527fu; out[5] = f + 0x9b05688cu;
    out[6] = g + 0x1f83d9abu; out[7] = h + 0x5be0cd19u;
}

__constant uchar RMD_RL[80] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15, 7,4,13,1,10,6,15,3,12,0,9,5,2,14,11,8,
    3,10,14,4,9,15,8,1,2,7,0,6,13,11,5,12, 1,9,11,10,0,8,12,4,13,3,7,15,14,5,6,2,
    4,0,5,9,7,12,2,10,14,1,3,8,11,6,15,13
};
__constant uchar RMD_RR[80] = {
    5,14,7,0,9,2,11,4,13,6,15,8,1,10,3,12, 6,11,3,7,0,13,5,10,14,15,8,12,4,9,1,2,
    15,5,1,3,7,14,6,9,11,8,12,2,10,0,4,13, 8,6,4,1,3,11,15,0,5,12,2,13,9,7,10,14,
    12,15,10,4,1,5,8,7,6,2,13,14,0,3,9,11
};
__constant uchar RMD_SL[80] = {
    11,14,15,12,5,8,7,9,11,13,14,15,6,7,9,8, 7,6,8,13,11,9,7,15,7,12,15,9,11,7,13,12,
    11,13,6,7,14,9,13,15,14,8,13,6,5,12,7,5, 11,12,14,15,14,15,9,8,9,14,5,6,8,6,5,12,
    9,15,5,11,6,8,13,12,5,12,13,14,11,8,5,6
};
__constant uchar RMD_SR[80] = {
    8,9,9,11,13,15,15,5,7,7,8,11,14,14,12,6, 9,13,15,7,12,8,9,11,7,7,12,7,6,15,13,11,
    9,7,15,11,8,6,6,14,12,13,5,14,13,13,7,5, 15,5,8,11,14,14,6,14,6,9,12,9,12,5,15,8,
    8,5,12,9,12,5,14,6,8,13,6,5,15,13,11,11
};

inline void ripemd160_check_fast(
    const uint sha[8],
    const uint target0, const uint target1, const uint target2, const uint target3, const uint target4,
    const uint target2Adj,
    uint tid, uint stepVal, uint dispIdx,
    __global volatile uint* outHit
) {
    uint x[8];
    x[0] = bswap32(sha[0]); x[1] = bswap32(sha[1]); x[2] = bswap32(sha[2]); x[3] = bswap32(sha[3]);
    x[4] = bswap32(sha[4]); x[5] = bswap32(sha[5]); x[6] = bswap32(sha[6]); x[7] = bswap32(sha[7]);

    uint al = 0x67452301u, bl = 0xEFCDAB89u, cl = 0x98BADCFEu, dl = 0x10325476u, el = 0xC3D2E1F0u;
    uint ar = al, br = bl, cr = cl, dr = dl, er = el;

    #define RMD_MSG(idx) ((idx) < 8 ? x[(idx)] : ((idx) == 8 ? 0x80u : ((idx) == 14 ? 256u : 0u)))
    #define RMD_STEP_L(j, f, k) do { \
        uint t = rotl32(al + (f) + RMD_MSG(RMD_RL[j]) + (k), RMD_SL[j]) + el; \
        al = el; el = dl; dl = rotl32(cl, 10u); cl = bl; bl = t; \
    } while (0)
    #define RMD_STEP_R(j, f, k) do { \
        uint t = rotl32(ar + (f) + RMD_MSG(RMD_RR[j]) + (k), RMD_SR[j]) + er; \
        ar = er; er = dr; dr = rotl32(cr, 10u); cr = br; br = t; \
    } while (0)

    #pragma unroll
    for (int j = 0; j < 16; j++) {
        RMD_STEP_L(j, bl ^ cl ^ dl, 0x00000000u);
        RMD_STEP_R(j, br ^ (cr | (~dr)), 0x50A28BE6u);
    }
    #pragma unroll
    for (int j = 16; j < 32; j++) {
        RMD_STEP_L(j, bitselect(dl, cl, bl), 0x5A827999u);
        RMD_STEP_R(j, bitselect(cr, br, dr), 0x5C4DD124u);
    }
    #pragma unroll
    for (int j = 32; j < 48; j++) {
        RMD_STEP_L(j, (bl | (~cl)) ^ dl, 0x6ED9EBA1u);
        RMD_STEP_R(j, (br | (~cr)) ^ dr, 0x6D703EF3u);
    }
    #pragma unroll
    for (int j = 48; j < 64; j++) {
        RMD_STEP_L(j, bitselect(cl, bl, dl), 0x8F1BBCDCu);
        RMD_STEP_R(j, bitselect(dr, cr, br), 0x7A6D76E9u);
    }
    #pragma unroll
    for (int j = 64; j < 76; j++) {
        RMD_STEP_L(j, bl ^ (cl | (~dl)), 0xA953FD4Eu);
        RMD_STEP_R(j, br ^ cr ^ dr, 0x00000000u);
    }
    // L76
    RMD_STEP_L(76, bl ^ (cl | (~dl)), 0xA953FD4Eu);
    // Exact round-76 early-abort on out2: skips last 7 half-rounds + finalization!
    if ((rotl32(bl, 10u) + rotl32(br, 10u)) != target2Adj) return;

    RMD_STEP_R(76, br ^ cr ^ dr, 0x00000000u);
    for (int j = 77; j < 80; j++) {
        RMD_STEP_L(j, bl ^ (cl | (~dl)), 0xA953FD4Eu);
        RMD_STEP_R(j, br ^ cr ^ dr, 0x00000000u);
    }
    #undef RMD_MSG
    #undef RMD_STEP_L
    #undef RMD_STEP_R

    uint out0 = bswap32(0xEFCDAB89u + cl + dr);
    uint out1 = bswap32(0x98BADCFEu + dl + er);
    uint out2 = bswap32(0x10325476u + el + ar);
    uint out3 = bswap32(0xC3D2E1F0u + al + br);
    uint out4 = bswap32(0x67452301u + bl + cr);
    if (out0 == target0 && out1 == target1 && out2 == target2 && out3 == target3 && out4 == target4) {
        if (atomic_xchg(&outHit[0], 1u) == 0u) {
            outHit[1] = tid;
            outHit[2] = stepVal;
            outHit[3] = dispIdx;
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void sirius_scan_64(
    __global uint* ptX,
    __global uint* ptY,
    __global const uint* jumpX,
    __global const uint* jumpY,
    __global volatile uint* outHit,
    const uint numThreads,
    const uint dispIdx,
    const uint target0,
    const uint target1,
    const uint target2,
    const uint target3,
    const uint target4,
    const uint target2Adj
) {
    uint tid = get_global_id(0);
    uint lid = get_local_id(0);
    int isActive = (tid < numThreads);

    __local fe wgJumpX[33];
    __local fe wgJumpY[33];
    __local fe wgProd[64];
    __local fe wgOrig[64];
    __local fe wgChunk[8];

    if (lid < 33u) {
        uint jb = lid * 8u;
        for (int i = 0; i < 8; i++) {
            wgJumpX[lid].v[i] = jumpX[jb + (uint)i];
            wgJumpY[lid].v[i] = jumpY[jb + (uint)i];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    fe cx, cy, dxH;
    fe cArr[8];
    fe totalProd = fe_one();

    if (isActive) {
        for (int i = 0; i < 8; i++) {
            uint idxSoA = (uint)i * numThreads + tid;
            cx.v[i] = ptX[idxSoA];
            cy.v[i] = ptY[idxSoA];
        }
        uint shaC[8];
        sha256_33((cy.v[0] & 1u) ? 3u : 2u, cx, shaC);
        ripemd160_check_fast(shaC, target0, target1, target2, target3, target4, target2Adj, tid, 32u, dispIdx, outHit);

        fe runProd = fe_one();
        for (uint b = 0u; b < 8u; b++) {
            uint s0 = b * 4u;
            for (uint k = 0u; k < 4u; k++) {
                fe dx = fe_sub(wgJumpX[s0 + k], cx);
                if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
                runProd = (b == 0u && k == 0u) ? dx : fe_mul(runProd, dx);
            }
            cArr[b] = runProd;
        }
        dxH = fe_sub(wgJumpX[32], cx);
        if ((dxH.v[0]|dxH.v[1]|dxH.v[2]|dxH.v[3]|dxH.v[4]|dxH.v[5]|dxH.v[6]|dxH.v[7]) == 0u) dxH.v[0] = 1u;
        totalProd = fe_mul(cArr[7], dxH);
    }

    // 64-Thread Wave64 Cooperative Batch Inversion (4,160 keys per single fe_inv!)
    wgOrig[lid] = totalProd;
    wgProd[lid] = totalProd;
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe acc = wgProd[lid];
        for (uint k = 1u; k < 8u; k++) {
            acc = fe_mul(acc, wgOrig[lid + k]);
            wgProd[lid + k] = acc;
        }
        wgChunk[lid >> 3u] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0u) {
        fe cp[8];
        cp[0] = wgChunk[0];
        for (uint c = 1u; c < 8u; c++) cp[c] = fe_mul(cp[c - 1u], wgChunk[c]);
        fe inv = fe_inv(cp[7]);
        for (int c = 7; c >= 1; c--) {
            fe origC = wgChunk[c];
            wgChunk[c] = fe_mul(inv, cp[c - 1]);
            inv = fe_mul(inv, origC);
        }
        wgChunk[0] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe inv = wgChunk[lid >> 3u];
        for (int k = 7; k >= 1; k--) {
            fe origK = wgOrig[lid + (uint)k];
            wgProd[lid + (uint)k] = fe_mul(inv, wgProd[lid + (uint)k - 1u]);
            inv = fe_mul(inv, origK);
        }
        wgProd[lid] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (!isActive) return;

    fe invAll = wgProd[lid];
    fe jxH = wgJumpX[32];
    fe jyH = wgJumpY[32];
    fe invDxH = fe_mul(invAll, cArr[7]);
    invAll = fe_mul(invAll, dxH);
    fe lamH = fe_mul(fe_sub(jyH, cy), invDxH);
    fe nextX = fe_sub(fe_sub(fe_sqr(lamH), cx), jxH);
    fe nextY = fe_sub(fe_mul(lamH, fe_sub(cx, nextX)), cy);

    for (int i = 0; i < 8; i++) {
        uint idxSoA = (uint)i * numThreads + tid;
        ptX[idxSoA] = nextX.v[i];
        ptY[idxSoA] = nextY.v[i];
    }

    for (int bIdx = 7; bIdx >= 0; bIdx--) {
        uint b = (uint)bIdx;
        uint s0 = b * 4u;
        fe dArr[4], mArr[4];
        for (uint k = 0u; k < 4u; k++) {
            fe dk = fe_sub(wgJumpX[s0 + k], cx);
            if ((dk.v[0]|dk.v[1]|dk.v[2]|dk.v[3]|dk.v[4]|dk.v[5]|dk.v[6]|dk.v[7]) == 0u) dk.v[0] = 1u;
            dArr[k] = dk;
            mArr[k] = (k == 0u) ? dk : fe_mul(mArr[k - 1u], dk);
        }
        fe blockInv;
        if (b == 0u) {
            blockInv = invAll;
        } else {
            blockInv = fe_mul(invAll, cArr[b - 1u]);
            invAll = fe_mul(invAll, mArr[3]);
        }
        for (int kIdx = 3; kIdx >= 0; kIdx--) {
            uint k = (uint)kIdx;
            uint s = s0 + k;
            fe invDx;
            if (k == 0u) {
                invDx = blockInv;
            } else {
                invDx = fe_mul(blockInv, mArr[k - 1u]);
                blockInv = fe_mul(blockInv, dArr[k]);
            }
            fe jx = wgJumpX[s];
            fe jy = wgJumpY[s];
            fe cxPlusJx = fe_add(cx, jx);

            fe lamP = fe_mul(fe_sub(jy, cy), invDx);
            fe nxP = fe_sub(fe_sqr(lamP), cxPlusJx);
            fe nyP = fe_sub(fe_mul(lamP, fe_sub(cx, nxP)), cy);
            uint shaP[8];
            sha256_33((nyP.v[0] & 1u) ? 3u : 2u, nxP, shaP);
            ripemd160_check_fast(shaP, target0, target1, target2, target3, target4, target2Adj, tid, 32u + s + 1u, dispIdx, outHit);

            fe lamM = fe_mul(fe_add(jy, cy), invDx);
            fe nxM = fe_sub(fe_sqr(lamM), cxPlusJx);
            fe negNyM = fe_add(fe_mul(lamM, fe_sub(cx, nxM)), cy);
            uint shaM[8];
            sha256_33((negNyM.v[0] & 1u) ? 2u : 3u, nxM, shaM);
            ripemd160_check_fast(shaM, target0, target1, target2, target3, target4, target2Adj, tid, 31u - s, dispIdx, outHit);
        }
    }
}

inline void sha256_block1(const uint wIn[16], uint out[8]) {
    uint w[16];
    for (int i = 0; i < 16; i++) w[i] = wIn[i];
    uint a = 0x6a09e667u, b = 0xbb67ae85u, c = 0x3c6ef372u, d = 0xa54ff53au;
    uint e = 0x510e527fu, f = 0x9b05688cu, g = 0x1f83d9abu, h = 0x5be0cd19u;
    for (int i = 0; i < 64; i++) {
        uint wi;
        if (i < 16) {
            wi = w[i];
        } else {
            int idx = i & 15;
            uint v15 = w[(idx + 1) & 15];
            uint v7  = w[(idx + 9) & 15];
            uint v2  = w[(idx + 14) & 15];
            uint q0 = rotr32(v15, 7u) ^ rotr32(v15, 18u) ^ (v15 >> 3u);
            uint q1 = rotr32(v2, 17u) ^ rotr32(v2, 19u) ^ (v2 >> 10u);
            wi = w[idx] + q0 + v7 + q1;
            w[idx] = wi;
        }
        uint S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u);
        uint ch = bitselect(g, f, e);
        uint t1 = h + S1 + ch + SHA_K[i] + wi;
        uint S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u);
        uint maj = bitselect(a, c, a ^ b);
        uint t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    out[0] = a + 0x6a09e667u; out[1] = b + 0xbb67ae85u;
    out[2] = c + 0x3c6ef372u; out[3] = d + 0xa54ff53au;
    out[4] = e + 0x510e527fu; out[5] = f + 0x9b05688cu;
    out[6] = g + 0x1f83d9abu; out[7] = h + 0x5be0cd19u;
}

inline void ripemd160_check_bloom(
    const uint sha[8],
    __global const uint* bloom,
    uint tid, uint stepVal, uint dispIdx,
    __global volatile uint* outHit
) {
    uint x[8];
    x[0] = bswap32(sha[0]); x[1] = bswap32(sha[1]); x[2] = bswap32(sha[2]); x[3] = bswap32(sha[3]);
    x[4] = bswap32(sha[4]); x[5] = bswap32(sha[5]); x[6] = bswap32(sha[6]); x[7] = bswap32(sha[7]);

    uint al = 0x67452301u, bl = 0xEFCDAB89u, cl = 0x98BADCFEu, dl = 0x10325476u, el = 0xC3D2E1F0u;
    uint ar = al, br = bl, cr = cl, dr = dl, er = el;

    #define RMD_MSG(idx) ((idx) < 8 ? x[(idx)] : ((idx) == 8 ? 0x80u : ((idx) == 14 ? 256u : 0u)))
    #define RMD_STEP_L(j, f, k) do { \
        uint t = rotl32(al + (f) + RMD_MSG(RMD_RL[j]) + (k), RMD_SL[j]) + el; \
        al = el; el = dl; dl = rotl32(cl, 10u); cl = bl; bl = t; \
    } while (0)
    #define RMD_STEP_R(j, f, k) do { \
        uint t = rotl32(ar + (f) + RMD_MSG(RMD_RR[j]) + (k), RMD_SR[j]) + er; \
        ar = er; er = dr; dr = rotl32(cr, 10u); cr = br; br = t; \
    } while (0)

    #pragma unroll
    for (int j = 0; j < 16; j++) {
        RMD_STEP_L(j, bl ^ cl ^ dl, 0x00000000u);
        RMD_STEP_R(j, br ^ (cr | (~dr)), 0x50A28BE6u);
    }
    #pragma unroll
    for (int j = 16; j < 32; j++) {
        RMD_STEP_L(j, bitselect(dl, cl, bl), 0x5A827999u);
        RMD_STEP_R(j, bitselect(cr, br, dr), 0x5C4DD124u);
    }
    #pragma unroll
    for (int j = 32; j < 48; j++) {
        RMD_STEP_L(j, (bl | (~cl)) ^ dl, 0x6ED9EBA1u);
        RMD_STEP_R(j, (br | (~cr)) ^ dr, 0x6D703EF3u);
    }
    #pragma unroll
    for (int j = 48; j < 64; j++) {
        RMD_STEP_L(j, bitselect(cl, bl, dl), 0x8F1BBCDCu);
        RMD_STEP_R(j, bitselect(dr, cr, br), 0x7A6D76E9u);
    }
    #pragma unroll
    for (int j = 64; j < 80; j++) {
        RMD_STEP_L(j, bl ^ (cl | (~dl)), 0xA953FD4Eu);
        RMD_STEP_R(j, br ^ cr ^ dr, 0x00000000u);
    }
    #undef RMD_MSG
    #undef RMD_STEP_L
    #undef RMD_STEP_R

    uint out0 = bswap32(0xEFCDAB89u + cl + dr);
    uint out1 = bswap32(0x98BADCFEu + dl + er);
    uint out2 = bswap32(0x10325476u + el + ar);
    uint g1 = out0 ^ (out1 * 0x9E3779B1u);
    uint g2 = out1 ^ (out2 * 0x85EBCA6Bu);
    uint m1 = (1u << (g1 >> 27u)) | (1u << ((g1 >> 22u) & 31u)) | (1u << ((g2 >> 17u) & 31u));
    if ((bloom[g1 & 0x7FFFFu] & m1) == m1) {
        uint m2 = (1u << (g2 >> 27u)) | (1u << ((g2 >> 22u) & 31u)) | (1u << ((g1 >> 17u) & 31u));
        if ((bloom[g2 & 0x7FFFFu] & m2) == m2) {
            uint slot = atomic_inc(&outHit[0]);
            if (slot < 256u) {
                uint ob = 1u + slot * 3u;
                outHit[ob] = tid;
                outHit[ob + 1u] = stepVal;
                outHit[ob + 2u] = dispIdx;
            }
        }
    }
}

void ripemd160_check_bloom_p2sh(
    const uint shaIn[8],
    __global const uint* bloom,
    uint tid, uint stepVal, uint dispIdx,
    __global volatile uint* outHit,
    const uint checkP2sh
) {
    uint curSha[8];
    for (int i = 0; i < 8; i++) curSha[i] = shaIn[i];
    uint passes = (checkP2sh != 0u) ? 2u : 1u;
    for (uint pass = 0u; pass < passes; pass++) {
        uint x[8];
        x[0] = bswap32(curSha[0]); x[1] = bswap32(curSha[1]); x[2] = bswap32(curSha[2]); x[3] = bswap32(curSha[3]);
        x[4] = bswap32(curSha[4]); x[5] = bswap32(curSha[5]); x[6] = bswap32(curSha[6]); x[7] = bswap32(curSha[7]);

        uint al = 0x67452301u, bl = 0xEFCDAB89u, cl = 0x98BADCFEu, dl = 0x10325476u, el = 0xC3D2E1F0u;
        uint ar = al, br = bl, cr = cl, dr = dl, er = el;

        #define RMD_MSG(idx) ((idx) < 8 ? x[(idx)] : ((idx) == 8 ? 0x80u : ((idx) == 14 ? 256u : 0u)))
        #define RMD_STEP_L(j, f, k) do { \
            uint t = rotl32(al + (f) + RMD_MSG(RMD_RL[j]) + (k), RMD_SL[j]) + el; \
            al = el; el = dl; dl = rotl32(cl, 10u); cl = bl; bl = t; \
        } while (0)
        #define RMD_STEP_R(j, f, k) do { \
            uint t = rotl32(ar + (f) + RMD_MSG(RMD_RR[j]) + (k), RMD_SR[j]) + er; \
            ar = er; er = dr; dr = rotl32(cr, 10u); cr = br; br = t; \
        } while (0)

        for (int j = 0; j < 16; j++) {
            RMD_STEP_L(j, bl ^ cl ^ dl, 0x00000000u);
            RMD_STEP_R(j, br ^ (cr | (~dr)), 0x50A28BE6u);
        }
        for (int j = 16; j < 32; j++) {
            RMD_STEP_L(j, bitselect(dl, cl, bl), 0x5A827999u);
            RMD_STEP_R(j, bitselect(cr, br, dr), 0x5C4DD124u);
        }
        for (int j = 32; j < 48; j++) {
            RMD_STEP_L(j, (bl | (~cl)) ^ dl, 0x6ED9EBA1u);
            RMD_STEP_R(j, (br | (~cr)) ^ dr, 0x6D703EF3u);
        }
        for (int j = 48; j < 64; j++) {
            RMD_STEP_L(j, bitselect(cl, bl, dl), 0x8F1BBCDCu);
            RMD_STEP_R(j, bitselect(dr, cr, br), 0x7A6D76E9u);
        }
        for (int j = 64; j < 80; j++) {
            RMD_STEP_L(j, bl ^ (cl | (~dl)), 0xA953FD4Eu);
            RMD_STEP_R(j, br ^ cr ^ dr, 0x00000000u);
        }
        #undef RMD_MSG
        #undef RMD_STEP_L
        #undef RMD_STEP_R

        uint out0 = bswap32(0xEFCDAB89u + cl + dr);
        uint out1 = bswap32(0x98BADCFEu + dl + er);
        uint out2 = bswap32(0x10325476u + el + ar);
        uint g1 = out0 ^ (out1 * 0x9E3779B1u);
        uint g2 = out1 ^ (out2 * 0x85EBCA6Bu);
        uint m1 = (1u << (g1 >> 27u)) | (1u << ((g1 >> 22u) & 31u)) | (1u << ((g2 >> 17u) & 31u));
        if ((bloom[g1 & 0x7FFFFu] & m1) == m1) {
            uint m2 = (1u << (g2 >> 27u)) | (1u << ((g2 >> 22u) & 31u)) | (1u << ((g1 >> 17u) & 31u));
            if ((bloom[g2 & 0x7FFFFu] & m2) == m2) {
                uint slot = atomic_inc(&outHit[0]);
                if (slot < 256u) {
                    uint ob = 1u + slot * 3u;
                    outHit[ob] = tid;
                    outHit[ob + 1u] = (pass == 0u) ? stepVal : (stepVal | 0x800u);
                    outHit[ob + 2u] = dispIdx;
                }
            }
        }
        if (pass == 0u && checkP2sh != 0u) {
            uint out3 = bswap32(0xC3D2E1F0u + al + br);
            uint out4 = bswap32(0x67452301u + bl + cr);
            uint wb[16];
            wb[0] = 0x00140000u | (out0 >> 16u);
            wb[1] = (out0 << 16u) | (out1 >> 16u);
            wb[2] = (out1 << 16u) | (out2 >> 16u);
            wb[3] = (out2 << 16u) | (out3 >> 16u);
            wb[4] = (out3 << 16u) | (out4 >> 16u);
            wb[5] = (out4 << 16u) | 0x00008000u;
            for (int i = 6; i < 15; i++) wb[i] = 0u;
            wb[15] = 176u;
            sha256_block1(wb, curSha);
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void sirius_scan_bloom_64(
    __global uint* ptX,
    __global uint* ptY,
    __global const uint* jumpX,
    __global const uint* jumpY,
    __global const uint* bloom,
    __global volatile uint* outHit,
    const uint numThreads,
    const uint dispIdx,
    const uint checkP2sh
) {
    uint tid = get_global_id(0);
    uint lid = get_local_id(0);
    int isActive = (tid < numThreads);

    __local fe wgJumpX[33];
    __local fe wgJumpY[33];
    __local fe wgProd[64];
    __local fe wgOrig[64];
    __local fe wgChunk[8];

    if (lid < 33u) {
        uint jb = lid * 8u;
        for (int i = 0; i < 8; i++) {
            wgJumpX[lid].v[i] = jumpX[jb + (uint)i];
            wgJumpY[lid].v[i] = jumpY[jb + (uint)i];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    fe cx, cy, dxH;
    fe cArr[8];
    fe totalProd = fe_one();

    if (isActive) {
        for (int i = 0; i < 8; i++) {
            uint idxSoA = (uint)i * numThreads + tid;
            cx.v[i] = ptX[idxSoA];
            cy.v[i] = ptY[idxSoA];
        }
        uint shaC[8];
        sha256_33((cy.v[0] & 1u) ? 3u : 2u, cx, shaC);
        ripemd160_check_bloom_p2sh(shaC, bloom, tid, 32u, dispIdx, outHit, checkP2sh);

        fe runProd = fe_one();
        for (uint b = 0u; b < 8u; b++) {
            uint s0 = b * 4u;
            for (uint k = 0u; k < 4u; k++) {
                fe dx = fe_sub(wgJumpX[s0 + k], cx);
                if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
                runProd = (b == 0u && k == 0u) ? dx : fe_mul(runProd, dx);
            }
            cArr[b] = runProd;
        }
        dxH = fe_sub(wgJumpX[32], cx);
        if ((dxH.v[0]|dxH.v[1]|dxH.v[2]|dxH.v[3]|dxH.v[4]|dxH.v[5]|dxH.v[6]|dxH.v[7]) == 0u) dxH.v[0] = 1u;
        totalProd = fe_mul(cArr[7], dxH);
    }

    wgOrig[lid] = totalProd;
    wgProd[lid] = totalProd;
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe acc = wgProd[lid];
        for (uint k = 1u; k < 8u; k++) {
            acc = fe_mul(acc, wgOrig[lid + k]);
            wgProd[lid + k] = acc;
        }
        wgChunk[lid >> 3u] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0u) {
        fe cp[8];
        cp[0] = wgChunk[0];
        for (uint c = 1u; c < 8u; c++) cp[c] = fe_mul(cp[c - 1u], wgChunk[c]);
        fe inv = fe_inv(cp[7]);
        for (int c = 7; c >= 1; c--) {
            fe origC = wgChunk[c];
            wgChunk[c] = fe_mul(inv, cp[c - 1]);
            inv = fe_mul(inv, origC);
        }
        wgChunk[0] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe inv = wgChunk[lid >> 3u];
        for (int k = 7; k >= 1; k--) {
            fe origK = wgOrig[lid + (uint)k];
            wgProd[lid + (uint)k] = fe_mul(inv, wgProd[lid + (uint)k - 1u]);
            inv = fe_mul(inv, origK);
        }
        wgProd[lid] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (!isActive) return;

    fe invAll = wgProd[lid];
    fe jxH = wgJumpX[32];
    fe jyH = wgJumpY[32];
    fe invDxH = fe_mul(invAll, cArr[7]);
    invAll = fe_mul(invAll, dxH);
    fe lamH = fe_mul(fe_sub(jyH, cy), invDxH);
    fe nextX = fe_sub(fe_sub(fe_sqr(lamH), cx), jxH);
    fe nextY = fe_sub(fe_mul(lamH, fe_sub(cx, nextX)), cy);

    for (int i = 0; i < 8; i++) {
        uint idxSoA = (uint)i * numThreads + tid;
        ptX[idxSoA] = nextX.v[i];
        ptY[idxSoA] = nextY.v[i];
    }

    for (int bIdx = 7; bIdx >= 0; bIdx--) {
        uint b = (uint)bIdx;
        uint s0 = b * 4u;
        fe dArr[4], mArr[4];
        for (uint k = 0u; k < 4u; k++) {
            fe dk = fe_sub(wgJumpX[s0 + k], cx);
            if ((dk.v[0]|dk.v[1]|dk.v[2]|dk.v[3]|dk.v[4]|dk.v[5]|dk.v[6]|dk.v[7]) == 0u) dk.v[0] = 1u;
            dArr[k] = dk;
            mArr[k] = (k == 0u) ? dk : fe_mul(mArr[k - 1u], dk);
        }
        fe blockInv;
        if (b == 0u) {
            blockInv = invAll;
        } else {
            blockInv = fe_mul(invAll, cArr[b - 1u]);
            invAll = fe_mul(invAll, mArr[3]);
        }
        for (int kIdx = 3; kIdx >= 0; kIdx--) {
            uint k = (uint)kIdx;
            uint s = s0 + k;
            fe invDx;
            if (k == 0u) {
                invDx = blockInv;
            } else {
                invDx = fe_mul(blockInv, mArr[k - 1u]);
                blockInv = fe_mul(blockInv, dArr[k]);
            }
            fe jx = wgJumpX[s];
            fe jy = wgJumpY[s];
            fe cxPlusJx = fe_add(cx, jx);

            fe lamP = fe_mul(fe_sub(jy, cy), invDx);
            fe nxP = fe_sub(fe_sqr(lamP), cxPlusJx);
            fe nyP = fe_sub(fe_mul(lamP, fe_sub(cx, nxP)), cy);
            uint shaP[8];
            sha256_33((nyP.v[0] & 1u) ? 3u : 2u, nxP, shaP);
            ripemd160_check_bloom_p2sh(shaP, bloom, tid, 32u + s + 1u, dispIdx, outHit, checkP2sh);

            fe lamM = fe_mul(fe_add(jy, cy), invDx);
            fe nxM = fe_sub(fe_sqr(lamM), cxPlusJx);
            fe negNyM = fe_add(fe_mul(lamM, fe_sub(cx, nxM)), cy);
            uint shaM[8];
            sha256_33((negNyM.v[0] & 1u) ? 2u : 3u, nxM, shaM);
            ripemd160_check_bloom_p2sh(shaM, bloom, tid, 31u - s, dispIdx, outHit, checkP2sh);
        }
    }
}

inline void sha256_65(const fe x, const fe y, uint out[8]) {
    uint x0 = x.v[0], x1 = x.v[1], x2 = x.v[2], x3 = x.v[3];
    uint x4 = x.v[4], x5 = x.v[5], x6 = x.v[6], x7 = x.v[7];
    uint y0 = y.v[0], y1 = y.v[1], y2 = y.v[2], y3 = y.v[3];
    uint y4 = y.v[4], y5 = y.v[5], y6 = y.v[6], y7 = y.v[7];

    uint w[16];
    w[0]  = 0x04000000u | (x7 >> 8u);
    w[1]  = ((x7 & 0xFFu) << 24u) | (x6 >> 8u);
    w[2]  = ((x6 & 0xFFu) << 24u) | (x5 >> 8u);
    w[3]  = ((x5 & 0xFFu) << 24u) | (x4 >> 8u);
    w[4]  = ((x4 & 0xFFu) << 24u) | (x3 >> 8u);
    w[5]  = ((x3 & 0xFFu) << 24u) | (x2 >> 8u);
    w[6]  = ((x2 & 0xFFu) << 24u) | (x1 >> 8u);
    w[7]  = ((x1 & 0xFFu) << 24u) | (x0 >> 8u);
    w[8]  = ((x0 & 0xFFu) << 24u) | (y7 >> 8u);
    w[9]  = ((y7 & 0xFFu) << 24u) | (y6 >> 8u);
    w[10] = ((y6 & 0xFFu) << 24u) | (y5 >> 8u);
    w[11] = ((y5 & 0xFFu) << 24u) | (y4 >> 8u);
    w[12] = ((y4 & 0xFFu) << 24u) | (y3 >> 8u);
    w[13] = ((y3 & 0xFFu) << 24u) | (y2 >> 8u);
    w[14] = ((y2 & 0xFFu) << 24u) | (y1 >> 8u);
    w[15] = ((y1 & 0xFFu) << 24u) | (y0 >> 8u);

    uint s0 = 0x6a09e667u, s1 = 0xbb67ae85u, s2 = 0x3c6ef372u, s3 = 0xa54ff53au;
    uint s4 = 0x510e527fu, s5 = 0x9b05688cu, s6 = 0x1f83d9abu, s7 = 0x5be0cd19u;
    uint a = s0, b = s1, c = s2, d = s3, e = s4, f = s5, g = s6, h = s7;

    #define S65_RND(K_VAL, W_VAL) do { \
        uint S1 = rotr32(e, 6u) ^ rotr32(e, 11u) ^ rotr32(e, 25u); \
        uint ch = bitselect(g, f, e); \
        uint t1 = h + S1 + ch + (K_VAL) + (W_VAL); \
        uint S0 = rotr32(a, 2u) ^ rotr32(a, 13u) ^ rotr32(a, 22u); \
        uint maj = bitselect(a, c, a ^ b); \
        uint t2 = S0 + maj; \
        h = g; g = f; f = e; e = d + t1; \
        d = c; c = b; b = a; a = t1 + t2; \
    } while (0)

    for (int i = 0; i < 64; i++) {
        uint wi;
        if (i < 16) {
            wi = w[i];
        } else {
            int idx = i & 15;
            uint v15 = w[(idx + 1) & 15];
            uint v7  = w[(idx + 9) & 15];
            uint v2  = w[(idx + 14) & 15];
            uint q0 = rotr32(v15, 7u) ^ rotr32(v15, 18u) ^ (v15 >> 3u);
            uint q1 = rotr32(v2, 17u) ^ rotr32(v2, 19u) ^ (v2 >> 10u);
            wi = w[idx] + q0 + v7 + q1;
            w[idx] = wi;
        }
        S65_RND(SHA_K[i], wi);
    }
    s0 += a; s1 += b; s2 += c; s3 += d; s4 += e; s5 += f; s6 += g; s7 += h;

    // Block 2: 1 trailing byte of y + 0x80 + 520-bit length
    w[0] = ((y0 & 0xFFu) << 24u) | 0x00800000u;
    for (int i = 1; i < 15; i++) w[i] = 0u;
    w[15] = 520u;
    a = s0; b = s1; c = s2; d = s3; e = s4; f = s5; g = s6; h = s7;
    for (int i = 0; i < 64; i++) {
        uint wi;
        if (i < 16) {
            wi = w[i];
        } else {
            int idx = i & 15;
            uint v15 = w[(idx + 1) & 15];
            uint v7  = w[(idx + 9) & 15];
            uint v2  = w[(idx + 14) & 15];
            uint q0 = rotr32(v15, 7u) ^ rotr32(v15, 18u) ^ (v15 >> 3u);
            uint q1 = rotr32(v2, 17u) ^ rotr32(v2, 19u) ^ (v2 >> 10u);
            wi = w[idx] + q0 + v7 + q1;
            w[idx] = wi;
        }
        S65_RND(SHA_K[i], wi);
    }
    #undef S65_RND
    out[0] = s0 + a; out[1] = s1 + b; out[2] = s2 + c; out[3] = s3 + d;
    out[4] = s4 + e; out[5] = s5 + f; out[6] = s6 + g; out[7] = s7 + h;
}

inline void bloom_check_glv6(
    const fe px, uint pfxPos,
    __global const uint* bloom,
    uint tid, uint stepVal, uint dispIdx,
    __global volatile uint* outHit
) {
    uint pfxNeg = (pfxPos == 2u) ? 3u : 2u;
    fe beta = fe_get_beta();
    fe curX = px;
    uint sha[8];
    for (uint v = 0u; v < 6u; v++) {
        uint pfx = (v & 1u) ? pfxNeg : pfxPos;
        sha256_33(pfx, curX, sha);
        ripemd160_check_bloom(sha, bloom, tid, stepVal | (v << 8u), dispIdx, outHit);
        if (v == 1u || v == 3u) curX = fe_mul(curX, beta);
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void sirius_scan_bloom_glv6_64(
    __global uint* ptX,
    __global uint* ptY,
    __global const uint* jumpX,
    __global const uint* jumpY,
    __global const uint* bloom,
    __global volatile uint* outHit,
    const uint numThreads,
    const uint dispIdx,
    const uint checkP2sh
) {
    uint tid = get_global_id(0);
    uint lid = get_local_id(0);
    int isActive = (tid < numThreads);

    __local fe wgJumpX[33];
    __local fe wgJumpY[33];
    __local fe wgProd[64];
    __local fe wgOrig[64];
    __local fe wgChunk[8];

    if (lid < 33u) {
        uint jb = lid * 8u;
        for (int i = 0; i < 8; i++) {
            wgJumpX[lid].v[i] = jumpX[jb + (uint)i];
            wgJumpY[lid].v[i] = jumpY[jb + (uint)i];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    fe cx, cy, dxH;
    fe cArr[8];
    fe totalProd = fe_one();

    if (isActive) {
        for (int i = 0; i < 8; i++) {
            uint idxSoA = (uint)i * numThreads + tid;
            cx.v[i] = ptX[idxSoA];
            cy.v[i] = ptY[idxSoA];
        }
        bloom_check_glv6(cx, (cy.v[0] & 1u) ? 3u : 2u, bloom, tid, 32u, dispIdx, outHit);

        fe runProd = fe_one();
        for (uint b = 0u; b < 8u; b++) {
            uint s0 = b * 4u;
            for (uint k = 0u; k < 4u; k++) {
                fe dx = fe_sub(wgJumpX[s0 + k], cx);
                if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
                runProd = (b == 0u && k == 0u) ? dx : fe_mul(runProd, dx);
            }
            cArr[b] = runProd;
        }
        dxH = fe_sub(wgJumpX[32], cx);
        if ((dxH.v[0]|dxH.v[1]|dxH.v[2]|dxH.v[3]|dxH.v[4]|dxH.v[5]|dxH.v[6]|dxH.v[7]) == 0u) dxH.v[0] = 1u;
        totalProd = fe_mul(cArr[7], dxH);
    }

    wgOrig[lid] = totalProd;
    wgProd[lid] = totalProd;
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe acc = wgProd[lid];
        for (uint k = 1u; k < 8u; k++) {
            acc = fe_mul(acc, wgOrig[lid + k]);
            wgProd[lid + k] = acc;
        }
        wgChunk[lid >> 3u] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0u) {
        fe cp[8];
        cp[0] = wgChunk[0];
        for (uint c = 1u; c < 8u; c++) cp[c] = fe_mul(cp[c - 1u], wgChunk[c]);
        fe inv = fe_inv(cp[7]);
        for (int c = 7; c >= 1; c--) {
            fe origC = wgChunk[c];
            wgChunk[c] = fe_mul(inv, cp[c - 1]);
            inv = fe_mul(inv, origC);
        }
        wgChunk[0] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe inv = wgChunk[lid >> 3u];
        for (int k = 7; k >= 1; k--) {
            fe origK = wgOrig[lid + (uint)k];
            wgProd[lid + (uint)k] = fe_mul(inv, wgProd[lid + (uint)k - 1u]);
            inv = fe_mul(inv, origK);
        }
        wgProd[lid] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (!isActive) return;

    fe invAll = wgProd[lid];
    fe jxH = wgJumpX[32];
    fe jyH = wgJumpY[32];
    fe invDxH = fe_mul(invAll, cArr[7]);
    invAll = fe_mul(invAll, dxH);
    fe lamH = fe_mul(fe_sub(jyH, cy), invDxH);
    fe nextX = fe_sub(fe_sub(fe_sqr(lamH), cx), jxH);
    fe nextY = fe_sub(fe_mul(lamH, fe_sub(cx, nextX)), cy);

    for (int i = 0; i < 8; i++) {
        uint idxSoA = (uint)i * numThreads + tid;
        ptX[idxSoA] = nextX.v[i];
        ptY[idxSoA] = nextY.v[i];
    }

    for (int bIdx = 7; bIdx >= 0; bIdx--) {
        uint b = (uint)bIdx;
        uint s0 = b * 4u;
        fe dArr[4], mArr[4];
        for (uint k = 0u; k < 4u; k++) {
            fe dk = fe_sub(wgJumpX[s0 + k], cx);
            if ((dk.v[0]|dk.v[1]|dk.v[2]|dk.v[3]|dk.v[4]|dk.v[5]|dk.v[6]|dk.v[7]) == 0u) dk.v[0] = 1u;
            dArr[k] = dk;
            mArr[k] = (k == 0u) ? dk : fe_mul(mArr[k - 1u], dk);
        }
        fe blockInv;
        if (b == 0u) {
            blockInv = invAll;
        } else {
            blockInv = fe_mul(invAll, cArr[b - 1u]);
            invAll = fe_mul(invAll, mArr[3]);
        }
        for (int kIdx = 3; kIdx >= 0; kIdx--) {
            uint k = (uint)kIdx;
            uint s = s0 + k;
            fe invDx;
            if (k == 0u) {
                invDx = blockInv;
            } else {
                invDx = fe_mul(blockInv, mArr[k - 1u]);
                blockInv = fe_mul(blockInv, dArr[k]);
            }
            fe jx = wgJumpX[s];
            fe jy = wgJumpY[s];
            fe cxPlusJx = fe_add(cx, jx);

            fe lamP = fe_mul(fe_sub(jy, cy), invDx);
            fe nxP = fe_sub(fe_sqr(lamP), cxPlusJx);
            fe nyP = fe_sub(fe_mul(lamP, fe_sub(cx, nxP)), cy);
            bloom_check_glv6(nxP, (nyP.v[0] & 1u) ? 3u : 2u, bloom, tid, 32u + s + 1u, dispIdx, outHit);

            fe lamM = fe_mul(fe_add(jy, cy), invDx);
            fe nxM = fe_sub(fe_sqr(lamM), cxPlusJx);
            fe negNyM = fe_add(fe_mul(lamM, fe_sub(cx, nxM)), cy);
            bloom_check_glv6(nxM, (negNyM.v[0] & 1u) ? 2u : 3u, bloom, tid, 31u - s, dispIdx, outHit);
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void sirius_scan_bloom_uncomp_64(
    __global uint* ptX,
    __global uint* ptY,
    __global const uint* jumpX,
    __global const uint* jumpY,
    __global const uint* bloom,
    __global volatile uint* outHit,
    const uint numThreads,
    const uint dispIdx,
    const uint checkP2sh
) {
    uint tid = get_global_id(0);
    uint lid = get_local_id(0);
    int isActive = (tid < numThreads);

    __local fe wgJumpX[33];
    __local fe wgJumpY[33];
    __local fe wgProd[64];
    __local fe wgOrig[64];
    __local fe wgChunk[8];

    if (lid < 33u) {
        uint jb = lid * 8u;
        for (int i = 0; i < 8; i++) {
            wgJumpX[lid].v[i] = jumpX[jb + (uint)i];
            wgJumpY[lid].v[i] = jumpY[jb + (uint)i];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    fe zp;
    zp.v[0] = 0xFFFFFC2Fu; zp.v[1] = 0xFFFFFFFEu; zp.v[2] = 0xFFFFFFFFu; zp.v[3] = 0xFFFFFFFFu;
    zp.v[4] = 0xFFFFFFFFu; zp.v[5] = 0xFFFFFFFFu; zp.v[6] = 0xFFFFFFFFu; zp.v[7] = 0xFFFFFFFFu;

    fe cx, cy, dxH;
    fe cArr[8];
    fe totalProd = fe_one();

    if (isActive) {
        for (int i = 0; i < 8; i++) {
            uint idxSoA = (uint)i * numThreads + tid;
            cx.v[i] = ptX[idxSoA];
            cy.v[i] = ptY[idxSoA];
        }
        uint shaC[8];
        sha256_33((cy.v[0] & 1u) ? 3u : 2u, cx, shaC);
        ripemd160_check_bloom_p2sh(shaC, bloom, tid, 32u, dispIdx, outHit, checkP2sh);
        sha256_65(cx, cy, shaC);
        ripemd160_check_bloom(shaC, bloom, tid, 32u | 0x100u, dispIdx, outHit);

        fe runProd = fe_one();
        for (uint b = 0u; b < 8u; b++) {
            uint s0 = b * 4u;
            for (uint k = 0u; k < 4u; k++) {
                fe dx = fe_sub(wgJumpX[s0 + k], cx);
                if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
                runProd = (b == 0u && k == 0u) ? dx : fe_mul(runProd, dx);
            }
            cArr[b] = runProd;
        }
        dxH = fe_sub(wgJumpX[32], cx);
        if ((dxH.v[0]|dxH.v[1]|dxH.v[2]|dxH.v[3]|dxH.v[4]|dxH.v[5]|dxH.v[6]|dxH.v[7]) == 0u) dxH.v[0] = 1u;
        totalProd = fe_mul(cArr[7], dxH);
    }

    wgOrig[lid] = totalProd;
    wgProd[lid] = totalProd;
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe acc = wgProd[lid];
        for (uint k = 1u; k < 8u; k++) {
            acc = fe_mul(acc, wgOrig[lid + k]);
            wgProd[lid + k] = acc;
        }
        wgChunk[lid >> 3u] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0u) {
        fe cp[8];
        cp[0] = wgChunk[0];
        for (uint c = 1u; c < 8u; c++) cp[c] = fe_mul(cp[c - 1u], wgChunk[c]);
        fe inv = fe_inv(cp[7]);
        for (int c = 7; c >= 1; c--) {
            fe origC = wgChunk[c];
            wgChunk[c] = fe_mul(inv, cp[c - 1]);
            inv = fe_mul(inv, origC);
        }
        wgChunk[0] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe inv = wgChunk[lid >> 3u];
        for (int k = 7; k >= 1; k--) {
            fe origK = wgOrig[lid + (uint)k];
            wgProd[lid + (uint)k] = fe_mul(inv, wgProd[lid + (uint)k - 1u]);
            inv = fe_mul(inv, origK);
        }
        wgProd[lid] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (!isActive) return;

    fe invAll = wgProd[lid];
    fe jxH = wgJumpX[32];
    fe jyH = wgJumpY[32];
    fe invDxH = fe_mul(invAll, cArr[7]);
    invAll = fe_mul(invAll, dxH);
    fe lamH = fe_mul(fe_sub(jyH, cy), invDxH);
    fe nextX = fe_sub(fe_sub(fe_sqr(lamH), cx), jxH);
    fe nextY = fe_sub(fe_mul(lamH, fe_sub(cx, nextX)), cy);

    for (int i = 0; i < 8; i++) {
        uint idxSoA = (uint)i * numThreads + tid;
        ptX[idxSoA] = nextX.v[i];
        ptY[idxSoA] = nextY.v[i];
    }

    for (int bIdx = 7; bIdx >= 0; bIdx--) {
        uint b = (uint)bIdx;
        uint s0 = b * 4u;
        fe dArr[4], mArr[4];
        for (uint k = 0u; k < 4u; k++) {
            fe dk = fe_sub(wgJumpX[s0 + k], cx);
            if ((dk.v[0]|dk.v[1]|dk.v[2]|dk.v[3]|dk.v[4]|dk.v[5]|dk.v[6]|dk.v[7]) == 0u) dk.v[0] = 1u;
            dArr[k] = dk;
            mArr[k] = (k == 0u) ? dk : fe_mul(mArr[k - 1u], dk);
        }
        fe blockInv;
        if (b == 0u) {
            blockInv = invAll;
        } else {
            blockInv = fe_mul(invAll, cArr[b - 1u]);
            invAll = fe_mul(invAll, mArr[3]);
        }
        for (int kIdx = 3; kIdx >= 0; kIdx--) {
            uint k = (uint)kIdx;
            uint s = s0 + k;
            fe invDx;
            if (k == 0u) {
                invDx = blockInv;
            } else {
                invDx = fe_mul(blockInv, mArr[k - 1u]);
                blockInv = fe_mul(blockInv, dArr[k]);
            }
            fe jx = wgJumpX[s];
            fe jy = wgJumpY[s];
            fe cxPlusJx = fe_add(cx, jx);

            fe lamP = fe_mul(fe_sub(jy, cy), invDx);
            fe nxP = fe_sub(fe_sqr(lamP), cxPlusJx);
            fe nyP = fe_sub(fe_mul(lamP, fe_sub(cx, nxP)), cy);
            uint shaP[8];
            sha256_33((nyP.v[0] & 1u) ? 3u : 2u, nxP, shaP);
            ripemd160_check_bloom_p2sh(shaP, bloom, tid, 32u + s + 1u, dispIdx, outHit, checkP2sh);
            sha256_65(nxP, nyP, shaP);
            ripemd160_check_bloom(shaP, bloom, tid, (32u + s + 1u) | 0x100u, dispIdx, outHit);

            fe lamM = fe_mul(fe_add(jy, cy), invDx);
            fe nxM = fe_sub(fe_sqr(lamM), cxPlusJx);
            fe negNyM = fe_add(fe_mul(lamM, fe_sub(cx, nxM)), cy);
            fe nyM = fe_sub(zp, negNyM);
            uint shaM[8];
            sha256_33((nyM.v[0] & 1u) ? 3u : 2u, nxM, shaM);
            ripemd160_check_bloom_p2sh(shaM, bloom, tid, 31u - s, dispIdx, outHit, checkP2sh);
            sha256_65(nxM, nyM, shaM);
            ripemd160_check_bloom(shaM, bloom, tid, (31u - s) | 0x100u, dispIdx, outHit);
        }
    }
}

// ==================== NATIVE 64-BIT OPENCL 2015 WEAK ENTROPY / PRNG / BRAINWALLET HUNTER ====================
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void sirius_weak2015_64(
    __global const uint* wTabX,
    __global const uint* wTabY,
    __global const uint* bloom,
    __global volatile uint* outHit,
    const uint numThreads,
    const ulong baseVal,
    const uint seedMode,
    const uint dispIdx,
    const uint checkP2sh
) {
    uint tid = get_global_id(0);
    uint lid = get_local_id(0);
    int isActive = (tid < numThreads);

    __local fe wgProd[64];
    __local fe wgOrig[64];
    __local fe wgChunk[8];

    fe jX = fe_one(), jY = fe_one(), jZ = fe_one();
    int isInf = 1;

    if (isActive) {
        ulong val = baseVal + (ulong)tid;
        uint priv[8]; // priv[0]=LSW .. priv[7]=MSW (secp256k1 scalar)
        if (seedMode == 0u || seedMode == 4u) {
            // Decimal ASCII string of val -> SHA256(str(val))
            uchar digs[20];
            int nLen = 0;
            if (val == 0UL) {
                digs[0] = (uchar)'0';
                nLen = 1;
            } else if (val <= 0xFFFFFFFFUL) {
                uint tmp32 = (uint)val;
                while (tmp32 > 0u) {
                    uint q = tmp32 / 10u;
                    digs[nLen++] = (uchar)('0' + (tmp32 - q * 10u));
                    tmp32 = q;
                }
            } else {
                ulong tmp = val;
                while (tmp > 0UL && nLen < 20) {
                    ulong q = tmp / 10UL;
                    digs[nLen++] = (uchar)('0' + (uint)(tmp - q * 10UL));
                    tmp = q;
                }
            }
            uint wb[16];
            for (int i = 0; i < 16; i++) wb[i] = 0u;
            for (int i = 0; i < nLen; i++) {
                uchar ch = digs[nLen - 1 - i];
                wb[i >> 2] |= ((uint)ch) << (24u - ((uint)(i & 3) << 3u));
            }
            wb[nLen >> 2] |= 0x80u << (24u - ((uint)(nLen & 3) << 3u));
            wb[15] = (uint)nLen * 8u;
            uint h[8];
            sha256_block1(wb, h);
            for (int i = 0; i < 8; i++) priv[7 - i] = h[i];
        } else if (seedMode == 1u) {
            // SHA256(pack("<I", val))
            uint v32 = (uint)val;
            uint wb[16];
            for (int i = 0; i < 16; i++) wb[i] = 0u;
            wb[0] = bswap32(v32);
            wb[1] = 0x80000000u;
            wb[15] = 32u;
            uint h[8];
            sha256_block1(wb, h);
            for (int i = 0; i < 8; i++) priv[7 - i] = h[i];
        } else if (seedMode == 2u) {
            // SHA256(pack(">I", val))
            uint v32 = (uint)val;
            uint wb[16];
            for (int i = 0; i < 16; i++) wb[i] = 0u;
            wb[0] = v32;
            wb[1] = 0x80000000u;
            wb[15] = 32u;
            uint h[8];
            sha256_block1(wb, h);
            for (int i = 0; i < 8; i++) priv[7 - i] = h[i];
        } else {
            // seedMode == 3: Classic C glibc LCG srand(val) -> 32 bytes (big-endian)
            uint st = (uint)val;
            for (int w = 7; w >= 0; w--) {
                uint accW = 0u;
                for (int b = 0; b < 4; b++) {
                    st = (st * 1103515245u + 12345u) & 0x7FFFFFFFu;
                    accW = (accW << 8u) | ((st >> 16u) & 0xFFu);
                }
                priv[w] = accW;
            }
        }

        // 8-bit windowed scalar multiplication k * G in Jacobian coordinates (32 windows, 512 KB L2-resident table, 0 inversions!)
        for (int by = 0; by < 32; by++) {
            uint d = (priv[by >> 2] >> ((uint)(by & 3) << 3u)) & 0xFFu;
            if (d == 0u) continue;
            uint off = ((uint)by * 256u + d) * 8u;
            fe ax, ay;
            for (int i = 0; i < 8; i++) {
                ax.v[i] = wTabX[off + (uint)i];
                ay.v[i] = wTabY[off + (uint)i];
            }
            if (isInf) {
                jX = ax; jY = ay; jZ = fe_one(); isInf = 0;
            } else {
                fe z2 = fe_sqr(jZ);
                fe z3 = fe_mul(z2, jZ);
                fe u2 = fe_mul(ax, z2);
                fe s2 = fe_mul(ay, z3);
                fe H = fe_sub(u2, jX);
                fe r = fe_sub(s2, jY);
                fe H2 = fe_sqr(H);
                fe H3 = fe_mul(H2, H);
                fe V = fe_mul(jX, H2);
                fe nX = fe_sub(fe_sub(fe_sqr(r), H3), fe_add(V, V));
                fe nY = fe_sub(fe_mul(r, fe_sub(V, nX)), fe_mul(jY, H3));
                fe nZ = fe_mul(jZ, H);
                jX = nX; jY = nY; jZ = nZ;
            }
        }
    }

    // 64-Thread Wave64 Batch Inversion of jZ (1 fe_inv per 64 weak keys!)
    fe zIn = (isActive && !isInf && (jZ.v[0]|jZ.v[1]|jZ.v[2]|jZ.v[3]|jZ.v[4]|jZ.v[5]|jZ.v[6]|jZ.v[7]) != 0u) ? jZ : fe_one();
    wgOrig[lid] = zIn;
    wgProd[lid] = zIn;
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe acc = wgProd[lid];
        for (uint k = 1u; k < 8u; k++) {
            acc = fe_mul(acc, wgOrig[lid + k]);
            wgProd[lid + k] = acc;
        }
        wgChunk[lid >> 3u] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0u) {
        fe cp[8];
        cp[0] = wgChunk[0];
        for (uint c = 1u; c < 8u; c++) cp[c] = fe_mul(cp[c - 1u], wgChunk[c]);
        fe inv = fe_inv(cp[7]);
        for (int c = 7; c >= 1; c--) {
            fe origC = wgChunk[c];
            wgChunk[c] = fe_mul(inv, cp[c - 1]);
            inv = fe_mul(inv, origC);
        }
        wgChunk[0] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe inv = wgChunk[lid >> 3u];
        for (int k = 7; k >= 1; k--) {
            fe origK = wgOrig[lid + (uint)k];
            wgProd[lid + (uint)k] = fe_mul(inv, wgProd[lid + (uint)k - 1u]);
            inv = fe_mul(inv, origK);
        }
        wgProd[lid] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (!isActive || isInf) return;

    fe invZ = wgProd[lid];
    fe invZ2 = fe_sqr(invZ);
    fe invZ3 = fe_mul(invZ2, invZ);
    fe px = fe_mul(jX, invZ2);
    fe py = fe_mul(jY, invZ3);

    uint sha[8];
    sha256_33((py.v[0] & 1u) ? 3u : 2u, px, sha);
    ripemd160_check_bloom_p2sh(sha, bloom, tid, seedMode, dispIdx, outHit, checkP2sh);
    sha256_65(px, py, sha);
    ripemd160_check_bloom(sha, bloom, tid, seedMode | 0x100u, dispIdx, outHit);
}

// ==================== NATIVE 64-BIT OPENCL GPU DICTIONARY + MUTATION BRAINWALLET HUNTER ====================
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void sirius_braindict_64(
    __global const uint* wTabX,
    __global const uint* wTabY,
    __global const uint* bloom,
    __global volatile uint* outHit,
    __global const uchar* dictWords,
    const uint numThreads,
    const ulong baseCand,
    const ulong totalCands,
    const uint mutCount,
    const uint doubleSha,
    const uint dispIdx,
    const uint checkP2sh
) {
    uint tid = get_global_id(0);
    uint lid = get_local_id(0);
    ulong candIdx = baseCand + (ulong)tid;
    int isActive = (tid < numThreads) && (candIdx < totalCands);

    __local fe wgProd[64];
    __local fe wgOrig[64];
    __local fe wgChunk[8];

    fe jX = fe_one(), jY = fe_one(), jZ = fe_one();
    int isInf = 1;

    if (isActive) {
        uint wordIdx = (uint)(candIdx / (ulong)mutCount);
        uint mutIdx  = (uint)(candIdx % (ulong)mutCount);
        uint wOff = wordIdx * 64u;
        uint wLen = (uint)dictWords[wOff];
        if (wLen > 48u) wLen = 48u;

        uchar buf[56];
        for (uint i = 0u; i < wLen; i++) {
            uchar ch = dictWords[wOff + 1u + i];
            if (mutIdx == 1u) {
                if (ch >= (uchar)'a' && ch <= (uchar)'z') ch = (uchar)(ch - 32u);
            } else if (mutIdx == 2u && i == 0u) {
                if (ch >= (uchar)'a' && ch <= (uchar)'z') ch = (uchar)(ch - 32u);
            }
            buf[i] = ch;
        }
        uint nLen = wLen;
        if (mutIdx == 3u) { buf[nLen++] = (uchar)'!'; }
        else if (mutIdx == 4u) { buf[nLen++] = (uchar)'1'; }
        else if (mutIdx == 5u) { buf[nLen++] = (uchar)'1'; buf[nLen++] = (uchar)'2'; buf[nLen++] = (uchar)'3'; }
        else if (mutIdx == 6u) { buf[nLen++] = (uchar)'1'; buf[nLen++] = (uchar)'2'; buf[nLen++] = (uchar)'3'; buf[nLen++] = (uchar)'4'; }
        else if (mutIdx == 7u) { buf[nLen++] = (uchar)'1'; buf[nLen++] = (uchar)'2'; buf[nLen++] = (uchar)'3'; buf[nLen++] = (uchar)'4'; buf[nLen++] = (uchar)'5'; }
        else if (mutIdx == 8u) { buf[nLen++] = (uchar)'1'; buf[nLen++] = (uchar)'2'; buf[nLen++] = (uchar)'3'; buf[nLen++] = (uchar)'4'; buf[nLen++] = (uchar)'5'; buf[nLen++] = (uchar)'6'; }
        else if (mutIdx == 9u) { buf[nLen++] = (uchar)'?'; }
        else if (mutIdx == 10u) { buf[nLen++] = (uchar)'.'; }
        else if (mutIdx >= 11u && mutIdx <= 87u) {
            uint yr = 1950u + (mutIdx - 11u);
            uint d0 = yr / 1000u; yr -= d0 * 1000u;
            uint d1 = yr / 100u;  yr -= d1 * 100u;
            uint d2 = yr / 10u;   uint d3 = yr - d2 * 10u;
            buf[nLen++] = (uchar)('0' + d0);
            buf[nLen++] = (uchar)('0' + d1);
            buf[nLen++] = (uchar)('0' + d2);
            buf[nLen++] = (uchar)('0' + d3);
        } else if (mutIdx >= 88u) {
            uint num = mutIdx - 88u;
            if (num >= 100u) {
                uint d0 = num / 100u; num -= d0 * 100u;
                uint d1 = num / 10u;  uint d2 = num - d1 * 10u;
                buf[nLen++] = (uchar)('0' + d0);
                buf[nLen++] = (uchar)('0' + d1);
                buf[nLen++] = (uchar)('0' + d2);
            } else if (num >= 10u) {
                uint d0 = num / 10u; uint d1 = num - d0 * 10u;
                buf[nLen++] = (uchar)('0' + d0);
                buf[nLen++] = (uchar)('0' + d1);
            } else {
                buf[nLen++] = (uchar)('0' + num);
            }
        }

        uint wb[16];
        for (int i = 0; i < 16; i++) wb[i] = 0u;
        for (uint i = 0u; i < nLen; i++) {
            wb[i >> 2u] |= ((uint)buf[i]) << (24u - ((i & 3u) << 3u));
        }
        wb[nLen >> 2u] |= 0x80u << (24u - ((nLen & 3u) << 3u));
        wb[15] = nLen * 8u;
        uint h[8];
        sha256_block1(wb, h);
        if (doubleSha != 0u) {
            uint wb2[16];
            for (int i = 0; i < 8; i++) wb2[i] = h[i];
            wb2[8] = 0x80000000u;
            for (int i = 9; i < 15; i++) wb2[i] = 0u;
            wb2[15] = 256u;
            sha256_block1(wb2, h);
        }
        uint priv[8];
        for (int i = 0; i < 8; i++) priv[7 - i] = h[i];

        // 8-bit windowed scalar multiplication k * G (32 windows, 512 KB L2-resident table)
        for (int by = 0; by < 32; by++) {
            uint d = (priv[by >> 2] >> ((uint)(by & 3) << 3u)) & 0xFFu;
            if (d == 0u) continue;
            uint off = ((uint)by * 256u + d) * 8u;
            fe ax, ay;
            for (int i = 0; i < 8; i++) {
                ax.v[i] = wTabX[off + (uint)i];
                ay.v[i] = wTabY[off + (uint)i];
            }
            if (isInf) {
                jX = ax; jY = ay; jZ = fe_one(); isInf = 0;
            } else {
                fe z2 = fe_sqr(jZ);
                fe z3 = fe_mul(z2, jZ);
                fe u2 = fe_mul(ax, z2);
                fe s2 = fe_mul(ay, z3);
                fe H = fe_sub(u2, jX);
                fe r = fe_sub(s2, jY);
                fe H2 = fe_sqr(H);
                fe H3 = fe_mul(H2, H);
                fe V = fe_mul(jX, H2);
                fe nX = fe_sub(fe_sub(fe_sqr(r), H3), fe_add(V, V));
                fe nY = fe_sub(fe_mul(r, fe_sub(V, nX)), fe_mul(jY, H3));
                fe nZ = fe_mul(jZ, H);
                jX = nX; jY = nY; jZ = nZ;
            }
        }
    }

    fe zIn = (isActive && !isInf && (jZ.v[0]|jZ.v[1]|jZ.v[2]|jZ.v[3]|jZ.v[4]|jZ.v[5]|jZ.v[6]|jZ.v[7]) != 0u) ? jZ : fe_one();
    wgOrig[lid] = zIn;
    wgProd[lid] = zIn;
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe acc = wgProd[lid];
        for (uint k = 1u; k < 8u; k++) {
            acc = fe_mul(acc, wgOrig[lid + k]);
            wgProd[lid + k] = acc;
        }
        wgChunk[lid >> 3u] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0u) {
        fe cp[8];
        cp[0] = wgChunk[0];
        for (uint c = 1u; c < 8u; c++) cp[c] = fe_mul(cp[c - 1u], wgChunk[c]);
        fe inv = fe_inv(cp[7]);
        for (int c = 7; c >= 1; c--) {
            fe origC = wgChunk[c];
            wgChunk[c] = fe_mul(inv, cp[c - 1]);
            inv = fe_mul(inv, origC);
        }
        wgChunk[0] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe inv = wgChunk[lid >> 3u];
        for (int k = 7; k >= 1; k--) {
            fe origK = wgOrig[lid + (uint)k];
            wgProd[lid + (uint)k] = fe_mul(inv, wgProd[lid + (uint)k - 1u]);
            inv = fe_mul(inv, origK);
        }
        wgProd[lid] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (!isActive || isInf) return;

    fe invZ = wgProd[lid];
    fe invZ2 = fe_sqr(invZ);
    fe invZ3 = fe_mul(invZ2, invZ);
    fe px = fe_mul(jX, invZ2);
    fe py = fe_mul(jY, invZ3);

    uint sha[8];
    sha256_33((py.v[0] & 1u) ? 3u : 2u, px, sha);
    ripemd160_check_bloom_p2sh(sha, bloom, tid, doubleSha, dispIdx, outHit, checkP2sh);
    sha256_65(px, py, sha);
    ripemd160_check_bloom(sha, bloom, tid, doubleSha | 0x100u, dispIdx, outHit);
}

// ==================== NATIVE 64-BIT OPENCL BSGS (X-ONLY + 2MB 4-BIT REGISTER-BLOCKED BLOOM) ====================
inline void bsgs_check_x(const fe px, uint tid, uint stepVal, uint dispIdx, uint bloomMask, __global const uint* bloom, __global volatile uint* outHit) {
    uint lo32 = px.v[0];
    uint hi32 = px.v[1];
    uint isZero = (px.v[0]|px.v[1]|px.v[2]|px.v[3]|px.v[4]|px.v[5]|px.v[6]|px.v[7]) == 0u;
    int hit = 0;
    if (isZero) {
        hit = 1;
    } else {
        uint g1 = lo32 ^ (hi32 * 0x9E3779B1u);
        uint g2 = hi32 ^ (lo32 * 0x85EBCA6Bu);
        uint bmask = (1u << (g1 >> 27u)) | (1u << (g2 >> 27u)) | (1u << ((g2 >> 22u) & 31u)) | (1u << ((g1 >> 22u) & 31u));
        if ((bloom[g1 & bloomMask] & bmask) == bmask) hit = 1;
    }
    if (hit) {
        uint slot = atomic_inc(&outHit[0]);
        if (slot < 256u) {
            uint ob = 1u + slot * 3u;
            outHit[ob] = tid;
            outHit[ob + 1u] = stepVal;
            outHit[ob + 2u] = dispIdx;
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void sirius_bsgs_64(
    __global uint* ptX,
    __global uint* ptY,
    __global const uint* jumpX,
    __global const uint* jumpY,
    __global const uint* bloom,
    __global volatile uint* outHit,
    const uint numThreads,
    const uint dispIdx,
    const uint bloomMask
) {
    uint tid = get_global_id(0);
    uint lid = get_local_id(0);
    int isActive = (tid < numThreads);

    __local fe wgJumpX[33];
    __local fe wgJumpY[33];
    __local fe wgProd[64];
    __local fe wgOrig[64];
    __local fe wgChunk[8];

    if (lid < 33u) {
        uint jb = lid * 8u;
        for (int i = 0; i < 8; i++) {
            wgJumpX[lid].v[i] = jumpX[jb + (uint)i];
            wgJumpY[lid].v[i] = jumpY[jb + (uint)i];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    fe cx, cy, dxH;
    fe cArr[8];
    fe totalProd = fe_one();
    int dxHZero = 0;

    if (isActive) {
        for (int i = 0; i < 8; i++) {
            uint idxSoA = (uint)i * numThreads + tid;
            cx.v[i] = ptX[idxSoA];
            cy.v[i] = ptY[idxSoA];
        }
        bsgs_check_x(cx, tid, 32u, dispIdx, bloomMask, bloom, outHit);

        fe runProd = fe_one();
        for (uint b = 0u; b < 8u; b++) {
            uint s0 = b * 4u;
            for (uint k = 0u; k < 4u; k++) {
                fe dx = fe_sub(wgJumpX[s0 + k], cx);
                if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
                runProd = (b == 0u && k == 0u) ? dx : fe_mul(runProd, dx);
            }
            cArr[b] = runProd;
        }
        dxH = fe_sub(wgJumpX[32], cx);
        dxHZero = (dxH.v[0]|dxH.v[1]|dxH.v[2]|dxH.v[3]|dxH.v[4]|dxH.v[5]|dxH.v[6]|dxH.v[7]) == 0u;
        if (dxHZero) dxH.v[0] = 1u;
        totalProd = fe_mul(cArr[7], dxH);
    }

    wgOrig[lid] = totalProd;
    wgProd[lid] = totalProd;
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe acc = wgProd[lid];
        for (uint k = 1u; k < 8u; k++) {
            acc = fe_mul(acc, wgOrig[lid + k]);
            wgProd[lid + k] = acc;
        }
        wgChunk[lid >> 3u] = acc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0u) {
        fe cp[8];
        cp[0] = wgChunk[0];
        for (uint c = 1u; c < 8u; c++) cp[c] = fe_mul(cp[c - 1u], wgChunk[c]);
        fe inv = fe_inv(cp[7]);
        for (int c = 7; c >= 1; c--) {
            fe origC = wgChunk[c];
            wgChunk[c] = fe_mul(inv, cp[c - 1]);
            inv = fe_mul(inv, origC);
        }
        wgChunk[0] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if ((lid & 7u) == 0u) {
        fe inv = wgChunk[lid >> 3u];
        for (int k = 7; k >= 1; k--) {
            fe origK = wgOrig[lid + (uint)k];
            wgProd[lid + (uint)k] = fe_mul(inv, wgProd[lid + (uint)k - 1u]);
            inv = fe_mul(inv, origK);
        }
        wgProd[lid] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (!isActive) return;

    fe invAll = wgProd[lid];
    fe jxH = wgJumpX[32];
    fe jyH = wgJumpY[32];
    fe nextX, nextY;
    if (dxHZero) {
        nextX = cx; nextY = cy;
    } else {
        fe invDxH = fe_mul(invAll, cArr[7]);
        invAll = fe_mul(invAll, dxH);
        fe lamH = fe_mul(fe_sub(jyH, cy), invDxH);
        nextX = fe_sub(fe_sub(fe_sqr(lamH), cx), jxH);
        nextY = fe_sub(fe_mul(lamH, fe_sub(cx, nextX)), cy);
    }

    for (int i = 0; i < 8; i++) {
        uint idxSoA = (uint)i * numThreads + tid;
        ptX[idxSoA] = nextX.v[i];
        ptY[idxSoA] = nextY.v[i];
    }

    // X-only P ± i*(S*G): skips y-coordinate calculation completely!
    for (int bIdx = 7; bIdx >= 0; bIdx--) {
        uint b = (uint)bIdx;
        uint s0 = b * 4u;
        fe dArr[4], mArr[4];
        int zArr[4];
        for (uint k = 0u; k < 4u; k++) {
            fe dk = fe_sub(wgJumpX[s0 + k], cx);
            int zk = (dk.v[0]|dk.v[1]|dk.v[2]|dk.v[3]|dk.v[4]|dk.v[5]|dk.v[6]|dk.v[7]) == 0u;
            zArr[k] = zk;
            if (zk) dk.v[0] = 1u;
            dArr[k] = dk;
            mArr[k] = (k == 0u) ? dk : fe_mul(mArr[k - 1u], dk);
        }
        fe blockInv;
        if (b == 0u) {
            blockInv = invAll;
        } else {
            blockInv = fe_mul(invAll, cArr[b - 1u]);
            invAll = fe_mul(invAll, mArr[3]);
        }
        for (int kIdx = 3; kIdx >= 0; kIdx--) {
            uint k = (uint)kIdx;
            uint s = s0 + k;
            fe invDx;
            if (k == 0u) {
                invDx = blockInv;
            } else {
                invDx = fe_mul(blockInv, mArr[k - 1u]);
                blockInv = fe_mul(blockInv, dArr[k]);
            }
            if (zArr[k]) {
                fe zf; for (int z = 0; z < 8; z++) zf.v[z] = 0u;
                bsgs_check_x(zf, tid, 32u + s + 1u, dispIdx, bloomMask, bloom, outHit);
                bsgs_check_x(zf, tid, 31u - s, dispIdx, bloomMask, bloom, outHit);
                continue;
            }
            fe jx = wgJumpX[s];
            fe jy = wgJumpY[s];
            fe cxPlusJx = fe_add(cx, jx);

            fe lamP = fe_mul(fe_sub(jy, cy), invDx);
            fe nxP = fe_sub(fe_sqr(lamP), cxPlusJx);
            bsgs_check_x(nxP, tid, 32u + s + 1u, dispIdx, bloomMask, bloom, outHit);

            fe lamM = fe_mul(fe_add(jy, cy), invDx);
            fe nxM = fe_sub(fe_sqr(lamM), cxPlusJx);
            bsgs_check_x(nxM, tid, 31u - s, dispIdx, bloomMask, bloom, outHit);
        }
    }
}

// ==================== NATIVE 64-BIT OPENCL KANGAROO (0-BARRIER, SOTA 3-HERD) + D6 GLV MULTI-TARGET RHO ====================
inline fe kang_get_beta(void) {
    fe b;
    b.v[0] = 0x719501EEu; b.v[1] = 0xC1396C28u; b.v[2] = 0x12F58995u; b.v[3] = 0x9CF04975u;
    b.v[4] = 0xAC3434E9u; b.v[5] = 0x6E64479Eu; b.v[6] = 0x657C0710u; b.v[7] = 0x7AE96A2Bu;
    return b;
}

inline fe kang_get_beta2(void) {
    fe b;
    b.v[0] = 0x8E6AFA40u; b.v[1] = 0x3EC693D6u; b.v[2] = 0xED0A766Au; b.v[3] = 0x630FB68Au;
    b.v[4] = 0x53CBCB16u; b.v[5] = 0x919BB861u; b.v[6] = 0x9A83F8EFu; b.v[7] = 0x851695D4u;
    return b;
}

inline int kang_fe_lt(const fe a, const fe b) {
    if (a.v[7] != b.v[7]) return a.v[7] < b.v[7];
    if (a.v[6] != b.v[6]) return a.v[6] < b.v[6];
    if (a.v[5] != b.v[5]) return a.v[5] < b.v[5];
    if (a.v[4] != b.v[4]) return a.v[4] < b.v[4];
    if (a.v[3] != b.v[3]) return a.v[3] < b.v[3];
    if (a.v[2] != b.v[2]) return a.v[2] < b.v[2];
    if (a.v[1] != b.v[1]) return a.v[1] < b.v[1];
    return a.v[0] < b.v[0];
}

inline fe kang_canon_x(const fe x) {
    fe best = x;
    fe x1 = fe_mul(x, kang_get_beta());
    if (kang_fe_lt(x1, best)) best = x1;
    fe x2 = fe_mul(x, kang_get_beta2());
    if (kang_fe_lt(x2, best)) best = x2;
    return best;
}

inline fe kang_load_fe(__global const uint* arr, uint kid, uint totalKangs) {
    fe r;
    #pragma unroll
    for (int i = 0; i < 8; i++) r.v[i] = arr[(uint)i * totalKangs + kid];
    return r;
}

inline void kang_store_xy(__global uint* kx, __global uint* ky, uint kid, uint totalKangs, const fe nx, const fe ny) {
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * totalKangs + kid;
        kx[idx] = nx.v[i];
        ky[idx] = ny.v[i];
    }
}

inline uint kang_jump_idx_pt(const fe px, uint useKronecker, uint useD6Glv) {
    if (useD6Glv) {
        fe cx = kang_canon_x(px);
        return cx.v[0] & 63u;
    }
    if (useKronecker) {
        ulong p = (ulong)px.v[0] * 0x6A09E667F3BCC908UL + ((ulong)px.v[1] * 0xF3BCC908UL << 32);
        return (uint)((p >> 58) & 63UL);
    }
    return px.v[0] & 63u;
}

inline fe kang_dx_of(__global const uint* kangX, __global const uint* kangHerd, __local const fe* wgJumpX, uint kid, uint totalKangs, uint useSotaNeg, uint useKronecker, uint useD6Glv) {
    fe px = kang_load_fe(kangX, kid, totalKangs);
    uint ji = kang_jump_idx_pt(px, useKronecker, useD6Glv);
    if (useSotaNeg != 0u && (kangHerd[kid] & 0x80000000u) != 0u) {
        ji = (ji + 1u) & 63u;
    }
    fe dx = fe_sub(wgJumpX[ji], px);
    if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
    return dx;
}

inline void kang_step_one(
    __global uint* kangX, __global uint* kangY, __global uint* kangDist, __global uint* kangHerd,
    __local const fe* wgJumpX, __local const fe* wgJumpY, __global const uint* kJumpDist,
    __global volatile uint* dpOut,
    uint kid, uint totalKangs, const fe invDx, const fe zp,
    uint dpMaskLo, uint dpMaskHi, uint useSotaNeg, uint useKronecker, uint useD6Glv
) {
    fe px = kang_load_fe(kangX, kid, totalKangs);
    fe py = kang_load_fe(kangY, kid, totalKangs);
    uint meta = kangHerd[kid];
    uint esc = (useSotaNeg != 0u) ? (meta >> 31u) : 0u;
    uint ji = kang_jump_idx_pt(px, useKronecker, useD6Glv);
    if (esc != 0u) {
        ji = (ji + 1u) & 63u;
    }
    fe jx = wgJumpX[ji];
    int isNeg = (useSotaNeg != 0u) && ((py.v[0] & 1u) != 0u);
    fe jy = isNeg ? fe_sub(zp, wgJumpY[ji]) : wgJumpY[ji];
    fe lam = fe_mul(fe_sub(jy, py), invDx);
    fe nx = fe_sub(fe_sub(fe_sqr(lam), px), jx);
    fe ny = fe_sub(fe_mul(lam, fe_sub(px, nx)), py);

    kang_store_xy(kangX, kangY, kid, totalKangs, nx, ny);

    uint jb = ji * 8u;
    if (isNeg) {
        long bw = 0L;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint idx = (uint)i * totalKangs + kid;
            long d = (long)kangDist[idx] - (long)kJumpDist[jb + (uint)i] - bw;
            kangDist[idx] = (uint)d;
            bw = (d < 0L) ? 1L : 0L;
        }
    } else {
        ulong cy = 0UL;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint idx = (uint)i * totalKangs + kid;
            ulong s = (ulong)kangDist[idx] + (ulong)kJumpDist[jb + (uint)i] + cy;
            kangDist[idx] = (uint)s;
            cy = s >> 32;
        }
    }

    fe dpX = useD6Glv ? kang_canon_x(nx) : nx;
    uint dpLo = (dpX.v[0] >> 6u) | (dpX.v[1] << 26u);
    uint dpHi = (dpX.v[1] >> 6u) | (dpX.v[2] << 26u);
    int isDp = ((dpLo & dpMaskLo) == 0u && (dpHi & dpMaskHi) == 0u);
    if (isDp) {
        uint slot = atomic_inc(&dpOut[0]);
        if (slot < 32768u) {
            uint ob = 1u + slot * 17u;
            dpOut[ob] = (useSotaNeg != 0u) ? (meta & 1u) : meta;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                dpOut[ob + 1u + (uint)i] = nx.v[i];
                dpOut[ob + 9u + (uint)i] = kangDist[(uint)i * totalKangs + kid];
            }
        }
    }

    // v245 SOTA 2-Cycle + 4/6-Cycle Escape (0 extra VRAM, 0 spill, exact dist invariant):
    // Packs last 2 signed jumps (prev1: bits 6..12, prev2: bits 13..19, hist: bits 20..21) + esc (bit 31) in kangHerd[kid].
    if (useSotaNeg != 0u) {
        uint nextJi = kang_jump_idx_pt(nx, useKronecker, useD6Glv);
        uint nextNeg = (ny.v[0] & 1u);
        uint curSym = ((isNeg ? 1u : 0u) << 6u) | ji;
        uint nxtSym = (nextNeg << 6u) | nextJi;
        uint escNxtSym = (nextNeg << 6u) | ((nextJi + 1u) & 63u);
        uint p1 = (meta >> 6u) & 0x7Fu;
        uint p2 = (meta >> 13u) & 0x7Fu;
        uint hist = (meta >> 20u) & 3u;
        int is2Cycle = (nxtSym == (curSym ^ 0x40u));
        int is4Cycle = (hist >= 2u) && (curSym == (p2 ^ 0x40u)) && (escNxtSym != (p1 ^ 0x40u)) && (escNxtSym != (curSym ^ 0x40u));
        uint escFlag = (is2Cycle || is4Cycle) ? 1u : 0u;
        uint newHist = (hist >= 1u) ? 2u : 1u;
        kangHerd[kid] = (escFlag << 31u) | (newHist << 20u) | (p1 << 13u) | (curSym << 6u) | (meta & 1u);
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void sirius_kang_64(
    __global uint* kangX,
    __global uint* kangY,
    __global uint* kangDist,
    __global uint* kangHerd,
    __global const uint* kJumpX,
    __global const uint* kJumpY,
    __global const uint* kJumpDist,
    __global volatile uint* dpOut,
    const uint numThreads,
    const uint stepsPerDispatch,
    const uint dpMaskLo,
    const uint dpMaskHi,
    const uint useSotaNeg,
    const uint useKronecker,
    const uint useD6Glv
) {
    uint tid = get_global_id(0);
    uint lid = get_local_id(0);
    uint totalKangs = numThreads * 16u;

    __local fe wgJumpX[64];
    __local fe wgJumpY[64];
    uint jbInit = lid * 8u;
    for (int i = 0; i < 8; i++) {
        wgJumpX[lid].v[i] = kJumpX[jbInit + (uint)i];
        wgJumpY[lid].v[i] = kJumpY[jbInit + (uint)i];
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (tid >= numThreads) return;

    fe zp;
    zp.v[0] = 0xFFFFFC2Fu; zp.v[1] = 0xFFFFFFFEu; zp.v[2] = 0xFFFFFFFFu; zp.v[3] = 0xFFFFFFFFu;
    zp.v[4] = 0xFFFFFFFFu; zp.v[5] = 0xFFFFFFFFu; zp.v[6] = 0xFFFFFFFFu; zp.v[7] = 0xFFFFFFFFu;

    for (uint step = 0u; step < stepsPerDispatch; step++) {
        fe acc = fe_one(), cp0 = fe_one(), cp1 = fe_one(), cp2 = fe_one();
        for (uint k = 0u; k < 12u; k++) {
            fe dx = kang_dx_of(kangX, kangHerd, wgJumpX, k * numThreads + tid, totalKangs, useSotaNeg, useKronecker, useD6Glv);
            acc = fe_mul(acc, dx);
            if (k == 3u)  cp0 = acc;
            if (k == 7u)  cp1 = acc;
            if (k == 11u) cp2 = acc;
        }
        fe d12 = kang_dx_of(kangX, kangHerd, wgJumpX, 12u * numThreads + tid, totalKangs, useSotaNeg, useKronecker, useD6Glv); fe p0 = fe_mul(cp2, d12);
        fe d13 = kang_dx_of(kangX, kangHerd, wgJumpX, 13u * numThreads + tid, totalKangs, useSotaNeg, useKronecker, useD6Glv); fe p1 = fe_mul(p0, d13);
        fe d14 = kang_dx_of(kangX, kangHerd, wgJumpX, 14u * numThreads + tid, totalKangs, useSotaNeg, useKronecker, useD6Glv); fe p2 = fe_mul(p1, d14);
        fe d15 = kang_dx_of(kangX, kangHerd, wgJumpX, 15u * numThreads + tid, totalKangs, useSotaNeg, useKronecker, useD6Glv); acc = fe_mul(p2, d15);

        fe inv = fe_inv(acc);

        kang_step_one(kangX, kangY, kangDist, kangHerd, wgJumpX, wgJumpY, kJumpDist, dpOut, 15u * numThreads + tid, totalKangs, fe_mul(inv, p2), zp, dpMaskLo, dpMaskHi, useSotaNeg, useKronecker, useD6Glv); inv = fe_mul(inv, d15);
        kang_step_one(kangX, kangY, kangDist, kangHerd, wgJumpX, wgJumpY, kJumpDist, dpOut, 14u * numThreads + tid, totalKangs, fe_mul(inv, p1), zp, dpMaskLo, dpMaskHi, useSotaNeg, useKronecker, useD6Glv); inv = fe_mul(inv, d14);
        kang_step_one(kangX, kangY, kangDist, kangHerd, wgJumpX, wgJumpY, kJumpDist, dpOut, 13u * numThreads + tid, totalKangs, fe_mul(inv, p0), zp, dpMaskLo, dpMaskHi, useSotaNeg, useKronecker, useD6Glv); inv = fe_mul(inv, d13);
        kang_step_one(kangX, kangY, kangDist, kangHerd, wgJumpX, wgJumpY, kJumpDist, dpOut, 12u * numThreads + tid, totalKangs, fe_mul(inv, cp2), zp, dpMaskLo, dpMaskHi, useSotaNeg, useKronecker, useD6Glv); inv = fe_mul(inv, d12);

        for (int grp = 2; grp >= 0; grp--) {
            uint base = (uint)grp * 4u;
            fe prevCp = (grp == 2) ? cp1 : ((grp == 1) ? cp0 : fe_one());
            fe dx0 = kang_dx_of(kangX, kangHerd, wgJumpX, base * numThreads + tid, totalKangs, useSotaNeg, useKronecker, useD6Glv);
            fe dx1 = kang_dx_of(kangX, kangHerd, wgJumpX, (base + 1u) * numThreads + tid, totalKangs, useSotaNeg, useKronecker, useD6Glv);
            fe dx2 = kang_dx_of(kangX, kangHerd, wgJumpX, (base + 2u) * numThreads + tid, totalKangs, useSotaNeg, useKronecker, useD6Glv);
            fe dx3 = kang_dx_of(kangX, kangHerd, wgJumpX, (base + 3u) * numThreads + tid, totalKangs, useSotaNeg, useKronecker, useD6Glv);
            fe q0 = fe_mul(prevCp, dx0);
            fe q1 = fe_mul(q0, dx1);
            fe q2 = fe_mul(q1, dx2);
            kang_step_one(kangX, kangY, kangDist, kangHerd, wgJumpX, wgJumpY, kJumpDist, dpOut, (base + 3u) * numThreads + tid, totalKangs, fe_mul(inv, q2), zp, dpMaskLo, dpMaskHi, useSotaNeg, useKronecker, useD6Glv); inv = fe_mul(inv, dx3);
            kang_step_one(kangX, kangY, kangDist, kangHerd, wgJumpX, wgJumpY, kJumpDist, dpOut, (base + 2u) * numThreads + tid, totalKangs, fe_mul(inv, q1), zp, dpMaskLo, dpMaskHi, useSotaNeg, useKronecker, useD6Glv); inv = fe_mul(inv, dx2);
            kang_step_one(kangX, kangY, kangDist, kangHerd, wgJumpX, wgJumpY, kJumpDist, dpOut, (base + 1u) * numThreads + tid, totalKangs, fe_mul(inv, q0), zp, dpMaskLo, dpMaskHi, useSotaNeg, useKronecker, useD6Glv); inv = fe_mul(inv, dx1);
            kang_step_one(kangX, kangY, kangDist, kangHerd, wgJumpX, wgJumpY, kJumpDist, dpOut, base * numThreads + tid, totalKangs, fe_mul(inv, prevCp), zp, dpMaskLo, dpMaskHi, useSotaNeg, useKronecker, useD6Glv); inv = fe_mul(inv, dx0);
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void sirius_shift_anchors_64(
    __global uint* ptX,
    __global uint* ptY,
    __global const uint* deltaXY,
    const uint numThreads
) {
    uint tid = get_global_id(0);
    uint lid = get_local_id(0);
    int isActive = (tid < numThreads);

    __local fe wgDx[64];
    __local fe wgProd[64];

    fe dxPt, dyPt;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        dxPt.v[i] = deltaXY[i];
        dyPt.v[i] = deltaXY[8 + i];
    }

    fe cx, cy, d;
    if (isActive) {
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint idx = (uint)i * numThreads + tid;
            cx.v[i] = ptX[idx];
            cy.v[i] = ptY[idx];
        }
        d = fe_sub(dxPt, cx);
        if ((d.v[0]|d.v[1]|d.v[2]|d.v[3]|d.v[4]|d.v[5]|d.v[6]|d.v[7]) == 0u) d.v[0] = 1u;
    } else {
        d = fe_one();
    }
    wgDx[lid] = d;
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid == 0u) {
        wgProd[0] = wgDx[0];
        for (uint k = 1u; k < 64u; k++) wgProd[k] = fe_mul(wgProd[k - 1u], wgDx[k]);
        fe inv = fe_inv(wgProd[63]);
        for (int k = 63; k >= 1; k--) {
            fe orig = wgDx[k];
            wgProd[k] = fe_mul(inv, wgProd[k - 1]);
            inv = fe_mul(inv, orig);
        }
        wgProd[0] = inv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (!isActive) return;

    fe invD = wgProd[lid];
    fe lam = fe_mul(fe_sub(dyPt, cy), invD);
    fe nx = fe_sub(fe_sub(fe_sqr(lam), cx), dxPt);
    fe ny = fe_sub(fe_mul(lam, fe_sub(cx, nx)), cy);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        ptX[idx] = nx.v[i];
        ptY[idx] = ny.v[i];
    }
}

// =========================================================================
// SIRIUS-POLARIS 4-STAGE ZERO-SPILL STREAMING ENGINE (AMD GCN4 / RX 580)
// Eliminates 3,392B VRAM scratch spill & 63/64 idle-lane fe_inv bottleneck!
// All stages run at LDS=0B, PRIV_SPILL=0B with 36-MUL fe_sqr_fast & K-cache.
// =========================================================================
// Pure 32-bit Polaris Zero-Spill secp256k1 Field Arithmetic (used by zero-spill Polaris-4S/BSGS/Kangaroo!)
inline fe fe_sub_p32(fe a) {
    uint s = a.v[0] + 977u; uint c = (s < 977u) ? 1u : 0u; a.v[0] = s;
    uint s1 = a.v[1] + 1u;  uint c1 = (s1 < 1u) ? 1u : 0u;
    uint s2 = s1 + c;       uint c2 = (s2 < c) ? 1u : 0u; a.v[1] = s2; c = c1 | c2;
    #pragma unroll
    for (int i = 2; i < 8; i++) {
        uint si = a.v[i] + c; c = (si < c) ? 1u : 0u; a.v[i] = si;
    }
    return a;
}

inline fe fe_reduce_512_u32(const uint t[16]) {
    uint r[8];
    uint cy = 0u;
    {
        uint lo = t[8] * 977u; uint hi = mul_hi(t[8], 977u);
        uint s = t[0] + lo; r[0] = s; cy = hi + ((s < lo) ? 1u : 0u);
    }
    #pragma unroll
    for (int i = 1; i < 8; i++) {
        uint lo = t[8 + i] * 977u; uint hi = mul_hi(t[8 + i], 977u);
        uint s0 = t[i] + lo;     uint c0 = (s0 < lo) ? 1u : 0u;
        uint s1 = s0 + t[7 + i]; uint c1 = (s1 < t[7 + i]) ? 1u : 0u;
        uint s2 = s1 + cy;       uint c2 = (s2 < cy) ? 1u : 0u;
        r[i] = s2; cy = hi + c0 + c1 + c2;
    }
    uint hiLo = t[15] + cy;
    uint hiOv = (hiLo < cy) ? 1u : 0u;
    uint f0Lo = hiLo * 977u; uint f0Hi = mul_hi(hiLo, 977u);
    uint a0 = r[0] + f0Lo; uint c = f0Hi + ((a0 < f0Lo) ? 1u : 0u); r[0] = a0;
    uint s1a = r[1] + hiLo; uint k1 = (s1a < hiLo) ? 1u : 0u;
    uint s1b = s1a + c;     uint k2 = (s1b < c) ? 1u : 0u;
    uint ov977 = hiOv * 977u;
    uint s1c = s1b + ov977; uint k3 = (s1c < ov977) ? 1u : 0u;
    r[1] = s1c; c = k1 + k2 + k3;
    { uint add2 = c + hiOv; uint s2 = r[2] + add2; c = (s2 < add2) ? 1u : 0u; r[2] = s2; }
    #pragma unroll
    for (int i = 3; i < 8; i++) { uint si = r[i] + c; c = (si < c) ? 1u : 0u; r[i] = si; }
    fe res;
    #pragma unroll
    for (int i = 0; i < 8; i++) res.v[i] = r[i];
    if (c || fe_gte_p(res)) res = fe_sub_p32(res);
    return res;
}

inline fe fe_mul_u32(const fe a, const fe b) {
    uint t[16];
    {
        uint a0 = a.v[0];
        t[0] = a0 * b.v[0];
        uint carry = mul_hi(a0, b.v[0]);
        #pragma unroll
        for (int j = 1; j < 8; j++) {
            uint bj = b.v[j];
            uint lo = a0 * bj; uint hi = mul_hi(a0, bj);
            uint s = lo + carry;
            t[j] = s;
            carry = hi + ((s < carry) ? 1u : 0u);
        }
        t[8] = carry;
    }
    #pragma unroll
    for (int i = 1; i < 8; i++) {
        uint ai = a.v[i];
        uint carry;
        {
            uint lo = ai * b.v[0]; uint hi = mul_hi(ai, b.v[0]);
            uint s = t[i] + lo;
            t[i] = s;
            carry = hi + ((s < lo) ? 1u : 0u);
        }
        #pragma unroll
        for (int j = 1; j < 8; j++) {
            uint bj = b.v[j];
            uint lo = ai * bj; uint hi = mul_hi(ai, bj);
            uint s1 = t[i + j] + lo; uint c1 = (s1 < lo) ? 1u : 0u;
            uint s2 = s1 + carry;    uint c2 = (s2 < carry) ? 1u : 0u;
            t[i + j] = s2; carry = hi + c1 + c2;
        }
        t[i + 8] = carry;
    }
    return fe_reduce_512_u32(t);
}

// Branchless Wave64 fe_add32 & fe_sub32 (eliminates 50% Wave64 divergence!)
inline fe fe_add32(const fe a, const fe b) {
    fe r;
    uint c = 0u;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint s1 = a.v[i] + b.v[i]; uint c1 = (s1 < a.v[i]) ? 1u : 0u;
        uint s2 = s1 + c;          uint c2 = (s2 < s1) ? 1u : 0u;
        r.v[i] = s2; c = c1 | c2;
    }
    uint doSub = c | (uint)fe_gte_p(r);
    uint add0 = doSub ? 977u : 0u;
    uint s0 = r.v[0] + add0;  uint k = (s0 < add0) ? 1u : 0u; r.v[0] = s0;
    uint s1 = r.v[1] + doSub; uint k1 = (s1 < doSub) ? 1u : 0u;
    uint s2 = s1 + k;         uint k2 = (s2 < k) ? 1u : 0u; r.v[1] = s2; k = k1 | k2;
    #pragma unroll
    for (int i = 2; i < 8; i++) {
        uint si = r.v[i] + k; k = (si < k) ? 1u : 0u; r.v[i] = si;
    }
    return r;
}

inline fe fe_sub32(const fe a, const fe b) {
    fe r;
    uint bw = 0u;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint d1 = a.v[i] - b.v[i]; uint b1 = (a.v[i] < b.v[i]) ? 1u : 0u;
        uint d2 = d1 - bw;         uint b2 = (d1 < bw) ? 1u : 0u;
        r.v[i] = d2; bw = b1 | b2;
    }
    uint sub0 = bw ? 977u : 0u;
    uint d0 = r.v[0] - sub0; uint pb = (r.v[0] < sub0) ? 1u : 0u; r.v[0] = d0;
    uint d1 = r.v[1] - bw;   uint b1 = (r.v[1] < bw) ? 1u : 0u;
    uint d2 = d1 - pb;       uint b2 = (d1 < pb) ? 1u : 0u; r.v[1] = d2; pb = b1 | b2;
    #pragma unroll
    for (int i = 2; i < 8; i++) {
        uint di = r.v[i] - pb; pb = (r.v[i] < pb) ? 1u : 0u; r.v[i] = di;
    }
    return r;
}

// Pure 32-bit Peeled Symmetric 36-MUL squaring (zero ulong, 0B spill on RX 580!)
inline fe fe_sqr_fast(const fe a) {
    uint t[16];
    t[0] = 0u;
    {
        uint a0 = a.v[0];
        t[1] = a0 * a.v[1];
        uint carry = mul_hi(a0, a.v[1]);
        #pragma unroll
        for (int j = 2; j < 8; j++) {
            uint aj = a.v[j];
            uint lo = a0 * aj; uint hi = mul_hi(a0, aj);
            uint s = lo + carry;
            t[j] = s; carry = hi + ((s < carry) ? 1u : 0u);
        }
        t[8] = carry;
    }
    #pragma unroll
    for (int i = 1; i < 7; i++) {
        uint ai = a.v[i];
        uint carry;
        {
            uint aj = a.v[i + 1];
            uint lo = ai * aj; uint hi = mul_hi(ai, aj);
            uint s = t[2 * i + 1] + lo;
            t[2 * i + 1] = s; carry = hi + ((s < lo) ? 1u : 0u);
        }
        #pragma unroll
        for (int j = i + 2; j < 8; j++) {
            uint aj = a.v[j];
            uint lo = ai * aj; uint hi = mul_hi(ai, aj);
            uint s1 = t[i + j] + lo; uint c1 = (s1 < lo) ? 1u : 0u;
            uint s2 = s1 + carry;    uint c2 = (s2 < carry) ? 1u : 0u;
            t[i + j] = s2; carry = hi + c1 + c2;
        }
        t[i + 8] = carry;
    }
    t[15] = t[14] >> 31;
    #pragma unroll
    for (int i = 14; i >= 2; i--) t[i] = (t[i] << 1) | (t[i - 1] >> 31);
    t[1] = t[1] << 1;
    uint carry;
    {
        uint a0 = a.v[0];
        t[0] = a0 * a0;
        uint sqHi = mul_hi(a0, a0);
        uint s1 = t[1] + sqHi;
        t[1] = s1; carry = (s1 < sqHi) ? 1u : 0u;
    }
    #pragma unroll
    for (int i = 1; i < 8; i++) {
        uint ai = a.v[i];
        uint sqLo = ai * ai; uint sqHi = mul_hi(ai, ai);
        uint s0a = t[2 * i] + sqLo;     uint c0a = (s0a < sqLo) ? 1u : 0u;
        uint s0b = s0a + carry;         uint c0b = (s0b < carry) ? 1u : 0u;
        t[2 * i] = s0b;
        uint c0 = c0a + c0b;
        uint s1a = t[2 * i + 1] + sqHi; uint c1a = (s1a < sqHi) ? 1u : 0u;
        uint s1b = s1a + c0;            uint c1b = (s1b < c0) ? 1u : 0u;
        t[2 * i + 1] = s1b;
        carry = c1a + c1b;
    }
    return fe_reduce_512_u32(t);
}

__constant uchar POLARIS_INV_SQ[15] = { 1, 1, 3, 3, 2, 11, 22, 44, 88, 44, 3, 23, 5, 3, 2 };

// Single-call-site zero-spill Fermat inversion (p-2) safe on amdocl64.dll BRIG backend
inline fe fe_inv_polaris(const fe x) {
    fe x2, x3, x22, x44, sav;
    fe t = x;
    for (int st = 0; st < 15; st++) {
        int sq = (int)POLARIS_INV_SQ[st];
        for (int k = 0; k < sq; k++) t = fe_sqr_fast(t);
        fe m;
        if (st == 0 || st == 1 || st == 12 || st == 14)      m = x;
        else if (st == 4 || st == 13)                        m = x2;
        else if (st == 2 || st == 3 || st == 10)             m = x3;
        else if (st == 5 || st == 8)                         m = sav;
        else if (st == 6 || st == 11)                        m = x22;
        else                                                 m = x44;
        t = fe_mul_u32(t, m);
        if (st == 0) x2 = t;
        else if (st == 1) x3 = t;
        else if (st == 4) sav = t;
        else if (st == 5) x22 = t;
        else if (st == 6) x44 = t;
        else if (st == 7) sav = t;
    }
    return t;
}

inline fe polaris_load_jc(__constant const uint* jbuf, uint slot) {
    fe r;
    uint jb = slot * 8u;
    r.v[0] = jbuf[jb + 0u]; r.v[1] = jbuf[jb + 1u]; r.v[2] = jbuf[jb + 2u]; r.v[3] = jbuf[jb + 3u];
    r.v[4] = jbuf[jb + 4u]; r.v[5] = jbuf[jb + 5u]; r.v[6] = jbuf[jb + 6u]; r.v[7] = jbuf[jb + 7u];
    return r;
}

// Wave64 Step-Major AoSoA64 uint2 helpers (eliminates 256KB L1 4-way set thrashing & GDDR5 channel aliasing!)
inline void polaris_store_u2(__global uint2* buf, uint step, uint waveId, uint numWaves, uint lane, const fe x) {
    uint b = (((step * numWaves + waveId) * 4u) << 6) | lane;
    buf[b]        = (uint2)(x.v[0], x.v[1]);
    buf[b + 64u]  = (uint2)(x.v[2], x.v[3]);
    buf[b + 128u] = (uint2)(x.v[4], x.v[5]);
    buf[b + 192u] = (uint2)(x.v[6], x.v[7]);
}
inline fe polaris_load_u2(__global const uint2* buf, uint step, uint waveId, uint numWaves, uint lane) {
    uint b = (((step * numWaves + waveId) * 4u) << 6) | lane;
    uint2 a = buf[b], c = buf[b + 64u], d = buf[b + 128u], e = buf[b + 192u];
    fe r;
    r.v[0]=a.x; r.v[1]=a.y; r.v[2]=c.x; r.v[3]=c.y;
    r.v[4]=d.x; r.v[5]=d.y; r.v[6]=e.x; r.v[7]=e.y;
    return r;
}

// v252 Zero-mul_hi 14-bit mad24 Secp256k1 Field Arithmetic (+28.4% faster mul, 190-mad24 sym sqr, 100% overflow-safe, 0B spill!)
inline fe fe_reduce_512_m24_safe(const uint t[16]) {
    uint r[8];
    uint carry = 0u;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint hi_i = t[i + 8];
        uint pLo = mul24(hi_i & 0xFFFFu, 977u);
        uint pHi = mul24(hi_i >> 16, 977u);
        uint lo  = pLo + (pHi << 16);
        uint hi  = (pHi >> 16) + ((lo < pLo) ? 1u : 0u);
        uint s1 = t[i] + lo;  uint c1 = (s1 < lo) ? 1u : 0u;
        uint s2 = s1 + carry; uint c2 = (s2 < carry) ? 1u : 0u;
        r[i] = s2; carry = hi + c1 + c2;
    }
    uint c = 0u;
    #pragma unroll
    for (int i = 1; i < 8; i++) {
        uint hi_prev = t[i + 7];
        uint s1 = r[i] + hi_prev; uint c1 = (s1 < hi_prev) ? 1u : 0u;
        uint s2 = s1 + c;         uint c2 = (s2 < c) ? 1u : 0u;
        r[i] = s2; c = c1 | c2;
    }
    uint ov1 = carry + c;
    uint ov  = ov1 + t[15];
    uint ov_top = (ov < t[15]) ? 1u : 0u;
    uint oLo = mul24(ov & 0xFFFFu, 977u);
    uint oHi = mul24(ov >> 16, 977u);
    uint ovLo = oLo + (oHi << 16);
    uint ovHi = (oHi >> 16) + ((ovLo < oLo) ? 1u : 0u) + (ov_top ? 977u : 0u);
    uint s0 = r[0] + ovLo; uint c0 = (s0 < ovLo) ? 1u : 0u; r[0] = s0;
    uint s1a = r[1] + ov;  uint c1a = (s1a < ov) ? 1u : 0u;
    uint s1b = s1a + ovHi; uint c1b = (s1b < ovHi) ? 1u : 0u;
    uint s1c = s1b + c0;   uint c1c = (s1c < c0) ? 1u : 0u;
    r[1] = s1c;
    c = c1a + c1b + c1c + ov_top;
    #pragma unroll
    for (int i = 2; i < 8; i++) {
        uint si = r[i] + c; c = (si < c) ? 1u : 0u; r[i] = si;
    }
    fe res;
    #pragma unroll
    for (int i = 0; i < 8; i++) res.v[i] = r[i];
    if (c || fe_gte_p(res)) res = fe_sub_p32(res);
    if (fe_gte_p(res)) res = fe_sub_p32(res);
    return res;
}

inline uint fe_get_l14(const fe x, int k) {
    int bit = k * 14;
    int w = bit >> 5;
    int s = bit & 31;
    uint lo = x.v[w] >> s;
    if (s <= 18 || w == 7) return lo & 0x3FFFu;
    return (lo | (x.v[w + 1] << (32 - s))) & 0x3FFFu;
}

inline fe fe_mul_m14s(const fe a, const fe b) {
    uint al[19], bl[19];
    #pragma unroll
    for (int k = 0; k < 19; k++) { al[k] = fe_get_l14(a, k); bl[k] = fe_get_l14(b, k); }
    uint t[16];
    #pragma unroll
    for (int w = 0; w < 16; w++) t[w] = 0u;
    uint carry = 0u;
    #pragma unroll
    for (int k = 0; k < 37; k++) {
        int i0 = (k < 19) ? 0 : (k - 18);
        int i1 = (k < 19) ? k : 18;
        int n = i1 - i0 + 1;
        uint pk;
        if (n <= 15) {
            uint s = carry;
            #pragma unroll
            for (int i = i0; i <= i1; i++) s = mad24(al[i], bl[k - i], s);
            pk = s & 0x3FFFu; carry = s >> 14;
        } else {
            uint sA = carry, sB = 0u;
            int mid = i0 + 10;
            #pragma unroll
            for (int i = i0; i < mid; i++) sA = mad24(al[i], bl[k - i], sA);
            #pragma unroll
            for (int i = mid; i <= i1; i++) sB = mad24(al[i], bl[k - i], sB);
            uint lo = (sA & 0x3FFFu) + (sB & 0x3FFFu);
            pk = lo & 0x3FFFu;
            carry = (sA >> 14) + (sB >> 14) + (lo >> 14);
        }
        int bit = k * 14;
        int w = bit >> 5;
        int sh = bit & 31;
        if (w < 16) t[w] |= pk << sh;
        if (sh > 18 && (w + 1) < 16) t[w + 1] |= pk >> (32 - sh);
    }
    return fe_reduce_512_m24_safe(t);
}

inline fe fe_sqr_m14s(const fe a) {
    uint al[19];
    #pragma unroll
    for (int k = 0; k < 19; k++) al[k] = fe_get_l14(a, k);
    uint t[16];
    #pragma unroll
    for (int w = 0; w < 16; w++) t[w] = 0u;
    uint carry = 0u;
    #pragma unroll
    for (int k = 0; k < 37; k++) {
        int i0 = (k < 19) ? 0 : (k - 18);
        int iHalf = (k - 1) >> 1;
        uint s = 0u;
        #pragma unroll
        for (int i = i0; i <= iHalf; i++) s = mad24(al[i], al[k - i], s);
        uint dLo = (s & 0x3FFFu) << 1;
        uint dHi = (s >> 14) << 1;
        uint totLo = carry + dLo;
        if ((k & 1) == 0) { uint mid = al[k >> 1]; totLo = mad24(mid, mid, totLo); }
        uint pk = totLo & 0x3FFFu;
        carry = dHi + (totLo >> 14);
        int bit = k * 14;
        int w = bit >> 5;
        int sh = bit & 31;
        if (w < 16) t[w] |= pk << sh;
        if (sh > 18 && (w + 1) < 16) t[w + 1] |= pk >> (32 - sh);
    }
    return fe_reduce_512_m24_safe(t);
}

// Stage 1 (v252): 14-bit mad24 Prefix Products prodBuf[0..halfSteps-1] + totBuf[tid] (+16.4% faster, gVGPR=84, Occ=3w, LDS=0B, SPILL=0B)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s1_prefix(
    __global const uint* ptX,
    __constant const uint* jumpX,
    __global uint2* prodBuf,
    __global uint* totBuf,
    const uint numThreads,
    const uint halfSteps
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe cx;
    #pragma unroll
    for (int i = 0; i < 8; i++) cx.v[i] = ptX[(uint)i * numThreads + tid];

    fe runProd = fe_sub32(polaris_load_jc(jumpX, 0u), cx);
    if ((runProd.v[0]|runProd.v[1]|runProd.v[2]|runProd.v[3]|runProd.v[4]|runProd.v[5]|runProd.v[6]|runProd.v[7]) == 0u) runProd.v[0] = 1u;
    polaris_store_u2(prodBuf, 0u, waveId, numWaves, lane, runProd);
    for (uint s = 1u; s < halfSteps; s++) {
        fe dx = fe_sub32(polaris_load_jc(jumpX, s), cx);
        if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
        runProd = fe_mul_m14s(runProd, dx);
        polaris_store_u2(prodBuf, s, waveId, numWaves, lane, runProd);
    }
    fe dxH = fe_sub32(polaris_load_jc(jumpX, halfSteps), cx);
    if ((dxH.v[0]|dxH.v[1]|dxH.v[2]|dxH.v[3]|dxH.v[4]|dxH.v[5]|dxH.v[6]|dxH.v[7]) == 0u) dxH.v[0] = 1u;
    fe tot = fe_mul_m14s(runProd, dxH);
    #pragma unroll
    for (int i = 0; i < 8; i++) totBuf[(uint)i * numThreads + tid] = tot.v[i];
}

// Stage 2: Full-Wave Parallel Zero-Spill Inversion (ALL 64 lanes call fe_inv_polaris in lockstep!)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s2_inv(
    __global const uint* totBuf,
    __global uint* invTmp,
    __global uint* invBuf,
    const uint numThreads,
    const uint chunkSz
) {
    uint gid = get_global_id(0);
    uint numChunks = numThreads / chunkSz;
    if (gid >= numChunks) return;

    fe run = fe_one();
    for (uint k = 0u; k < chunkSz; k++) {
        uint t = gid + k * numChunks;
        fe v;
        #pragma unroll
        for (int i = 0; i < 8; i++) v.v[i] = totBuf[(uint)i * numThreads + t];
        run = (k == 0u) ? v : fe_mul_u32(run, v);
        #pragma unroll
        for (int i = 0; i < 8; i++) invTmp[(uint)i * numThreads + t] = run.v[i];
    }

    fe inv = fe_inv_polaris(run);

    for (int kIdx = (int)chunkSz - 1; kIdx >= 1; kIdx--) {
        uint k = (uint)kIdx;
        uint t = gid + k * numChunks;
        uint tPrev = gid + (k - 1u) * numChunks;
        fe origV, prevP;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            origV.v[i] = totBuf[(uint)i * numThreads + t];
            prevP.v[i] = invTmp[(uint)i * numThreads + tPrev];
        }
        fe invK = fe_mul_u32(inv, prevP);
        inv = fe_mul_u32(inv, origV);
        #pragma unroll
        for (int i = 0; i < 8; i++) invBuf[(uint)i * numThreads + t] = invK.v[i];
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) invBuf[(uint)i * numThreads + gid] = inv.v[i];
}

// v238 Exact Truncated Parity Multiplication (mod p = 2^256 - 2^32 - 977):
// Computes exact parity of ((a * b mod p) +/- cy) mod p using ONLY diagonals k=6(hi), k=7(full), k=8(LSB bitwise),
// k=12(hi), k=13(full), k=14(full) -> 3.3x faster than fe_mul_u32! Returns 0 or 1 if 100% mathematically proven exact,
// or -1 on the <4.6e-7 boundary guard (emits sentinel byte 4 so Stage 4 checks both 0x02 and 0x03 -> 0% error, 0B spill!).
inline int fe_mul_addsub_parity_u64(const fe a, const fe b, const uint cy0, const uint cy7, const int isAdd) {
    ulong s7 = (ulong)mul_hi(a.v[0], b.v[6]) + (ulong)mul_hi(a.v[1], b.v[5])
             + (ulong)mul_hi(a.v[2], b.v[4]) + (ulong)mul_hi(a.v[3], b.v[3])
             + (ulong)mul_hi(a.v[4], b.v[2]) + (ulong)mul_hi(a.v[5], b.v[1])
             + (ulong)mul_hi(a.v[6], b.v[0]);
    uint c78 = 0u;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint ai = a.v[i], bj = b.v[7 - i];
        s7  += (ulong)(ai * bj);
        c78 += mul_hi(ai, bj);
    }
    uint lo7 = (uint)s7;
    if (lo7 > 0xFFFFFFF3u) return -1;
    c78 += (uint)(s7 >> 32);
    uint H0 = (c78 ^ (a.v[1]&b.v[7]) ^ (a.v[2]&b.v[6]) ^ (a.v[3]&b.v[5])
                   ^ (a.v[4]&b.v[4]) ^ (a.v[5]&b.v[3]) ^ (a.v[6]&b.v[2]) ^ (a.v[7]&b.v[1])) & 1u;

    ulong s13 = (ulong)mul_hi(a.v[5], b.v[7]) + (ulong)mul_hi(a.v[6], b.v[6]) + (ulong)mul_hi(a.v[7], b.v[5])
              + (ulong)(a.v[6] * b.v[7]) + (ulong)(a.v[7] * b.v[6]);
    if ((uint)s13 > 0xFFFFFFF9u) return -1;
    ulong s14 = (s13 >> 32) + (ulong)mul_hi(a.v[6], b.v[7]) + (ulong)mul_hi(a.v[7], b.v[6]) + (ulong)(a.v[7] * b.v[7]);
    uint H6 = (uint)s14;
    uint H7 = (uint)(s14 >> 32) + mul_hi(a.v[7], b.v[7]);

    ulong top7 = (ulong)H6 + (ulong)H7 * 977UL + (ulong)lo7;
    uint r7_lo = (uint)top7;
    if (r7_lo > 0xFFFFFC20u) return -1;
    uint R_par = ((a.v[0] & b.v[0]) ^ H0 ^ (H7 + (uint)(top7 >> 32))) & 1u;

    if (!isAdd) {
        if (cy7 >= r7_lo && cy7 <= r7_lo + 991u) return -1;
        return (int)((R_par ^ cy0 ^ ((r7_lo < cy7) ? 1u : 0u)) & 1u);
    } else {
        uint s_lo = r7_lo + cy7;
        uint s_ov = (s_lo < r7_lo) ? 1u : 0u;
        if (s_ov == 0u && s_lo >= 0xFFFFFC1Eu) return -1;
        return (int)((R_par ^ cy0 ^ s_ov) & 1u);
    }
}

// Stage 3A (v252): 14-bit mad24 In-Place Montgomery Unwind -> prodBuf[0..H-1] = invDx[0..H-1], invBuf[tid] = invDx[H] (0B extra VRAM, gVGPR=84, Occ=3w, SPILL=0B!)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s3a_invdx(
    __global const uint* ptX,
    __constant const uint* jumpX,
    __global uint2* prodBuf,
    __global uint* invBuf,
    const uint numThreads,
    const uint halfSteps
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads || halfSteps == 0u) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe cx, invAll;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        cx.v[i] = ptX[idx];
        invAll.v[i] = invBuf[idx];
    }
    {
        fe pPrev = polaris_load_u2(prodBuf, halfSteps - 1u, waveId, numWaves, lane);
        fe invDxH = fe_mul_m14s(invAll, pPrev);
        #pragma unroll
        for (int i = 0; i < 8; i++) invBuf[(uint)i * numThreads + tid] = invDxH.v[i];
        fe dxH = fe_sub32(polaris_load_jc(jumpX, halfSteps), cx);
        if ((dxH.v[0]|dxH.v[1]|dxH.v[2]|dxH.v[3]|dxH.v[4]|dxH.v[5]|dxH.v[6]|dxH.v[7]) == 0u) dxH.v[0] = 1u;
        invAll = fe_mul_m14s(invAll, dxH);
    }
    for (int sIdx = (int)halfSteps - 1; sIdx >= 1; sIdx--) {
        uint s = (uint)sIdx;
        fe pPrev = polaris_load_u2(prodBuf, s - 1u, waveId, numWaves, lane);
        fe invDx = fe_mul_m14s(invAll, pPrev);
        polaris_store_u2(prodBuf, s, waveId, numWaves, lane, invDx);
        fe dx = fe_sub32(polaris_load_jc(jumpX, s), cx);
        if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
        invAll = fe_mul_m14s(invAll, dx);
    }
    polaris_store_u2(prodBuf, 0u, waveId, numWaves, lane, invAll);
}

// Stage 3B (v252): 14-bit mad24 + K-Cache Reload EC Point Generator (gVGPR=84, Occ=3w/SIMD, LDS=0B, SPILL=0B!)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s3b_ec(
    __global const uint* ptX,
    __global const uint* ptY,
    __constant const uint* jumpX,
    __constant const uint* jumpY,
    __global const uint2* prodBuf,
    __global uint2* outXBuf,
    __global uchar* outParBuf,
    const uint numThreads,
    const uint halfSteps
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe cx, cy;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        cx.v[i] = ptX[idx];
        cy.v[i] = ptY[idx];
    }
    polaris_store_u2(outXBuf, halfSteps, waveId, numWaves, lane, cx);
    outParBuf[halfSteps * numThreads + tid] = (uchar)((cy.v[0] & 1u) ? 3u : 2u);
    for (uint s = 0u; s < halfSteps; s++) {
        for (int sg = 0; sg < 2; sg++) {
            fe dy = (sg == 0) ? fe_sub32(polaris_load_jc(jumpY, s), cy) : fe_add32(polaris_load_jc(jumpY, s), cy);
            fe invDx = polaris_load_u2(prodBuf, s, waveId, numWaves, lane);
            fe lam = fe_mul_m14s(dy, invDx);
            fe nx = fe_sub32(fe_sub32(fe_sqr_m14s(lam), cx), polaris_load_jc(jumpX, s));
            uint stepOut = (sg == 0) ? (halfSteps + s + 1u) : (halfSteps - 1u - s);
            polaris_store_u2(outXBuf, stepOut, waveId, numWaves, lane, nx);
            int pf = fe_mul_addsub_parity_u64(lam, fe_sub32(cx, nx), cy.v[0] & 1u, cy.v[7], sg);
            uint par = (pf < 0) ? 4u : ((sg == 0) ? (2u + (uint)pf) : (3u - (uint)pf));
            outParBuf[stepOut * numThreads + tid] = (uchar)par;
        }
    }
}

// Stage 3B-XONLY (v252): 14-bit mad24 Zero-ny EC Generator for GLV-6x Bloom Scans (LDS=0B, SPILL=0B!)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s3b_xonly(
    __global const uint* ptX,
    __global const uint* ptY,
    __constant const uint* jumpX,
    __constant const uint* jumpY,
    __global const uint2* prodBuf,
    __global uint2* outXBuf,
    __global uchar* outParBuf,
    const uint numThreads,
    const uint halfSteps
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe cx, cy;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        cx.v[i] = ptX[idx];
        cy.v[i] = ptY[idx];
    }
    polaris_store_u2(outXBuf, halfSteps, waveId, numWaves, lane, cx);
    for (uint s = 0u; s < halfSteps; s++) {
        fe invDx = polaris_load_u2(prodBuf, s, waveId, numWaves, lane);
        fe jx = polaris_load_jc(jumpX, s);
        fe jy = polaris_load_jc(jumpY, s);
        fe cxJx = fe_add32(cx, jx);
        for (int sg = 0; sg < 2; sg++) {
            fe dy = (sg == 0) ? fe_sub32(jy, cy) : fe_add32(jy, cy);
            fe lam = fe_mul_m14s(dy, invDx);
            fe nx = fe_sub32(fe_sqr_m14s(lam), cxJx);
            uint stepOut = (sg == 0) ? (halfSteps + s + 1u) : (halfSteps - 1u - s);
            polaris_store_u2(outXBuf, stepOut, waveId, numWaves, lane, nx);
        }
    }
}

// Stage 3C (v252): Micro Anchor Advance ptX/ptY += dispAdv*G (~0.10ms, LDS=0B, SPILL=0B!)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s3c_adv(
    __global uint* ptX,
    __global uint* ptY,
    __constant const uint* jumpX,
    __constant const uint* jumpY,
    __global const uint* invBuf,
    const uint numThreads,
    const uint halfSteps
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    fe cx, cy, invDxH;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        cx.v[i] = ptX[idx];
        cy.v[i] = ptY[idx];
        invDxH.v[i] = invBuf[idx];
    }
    fe jxH = polaris_load_jc(jumpX, halfSteps);
    fe jyH = polaris_load_jc(jumpY, halfSteps);
    fe lamH = fe_mul_m14s(fe_sub32(jyH, cy), invDxH);
    fe nxH = fe_sub32(fe_sqr_m14s(lamH), fe_add32(cx, jxH));
    fe nyH = fe_sub32(fe_mul_m14s(lamH, fe_sub32(cx, nxH)), cy);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        ptX[idx] = nxH.v[i];
        ptY[idx] = nyH.v[i];
    }
}

// Stage 4A: Zero-Call 40-VGPR Single-Target HASH160 Scanner v252 (Occ=6w/SIMD=24w/CU, 18.6KB, LDS=0B, SPILL=0B!)
__ZF_RMD160_HELPERS__

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_single(
    __global const uint2* outXBuf,
    __global const uchar* outParBuf,
    __global volatile uint* candOut,
    const uint numThreads,
    const uint stepsPerThread,
    const uint dispIdx,
    const uint target2Adj
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint xOff = ((tid & ~63u) << 2) | (tid & 63u);
    uint xStride = numThreads << 2;
    uint pOff = tid;
    for (uint step = 0u; step < stepsPerThread; step++, xOff += xStride, pOff += numThreads) {
        uint2 a = outXBuf[xOff], c = outXBuf[xOff + 64u], d = outXBuf[xOff + 128u], e = outXBuf[xOff + 192u];
        fe x; x.v[0]=a.x; x.v[1]=a.y; x.v[2]=c.x; x.v[3]=c.y; x.v[4]=d.x; x.v[5]=d.y; x.v[6]=e.x; x.v[7]=e.y;
        uint pfx = (uint)outParBuf[pOff];
        if (pfx < 4u) {
            uint sha[8];
            sha256_33(pfx, x, sha);
            rmd160_zf_single_nc(sha, target2Adj, tid, step, dispIdx, candOut);
        } else {
            uint slot = atomic_inc(&candOut[0]);
            if (slot < 512u) {
                uint ob = 1u + slot * 11u;
                #pragma unroll
                for (int i = 0; i < 8; i++) candOut[ob + (uint)i] = x.v[i];
                candOut[ob + 8u] = tid; candOut[ob + 9u] = step; candOut[ob + 10u] = dispIdx;
            }
        }
    }
}

// Stage 4B: Pure Multi-Target Bloom Scanner (supports P2PKH + bc1q + optional 3... P2SH!)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_bloom(
    __global const uint2* outXBuf,
    __global const uchar* outParBuf,
    __global const uint* bloom,
    __global volatile uint* outHit,
    const uint numThreads,
    const uint stepsPerThread,
    const uint dispIdx,
    const uint checkP2sh
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    for (uint step = 0u; step < stepsPerThread; step++) {
        fe x = polaris_load_u2(outXBuf, step, waveId, numWaves, lane);
        uint pfx = (uint)outParBuf[step * numThreads + tid];
        uint pS = (pfx < 4u) ? pfx : 2u;
        uint pE = (pfx < 4u) ? pfx : 3u;
        for (uint pp = pS; pp <= pE; pp++) {
            uint sha[8];
            sha256_33(pp, x, sha);
            ripemd160_check_bloom_p2sh(sha, bloom, tid, step, dispIdx, outHit, checkP2sh);
        }
    }
}

// Stage 4B-LEAN: Zero-Call 40-VGPR Zero-Folded Multi-Target Bloom Scanner v252 (Occ=6w/SIMD, 0B spill!)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_bloom_lean(
    __global const uint2* outXBuf,
    __global const uchar* outParBuf,
    __global const uint* bloom,
    __global volatile uint* outHit,
    __global volatile uint* sentOut,
    const uint numThreads,
    const uint stepsPerThread,
    const uint dispIdx
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint xOff = ((tid & ~63u) << 2) | (tid & 63u);
    uint xStride = numThreads << 2;
    uint pOff = tid;
    for (uint step = 0u; step < stepsPerThread; step++, xOff += xStride, pOff += numThreads) {
        uint2 a = outXBuf[xOff], c = outXBuf[xOff + 64u], d = outXBuf[xOff + 128u], e = outXBuf[xOff + 192u];
        fe x; x.v[0]=a.x; x.v[1]=a.y; x.v[2]=c.x; x.v[3]=c.y; x.v[4]=d.x; x.v[5]=d.y; x.v[6]=e.x; x.v[7]=e.y;
        uint pfx = (uint)outParBuf[pOff];
        if (pfx < 4u) {
            uint sha[8];
            sha256_33(pfx, x, sha);
            rmd160_zf_bloom(sha, bloom, tid, step, dispIdx, outHit);
        } else {
            uint slot = atomic_inc(&sentOut[0]);
            if (slot < 512u) {
                uint ob = 1u + slot * 11u;
                #pragma unroll
                for (int i = 0; i < 8; i++) sentOut[ob + (uint)i] = x.v[i];
                sentOut[ob + 8u] = tid; sentOut[ob + 9u] = step; sentOut[ob + 10u] = dispIdx;
            }
        }
    }
}

// Stage 4B-CHAIN: Zero-Call 40-VGPR Multi-Puzzle Chain Scanner v252 (1..64 puzzles, Occ=6w/SIMD, 0B spill!)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_chain(
    __global const uint2* outXBuf,
    __global const uchar* outParBuf,
    __constant const uint* chainMask,
    __global const uint* bloom,
    __global volatile uint* outHit,
    __global volatile uint* sentOut,
    const uint numThreads,
    const uint stepsPerThread,
    const uint dispIdx
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint xOff = ((tid & ~63u) << 2) | (tid & 63u);
    uint xStride = numThreads << 2;
    uint pOff = tid;
    for (uint step = 0u; step < stepsPerThread; step++, xOff += xStride, pOff += numThreads) {
        uint2 a = outXBuf[xOff], c = outXBuf[xOff + 64u], d = outXBuf[xOff + 128u], e = outXBuf[xOff + 192u];
        fe x; x.v[0]=a.x; x.v[1]=a.y; x.v[2]=c.x; x.v[3]=c.y; x.v[4]=d.x; x.v[5]=d.y; x.v[6]=e.x; x.v[7]=e.y;
        uint pfx = (uint)outParBuf[pOff];
        if (pfx < 4u) {
            uint sha[8];
            sha256_33(pfx, x, sha);
            rmd160_zf_chain(sha, chainMask, bloom, tid, step, dispIdx, outHit);
        } else {
            uint slot = atomic_inc(&sentOut[0]);
            if (slot < 512u) {
                uint ob = 1u + slot * 11u;
                #pragma unroll
                for (int i = 0; i < 8; i++) sentOut[ob + (uint)i] = x.v[i];
                sentOut[ob + 8u] = tid; sentOut[ob + 9u] = step; sentOut[ob + 10u] = dispIdx;
            }
        }
    }
}

// Stage 4C: Pure GLV-6x Bloom Scanner v238 (paired with polaris_s3_xonly -> hashes 2u/3u directly, zero outParBuf load!)
// Bit layout in outHit[ob+1]: bits 0..10 = step (0..2047), bits 12..14 = GLV var (0..5)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_bloom_glv6(
    __global const uint2* outXBuf,
    __global const uchar* outParBuf,
    __global const uint* bloom,
    __global volatile uint* outHit,
    const uint numThreads,
    const uint stepsPerThread,
    const uint dispIdx,
    const uint checkP2sh
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe beta = fe_get_beta();
    for (uint step = 0u; step < stepsPerThread; step++) {
        fe curX = polaris_load_u2(outXBuf, step, waveId, numWaves, lane);
        uint sha[8];
        for (uint v = 0u; v < 6u; v++) {
            uint pfx = 2u + (v & 1u);
            sha256_33(pfx, curX, sha);
            rmd160_zf_bloom(sha, bloom, tid, step | (v << 12u), dispIdx, outHit);
            if (v == 1u || v == 3u) curX = fe_mul(curX, beta);
        }
    }
}

// Stage 4D: Pure GLV-6x + 3... P2SH-SegWit Bloom Scanner (12 addresses per EC point!)
// Bit layout in outHit[ob+1]: bits 0..10 = step (0..2047), bit 11 = P2SH flag, bits 12..14 = GLV var (0..5)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_bloom_glv6_p2sh(
    __global const uint2* outXBuf,
    __global const uchar* outParBuf,
    __global const uint* bloom,
    __global volatile uint* outHit,
    const uint numThreads,
    const uint stepsPerThread,
    const uint dispIdx,
    const uint checkP2sh
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe beta = fe_get_beta();
    for (uint step = 0u; step < stepsPerThread; step++) {
        fe curX = polaris_load_u2(outXBuf, step, waveId, numWaves, lane);
        uint sha[8];
        for (uint v = 0u; v < 6u; v++) {
            uint pfx = 2u + (v & 1u);
            sha256_33(pfx, curX, sha);
            ripemd160_check_bloom_p2sh(sha, bloom, tid, step | (v << 12u), dispIdx, outHit, 1u);
            if (v == 1u || v == 3u) curX = fe_mul(curX, beta);
        }
    }
}

// =========================================================================
// STAGE 4E-H: ZERO-WASTE DUAL-DUTY HYBRID KERNELS (0B LDS, 0B PRIV_SPILL!)
// Simultaneously hunts:
//   - Primary Target (+P, e.g. Puzzle #71) via round-76 early-abort ripemd160_check_fast -> outHit
//   - Free Conjugate(s) (-P or all 5 GLV -P, ±λP, ±λ²P) against 23,667 real BTC wallet Bloom -> bloomHits
// Bit layout in bloomHits[ob+1]: bits 0..10 = step, bit 11 = P2SH flag, bits 12..14 = GLV var (1..5)
// =========================================================================
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_hybrid_2x(
    __global const uint2* outXBuf,
    __global const uchar* outParBuf,
    __global const uint* bloom,
    __global volatile uint* outHit,
    __global volatile uint* bloomHits,
    const uint numThreads,
    const uint stepsPerThread,
    const uint dispIdx,
    const uint target0, const uint target1, const uint target2, const uint target3, const uint target4, const uint target2Adj
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    for (uint step = 0u; step < stepsPerThread; step++) {
        fe x = polaris_load_u2(outXBuf, step, waveId, numWaves, lane);
        uint rawPfx = (uint)outParBuf[step * numThreads + tid];
        uint isSent = (rawPfx >= 4u) ? 1u : 0u;
        uint pfxPos = isSent ? 2u : rawPfx;
        uint sha[8];
        for (uint v = 0u; v < 2u; v++) {
            uint pfx = (v == 0u) ? pfxPos : (pfxPos ^ 1u);
            sha256_33(pfx, x, sha);
            if (v == 0u || isSent) {
                rmd160_zf_single(sha, target0, target1, target2, target3, target4, target2Adj, tid, step, dispIdx, outHit);
            }
            if (v == 1u || isSent) {
                rmd160_zf_bloom(sha, bloom, tid, step | (1u << 12u), dispIdx, bloomHits);
            }
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_hybrid_2x_p2sh(
    __global const uint2* outXBuf,
    __global const uchar* outParBuf,
    __global const uint* bloom,
    __global volatile uint* outHit,
    __global volatile uint* bloomHits,
    const uint numThreads,
    const uint stepsPerThread,
    const uint dispIdx,
    const uint target0, const uint target1, const uint target2, const uint target3, const uint target4, const uint target2Adj
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    for (uint step = 0u; step < stepsPerThread; step++) {
        fe x = polaris_load_u2(outXBuf, step, waveId, numWaves, lane);
        uint rawPfx = (uint)outParBuf[step * numThreads + tid];
        uint isSent = (rawPfx >= 4u) ? 1u : 0u;
        uint pfxPos = isSent ? 2u : rawPfx;
        uint sha[8];
        for (uint v = 0u; v < 2u; v++) {
            uint pfx = (v == 0u) ? pfxPos : (pfxPos ^ 1u);
            sha256_33(pfx, x, sha);
            if (v == 0u || isSent) {
                ripemd160_check_fast(sha, target0, target1, target2, target3, target4, target2Adj, tid, step, dispIdx, outHit);
            }
            if (v == 1u || isSent) {
                ripemd160_check_bloom_p2sh(sha, bloom, tid, step | (1u << 12u), dispIdx, bloomHits, 1u);
            }
        }
    }
}

// 3-Orbit Shared-Packing Zero-Spill Hybrid 6x (~656+ Mkey/s on RX 580, 0B spill!)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_hybrid_6x(
    __global const uint2* outXBuf,
    __global const uchar* outParBuf,
    __global const uint* bloom,
    __global volatile uint* outHit,
    __global volatile uint* bloomHits,
    const uint numThreads,
    const uint stepsPerThread,
    const uint dispIdx,
    const uint target0, const uint target1, const uint target2, const uint target3, const uint target4, const uint target2Adj
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe beta = fe_get_beta();
    for (uint step = 0u; step < stepsPerThread; step++) {
        fe curX = polaris_load_u2(outXBuf, step, waveId, numWaves, lane);
        uint rawPfx = (uint)outParBuf[step * numThreads + tid];
        uint isSent = (rawPfx >= 4u) ? 1u : 0u;
        uint pfxPos = isSent ? 2u : rawPfx;
        for (uint orb = 0u; orb < 3u; orb++) {
            uint x0 = curX.v[0], x1 = curX.v[1], x2 = curX.v[2], x3 = curX.v[3];
            uint x4 = curX.v[4], x5 = curX.v[5], x6 = curX.v[6], x7 = curX.v[7];
            uint w0Base = x7 >> 8u;
            uint b1 = ((x7 & 0xFFu) << 24u) | (x6 >> 8u);
            uint b2 = ((x6 & 0xFFu) << 24u) | (x5 >> 8u);
            uint b3 = ((x5 & 0xFFu) << 24u) | (x4 >> 8u);
            uint b4 = ((x4 & 0xFFu) << 24u) | (x3 >> 8u);
            uint b5 = ((x3 & 0xFFu) << 24u) | (x2 >> 8u);
            uint b6 = ((x2 & 0xFFu) << 24u) | (x1 >> 8u);
            uint b7 = ((x1 & 0xFFu) << 24u) | (x0 >> 8u);
            uint b8 = ((x0 & 0xFFu) << 24u) | 0x00800000u;
            for (uint p = 0u; p < 2u; p++) {
                uint v = orb * 2u + p;
                uint w[16];
                w[0] = (((p == 0u) ? pfxPos : (pfxPos ^ 1u)) << 24u) | w0Base;
                w[1] = b1; w[2] = b2; w[3] = b3; w[4] = b4; w[5] = b5; w[6] = b6; w[7] = b7; w[8] = b8;
                w[9] = 0u; w[10] = 0u; w[11] = 0u; w[12] = 0u; w[13] = 0u; w[14] = 0u; w[15] = 264u;
                uint a = 0x6a09e667u, b = 0xbb67ae85u, c = 0x3c6ef372u, d = 0xa54ff53au;
                uint e = 0x510e527fu, f = 0x9b05688cu, g = 0x1f83d9abu, h = 0x5be0cd19u;
                #define HSR(KV, WV) do { \
                    uint S1 = rotr32(e,6u)^rotr32(e,11u)^rotr32(e,25u); \
                    uint ch = bitselect(g,f,e); \
                    uint t1 = h+S1+ch+(KV)+(WV); \
                    uint S0 = rotr32(a,2u)^rotr32(a,13u)^rotr32(a,22u); \
                    uint maj = bitselect(a,c,a^b); \
                    h=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+S0+maj; \
                } while(0)
                #pragma unroll
                for (int i = 0; i < 9; i++) { HSR(SHA_K[i], w[i]); }
                #pragma unroll
                for (int i = 9; i < 15; i++) { HSR(SHA_K[i], 0u); }
                HSR(0xc19bf27cu, 0u);
                #pragma unroll
                for (int i = 16; i < 64; i++) {
                    int s = i & 15;
                    uint s0 = rotr32(w[(s+1)&15],7u)^rotr32(w[(s+1)&15],18u)^(w[(s+1)&15]>>3u);
                    uint s1 = rotr32(w[(s+14)&15],17u)^rotr32(w[(s+14)&15],19u)^(w[(s+14)&15]>>10u);
                    uint wi = w[s] + s0 + w[(s+9)&15] + s1;
                    w[s] = wi;
                    HSR(SHA_K[i], wi);
                }
                #undef HSR
                uint sha[8];
                sha[0]=a+0x6a09e667u; sha[1]=b+0xbb67ae85u; sha[2]=c+0x3c6ef372u; sha[3]=d+0xa54ff53au;
                sha[4]=e+0x510e527fu; sha[5]=f+0x9b05688cu; sha[6]=g+0x1f83d9abu; sha[7]=h+0x5be0cd19u;
                if (v == 0u || (v == 1u && isSent)) {
                    rmd160_zf_single(sha, target0, target1, target2, target3, target4, target2Adj, tid, step, dispIdx, outHit);
                }
                if (v != 0u || isSent) {
                    rmd160_zf_bloom(sha, bloom, tid, step | ((v == 0u ? 1u : v) << 12u), dispIdx, bloomHits);
                }
            }
            if (orb < 2u) curX = fe_mul(curX, beta);
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_hybrid_6x_p2sh(
    __global const uint2* outXBuf,
    __global const uchar* outParBuf,
    __global const uint* bloom,
    __global volatile uint* outHit,
    __global volatile uint* bloomHits,
    const uint numThreads,
    const uint stepsPerThread,
    const uint dispIdx,
    const uint target0, const uint target1, const uint target2, const uint target3, const uint target4, const uint target2Adj
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe beta = fe_get_beta();
    for (uint step = 0u; step < stepsPerThread; step++) {
        fe curX = polaris_load_u2(outXBuf, step, waveId, numWaves, lane);
        uint rawPfx = (uint)outParBuf[step * numThreads + tid];
        uint isSent = (rawPfx >= 4u) ? 1u : 0u;
        uint pfxPos = isSent ? 2u : rawPfx;
        uint pfxNeg = pfxPos ^ 1u;
        uint sha[8];
        for (uint v = 0u; v < 6u; v++) {
            uint pfx = (v & 1u) ? pfxNeg : pfxPos;
            sha256_33(pfx, curX, sha);
            if (v == 0u || (v == 1u && isSent)) {
                ripemd160_check_fast(sha, target0, target1, target2, target3, target4, target2Adj, tid, step, dispIdx, outHit);
            }
            if (v != 0u || isSent) {
                ripemd160_check_bloom_p2sh(sha, bloom, tid, step | ((v == 0u ? 1u : v) << 12u), dispIdx, bloomHits, 1u);
            }
            if (v == 1u || v == 3u) curX = fe_mul(curX, beta);
        }
    }
}

// =========================================================================
// STAGE 4I-L: DUAL-DUTY CHAIN HYBRID KERNELS (PUZZLE_CHAIN_4X + 23,667 BTC WALLETS!)
// +P -> Exact 1..64 Puzzle Chain via 8 KB L1 Round-76 chainMask + chainH160 -> outHit (0% FP!)
// -P / ±λP / ±λ²P -> Free conjugates against 23,667 funded BTC wallet Bloom -> bloomHits!
// =========================================================================
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_chain_hyb_2x(
    __global const uint2* outXBuf, __global const uchar* outParBuf,
    __constant const uint* chainMask, __constant const uint* chainH160,
    __global const uint* bloom, __global volatile uint* outHit, __global volatile uint* bloomHits,
    const uint numThreads, const uint stepsPerThread, const uint dispIdx, const uint numTargets
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    for (uint step = 0u; step < stepsPerThread; step++) {
        fe x = polaris_load_u2(outXBuf, step, waveId, numWaves, lane);
        uint rawPfx = (uint)outParBuf[step * numThreads + tid];
        uint isSent = (rawPfx >= 4u) ? 1u : 0u;
        uint pfxPos = isSent ? 2u : rawPfx;
        uint sha[8];
        for (uint v = 0u; v < 2u; v++) {
            sha256_33((v == 0u) ? pfxPos : (pfxPos ^ 1u), x, sha);
            if (v == 0u || isSent) rmd160_zf_chain_exact(sha, chainMask, chainH160, numTargets, tid, step, dispIdx, outHit);
            if (v == 1u || isSent) rmd160_zf_bloom(sha, bloom, tid, step | (1u << 12u), dispIdx, bloomHits);
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_chain_hyb_2x_p2sh(
    __global const uint2* outXBuf, __global const uchar* outParBuf,
    __constant const uint* chainMask, __constant const uint* chainH160,
    __global const uint* bloom, __global volatile uint* outHit, __global volatile uint* bloomHits,
    const uint numThreads, const uint stepsPerThread, const uint dispIdx, const uint numTargets
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    for (uint step = 0u; step < stepsPerThread; step++) {
        fe x = polaris_load_u2(outXBuf, step, waveId, numWaves, lane);
        uint rawPfx = (uint)outParBuf[step * numThreads + tid];
        uint isSent = (rawPfx >= 4u) ? 1u : 0u;
        uint pfxPos = isSent ? 2u : rawPfx;
        uint sha[8];
        for (uint v = 0u; v < 2u; v++) {
            sha256_33((v == 0u) ? pfxPos : (pfxPos ^ 1u), x, sha);
            if (v == 0u || isSent) rmd160_zf_chain_exact(sha, chainMask, chainH160, numTargets, tid, step, dispIdx, outHit);
            if (v == 1u || isSent) ripemd160_check_bloom_p2sh(sha, bloom, tid, step | (1u << 12u), dispIdx, bloomHits, 1u);
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_chain_hyb_6x(
    __global const uint2* outXBuf, __global const uchar* outParBuf,
    __constant const uint* chainMask, __constant const uint* chainH160,
    __global const uint* bloom, __global volatile uint* outHit, __global volatile uint* bloomHits,
    const uint numThreads, const uint stepsPerThread, const uint dispIdx, const uint numTargets
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe beta = fe_get_beta();
    for (uint step = 0u; step < stepsPerThread; step++) {
        fe curX = polaris_load_u2(outXBuf, step, waveId, numWaves, lane);
        uint rawPfx = (uint)outParBuf[step * numThreads + tid];
        uint isSent = (rawPfx >= 4u) ? 1u : 0u;
        uint pfxPos = isSent ? 2u : rawPfx;
        uint pfxNeg = pfxPos ^ 1u;
        uint sha[8];
        for (uint v = 0u; v < 6u; v++) {
            sha256_33((v & 1u) ? pfxNeg : pfxPos, curX, sha);
            if (v == 0u || (v == 1u && isSent)) {
                rmd160_zf_chain_exact(sha, chainMask, chainH160, numTargets, tid, step, dispIdx, outHit);
            }
            if (v != 0u || isSent) {
                rmd160_zf_bloom(sha, bloom, tid, step | ((v == 0u ? 1u : v) << 12u), dispIdx, bloomHits);
            }
            if (v == 1u || v == 3u) curX = fe_mul(curX, beta);
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s4_chain_hyb_6x_p2sh(
    __global const uint2* outXBuf, __global const uchar* outParBuf,
    __constant const uint* chainMask, __constant const uint* chainH160,
    __global const uint* bloom, __global volatile uint* outHit, __global volatile uint* bloomHits,
    const uint numThreads, const uint stepsPerThread, const uint dispIdx, const uint numTargets
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe beta = fe_get_beta();
    for (uint step = 0u; step < stepsPerThread; step++) {
        fe curX = polaris_load_u2(outXBuf, step, waveId, numWaves, lane);
        uint rawPfx = (uint)outParBuf[step * numThreads + tid];
        uint isSent = (rawPfx >= 4u) ? 1u : 0u;
        uint pfxPos = isSent ? 2u : rawPfx;
        uint pfxNeg = pfxPos ^ 1u;
        uint sha[8];
        for (uint v = 0u; v < 6u; v++) {
            sha256_33((v & 1u) ? pfxNeg : pfxPos, curX, sha);
            if (v == 0u || (v == 1u && isSent)) {
                rmd160_zf_chain_exact(sha, chainMask, chainH160, numTargets, tid, step, dispIdx, outHit);
            }
            if (v != 0u || isSent) {
                ripemd160_check_bloom_p2sh(sha, bloom, tid, step | ((v == 0u ? 1u : v) << 12u), dispIdx, bloomHits, 1u);
            }
            if (v == 1u || v == 3u) curX = fe_mul(curX, beta);
        }
    }
}

// =========================================================================
// POLARIS-TOTAL TURBO UPGRADE:
// 1) POLARIS-KANG-V3 (LDS=0B, -90% spill, ~1.7x faster Kangaroo & Multi-Target Rho #140-#160!)
// 2) POLARIS-BSGS-LEAN (LDS=0B, PRIV_SPILL=0B, X-only, ~2.25x faster BSGS!)
// 3) POLARIS-SHIFT (LDS=0B, PRIV_SPILL=0B, replaces spilled sirius_shift_anchors_64!)
// =========================================================================
__attribute__((noinline))
void fe_inv_polaris_buf(__global uint* prodBuf, uint lastKid, uint totalKangs) {
    fe x;
    #pragma unroll
    for (int i = 0; i < 8; i++) x.v[i] = prodBuf[(uint)i * totalKangs + lastKid];
    fe r = fe_inv_polaris(x);
    #pragma unroll
    for (int i = 0; i < 8; i++) prodBuf[(uint)i * totalKangs + lastKid] = r.v[i];
}

__attribute__((noinline))
void polaris_kang_fwd_ni(
    __global const uint* kangX, __global const uint* kangHerd, __global const uint* kJumpX,
    __global uint* prodBuf, __global uchar* jIdxBuf,
    uint tid, uint numThreads, uint kPerThread, uint totalKangs, uint useSotaNeg, uint useKronecker
) {
    fe run = fe_one();
    for (uint k = 0u; k < kPerThread; k++) {
        uint kid = k * numThreads + tid;
        fe px;
        #pragma unroll
        for (int i = 0; i < 8; i++) px.v[i] = kangX[(uint)i * totalKangs + kid];
        uint ji = (useKronecker != 0u)
            ? (uint)((((ulong)px.v[0] * 0x6A09E667F3BCC908UL + ((ulong)px.v[1] * 0xF3BCC908UL << 32)) >> 58) & 63UL)
            : (px.v[0] & 63u);
        if (useSotaNeg != 0u && (kangHerd[kid] & 0x80000000u) != 0u) ji = (ji + 1u) & 63u;
        jIdxBuf[kid] = (uchar)ji;
        fe jx;
        uint jb = ji * 8u;
        #pragma unroll
        for (int i = 0; i < 8; i++) jx.v[i] = kJumpX[jb + (uint)i];
        fe dx = fe_sub32(jx, px);
        if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
        run = (k == 0u) ? dx : fe_mul(run, dx);
        #pragma unroll
        for (int i = 0; i < 8; i++) prodBuf[(uint)i * totalKangs + kid] = run.v[i];
    }
}

__attribute__((noinline))
void polaris_kang_bwd_ni(
    __global uint* kangX, __global uint* kangY, __global uint* kangDist, __global uint* kangHerd,
    __global const uint* kJumpX, __global const uint* kJumpY, __global const uint* kJumpDist,
    __global const uint* prodBuf, __global const uchar* jIdxBuf, __global volatile uint* dpOut,
    uint tid, uint numThreads, uint kPerThread, uint totalKangs,
    uint dpMaskLo, uint dpMaskHi, uint useSotaNeg, uint useKronecker
) {
    uint lastKid = (kPerThread - 1u) * numThreads + tid;
    fe inv;
    #pragma unroll
    for (int i = 0; i < 8; i++) inv.v[i] = prodBuf[(uint)i * totalKangs + lastKid];
    for (int kIdx = (int)kPerThread - 1; kIdx >= 0; kIdx--) {
        uint k = (uint)kIdx;
        uint kid = k * numThreads + tid;
        uint ji = (uint)jIdxBuf[kid];
        uint jb = ji * 8u;
        fe px, jx;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            px.v[i] = kangX[(uint)i * totalKangs + kid];
            jx.v[i] = kJumpX[jb + (uint)i];
        }
        fe invDx;
        if (k == 0u) {
            invDx = inv;
        } else {
            uint prevKid = (k - 1u) * numThreads + tid;
            fe prevP;
            #pragma unroll
            for (int i = 0; i < 8; i++) prevP.v[i] = prodBuf[(uint)i * totalKangs + prevKid];
            invDx = fe_mul(inv, prevP);
            fe dx = fe_sub32(jx, px);
            if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
            inv = fe_mul(inv, dx);
        }
        fe py, jy;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            py.v[i] = kangY[(uint)i * totalKangs + kid];
            jy.v[i] = kJumpY[jb + (uint)i];
        }
        int isNeg = (useSotaNeg != 0u) && ((py.v[0] & 1u) != 0u);
        fe dy;
        if (isNeg) {
            fe sumY = fe_add32(jy, py);
            fe zp;
            zp.v[0] = 0xFFFFFC2Fu; zp.v[1] = 0xFFFFFFFEu; zp.v[2] = 0xFFFFFFFFu; zp.v[3] = 0xFFFFFFFFu;
            zp.v[4] = 0xFFFFFFFFu; zp.v[5] = 0xFFFFFFFFu; zp.v[6] = 0xFFFFFFFFu; zp.v[7] = 0xFFFFFFFFu;
            dy = fe_sub32(zp, sumY);
        } else {
            dy = fe_sub32(jy, py);
        }
        fe lam = fe_mul(dy, invDx);
        fe nx = fe_sub32(fe_sqr_fast(lam), fe_add32(px, jx));
        fe ny = fe_sub32(fe_mul(lam, fe_sub32(px, nx)), py);
        uint nx0 = nx.v[0], nx1 = nx.v[1], nx2 = nx.v[2], ny0 = ny.v[0];
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint idx = (uint)i * totalKangs + kid;
            kangX[idx] = nx.v[i];
            kangY[idx] = ny.v[i];
        }
        if (isNeg) {
            uint bw = 0u;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint idx = (uint)i * totalKangs + kid;
                uint a = kangDist[idx]; uint b = kJumpDist[jb + (uint)i];
                uint d1 = a - b; uint b1 = (a < b) ? 1u : 0u;
                uint d2 = d1 - bw; uint b2 = (d1 < bw) ? 1u : 0u;
                kangDist[idx] = d2; bw = b1 | b2;
            }
        } else {
            uint cy = 0u;
            #pragma unroll
            for (int i = 0; i < 8; i++) {
                uint idx = (uint)i * totalKangs + kid;
                uint a = kangDist[idx]; uint b = kJumpDist[jb + (uint)i];
                uint s1 = a + b; uint c1 = (s1 < a) ? 1u : 0u;
                uint s2 = s1 + cy; uint c2 = (s2 < s1) ? 1u : 0u;
                kangDist[idx] = s2; cy = c1 | c2;
            }
        }
        uint meta = kangHerd[kid];
        uint dpLo = (nx0 >> 6u) | (nx1 << 26u);
        uint dpHi = (nx1 >> 6u) | (nx2 << 26u);
        int isDp = ((dpLo & dpMaskLo) == 0u && (dpHi & dpMaskHi) == 0u);
        if (isDp) {
            uint slot = atomic_inc(&dpOut[0]);
            if (slot < 32768u) {
                uint ob = 1u + slot * 17u;
                dpOut[ob] = (useSotaNeg != 0u) ? (meta & 0x3Fu) : meta;
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint idx = (uint)i * totalKangs + kid;
                    dpOut[ob + 1u + (uint)i] = kangX[idx];
                    dpOut[ob + 9u + (uint)i] = kangDist[idx];
                }
            }
        }
        if (useSotaNeg != 0u) {
            uint nextJi = (useKronecker != 0u)
                ? (uint)((((ulong)nx0 * 0x6A09E667F3BCC908UL + ((ulong)nx1 * 0xF3BCC908UL << 32)) >> 58) & 63UL)
                : (nx0 & 63u);
            uint nextNeg = (ny0 & 1u);
            uint curSym = ((isNeg ? 1u : 0u) << 6u) | ji;
            uint nxtSym = (nextNeg << 6u) | nextJi;
            uint escNxtSym = (nextNeg << 6u) | ((nextJi + 1u) & 63u);
            uint p1 = (meta >> 6u) & 0x7Fu;
            uint p2 = (meta >> 13u) & 0x7Fu;
            uint hist = (meta >> 20u) & 3u;
            int is2Cycle = (nxtSym == (curSym ^ 0x40u));
            int is4Cycle = (hist >= 2u) && (curSym == (p2 ^ 0x40u)) && (escNxtSym != (p1 ^ 0x40u)) && (escNxtSym != (curSym ^ 0x40u));
            uint doEsc = (is2Cycle || is4Cycle) ? 1u : 0u;
            uint newHist = (hist >= 1u) ? 2u : 1u;
            kangHerd[kid] = (doEsc << 31u) | (newHist << 20u) | (p1 << 13u) | (curSym << 6u) | (meta & 0x3Fu);
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_kang_v3(
    __global uint* kangX, __global uint* kangY, __global uint* kangDist, __global uint* kangHerd,
    __global const uint* kJumpX, __global const uint* kJumpY, __global const uint* kJumpDist,
    __global uint* prodBuf, __global uchar* jIdxBuf, __global volatile uint* dpOut,
    const uint numThreads, const uint kPerThread, const uint stepsPerDispatch,
    const uint dpMaskLo, const uint dpMaskHi, const uint useSotaNeg, const uint useKronecker
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint totalKangs = numThreads * kPerThread;
    uint lastKid = (kPerThread - 1u) * numThreads + tid;
    for (uint step = 0u; step < stepsPerDispatch; step++) {
        polaris_kang_fwd_ni(kangX, kangHerd, kJumpX, prodBuf, jIdxBuf, tid, numThreads, kPerThread, totalKangs, useSotaNeg, useKronecker);
        fe_inv_polaris_buf(prodBuf, lastKid, totalKangs);
        polaris_kang_bwd_ni(kangX, kangY, kangDist, kangHerd, kJumpX, kJumpY, kJumpDist, prodBuf, jIdxBuf, dpOut, tid, numThreads, kPerThread, totalKangs, dpMaskLo, dpMaskHi, useSotaNeg, useKronecker);
    }
}

inline int bsgs_bloom_hit2(__global const uint* bloom, uint lo32, uint hi32, uint l2Mask) {
    uint g1 = lo32 ^ (hi32 * 0x9E3779B1u);
    uint g2 = hi32 ^ (lo32 * 0x85EBCA6Bu);
    uint bm1 = (1u << (g1 >> 27u)) | (1u << (g2 >> 27u)) | (1u << ((g2 >> 22u) & 31u)) | (1u << ((g1 >> 22u) & 31u));
    if ((bloom[g1 & 0x7FFFFu] & bm1) != bm1) return 0;
    if (l2Mask == 0u) return 1;
    uint g3 = (lo32 * 0xC2B2AE35u) ^ (hi32 * 0x27D4EB2Fu);
    uint g4 = (hi32 * 0x165667B1u) ^ (lo32 * 0x9E3779B9u);
    uint bm2 = (1u << (g3 >> 27u)) | (1u << (g4 >> 27u)) | (1u << ((g3 >> 22u) & 31u)) | (1u << ((g4 >> 22u) & 31u)) | (1u << ((g4 >> 17u) & 31u));
    return ((bloom[524288u + (g3 & l2Mask)] & bm2) == bm2);
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s3_bsgs_lean(
    __global uint* ptX,
    __global uint* ptY,
    __constant const uint* jumpX,
    __constant const uint* jumpY,
    __global const uint2* prodBuf,
    __global const uint* invBuf,
    __global const uint* bloom,
    __global volatile uint* outHit,
    const uint numThreads,
    const uint halfSteps,
    const uint dispIdx,
    const uint l2Mask
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;

    fe cx, cy, invAll;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idxSoA = (uint)i * numThreads + tid;
        cx.v[i] = ptX[idxSoA];
        cy.v[i] = ptY[idxSoA];
        invAll.v[i] = invBuf[idxSoA];
    }

    {
        uint isZ = ((cx.v[0]|cx.v[1]|cx.v[2]|cx.v[3]|cx.v[4]|cx.v[5]|cx.v[6]|cx.v[7]) == 0u);
        if (isZ || bsgs_bloom_hit2(bloom, cx.v[0], cx.v[1], l2Mask)) {
            uint slot = atomic_inc(&outHit[0]);
            if (slot < 256u) {
                uint ob = 1u + slot * 3u;
                outHit[ob] = tid; outHit[ob + 1u] = halfSteps; outHit[ob + 2u] = dispIdx;
            }
        }
    }

    for (int sIdx = (int)halfSteps; sIdx >= 0; sIdx--) {
        uint s = (uint)sIdx;
        fe jx = polaris_load_jc(jumpX, s);
        fe invDx;
        int dxZ = 0;
        if (s == 0u) {
            fe dx0 = fe_sub32(jx, cx);
            dxZ = ((dx0.v[0]|dx0.v[1]|dx0.v[2]|dx0.v[3]|dx0.v[4]|dx0.v[5]|dx0.v[6]|dx0.v[7]) == 0u);
            invDx = invAll;
        } else {
            fe prevP = polaris_load_u2(prodBuf, s - 1u, waveId, numWaves, lane);
            invDx = fe_mul_u32(invAll, prevP);
            fe dx = fe_sub32(jx, cx);
            dxZ = ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u);
            if (dxZ) dx.v[0] = 1u;
            invAll = fe_mul_u32(invAll, dx);
        }

        fe jy = polaris_load_jc(jumpY, s);
        fe cxJx = fe_add32(cx, jx);
        int sgMax = (s == halfSteps) ? 1 : 2;
        for (int sg = 0; sg < sgMax; sg++) {
            fe dy = (sg == 0) ? fe_sub32(jy, cy) : fe_add32(jy, cy);
            fe lam = fe_mul_u32(dy, invDx);
            fe nx = fe_sub32(fe_sqr_fast(lam), cxJx);
            if (s == halfSteps) {
                fe ny = fe_sub32(fe_mul_u32(lam, fe_sub32(cx, nx)), cy);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint idxSoA = (uint)i * numThreads + tid;
                    ptX[idxSoA] = nx.v[i];
                    ptY[idxSoA] = ny.v[i];
                }
            } else {
                if (dxZ || bsgs_bloom_hit2(bloom, nx.v[0], nx.v[1], l2Mask)) {
                    uint slot = atomic_inc(&outHit[0]);
                    if (slot < 256u) {
                        uint ob = 1u + slot * 3u;
                        outHit[ob] = tid;
                        outHit[ob + 1u] = (sg == 0) ? (halfSteps + s + 1u) : (halfSteps - 1u - s);
                        outHit[ob + 2u] = dispIdx;
                    }
                }
            }
        }
    }
}

// =========================================================================
// SIRIUS GPU MEGA-BSGS ENGINE (100% GPU BABY TABLE + 5-LAYER 1-BUF BLOOM + GPU RESOLVER)
// M up to 134,217,728 (S=268.4M, 256x stride, ~83 Pkey/s on RX 580, FP=2.86e-12, 0B spill!)
// Single buffer layout (totalWords = 2 * l1Words, qWords = l1Words >> 2):
//   [0 .. l1Words-1]                   : L1 (6 bits, lambda=0.5 -> 99.978% reject on 1 DRAM read!)
//   [l1Words + k*qWords .. +qWords-1]  : L2..L5 (9 bits each, k=0..3, combined FP=2.86e-12!)
// =========================================================================
inline void mega_bloom_insert(
    __global uint* bloom, uint x0, uint x1, uint x2, uint x3,
    uint l1Words, uint l1Mask, uint qWords, uint qMask
) {
    uint h1 = x0 ^ (x1 * 0x9E3779B1u);
    uint h2 = x1 ^ (x2 * 0x85EBCA6Bu);
    uint m1 = (1u << (h1 >> 27u)) | (1u << ((h1 >> 22u) & 31u)) | (1u << ((h1 >> 17u) & 31u))
            | (1u << (h2 >> 27u)) | (1u << ((h2 >> 22u) & 31u)) | (1u << ((h2 >> 17u) & 31u));
    atomic_or(&bloom[(h1 ^ (h2 * 0xC2B2AE35u)) & l1Mask], m1);

    uint a2 = (x0 * 0xC2B2AE35u) ^ (x2 * 0x27D4EB2Fu) ^ x3;
    uint b2 = (x1 * 0x165667B1u) ^ (x3 * 0x9E3779B9u) ^ x0;
    uint m2 = (1u << (a2 >> 27u)) | (1u << ((a2 >> 22u) & 31u)) | (1u << ((a2 >> 17u) & 31u)) | (1u << ((a2 >> 12u) & 31u)) | (1u << ((a2 >> 7u) & 31u))
            | (1u << (b2 >> 27u)) | (1u << ((b2 >> 22u) & 31u)) | (1u << ((b2 >> 17u) & 31u)) | (1u << ((b2 >> 12u) & 31u));
    atomic_or(&bloom[l1Words + ((a2 ^ (b2 * 0x27D4EB2Fu)) & qMask)], m2);

    uint a3 = (x2 * 0x7FEB352Du) ^ (x3 * 0x846CA68Bu) ^ x1;
    uint b3 = (x3 * 0x045D9F3Bu) ^ (x0 * 0x1B873593u) ^ x2;
    uint m3 = (1u << (a3 >> 27u)) | (1u << ((a3 >> 22u) & 31u)) | (1u << ((a3 >> 17u) & 31u)) | (1u << ((a3 >> 12u) & 31u)) | (1u << ((a3 >> 7u) & 31u))
            | (1u << (b3 >> 27u)) | (1u << ((b3 >> 22u) & 31u)) | (1u << ((b3 >> 17u) & 31u)) | (1u << ((b3 >> 12u) & 31u));
    atomic_or(&bloom[l1Words + qWords + ((a3 ^ (b3 * 0x165667B1u)) & qMask)], m3);

    uint a4 = (x3 * 0xCC9E2D51u) ^ (x1 * 0x517CC1B7u) ^ x0;
    uint b4 = (x2 * 0x94D049BBu) ^ (x0 * 0xBF58476Du) ^ x3;
    uint m4 = (1u << (a4 >> 27u)) | (1u << ((a4 >> 22u) & 31u)) | (1u << ((a4 >> 17u) & 31u)) | (1u << ((a4 >> 12u) & 31u)) | (1u << ((a4 >> 7u) & 31u))
            | (1u << (b4 >> 27u)) | (1u << ((b4 >> 22u) & 31u)) | (1u << ((b4 >> 17u) & 31u)) | (1u << ((b4 >> 12u) & 31u));
    atomic_or(&bloom[l1Words + (qWords << 1u) + ((a4 ^ (b4 * 0x85EBCA6Bu)) & qMask)], m4);

    uint a5 = (x1 * 0x6A09E667u) ^ (x0 * 0xBB67AE85u) ^ x2;
    uint b5 = (x0 * 0x3C6EF372u) ^ (x3 * 0xA54FF53Au) ^ x1;
    uint m5 = (1u << (a5 >> 27u)) | (1u << ((a5 >> 22u) & 31u)) | (1u << ((a5 >> 17u) & 31u)) | (1u << ((a5 >> 12u) & 31u)) | (1u << ((a5 >> 7u) & 31u))
            | (1u << (b5 >> 27u)) | (1u << ((b5 >> 22u) & 31u)) | (1u << ((b5 >> 17u) & 31u)) | (1u << ((b5 >> 12u) & 31u));
    atomic_or(&bloom[l1Words + qWords * 3u + ((a5 ^ (b5 * 0x9E3779B1u)) & qMask)], m5);
}

inline int mega_bloom_query(
    __global const uint* bloom, uint x0, uint x1, uint x2, uint x3,
    uint l1Words, uint l1Mask, uint qWords, uint qMask
) {
    uint h1 = x0 ^ (x1 * 0x9E3779B1u);
    uint h2 = x1 ^ (x2 * 0x85EBCA6Bu);
    uint m1 = (1u << (h1 >> 27u)) | (1u << ((h1 >> 22u) & 31u)) | (1u << ((h1 >> 17u) & 31u))
            | (1u << (h2 >> 27u)) | (1u << ((h2 >> 22u) & 31u)) | (1u << ((h2 >> 17u) & 31u));
    if ((bloom[(h1 ^ (h2 * 0xC2B2AE35u)) & l1Mask] & m1) != m1) return 0;

    uint a2 = (x0 * 0xC2B2AE35u) ^ (x2 * 0x27D4EB2Fu) ^ x3;
    uint b2 = (x1 * 0x165667B1u) ^ (x3 * 0x9E3779B9u) ^ x0;
    uint m2 = (1u << (a2 >> 27u)) | (1u << ((a2 >> 22u) & 31u)) | (1u << ((a2 >> 17u) & 31u)) | (1u << ((a2 >> 12u) & 31u)) | (1u << ((a2 >> 7u) & 31u))
            | (1u << (b2 >> 27u)) | (1u << ((b2 >> 22u) & 31u)) | (1u << ((b2 >> 17u) & 31u)) | (1u << ((b2 >> 12u) & 31u));
    if ((bloom[l1Words + ((a2 ^ (b2 * 0x27D4EB2Fu)) & qMask)] & m2) != m2) return 0;

    uint a3 = (x2 * 0x7FEB352Du) ^ (x3 * 0x846CA68Bu) ^ x1;
    uint b3 = (x3 * 0x045D9F3Bu) ^ (x0 * 0x1B873593u) ^ x2;
    uint m3 = (1u << (a3 >> 27u)) | (1u << ((a3 >> 22u) & 31u)) | (1u << ((a3 >> 17u) & 31u)) | (1u << ((a3 >> 12u) & 31u)) | (1u << ((a3 >> 7u) & 31u))
            | (1u << (b3 >> 27u)) | (1u << ((b3 >> 22u) & 31u)) | (1u << ((b3 >> 17u) & 31u)) | (1u << ((b3 >> 12u) & 31u));
    if ((bloom[l1Words + qWords + ((a3 ^ (b3 * 0x165667B1u)) & qMask)] & m3) != m3) return 0;

    uint a4 = (x3 * 0xCC9E2D51u) ^ (x1 * 0x517CC1B7u) ^ x0;
    uint b4 = (x2 * 0x94D049BBu) ^ (x0 * 0xBF58476Du) ^ x3;
    uint m4 = (1u << (a4 >> 27u)) | (1u << ((a4 >> 22u) & 31u)) | (1u << ((a4 >> 17u) & 31u)) | (1u << ((a4 >> 12u) & 31u)) | (1u << ((a4 >> 7u) & 31u))
            | (1u << (b4 >> 27u)) | (1u << ((b4 >> 22u) & 31u)) | (1u << ((b4 >> 17u) & 31u)) | (1u << ((b4 >> 12u) & 31u));
    if ((bloom[l1Words + (qWords << 1u) + ((a4 ^ (b4 * 0x85EBCA6Bu)) & qMask)] & m4) != m4) return 0;

    uint a5 = (x1 * 0x6A09E667u) ^ (x0 * 0xBB67AE85u) ^ x2;
    uint b5 = (x0 * 0x3C6EF372u) ^ (x3 * 0xA54FF53Au) ^ x1;
    uint m5 = (1u << (a5 >> 27u)) | (1u << ((a5 >> 22u) & 31u)) | (1u << ((a5 >> 17u) & 31u)) | (1u << ((a5 >> 12u) & 31u)) | (1u << ((a5 >> 7u) & 31u))
            | (1u << (b5 >> 27u)) | (1u << ((b5 >> 22u) & 31u)) | (1u << ((b5 >> 17u) & 31u)) | (1u << ((b5 >> 12u) & 31u));
    return ((bloom[l1Words + qWords * 3u + ((a5 ^ (b5 * 0x9E3779B1u)) & qMask)] & m5) == m5);
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_zero_u32(__global uint4* buf, const uint numVec4) {
    uint gid = get_global_id(0);
    uint stride = get_global_size(0);
    uint4 z = (uint4)(0u, 0u, 0u, 0u);
    for (uint i = gid; i < numVec4; i += stride) buf[i] = z;
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_bsgs_build_mega(
    __global uint* ptX, __global uint* ptY,
    __constant const uint* jumpX, __constant const uint* jumpY,
    __global const uint2* prodBuf, __global const uint* invBuf,
    __global uint* megaBloom,
    const uint numThreads, const uint halfSteps,
    const uint baseBaby, const uint maxBaby,
    const uint l1Words, const uint l1Mask, const uint qWords, const uint qMask
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    uint steps = halfSteps * 2u + 1u;
    uint tBase = baseBaby + tid * steps;

    fe cx, cy, invAll;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        cx.v[i] = ptX[idx]; cy.v[i] = ptY[idx]; invAll.v[i] = invBuf[idx];
    }

    if (tBase + halfSteps <= maxBaby) {
        mega_bloom_insert(megaBloom, cx.v[0], cx.v[1], cx.v[2], cx.v[3], l1Words, l1Mask, qWords, qMask);
    }

    for (int sIdx = (int)halfSteps; sIdx >= 0; sIdx--) {
        uint s = (uint)sIdx;
        fe jx = polaris_load_jc(jumpX, s);
        fe invDx;
        if (s == 0u) {
            invDx = invAll;
        } else {
            fe prevP = polaris_load_u2(prodBuf, s - 1u, waveId, numWaves, lane);
            invDx = fe_mul_u32(invAll, prevP);
            fe dx = fe_sub32(jx, cx);
            if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
            invAll = fe_mul_u32(invAll, dx);
        }
        fe jy = polaris_load_jc(jumpY, s);
        fe cxJx = fe_add32(cx, jx);
        int sgMax = (s == halfSteps) ? 1 : 2;
        for (int sg = 0; sg < sgMax; sg++) {
            fe dy = (sg == 0) ? fe_sub32(jy, cy) : fe_add32(jy, cy);
            fe lam = fe_mul_u32(dy, invDx);
            fe nx = fe_sub32(fe_sqr_fast(lam), cxJx);
            if (s == halfSteps) {
                fe ny = fe_sub32(fe_mul_u32(lam, fe_sub32(cx, nx)), cy);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint idx = (uint)i * numThreads + tid;
                    ptX[idx] = nx.v[i]; ptY[idx] = ny.v[i];
                }
            } else {
                uint stepOff = (sg == 0) ? (halfSteps + s + 1u) : (halfSteps - 1u - s);
                if (tBase + stepOff <= maxBaby) {
                    mega_bloom_insert(megaBloom, nx.v[0], nx.v[1], nx.v[2], nx.v[3], l1Words, l1Mask, qWords, qMask);
                }
            }
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s3_bsgs_mega(
    __global uint* ptX, __global uint* ptY,
    __constant const uint* jumpX, __constant const uint* jumpY,
    __global const uint2* prodBuf, __global const uint* invBuf,
    __global const uint* megaBloom, __global volatile uint* outHit,
    const uint numThreads, const uint halfSteps, const uint dispIdx,
    const uint l1Words, const uint l1Mask, const uint qWords, const uint qMask
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;

    fe cx, cy, invAll;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        cx.v[i] = ptX[idx]; cy.v[i] = ptY[idx]; invAll.v[i] = invBuf[idx];
    }

    {
        uint isZ = ((cx.v[0]|cx.v[1]|cx.v[2]|cx.v[3]|cx.v[4]|cx.v[5]|cx.v[6]|cx.v[7]) == 0u);
        if (isZ || mega_bloom_query(megaBloom, cx.v[0], cx.v[1], cx.v[2], cx.v[3], l1Words, l1Mask, qWords, qMask)) {
            uint slot = atomic_inc(&outHit[0]);
            if (slot < 256u) {
                uint ob = 1u + slot * 3u;
                outHit[ob] = tid; outHit[ob + 1u] = halfSteps; outHit[ob + 2u] = dispIdx;
            }
        }
    }

    for (int sIdx = (int)halfSteps; sIdx >= 0; sIdx--) {
        uint s = (uint)sIdx;
        fe jx = polaris_load_jc(jumpX, s);
        fe invDx;
        int dxZ = 0;
        if (s == 0u) {
            fe dx0 = fe_sub32(jx, cx);
            dxZ = ((dx0.v[0]|dx0.v[1]|dx0.v[2]|dx0.v[3]|dx0.v[4]|dx0.v[5]|dx0.v[6]|dx0.v[7]) == 0u);
            invDx = invAll;
        } else {
            fe prevP = polaris_load_u2(prodBuf, s - 1u, waveId, numWaves, lane);
            invDx = fe_mul_u32(invAll, prevP);
            fe dx = fe_sub32(jx, cx);
            dxZ = ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u);
            if (dxZ) dx.v[0] = 1u;
            invAll = fe_mul_u32(invAll, dx);
        }
        fe jy = polaris_load_jc(jumpY, s);
        fe cxJx = fe_add32(cx, jx);
        int sgMax = (s == halfSteps) ? 1 : 2;
        for (int sg = 0; sg < sgMax; sg++) {
            fe dy = (sg == 0) ? fe_sub32(jy, cy) : fe_add32(jy, cy);
            fe lam = fe_mul_u32(dy, invDx);
            fe nx = fe_sub32(fe_sqr_fast(lam), cxJx);
            if (s == halfSteps) {
                fe ny = fe_sub32(fe_mul_u32(lam, fe_sub32(cx, nx)), cy);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint idx = (uint)i * numThreads + tid;
                    ptX[idx] = nx.v[i]; ptY[idx] = ny.v[i];
                }
            } else {
                if (dxZ || mega_bloom_query(megaBloom, nx.v[0], nx.v[1], nx.v[2], nx.v[3], l1Words, l1Mask, qWords, qMask)) {
                    uint slot = atomic_inc(&outHit[0]);
                    if (slot < 256u) {
                        uint ob = 1u + slot * 3u;
                        outHit[ob] = tid;
                        outHit[ob + 1u] = (sg == 0) ? (halfSteps + s + 1u) : (halfSteps - 1u - s);
                        outHit[ob + 2u] = dispIdx;
                    }
                }
            }
        }
    }
}

// =========================================================================
// SIRIUS GPU SPLIT-BUFFER ULTRA-BSGS ENGINE (v228)
// L1 (512 MB, 4 bits/item, FP_L1=0.25%) + L2..L5 (2,048 MB = 4x512 MB, 8 bits/item each)
// Total VRAM = M * 10 bytes (2,560 MB for M=268,435,456, S=536,870,913, FP=3.9e-16!)
// Stays under Windows WDDM ~2.8-3.0 GB fast-GDDR5 threshold on RX 580 8 GB!
// =========================================================================
inline void split_bloom_insert(
    __global uint* l1Buf, __global uint* l2Buf,
    uint x0, uint x1, uint x2, uint x3,
    uint l1Mask, uint qWords, uint qMask
) {
    uint g1 = x0 ^ (x1 * 0x9E3779B1u) ^ (x2 * 0x85EBCA6Bu);
    uint g2 = x1 ^ (x2 * 0xC2B2AE35u) ^ (x3 * 0x27D4EB2Fu);
    uint m1 = (1u << (g2 >> 27u)) | (1u << ((g2 >> 22u) & 31u)) | (1u << ((g2 >> 17u) & 31u)) | (1u << ((g2 >> 12u) & 31u));
    atomic_or(&l1Buf[g1 & l1Mask], m1);

    uint a2 = (x0 * 0x27D4EB2Fu) ^ (x3 * 0x165667B1u) ^ x2;
    uint b2 = (x2 * 0x9E3779B9u) ^ (x1 * 0x85EBCA77u) ^ x0;
    uint m2 = (1u << (a2 >> 27u)) | (1u << ((a2 >> 22u) & 31u)) | (1u << ((a2 >> 17u) & 31u)) | (1u << ((a2 >> 12u) & 31u))
            | (1u << (b2 >> 27u)) | (1u << ((b2 >> 22u) & 31u)) | (1u << ((b2 >> 17u) & 31u)) | (1u << ((b2 >> 12u) & 31u));
    atomic_or(&l2Buf[(a2 ^ (b2 * 0xC2B2AE3Du)) & qMask], m2);

    uint a3 = (x1 * 0xC2B2AE3Du) ^ (x0 * 0x165667B1u) ^ x3;
    uint b3 = (x3 * 0x85EBCA6Bu) ^ (x2 * 0x9E3779B1u) ^ x1;
    uint m3 = (1u << (a3 >> 27u)) | (1u << ((a3 >> 22u) & 31u)) | (1u << ((a3 >> 17u) & 31u)) | (1u << ((a3 >> 12u) & 31u))
            | (1u << (b3 >> 27u)) | (1u << ((b3 >> 22u) & 31u)) | (1u << ((b3 >> 17u) & 31u)) | (1u << ((b3 >> 12u) & 31u));
    atomic_or(&l2Buf[qWords + ((a3 ^ (b3 * 0x27D4EB2Fu)) & qMask)], m3);

    uint a4 = (x2 * 0x165667B1u) ^ (x1 * 0x27D4EB2Fu) ^ x0;
    uint b4 = (x0 * 0xC2B2AE35u) ^ (x3 * 0x9E3779B9u) ^ x2;
    uint m4 = (1u << (a4 >> 27u)) | (1u << ((a4 >> 22u) & 31u)) | (1u << ((a4 >> 17u) & 31u)) | (1u << ((a4 >> 12u) & 31u))
            | (1u << (b4 >> 27u)) | (1u << ((b4 >> 22u) & 31u)) | (1u << ((b4 >> 17u) & 31u)) | (1u << ((b4 >> 12u) & 31u));
    atomic_or(&l2Buf[(qWords << 1u) + ((a4 ^ (b4 * 0x85EBCA6Bu)) & qMask)], m4);

    uint a5 = (x3 * 0x9E3779B1u) ^ (x2 * 0xC2B2AE3Du) ^ x1;
    uint b5 = (x1 * 0x27D4EB2Fu) ^ (x0 * 0x165667B1u) ^ x3;
    uint m5 = (1u << (a5 >> 27u)) | (1u << ((a5 >> 22u) & 31u)) | (1u << ((a5 >> 17u) & 31u)) | (1u << ((a5 >> 12u) & 31u))
            | (1u << (b5 >> 27u)) | (1u << ((b5 >> 22u) & 31u)) | (1u << ((b5 >> 17u) & 31u)) | (1u << ((b5 >> 12u) & 31u));
    atomic_or(&l2Buf[qWords * 3u + ((a5 ^ (b5 * 0x9E3779B1u)) & qMask)], m5);
}

inline int split_bloom_query(
    __global const uint* l1Buf, __global const uint* l2Buf,
    uint x0, uint x1, uint x2, uint x3,
    uint l1Mask, uint qWords, uint qMask
) {
    uint g1 = x0 ^ (x1 * 0x9E3779B1u) ^ (x2 * 0x85EBCA6Bu);
    uint g2 = x1 ^ (x2 * 0xC2B2AE35u) ^ (x3 * 0x27D4EB2Fu);
    uint m1 = (1u << (g2 >> 27u)) | (1u << ((g2 >> 22u) & 31u)) | (1u << ((g2 >> 17u) & 31u)) | (1u << ((g2 >> 12u) & 31u));
    if ((l1Buf[g1 & l1Mask] & m1) != m1) return 0;

    uint a2 = (x0 * 0x27D4EB2Fu) ^ (x3 * 0x165667B1u) ^ x2;
    uint b2 = (x2 * 0x9E3779B9u) ^ (x1 * 0x85EBCA77u) ^ x0;
    uint m2 = (1u << (a2 >> 27u)) | (1u << ((a2 >> 22u) & 31u)) | (1u << ((a2 >> 17u) & 31u)) | (1u << ((a2 >> 12u) & 31u))
            | (1u << (b2 >> 27u)) | (1u << ((b2 >> 22u) & 31u)) | (1u << ((b2 >> 17u) & 31u)) | (1u << ((b2 >> 12u) & 31u));
    if ((l2Buf[(a2 ^ (b2 * 0xC2B2AE3Du)) & qMask] & m2) != m2) return 0;

    uint a3 = (x1 * 0xC2B2AE3Du) ^ (x0 * 0x165667B1u) ^ x3;
    uint b3 = (x3 * 0x85EBCA6Bu) ^ (x2 * 0x9E3779B1u) ^ x1;
    uint m3 = (1u << (a3 >> 27u)) | (1u << ((a3 >> 22u) & 31u)) | (1u << ((a3 >> 17u) & 31u)) | (1u << ((a3 >> 12u) & 31u))
            | (1u << (b3 >> 27u)) | (1u << ((b3 >> 22u) & 31u)) | (1u << ((b3 >> 17u) & 31u)) | (1u << ((b3 >> 12u) & 31u));
    if ((l2Buf[qWords + ((a3 ^ (b3 * 0x27D4EB2Fu)) & qMask)] & m3) != m3) return 0;

    uint a4 = (x2 * 0x165667B1u) ^ (x1 * 0x27D4EB2Fu) ^ x0;
    uint b4 = (x0 * 0xC2B2AE35u) ^ (x3 * 0x9E3779B9u) ^ x2;
    uint m4 = (1u << (a4 >> 27u)) | (1u << ((a4 >> 22u) & 31u)) | (1u << ((a4 >> 17u) & 31u)) | (1u << ((a4 >> 12u) & 31u))
            | (1u << (b4 >> 27u)) | (1u << ((b4 >> 22u) & 31u)) | (1u << ((b4 >> 17u) & 31u)) | (1u << ((b4 >> 12u) & 31u));
    if ((l2Buf[(qWords << 1u) + ((a4 ^ (b4 * 0x85EBCA6Bu)) & qMask)] & m4) != m4) return 0;

    uint a5 = (x3 * 0x9E3779B1u) ^ (x2 * 0xC2B2AE3Du) ^ x1;
    uint b5 = (x1 * 0x27D4EB2Fu) ^ (x0 * 0x165667B1u) ^ x3;
    uint m5 = (1u << (a5 >> 27u)) | (1u << ((a5 >> 22u) & 31u)) | (1u << ((a5 >> 17u) & 31u)) | (1u << ((a5 >> 12u) & 31u))
            | (1u << (b5 >> 27u)) | (1u << ((b5 >> 22u) & 31u)) | (1u << ((b5 >> 17u) & 31u)) | (1u << ((b5 >> 12u) & 31u));
    return ((l2Buf[qWords * 3u + ((a5 ^ (b5 * 0x9E3779B1u)) & qMask)] & m5) == m5);
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_bsgs_build_split(
    __global uint* ptX, __global uint* ptY,
    __constant const uint* jumpX, __constant const uint* jumpY,
    __global const uint2* prodBuf, __global const uint* invBuf,
    __global uint* l1Buf, __global uint* l2Buf,
    const uint numThreads, const uint halfSteps,
    const uint baseBaby, const uint maxBaby,
    const uint l1Mask, const uint qWords, const uint qMask
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    uint steps = halfSteps * 2u + 1u;
    uint tBase = baseBaby + tid * steps;

    fe cx, cy, invAll;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        cx.v[i] = ptX[idx]; cy.v[i] = ptY[idx]; invAll.v[i] = invBuf[idx];
    }

    if (tBase + halfSteps <= maxBaby) {
        split_bloom_insert(l1Buf, l2Buf, cx.v[0], cx.v[1], cx.v[2], cx.v[3], l1Mask, qWords, qMask);
    }

    for (int sIdx = (int)halfSteps; sIdx >= 0; sIdx--) {
        uint s = (uint)sIdx;
        fe jx = polaris_load_jc(jumpX, s);
        fe invDx;
        if (s == 0u) {
            invDx = invAll;
        } else {
            fe prevP = polaris_load_u2(prodBuf, s - 1u, waveId, numWaves, lane);
            invDx = fe_mul_u32(invAll, prevP);
            fe dx = fe_sub32(jx, cx);
            if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
            invAll = fe_mul_u32(invAll, dx);
        }
        fe jy = polaris_load_jc(jumpY, s);
        fe cxJx = fe_add32(cx, jx);
        int sgMax = (s == halfSteps) ? 1 : 2;
        for (int sg = 0; sg < sgMax; sg++) {
            fe dy = (sg == 0) ? fe_sub32(jy, cy) : fe_add32(jy, cy);
            fe lam = fe_mul_u32(dy, invDx);
            fe nx = fe_sub32(fe_sqr_fast(lam), cxJx);
            if (s == halfSteps) {
                fe ny = fe_sub32(fe_mul_u32(lam, fe_sub32(cx, nx)), cy);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint idx = (uint)i * numThreads + tid;
                    ptX[idx] = nx.v[i]; ptY[idx] = ny.v[i];
                }
            } else {
                uint stepOff = (sg == 0) ? (halfSteps + s + 1u) : (halfSteps - 1u - s);
                if (tBase + stepOff <= maxBaby) {
                    split_bloom_insert(l1Buf, l2Buf, nx.v[0], nx.v[1], nx.v[2], nx.v[3], l1Mask, qWords, qMask);
                }
            }
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s3_bsgs_split(
    __global uint* ptX, __global uint* ptY,
    __constant const uint* jumpX, __constant const uint* jumpY,
    __global const uint2* prodBuf, __global const uint* invBuf,
    __global const uint* l1Buf, __global const uint* l2Buf,
    __global volatile uint* outHit,
    const uint numThreads, const uint halfSteps, const uint dispIdx,
    const uint l1Mask, const uint qWords, const uint qMask
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;

    fe cx, cy, invAll;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        cx.v[i] = ptX[idx]; cy.v[i] = ptY[idx]; invAll.v[i] = invBuf[idx];
    }

    {
        uint isZ = ((cx.v[0]|cx.v[1]|cx.v[2]|cx.v[3]|cx.v[4]|cx.v[5]|cx.v[6]|cx.v[7]) == 0u);
        if (isZ || split_bloom_query(l1Buf, l2Buf, cx.v[0], cx.v[1], cx.v[2], cx.v[3], l1Mask, qWords, qMask)) {
            uint slot = atomic_inc(&outHit[0]);
            if (slot < 256u) {
                uint ob = 1u + slot * 3u;
                outHit[ob] = tid; outHit[ob + 1u] = halfSteps; outHit[ob + 2u] = dispIdx;
            }
        }
    }

    for (int sIdx = (int)halfSteps; sIdx >= 0; sIdx--) {
        uint s = (uint)sIdx;
        fe jx = polaris_load_jc(jumpX, s);
        fe invDx;
        int dxZ = 0;
        if (s == 0u) {
            fe dx0 = fe_sub32(jx, cx);
            dxZ = ((dx0.v[0]|dx0.v[1]|dx0.v[2]|dx0.v[3]|dx0.v[4]|dx0.v[5]|dx0.v[6]|dx0.v[7]) == 0u);
            invDx = invAll;
        } else {
            fe prevP = polaris_load_u2(prodBuf, s - 1u, waveId, numWaves, lane);
            invDx = fe_mul_u32(invAll, prevP);
            fe dx = fe_sub32(jx, cx);
            dxZ = ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u);
            if (dxZ) dx.v[0] = 1u;
            invAll = fe_mul_u32(invAll, dx);
        }
        fe jy = polaris_load_jc(jumpY, s);
        fe cxJx = fe_add32(cx, jx);
        int sgMax = (s == halfSteps) ? 1 : 2;
        for (int sg = 0; sg < sgMax; sg++) {
            fe dy = (sg == 0) ? fe_sub32(jy, cy) : fe_add32(jy, cy);
            fe lam = fe_mul_u32(dy, invDx);
            fe nx = fe_sub32(fe_sqr_fast(lam), cxJx);
            if (s == halfSteps) {
                fe ny = fe_sub32(fe_mul_u32(lam, fe_sub32(cx, nx)), cy);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint idx = (uint)i * numThreads + tid;
                    ptX[idx] = nx.v[i]; ptY[idx] = ny.v[i];
                }
            } else {
                if (dxZ || split_bloom_query(l1Buf, l2Buf, nx.v[0], nx.v[1], nx.v[2], nx.v[3], l1Mask, qWords, qMask)) {
                    uint slot = atomic_inc(&outHit[0]);
                    if (slot < 256u) {
                        uint ob = 1u + slot * 3u;
                        outHit[ob] = tid;
                        outHit[ob + 1u] = (sg == 0) ? (halfSteps + s + 1u) : (halfSteps - 1u - s);
                        outHit[ob + 2u] = dispIdx;
                    }
                }
            }
        }
    }
}

inline void dual_bloom_insert(
    __global uint* l1Buf, __global uint* l2aBuf, __global uint* l2bBuf,
    uint x0, uint x1, uint x2, uint x3,
    uint l1Mask, uint qWords, uint qMask
) {
    uint g1 = x0 ^ (x1 * 0x9E3779B1u) ^ (x2 * 0x85EBCA6Bu);
    uint g2 = x1 ^ (x2 * 0xC2B2AE35u) ^ (x3 * 0x27D4EB2Fu);
    uint m1 = (1u << (g2 >> 27u)) | (1u << ((g2 >> 22u) & 31u)) | (1u << ((g2 >> 17u) & 31u)) | (1u << ((g2 >> 12u) & 31u));
    atomic_or(&l1Buf[g1 & l1Mask], m1);

    uint a2 = (x0 * 0x27D4EB2Fu) ^ (x3 * 0x165667B1u) ^ x2;
    uint b2 = (x2 * 0x9E3779B9u) ^ (x1 * 0x85EBCA77u) ^ x0;
    uint m2 = (1u << (a2 >> 27u)) | (1u << ((a2 >> 22u) & 31u)) | (1u << ((a2 >> 17u) & 31u)) | (1u << ((a2 >> 12u) & 31u))
            | (1u << (b2 >> 27u)) | (1u << ((b2 >> 22u) & 31u)) | (1u << ((b2 >> 17u) & 31u)) | (1u << ((b2 >> 12u) & 31u));
    atomic_or(&l2aBuf[(a2 ^ (b2 * 0xC2B2AE3Du)) & qMask], m2);

    uint a3 = (x1 * 0xC2B2AE3Du) ^ (x0 * 0x165667B1u) ^ x3;
    uint b3 = (x3 * 0x85EBCA6Bu) ^ (x2 * 0x9E3779B1u) ^ x1;
    uint m3 = (1u << (a3 >> 27u)) | (1u << ((a3 >> 22u) & 31u)) | (1u << ((a3 >> 17u) & 31u)) | (1u << ((a3 >> 12u) & 31u))
            | (1u << (b3 >> 27u)) | (1u << ((b3 >> 22u) & 31u)) | (1u << ((b3 >> 17u) & 31u)) | (1u << ((b3 >> 12u) & 31u));
    atomic_or(&l2aBuf[qWords + ((a3 ^ (b3 * 0x27D4EB2Fu)) & qMask)], m3);

    uint a4 = (x2 * 0x165667B1u) ^ (x1 * 0x27D4EB2Fu) ^ x0;
    uint b4 = (x0 * 0xC2B2AE35u) ^ (x3 * 0x9E3779B9u) ^ x2;
    uint m4 = (1u << (a4 >> 27u)) | (1u << ((a4 >> 22u) & 31u)) | (1u << ((a4 >> 17u) & 31u)) | (1u << ((a4 >> 12u) & 31u))
            | (1u << (b4 >> 27u)) | (1u << ((b4 >> 22u) & 31u)) | (1u << ((b4 >> 17u) & 31u)) | (1u << ((b4 >> 12u) & 31u));
    atomic_or(&l2bBuf[(a4 ^ (b4 * 0x85EBCA6Bu)) & qMask], m4);

    uint a5 = (x3 * 0x9E3779B1u) ^ (x2 * 0xC2B2AE3Du) ^ x1;
    uint b5 = (x1 * 0x27D4EB2Fu) ^ (x0 * 0x165667B1u) ^ x3;
    uint m5 = (1u << (a5 >> 27u)) | (1u << ((a5 >> 22u) & 31u)) | (1u << ((a5 >> 17u) & 31u)) | (1u << ((a5 >> 12u) & 31u))
            | (1u << (b5 >> 27u)) | (1u << ((b5 >> 22u) & 31u)) | (1u << ((b5 >> 17u) & 31u)) | (1u << ((b5 >> 12u) & 31u));
    atomic_or(&l2bBuf[qWords + ((a5 ^ (b5 * 0x9E3779B1u)) & qMask)], m5);
}

inline int dual_bloom_query(
    __global const uint* l1Buf, __global const uint* l2aBuf, __global const uint* l2bBuf,
    uint x0, uint x1, uint x2, uint x3,
    uint l1Mask, uint qWords, uint qMask
) {
    uint g1 = x0 ^ (x1 * 0x9E3779B1u) ^ (x2 * 0x85EBCA6Bu);
    uint g2 = x1 ^ (x2 * 0xC2B2AE35u) ^ (x3 * 0x27D4EB2Fu);
    uint m1 = (1u << (g2 >> 27u)) | (1u << ((g2 >> 22u) & 31u)) | (1u << ((g2 >> 17u) & 31u)) | (1u << ((g2 >> 12u) & 31u));
    if ((l1Buf[g1 & l1Mask] & m1) != m1) return 0;

    uint a2 = (x0 * 0x27D4EB2Fu) ^ (x3 * 0x165667B1u) ^ x2;
    uint b2 = (x2 * 0x9E3779B9u) ^ (x1 * 0x85EBCA77u) ^ x0;
    uint m2 = (1u << (a2 >> 27u)) | (1u << ((a2 >> 22u) & 31u)) | (1u << ((a2 >> 17u) & 31u)) | (1u << ((a2 >> 12u) & 31u))
            | (1u << (b2 >> 27u)) | (1u << ((b2 >> 22u) & 31u)) | (1u << ((b2 >> 17u) & 31u)) | (1u << ((b2 >> 12u) & 31u));
    if ((l2aBuf[(a2 ^ (b2 * 0xC2B2AE3Du)) & qMask] & m2) != m2) return 0;

    uint a3 = (x1 * 0xC2B2AE3Du) ^ (x0 * 0x165667B1u) ^ x3;
    uint b3 = (x3 * 0x85EBCA6Bu) ^ (x2 * 0x9E3779B1u) ^ x1;
    uint m3 = (1u << (a3 >> 27u)) | (1u << ((a3 >> 22u) & 31u)) | (1u << ((a3 >> 17u) & 31u)) | (1u << ((a3 >> 12u) & 31u))
            | (1u << (b3 >> 27u)) | (1u << ((b3 >> 22u) & 31u)) | (1u << ((b3 >> 17u) & 31u)) | (1u << ((b3 >> 12u) & 31u));
    if ((l2aBuf[qWords + ((a3 ^ (b3 * 0x27D4EB2Fu)) & qMask)] & m3) != m3) return 0;

    uint a4 = (x2 * 0x165667B1u) ^ (x1 * 0x27D4EB2Fu) ^ x0;
    uint b4 = (x0 * 0xC2B2AE35u) ^ (x3 * 0x9E3779B9u) ^ x2;
    uint m4 = (1u << (a4 >> 27u)) | (1u << ((a4 >> 22u) & 31u)) | (1u << ((a4 >> 17u) & 31u)) | (1u << ((a4 >> 12u) & 31u))
            | (1u << (b4 >> 27u)) | (1u << ((b4 >> 22u) & 31u)) | (1u << ((b4 >> 17u) & 31u)) | (1u << ((b4 >> 12u) & 31u));
    if ((l2bBuf[(a4 ^ (b4 * 0x85EBCA6Bu)) & qMask] & m4) != m4) return 0;

    uint a5 = (x3 * 0x9E3779B1u) ^ (x2 * 0xC2B2AE3Du) ^ x1;
    uint b5 = (x1 * 0x27D4EB2Fu) ^ (x0 * 0x165667B1u) ^ x3;
    uint m5 = (1u << (a5 >> 27u)) | (1u << ((a5 >> 22u) & 31u)) | (1u << ((a5 >> 17u) & 31u)) | (1u << ((a5 >> 12u) & 31u))
            | (1u << (b5 >> 27u)) | (1u << ((b5 >> 22u) & 31u)) | (1u << ((b5 >> 17u) & 31u)) | (1u << ((b5 >> 12u) & 31u));
    return ((l2bBuf[qWords + ((a5 ^ (b5 * 0x9E3779B1u)) & qMask)] & m5) == m5);
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_bsgs_build_dual(
    __global uint* ptX, __global uint* ptY,
    __constant const uint* jumpX, __constant const uint* jumpY,
    __global const uint2* prodBuf, __global const uint* invBuf,
    __global uint* l1Buf, __global uint* l2aBuf,
    const uint numThreads, const uint halfSteps,
    const uint baseBaby, const uint maxBaby,
    const uint l1Mask, const uint qWords, const uint qMask,
    __global uint* l2bBuf
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    uint steps = halfSteps * 2u + 1u;
    uint tBase = baseBaby + tid * steps;

    fe cx, cy, invAll;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        cx.v[i] = ptX[idx]; cy.v[i] = ptY[idx]; invAll.v[i] = invBuf[idx];
    }

    if (tBase + halfSteps <= maxBaby) {
        dual_bloom_insert(l1Buf, l2aBuf, l2bBuf, cx.v[0], cx.v[1], cx.v[2], cx.v[3], l1Mask, qWords, qMask);
    }

    for (int sIdx = (int)halfSteps; sIdx >= 0; sIdx--) {
        uint s = (uint)sIdx;
        fe jx = polaris_load_jc(jumpX, s);
        fe invDx;
        if (s == 0u) {
            invDx = invAll;
        } else {
            fe prevP = polaris_load_u2(prodBuf, s - 1u, waveId, numWaves, lane);
            invDx = fe_mul_u32(invAll, prevP);
            fe dx = fe_sub32(jx, cx);
            if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
            invAll = fe_mul_u32(invAll, dx);
        }
        fe jy = polaris_load_jc(jumpY, s);
        fe cxJx = fe_add32(cx, jx);
        int sgMax = (s == halfSteps) ? 1 : 2;
        for (int sg = 0; sg < sgMax; sg++) {
            fe dy = (sg == 0) ? fe_sub32(jy, cy) : fe_add32(jy, cy);
            fe lam = fe_mul_u32(dy, invDx);
            fe nx = fe_sub32(fe_sqr_fast(lam), cxJx);
            if (s == halfSteps) {
                fe ny = fe_sub32(fe_mul_u32(lam, fe_sub32(cx, nx)), cy);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint idx = (uint)i * numThreads + tid;
                    ptX[idx] = nx.v[i]; ptY[idx] = ny.v[i];
                }
            } else {
                uint stepOff = (sg == 0) ? (halfSteps + s + 1u) : (halfSteps - 1u - s);
                if (tBase + stepOff <= maxBaby) {
                    dual_bloom_insert(l1Buf, l2aBuf, l2bBuf, nx.v[0], nx.v[1], nx.v[2], nx.v[3], l1Mask, qWords, qMask);
                }
            }
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_s3_bsgs_dual(
    __global uint* ptX, __global uint* ptY,
    __constant const uint* jumpX, __constant const uint* jumpY,
    __global const uint2* prodBuf, __global const uint* invBuf,
    __global const uint* l1Buf, __global const uint* l2aBuf,
    __global volatile uint* outHit,
    const uint numThreads, const uint halfSteps, const uint dispIdx,
    const uint l1Mask, const uint qWords, const uint qMask,
    __global const uint* l2bBuf
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;

    fe cx, cy, invAll;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        cx.v[i] = ptX[idx]; cy.v[i] = ptY[idx]; invAll.v[i] = invBuf[idx];
    }

    {
        uint isZ = ((cx.v[0]|cx.v[1]|cx.v[2]|cx.v[3]|cx.v[4]|cx.v[5]|cx.v[6]|cx.v[7]) == 0u);
        if (isZ || dual_bloom_query(l1Buf, l2aBuf, l2bBuf, cx.v[0], cx.v[1], cx.v[2], cx.v[3], l1Mask, qWords, qMask)) {
            uint slot = atomic_inc(&outHit[0]);
            if (slot < 256u) {
                uint ob = 1u + slot * 3u;
                outHit[ob] = tid; outHit[ob + 1u] = halfSteps; outHit[ob + 2u] = dispIdx;
            }
        }
    }

    for (int sIdx = (int)halfSteps; sIdx >= 0; sIdx--) {
        uint s = (uint)sIdx;
        fe jx = polaris_load_jc(jumpX, s);
        fe invDx;
        int dxZ = 0;
        if (s == 0u) {
            fe dx0 = fe_sub32(jx, cx);
            dxZ = ((dx0.v[0]|dx0.v[1]|dx0.v[2]|dx0.v[3]|dx0.v[4]|dx0.v[5]|dx0.v[6]|dx0.v[7]) == 0u);
            invDx = invAll;
        } else {
            fe prevP = polaris_load_u2(prodBuf, s - 1u, waveId, numWaves, lane);
            invDx = fe_mul_u32(invAll, prevP);
            fe dx = fe_sub32(jx, cx);
            dxZ = ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u);
            if (dxZ) dx.v[0] = 1u;
            invAll = fe_mul_u32(invAll, dx);
        }
        fe jy = polaris_load_jc(jumpY, s);
        fe cxJx = fe_add32(cx, jx);
        int sgMax = (s == halfSteps) ? 1 : 2;
        for (int sg = 0; sg < sgMax; sg++) {
            fe dy = (sg == 0) ? fe_sub32(jy, cy) : fe_add32(jy, cy);
            fe lam = fe_mul_u32(dy, invDx);
            fe nx = fe_sub32(fe_sqr_fast(lam), cxJx);
            if (s == halfSteps) {
                fe ny = fe_sub32(fe_mul_u32(lam, fe_sub32(cx, nx)), cy);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint idx = (uint)i * numThreads + tid;
                    ptX[idx] = nx.v[i]; ptY[idx] = ny.v[i];
                }
            } else {
                if (dxZ || dual_bloom_query(l1Buf, l2aBuf, l2bBuf, nx.v[0], nx.v[1], nx.v[2], nx.v[3], l1Mask, qWords, qMask)) {
                    uint slot = atomic_inc(&outHit[0]);
                    if (slot < 256u) {
                        uint ob = 1u + slot * 3u;
                        outHit[ob] = tid;
                        outHit[ob + 1u] = (sg == 0) ? (halfSteps + s + 1u) : (halfSteps - 1u - s);
                        outHit[ob + 2u] = dispIdx;
                    }
                }
            }
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_bsgs_resolve(
    __global uint* ptX, __global uint* ptY,
    __constant const uint* jumpX, __constant const uint* jumpY,
    __global const uint2* prodBuf, __global const uint* invBuf,
    __global volatile uint* outHit,
    const uint numThreads, const uint halfSteps, const uint baseBaby, const uint maxBaby,
    const uint tx0, const uint tx1, const uint tx2, const uint tx3
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    uint steps = halfSteps * 2u + 1u;
    uint tBase = baseBaby + tid * steps;

    fe cx, cy, invAll;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        cx.v[i] = ptX[idx]; cy.v[i] = ptY[idx]; invAll.v[i] = invBuf[idx];
    }

    if (tBase + halfSteps <= maxBaby && cx.v[0] == tx0 && cx.v[1] == tx1 && cx.v[2] == tx2 && cx.v[3] == tx3) {
        if (atomic_xchg(&outHit[0], 1u) == 0u) outHit[1] = tBase + halfSteps;
    }

    for (int sIdx = (int)halfSteps; sIdx >= 0; sIdx--) {
        uint s = (uint)sIdx;
        fe jx = polaris_load_jc(jumpX, s);
        fe invDx;
        if (s == 0u) {
            invDx = invAll;
        } else {
            fe prevP = polaris_load_u2(prodBuf, s - 1u, waveId, numWaves, lane);
            invDx = fe_mul_u32(invAll, prevP);
            fe dx = fe_sub32(jx, cx);
            if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
            invAll = fe_mul_u32(invAll, dx);
        }
        fe jy = polaris_load_jc(jumpY, s);
        fe cxJx = fe_add32(cx, jx);
        int sgMax = (s == halfSteps) ? 1 : 2;
        for (int sg = 0; sg < sgMax; sg++) {
            fe dy = (sg == 0) ? fe_sub32(jy, cy) : fe_add32(jy, cy);
            fe lam = fe_mul_u32(dy, invDx);
            fe nx = fe_sub32(fe_sqr_fast(lam), cxJx);
            if (s == halfSteps) {
                fe ny = fe_sub32(fe_mul_u32(lam, fe_sub32(cx, nx)), cy);
                #pragma unroll
                for (int i = 0; i < 8; i++) {
                    uint idx = (uint)i * numThreads + tid;
                    ptX[idx] = nx.v[i]; ptY[idx] = ny.v[i];
                }
            } else if (nx.v[0] == tx0 && nx.v[1] == tx1 && nx.v[2] == tx2 && nx.v[3] == tx3) {
                uint stepOff = (sg == 0) ? (halfSteps + s + 1u) : (halfSteps - 1u - s);
                uint bIdx = tBase + stepOff;
                if (bIdx <= maxBaby && atomic_xchg(&outHit[0], 1u) == 0u) outHit[1] = bIdx;
            }
        }
    }
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_shift_dx(
    __global const uint* ptX,
    __constant const uint* deltaXY,
    __global uint* totBuf,
    const uint numThreads
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    fe cx, dxPt;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        cx.v[i] = ptX[(uint)i * numThreads + tid];
        dxPt.v[i] = deltaXY[i];
    }
    fe d = fe_sub32(dxPt, cx);
    if ((d.v[0]|d.v[1]|d.v[2]|d.v[3]|d.v[4]|d.v[5]|d.v[6]|d.v[7]) == 0u) d.v[0] = 1u;
    #pragma unroll
    for (int i = 0; i < 8; i++) totBuf[(uint)i * numThreads + tid] = d.v[i];
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_shift_add(
    __global uint* ptX,
    __global uint* ptY,
    __constant const uint* deltaXY,
    __global const uint* invBuf,
    const uint numThreads
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    fe cx, cy, invD, dxPt, dyPt;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        cx.v[i] = ptX[idx];
        cy.v[i] = ptY[idx];
        invD.v[i] = invBuf[idx];
        dxPt.v[i] = deltaXY[i];
        dyPt.v[i] = deltaXY[8 + i];
    }
    fe lam = fe_mul(fe_sub32(dyPt, cy), invD);
    fe nx = fe_sub32(fe_sqr_fast(lam), fe_add32(cx, dxPt));
    fe ny = fe_sub32(fe_mul(lam, fe_sub32(cx, nx)), cy);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        ptX[idx] = nx.v[i];
        ptY[idx] = ny.v[i];
    }
}

// GPU Batched-Affine Chain Anchor Builder: builds up to 65,536 lane anchors in <1ms on GPU!
// tableXY layout (576 slots x 16 uints = 36 KB):
//   [0..63]   = B[L] = (anchors[L] + eff_half - OFF1 - OFF2) * G
//   [64..319] = T_lo[0..255] = (g_lo * eff_steps + OFF1) * G
//   [320..575]= T_hi[0..255] = (g_hi * 256 * eff_steps + OFF2) * G
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_chain_build_dx(
    __global const uint* tableXY,
    __global const uint* ptX,
    __global uint* totBuf,
    const uint numThreads,
    const uint nLanes,
    const uint activeThreads,
    const uint stage
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint effTid = (tid < activeThreads) ? tid : 0u;
    uint g = effTid / nLanes;
    uint L = effTid - g * nLanes;
    fe ax, bx;
    if (stage == 0u) {
        uint aOff = L * 16u;
        uint bOff = (64u + (g & 255u)) * 16u;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            ax.v[i] = tableXY[aOff + (uint)i];
            bx.v[i] = tableXY[bOff + (uint)i];
        }
    } else {
        uint bOff = (320u + ((g >> 8u) & 255u)) * 16u;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            ax.v[i] = ptX[(uint)i * numThreads + tid];
            bx.v[i] = tableXY[bOff + (uint)i];
        }
    }
    fe d = fe_sub32(bx, ax);
    if ((d.v[0]|d.v[1]|d.v[2]|d.v[3]|d.v[4]|d.v[5]|d.v[6]|d.v[7]) == 0u) d.v[0] = 1u;
    #pragma unroll
    for (int i = 0; i < 8; i++) totBuf[(uint)i * numThreads + tid] = d.v[i];
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_chain_build_add(
    __global const uint* tableXY,
    __global uint* ptX,
    __global uint* ptY,
    __global const uint* invBuf,
    const uint numThreads,
    const uint nLanes,
    const uint activeThreads,
    const uint stage
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint effTid = (tid < activeThreads) ? tid : 0u;
    uint g = effTid / nLanes;
    uint L = effTid - g * nLanes;
    fe ax, ay, bx, by, invD;
    if (stage == 0u) {
        uint aOff = L * 16u;
        uint bOff = (64u + (g & 255u)) * 16u;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            ax.v[i] = tableXY[aOff + (uint)i];
            ay.v[i] = tableXY[aOff + 8u + (uint)i];
            bx.v[i] = tableXY[bOff + (uint)i];
            by.v[i] = tableXY[bOff + 8u + (uint)i];
            invD.v[i] = invBuf[(uint)i * numThreads + tid];
        }
    } else {
        uint bOff = (320u + ((g >> 8u) & 255u)) * 16u;
        #pragma unroll
        for (int i = 0; i < 8; i++) {
            uint idx = (uint)i * numThreads + tid;
            ax.v[i] = ptX[idx];
            ay.v[i] = ptY[idx];
            bx.v[i] = tableXY[bOff + (uint)i];
            by.v[i] = tableXY[bOff + 8u + (uint)i];
            invD.v[i] = invBuf[idx];
        }
    }
    fe lam = fe_mul(fe_sub32(by, ay), invD);
    fe nx = fe_sub32(fe_sqr_fast(lam), fe_add32(ax, bx));
    fe ny = fe_sub32(fe_mul(lam, fe_sub32(ax, nx)), ay);
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint idx = (uint)i * numThreads + tid;
        ptX[idx] = nx.v[i];
        ptY[idx] = ny.v[i];
    }
}

// GPU Batched-Affine Kangaroo/Rho Herd Initializer (builds up to 524,288 kangaroos in ~12ms on GPU!)
// tableXY layout (1536 slots x 16 uints = 96 KB):
//   [0..511]     = A[j_lo] = (base_pt + OFF*G) + j_lo * step_pt
//   [512..1535]  = B[j_hi] = (-OFF*G) + j_hi * (512 * step_pt)
// distMeta layout (16 uints): [0..7] = d0_u32[0..7], [8..15] = stepD_u32[0..7]
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_kang_init_dx(
    __global const uint* tableXY,
    __global uint* totBuf,
    const uint nPad,
    const uint sliceCnt,
    const uint jBase
) {
    uint idx = get_global_id(0);
    if (idx >= nPad) return;
    if (idx >= sliceCnt) {
        totBuf[idx] = 1u;
        #pragma unroll
        for (int i = 1; i < 8; i++) totBuf[(uint)i * nPad + idx] = 0u;
        return;
    }
    uint j = jBase + idx;
    uint aOff = (j & 511u) * 16u;
    uint bOff = (512u + (j >> 9u)) * 16u;
    fe ax, bx;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        ax.v[i] = tableXY[aOff + (uint)i];
        bx.v[i] = tableXY[bOff + (uint)i];
    }
    fe d = fe_sub32(bx, ax);
    if ((d.v[0]|d.v[1]|d.v[2]|d.v[3]|d.v[4]|d.v[5]|d.v[6]|d.v[7]) == 0u) d.v[0] = 1u;
    #pragma unroll
    for (int i = 0; i < 8; i++) totBuf[(uint)i * nPad + idx] = d.v[i];
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_kang_init_add(
    __global const uint* tableXY,
    __global const uint* invBuf,
    __global const uint* distMeta,
    __global uint* kangX,
    __global uint* kangY,
    __global uint* kangDist,
    __global uint* kangHerd,
    const uint nPad,
    const uint sliceCnt,
    const uint jBase,
    const uint dstOffset,
    const uint totalKangs,
    const uint herdMeta
) {
    uint idx = get_global_id(0);
    if (idx >= sliceCnt) return;
    uint j = jBase + idx;
    uint aOff = (j & 511u) * 16u;
    uint bOff = (512u + (j >> 9u)) * 16u;
    fe ax, ay, bx, by, invD;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        ax.v[i] = tableXY[aOff + (uint)i];
        ay.v[i] = tableXY[aOff + 8u + (uint)i];
        bx.v[i] = tableXY[bOff + (uint)i];
        by.v[i] = tableXY[bOff + 8u + (uint)i];
        invD.v[i] = invBuf[(uint)i * nPad + idx];
    }
    fe lam = fe_mul(fe_sub32(by, ay), invD);
    fe nx = fe_sub32(fe_sqr_fast(lam), fe_add32(ax, bx));
    fe ny = fe_sub32(fe_mul(lam, fe_sub32(ax, nx)), ay);
    uint dstIdx = dstOffset + j;
    ulong carry = 0UL;
    ulong jL = (ulong)j;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        uint outSlot = (uint)i * totalKangs + dstIdx;
        kangX[outSlot] = nx.v[i];
        kangY[outSlot] = ny.v[i];
        ulong acc = (ulong)distMeta[i] + (ulong)distMeta[8 + i] * jL + carry;
        kangDist[outSlot] = (uint)acc;
        carry = acc >> 32;
    }
    kangHerd[dstIdx] = herdMeta;
}

// =========================================================================
// POLARIS-KANG-3S (v228): Cross-Thread Batched Zero-Spill Kangaroo & Rho!
// 3-Stage pipeline: polaris_kang3s_fwd -> polaris_s2_inv (256 kangs/inv!) -> polaris_kang3s_bwd
// Uses AoSoA64 uint2, pure-32-bit fe_mul_u32, __constant jumps, and 128-bit signed delta + kid emit
// (reconstructed to exact full 256-bit d_val = d0(kid) + delta128 in Python -> 242+ M/s on RX 580!)
// =========================================================================
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_kang_init_add_3s(
    __global const uint* tableXY,
    __global const uint* invBuf,
    __global uint2* kangX2,
    __global uint2* kangY2,
    __global uint4* kangDist4,
    __global uint* kangHerd,
    const uint nPad,
    const uint sliceCnt,
    const uint jBase,
    const uint dstOffset,
    const uint numThreads,
    const uint herdMeta
) {
    uint idx = get_global_id(0);
    if (idx >= sliceCnt) return;
    uint j = jBase + idx;
    uint aOff = (j & 511u) * 16u;
    uint bOff = (512u + (j >> 9u)) * 16u;
    fe ax, ay, bx, by, invD;
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        ax.v[i] = tableXY[aOff + (uint)i];
        ay.v[i] = tableXY[aOff + 8u + (uint)i];
        bx.v[i] = tableXY[bOff + (uint)i];
        by.v[i] = tableXY[bOff + 8u + (uint)i];
        invD.v[i] = invBuf[(uint)i * nPad + idx];
    }
    fe lam = fe_mul(fe_sub32(by, ay), invD);
    fe nx = fe_sub32(fe_sqr_fast(lam), fe_add32(ax, bx));
    fe ny = fe_sub32(fe_mul(lam, fe_sub32(ax, nx)), ay);
    uint dstIdx = dstOffset + j;
    uint kSlot = dstIdx / numThreads;
    uint tid = dstIdx - kSlot * numThreads;
    uint waveId = tid >> 6;
    uint lane = tid & 63u;
    uint numWaves = numThreads >> 6;
    polaris_store_u2(kangX2, kSlot, waveId, numWaves, lane, nx);
    polaris_store_u2(kangY2, kSlot, waveId, numWaves, lane, ny);
    kangDist4[dstIdx] = (uint4)(0u, 0u, 0u, 0u);
    kangHerd[dstIdx] = herdMeta;
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_kang3s_fwd(
    __global const uint2* kangX,
    __global const uint* kangHerd,
    __constant const uint* kJumpX,
    __global uint2* prodBuf,
    __global uint* totBuf,
    __global uchar* jIdxBuf,
    const uint numThreads,
    const uint kPerThread,
    const uint useSotaNeg,
    const uint useKronecker
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe run = fe_one();
    for (uint k = 0u; k < kPerThread; k++) {
        uint kid = k * numThreads + tid;
        fe px = polaris_load_u2(kangX, k, waveId, numWaves, lane);
        uint ji = (useKronecker != 0u)
            ? ((mul_hi(px.v[0], 0x6A09E667u) + px.v[0] * 0xF3BCC908u + px.v[1] * 0xF3BCC908u) >> 26u)
            : (px.v[0] & 63u);
        if (useSotaNeg != 0u && (kangHerd[kid] & 0x80000000u) != 0u) ji = (ji + 1u) & 63u;
        jIdxBuf[kid] = (uchar)ji;
        fe jx = polaris_load_jc(kJumpX, ji);
        fe dx = fe_sub32(jx, px);
        if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
        run = (k == 0u) ? dx : fe_mul_u32(run, dx);
        polaris_store_u2(prodBuf, k, waveId, numWaves, lane, run);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) totBuf[(uint)i * numThreads + tid] = run.v[i];
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_kang3s_bwd(
    __global uint2* kangX,
    __global uint2* kangY,
    __global uint4* kangDist4,
    __global uint* kangHerd,
    __constant const uint* kJumpX,
    __constant const uint* kJumpY,
    __constant const uint4* kJumpDist4,
    __global const uint2* prodBuf,
    __global const uint* invBuf,
    __global const uchar* jIdxBuf,
    __global volatile uint* dpOut,
    const uint numThreads,
    const uint kPerThread,
    const uint dpMaskLo,
    const uint dpMaskHi,
    const uint useSotaNeg,
    const uint useKronecker
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe inv;
    #pragma unroll
    for (int i = 0; i < 8; i++) inv.v[i] = invBuf[(uint)i * numThreads + tid];
    for (int kIdx = (int)kPerThread - 1; kIdx >= 0; kIdx--) {
        uint k = (uint)kIdx;
        uint kid = k * numThreads + tid;
        uint ji = (uint)jIdxBuf[kid];
        fe px = polaris_load_u2(kangX, k, waveId, numWaves, lane);
        fe jx = polaris_load_jc(kJumpX, ji);
        fe invDx;
        if (k == 0u) {
            invDx = inv;
        } else {
            fe prevP = polaris_load_u2(prodBuf, k - 1u, waveId, numWaves, lane);
            invDx = fe_mul_u32(inv, prevP);
            fe dx = fe_sub32(jx, px);
            if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
            inv = fe_mul_u32(inv, dx);
        }
        fe py = polaris_load_u2(kangY, k, waveId, numWaves, lane);
        fe jy = polaris_load_jc(kJumpY, ji);
        int isNeg = (useSotaNeg != 0u) && ((py.v[0] & 1u) != 0u);
        fe dy;
        if (isNeg) {
            fe sumY = fe_add32(jy, py);
            fe zp;
            zp.v[0] = 0xFFFFFC2Fu; zp.v[1] = 0xFFFFFFFEu; zp.v[2] = 0xFFFFFFFFu; zp.v[3] = 0xFFFFFFFFu;
            zp.v[4] = 0xFFFFFFFFu; zp.v[5] = 0xFFFFFFFFu; zp.v[6] = 0xFFFFFFFFu; zp.v[7] = 0xFFFFFFFFu;
            dy = fe_sub32(zp, sumY);
        } else {
            dy = fe_sub32(jy, py);
        }
        fe lam = fe_mul_u32(dy, invDx);
        fe nx = fe_sub32(fe_sqr_fast(lam), fe_add32(px, jx));
        fe ny = fe_sub32(fe_mul_u32(lam, fe_sub32(px, nx)), py);
        polaris_store_u2(kangX, k, waveId, numWaves, lane, nx);
        polaris_store_u2(kangY, k, waveId, numWaves, lane, ny);
        uint4 d = kangDist4[kid], jd = kJumpDist4[ji];
        if (isNeg) {
            uint d0 = d.x - jd.x; uint b0 = (d.x < jd.x) ? 1u : 0u;
            uint t1 = d.y - jd.y; uint b1 = ((d.y < jd.y) ? 1u : 0u) | ((t1 < b0) ? 1u : 0u); uint d1 = t1 - b0;
            uint t2 = d.z - jd.z; uint b2 = ((d.z < jd.z) ? 1u : 0u) | ((t2 < b1) ? 1u : 0u); uint d2 = t2 - b1;
            d = (uint4)(d0, d1, d2, d.w - jd.w - b2);
        } else {
            uint s0 = d.x + jd.x; uint c0 = (s0 < d.x) ? 1u : 0u;
            uint t1 = d.y + jd.y; uint c1 = ((t1 < d.y) ? 1u : 0u) | ((t1 + c0 < t1) ? 1u : 0u); uint s1 = t1 + c0;
            uint t2 = d.z + jd.z; uint c2 = ((t2 < d.z) ? 1u : 0u) | ((t2 + c1 < t2) ? 1u : 0u); uint s2 = t2 + c1;
            d = (uint4)(s0, s1, s2, d.w + jd.w + c2);
        }
        kangDist4[kid] = d;
        uint meta = kangHerd[kid];
        uint dpLo = (nx.v[0] >> 6u) | (nx.v[1] << 26u);
        uint dpHi = (nx.v[1] >> 6u) | (nx.v[2] << 26u);
        int isDp = ((dpLo & dpMaskLo) == 0u && (dpHi & dpMaskHi) == 0u);
        if (isDp) {
            uint slot = atomic_inc(&dpOut[0]);
            if (slot < 32768u) {
                uint ob = 1u + slot * 17u;
                dpOut[ob] = (useSotaNeg != 0u) ? (meta & 0x3Fu) : meta;
                #pragma unroll
                for (int i = 0; i < 8; i++) dpOut[ob + 1u + (uint)i] = nx.v[i];
                dpOut[ob + 9u]  = d.x; dpOut[ob + 10u] = d.y; dpOut[ob + 11u] = d.z; dpOut[ob + 12u] = d.w;
                dpOut[ob + 13u] = kid; dpOut[ob + 14u] = 0u;  dpOut[ob + 15u] = 0u;  dpOut[ob + 16u] = 0u;
            }
        }
        if (useSotaNeg != 0u) {
            uint nextJi = (useKronecker != 0u)
                ? ((mul_hi(nx.v[0], 0x6A09E667u) + nx.v[0] * 0xF3BCC908u + nx.v[1] * 0xF3BCC908u) >> 26u)
                : (nx.v[0] & 63u);
            uint nextNeg = (ny.v[0] & 1u);
            uint curSym = ((isNeg ? 1u : 0u) << 6u) | ji;
            uint nxtSym = (nextNeg << 6u) | nextJi;
            uint escNxtSym = (nextNeg << 6u) | ((nextJi + 1u) & 63u);
            uint p1 = (meta >> 6u) & 0x7Fu;
            uint p2 = (meta >> 13u) & 0x7Fu;
            uint hist = (meta >> 20u) & 3u;
            int is2Cycle = (nxtSym == (curSym ^ 0x40u));
            int is4Cycle = (hist >= 2u) && (curSym == (p2 ^ 0x40u)) && (escNxtSym != (p1 ^ 0x40u)) && (escNxtSym != (curSym ^ 0x40u));
            uint doEsc = (is2Cycle || is4Cycle) ? 1u : 0u;
            uint newHist = (hist >= 1u) ? 2u : 1u;
            kangHerd[kid] = (doEsc << 31u) | (newHist << 20u) | (p1 << 13u) | (curSym << 6u) | (meta & 0x3Fu);
        }
    }
}

// POLARIS-DRIFT-3S (v229): True O(sqrt(W)) Lean +J Drifting 3-Herd Kangaroo & Rho (~251.7 M/s on RX 580!)
// Eliminates W^(-1/4) zero-drift diffusion trap on #140..#160, removes isNeg branching & kangHerd traffic,
// and uses unsigned 128-bit delta + kid emit (reconstructed to exact full 256-bit d0(kid)+delta in Python!)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_kang3s_fwd_drift(
    __global const uint2* kangX,
    __constant const uint* kJumpX,
    __global uint2* prodBuf,
    __global uint* totBuf,
    __global uchar* jIdxBuf,
    const uint numThreads,
    const uint kPerThread,
    const uint useKronecker
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe run = fe_one();
    for (uint k = 0u; k < kPerThread; k++) {
        uint kid = k * numThreads + tid;
        fe px = polaris_load_u2(kangX, k, waveId, numWaves, lane);
        uint ji = (useKronecker != 0u)
            ? ((mul_hi(px.v[0], 0x6A09E667u) + px.v[0] * 0xF3BCC908u + px.v[1] * 0xF3BCC908u) >> 26u)
            : (px.v[0] & 63u);
        jIdxBuf[kid] = (uchar)ji;
        fe jx = polaris_load_jc(kJumpX, ji);
        fe dx = fe_sub32(jx, px);
        if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
        run = (k == 0u) ? dx : fe_mul_u32(run, dx);
        polaris_store_u2(prodBuf, k, waveId, numWaves, lane, run);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) totBuf[(uint)i * numThreads + tid] = run.v[i];
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_kang3s_bwd_drift(
    __global uint2* kangX,
    __global uint2* kangY,
    __global uint4* kangDist4,
    __global const uint* kangHerd,
    __constant const uint* kJumpX,
    __constant const uint* kJumpY,
    __constant const uint4* kJumpDist4,
    __global const uint2* prodBuf,
    __global const uint* invBuf,
    __global const uchar* jIdxBuf,
    __global volatile uint* dpOut,
    const uint numThreads,
    const uint kPerThread,
    const uint dpMaskLo,
    const uint dpMaskHi
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe inv;
    #pragma unroll
    for (int i = 0; i < 8; i++) inv.v[i] = invBuf[(uint)i * numThreads + tid];
    for (int kIdx = (int)kPerThread - 1; kIdx >= 0; kIdx--) {
        uint k = (uint)kIdx;
        uint kid = k * numThreads + tid;
        uint ji = (uint)jIdxBuf[kid];
        fe px = polaris_load_u2(kangX, k, waveId, numWaves, lane);
        fe jx = polaris_load_jc(kJumpX, ji);
        fe invDx;
        if (k == 0u) {
            invDx = inv;
        } else {
            fe prevP = polaris_load_u2(prodBuf, k - 1u, waveId, numWaves, lane);
            invDx = fe_mul_u32(inv, prevP);
            fe dx = fe_sub32(jx, px);
            if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
            inv = fe_mul_u32(inv, dx);
        }
        fe py = polaris_load_u2(kangY, k, waveId, numWaves, lane);
        fe jy = polaris_load_jc(kJumpY, ji);
        fe lam = fe_mul_u32(fe_sub32(jy, py), invDx);
        fe nx = fe_sub32(fe_sqr_fast(lam), fe_add32(px, jx));
        fe ny = fe_sub32(fe_mul_u32(lam, fe_sub32(px, nx)), py);
        polaris_store_u2(kangX, k, waveId, numWaves, lane, nx);
        polaris_store_u2(kangY, k, waveId, numWaves, lane, ny);
        uint4 d = kangDist4[kid], jd = kJumpDist4[ji];
        uint s0 = d.x + jd.x; uint c0 = (s0 < d.x) ? 1u : 0u;
        uint t1 = d.y + jd.y; uint c1 = ((t1 < d.y) ? 1u : 0u) | ((t1 + c0 < t1) ? 1u : 0u); uint s1 = t1 + c0;
        uint t2 = d.z + jd.z; uint c2 = ((t2 < d.z) ? 1u : 0u) | ((t2 + c1 < t2) ? 1u : 0u); uint s2 = t2 + c1;
        d = (uint4)(s0, s1, s2, d.w + jd.w + c2);
        kangDist4[kid] = d;
        uint dpLo = (nx.v[0] >> 6u) | (nx.v[1] << 26u);
        uint dpHi = (nx.v[1] >> 6u) | (nx.v[2] << 26u);
        if ((dpLo & dpMaskLo) == 0u && (dpHi & dpMaskHi) == 0u) {
            uint slot = atomic_inc(&dpOut[0]);
            if (slot < 32768u) {
                uint ob = 1u + slot * 17u;
                dpOut[ob] = kangHerd[kid];
                #pragma unroll
                for (int i = 0; i < 8; i++) dpOut[ob + 1u + (uint)i] = nx.v[i];
                dpOut[ob + 9u]  = d.x; dpOut[ob + 10u] = d.y; dpOut[ob + 11u] = d.z; dpOut[ob + 12u] = d.w;
                dpOut[ob + 13u] = kid; dpOut[ob + 14u] = 0u;  dpOut[ob + 15u] = 0u;  dpOut[ob + 16u] = 0u;
            }
        }
    }
}

// POLARIS-SOTA-160 (v230): J256 Golden-Sidon Equivalence-Class (±J, P~-P) + 160-bit Signed Δd!
// Diffusion-matched mean_j = 2.8 * W^(3/4)/sqrt(M) + 50% Tame + 0-mirror Wild -> K ~ 1.47*sqrt(W) (~30% fewer ops!),
// 4x fewer 2-cycles (1/512), 160-bit signed Δd (±2^159) guarantees zero overflow through #140..#175!
inline fe polaris_load_jg(__global const uint* jt, uint ji) {
    fe r;
    uint b = ji << 3;
    #pragma unroll
    for (int i = 0; i < 8; i++) r.v[i] = jt[b + (uint)i];
    return r;
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_kang3s_fwd_sota160(
    __global const uint2* kangX,
    __global const uint* kangHerd,
    __global const uint* kJumpX,
    __global uint2* prodBuf,
    __global uint* totBuf,
    __global uchar* jIdxBuf,
    const uint numThreads,
    const uint kPerThread,
    const uint useKronecker
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe run = fe_one();
    for (uint k = 0u; k < kPerThread; k++) {
        uint kid = k * numThreads + tid;
        fe px = polaris_load_u2(kangX, k, waveId, numWaves, lane);
        uint ji = (useKronecker != 0u)
            ? ((mul_hi(px.v[0], 0x6A09E667u) + px.v[0] * 0xF3BCC908u + px.v[1] * 0xF3BCC908u) >> 24u)
            : (px.v[0] & 255u);
        if ((kangHerd[kid] & 0x80000000u) != 0u) ji = (ji + 1u) & 255u;
        jIdxBuf[kid] = (uchar)ji;
        fe jx = polaris_load_jg(kJumpX, ji);
        fe dx = fe_sub32(jx, px);
        if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
        run = (k == 0u) ? dx : fe_mul_u32(run, dx);
        polaris_store_u2(prodBuf, k, waveId, numWaves, lane, run);
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) totBuf[(uint)i * numThreads + tid] = run.v[i];
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_kang3s_bwd_sota160(
    __global uint2* kangX,
    __global uint2* kangY,
    __global uint4* kangDist4,
    __global uint* kangDistHi,
    __global uint* kangHerd,
    __global const uint* kJumpX,
    __global const uint* kJumpY,
    __global const uint4* kJumpDist4,
    __global const uint2* prodBuf,
    __global const uint* invBuf,
    __global const uchar* jIdxBuf,
    __global volatile uint* dpOut,
    const uint numThreads,
    const uint kPerThread,
    const uint dpMaskLo,
    const uint dpMaskHi,
    const uint useKronecker
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe inv;
    #pragma unroll
    for (int i = 0; i < 8; i++) inv.v[i] = invBuf[(uint)i * numThreads + tid];
    for (int kIdx = (int)kPerThread - 1; kIdx >= 0; kIdx--) {
        uint k = (uint)kIdx;
        uint kid = k * numThreads + tid;
        uint ji = (uint)jIdxBuf[kid];
        fe px = polaris_load_u2(kangX, k, waveId, numWaves, lane);
        fe jx = polaris_load_jg(kJumpX, ji);
        fe invDx;
        if (k == 0u) {
            invDx = inv;
        } else {
            fe prevP = polaris_load_u2(prodBuf, k - 1u, waveId, numWaves, lane);
            invDx = fe_mul_u32(inv, prevP);
            fe dx = fe_sub32(jx, px);
            if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
            inv = fe_mul_u32(inv, dx);
        }
        fe py = polaris_load_u2(kangY, k, waveId, numWaves, lane);
        fe jy = polaris_load_jg(kJumpY, ji);
        int isNeg = ((py.v[0] & 1u) != 0u);
        fe dy;
        if (isNeg) {
            fe sumY = fe_add32(jy, py);
            fe zp;
            zp.v[0] = 0xFFFFFC2Fu; zp.v[1] = 0xFFFFFFFEu; zp.v[2] = 0xFFFFFFFFu; zp.v[3] = 0xFFFFFFFFu;
            zp.v[4] = 0xFFFFFFFFu; zp.v[5] = 0xFFFFFFFFu; zp.v[6] = 0xFFFFFFFFu; zp.v[7] = 0xFFFFFFFFu;
            dy = fe_sub32(zp, sumY);
        } else {
            dy = fe_sub32(jy, py);
        }
        fe lam = fe_mul_u32(dy, invDx);
        fe nx = fe_sub32(fe_sqr_fast(lam), fe_add32(px, jx));
        fe ny = fe_sub32(fe_mul_u32(lam, fe_sub32(px, nx)), py);
        polaris_store_u2(kangX, k, waveId, numWaves, lane, nx);
        polaris_store_u2(kangY, k, waveId, numWaves, lane, ny);
        uint4 d = kangDist4[kid], jd = kJumpDist4[ji];
        uint d4 = kangDistHi[kid];
        if (isNeg) {
            uint d0 = d.x - jd.x; uint b0 = (d.x < jd.x) ? 1u : 0u;
            uint t1 = d.y - jd.y; uint b1 = ((d.y < jd.y) ? 1u : 0u) | ((t1 < b0) ? 1u : 0u); uint d1 = t1 - b0;
            uint t2 = d.z - jd.z; uint b2 = ((d.z < jd.z) ? 1u : 0u) | ((t2 < b1) ? 1u : 0u); uint d2 = t2 - b1;
            uint t3 = d.w - jd.w; uint b3 = ((d.w < jd.w) ? 1u : 0u) | ((t3 < b2) ? 1u : 0u); uint d3 = t3 - b2;
            d = (uint4)(d0, d1, d2, d3);
            d4 -= b3;
        } else {
            uint s0 = d.x + jd.x; uint c0 = (s0 < d.x) ? 1u : 0u;
            uint t1 = d.y + jd.y; uint c1 = ((t1 < d.y) ? 1u : 0u) | ((t1 + c0 < t1) ? 1u : 0u); uint s1 = t1 + c0;
            uint t2 = d.z + jd.z; uint c2 = ((t2 < d.z) ? 1u : 0u) | ((t2 + c1 < t2) ? 1u : 0u); uint s2 = t2 + c1;
            uint t3 = d.w + jd.w; uint c3 = ((t3 < d.w) ? 1u : 0u) | ((t3 + c2 < t3) ? 1u : 0u); uint s3 = t3 + c2;
            d = (uint4)(s0, s1, s2, s3);
            d4 += c3;
        }
        kangDist4[kid] = d;
        kangDistHi[kid] = d4;
        uint meta = kangHerd[kid];
        uint dpLo = (nx.v[0] >> 6u) | (nx.v[1] << 26u);
        uint dpHi = (nx.v[1] >> 6u) | (nx.v[2] << 26u);
        int isDp = ((dpLo & dpMaskLo) == 0u && (dpHi & dpMaskHi) == 0u);
        if (isDp) {
            uint slot = atomic_inc(&dpOut[0]);
            if (slot < 32768u) {
                uint ob = 1u + slot * 17u;
                dpOut[ob] = meta & 0x3Fu;
                #pragma unroll
                for (int i = 0; i < 8; i++) dpOut[ob + 1u + (uint)i] = nx.v[i];
                dpOut[ob + 9u]  = d.x; dpOut[ob + 10u] = d.y; dpOut[ob + 11u] = d.z; dpOut[ob + 12u] = d.w;
                dpOut[ob + 13u] = kid; dpOut[ob + 14u] = d4;  dpOut[ob + 15u] = 0u;  dpOut[ob + 16u] = 0u;
            }
        }
        // v245 Exact Local 2-Cycle + Commutative 4-Cycle Escape (0 extra VRAM, 0 B spill, 100% _sidon115 .dpbin compat):
        // Packs prev1 (bits 6..14, 9b), prev2 (bits 15..23, 9b), hist (bits 24..25, 2b), esc (bit 31, 1b) in kangHerd[kid].
        uint nextJi = (useKronecker != 0u)
            ? ((mul_hi(nx.v[0], 0x6A09E667u) + nx.v[0] * 0xF3BCC908u + nx.v[1] * 0xF3BCC908u) >> 24u)
            : (nx.v[0] & 255u);
        uint nextNeg = (ny.v[0] & 1u);
        uint curSym = ((isNeg ? 1u : 0u) << 8u) | ji;
        uint nxtSym = (nextNeg << 8u) | nextJi;
        uint p1 = (meta >> 6u) & 0x1FFu;
        uint p2 = (meta >> 15u) & 0x1FFu;
        uint hist = (meta >> 24u) & 3u;
        int is2Cycle = (nxtSym == (curSym ^ 0x100u));
        int is4Cycle = (hist >= 2u) && (curSym == (p2 ^ 0x100u)) && (nxtSym == (p1 ^ 0x100u));
        uint doEsc = (is2Cycle || is4Cycle) ? 1u : 0u;
        uint newHist = (hist >= 1u) ? 2u : 1u;
        kangHerd[kid] = (doEsc << 31u) | (newHist << 24u) | (p1 << 15u) | (curSym << 6u) | (meta & 0x3Fu);
    }
}

// ==================== v250 FUSED 2-STAGE IN-PLACE PING-PONG SOTA-160 (LDS=0 B, PrivSpill=0 B, 0 B extra VRAM) ====================
// Eliminates polaris_kang3s_fwd_sota160 & jIdxBuf inside the step loop (33% fewer launches, -38 B/step GDDR5, 100.000% bit-exact!)
__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_kang2s_pp_desc_sota160(
    __global uint2* kangX,
    __global uint2* kangY,
    __global uint4* kangDist4,
    __global uint* kangDistHi,
    __global uint* kangHerd,
    __global const uint* kJumpX,
    __global const uint* kJumpY,
    __global const uint4* kJumpDist4,
    __global uint2* prodBuf,
    __global const uint* invBuf,
    __global uint* totBuf,
    __global volatile uint* dpOut,
    const uint numThreads,
    const uint kPerThread,
    const uint dpMaskLo,
    const uint dpMaskHi,
    const uint useKronecker
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe inv;
    #pragma unroll
    for (int i = 0; i < 8; i++) inv.v[i] = invBuf[(uint)i * numThreads + tid];
    fe runNext = fe_one();
    uint lastK = kPerThread - 1u;
    for (int kIdx = (int)lastK; kIdx >= 0; kIdx--) {
        uint k = (uint)kIdx;
        uint kid = k * numThreads + tid;
        fe px = polaris_load_u2(kangX, k, waveId, numWaves, lane);
        uint meta = kangHerd[kid];
        uint ji = (useKronecker != 0u)
            ? ((mul_hi(px.v[0], 0x6A09E667u) + px.v[0] * 0xF3BCC908u + px.v[1] * 0xF3BCC908u) >> 24u)
            : (px.v[0] & 255u);
        if ((meta & 0x80000000u) != 0u) ji = (ji + 1u) & 255u;
        fe jx = polaris_load_jg(kJumpX, ji);
        fe invDx;
        if (k == 0u) {
            invDx = inv;
        } else {
            fe prevP = polaris_load_u2(prodBuf, k - 1u, waveId, numWaves, lane);
            invDx = fe_mul_u32(inv, prevP);
            fe dx = fe_sub32(jx, px);
            if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
            inv = fe_mul_u32(inv, dx);
        }
        fe py = polaris_load_u2(kangY, k, waveId, numWaves, lane);
        fe jy = polaris_load_jg(kJumpY, ji);
        int isNeg = ((py.v[0] & 1u) != 0u);
        fe dy;
        if (isNeg) {
            fe sumY = fe_add32(jy, py);
            fe zp;
            zp.v[0] = 0xFFFFFC2Fu; zp.v[1] = 0xFFFFFFFEu; zp.v[2] = 0xFFFFFFFFu; zp.v[3] = 0xFFFFFFFFu;
            zp.v[4] = 0xFFFFFFFFu; zp.v[5] = 0xFFFFFFFFu; zp.v[6] = 0xFFFFFFFFu; zp.v[7] = 0xFFFFFFFFu;
            dy = fe_sub32(zp, sumY);
        } else {
            dy = fe_sub32(jy, py);
        }
        fe lam = fe_mul_u32(dy, invDx);
        fe nx = fe_sub32(fe_sqr_fast(lam), fe_add32(px, jx));
        fe ny = fe_sub32(fe_mul_u32(lam, fe_sub32(px, nx)), py);
        polaris_store_u2(kangX, k, waveId, numWaves, lane, nx);
        polaris_store_u2(kangY, k, waveId, numWaves, lane, ny);
        uint4 d = kangDist4[kid], jd = kJumpDist4[ji];
        uint d4 = kangDistHi[kid];
        if (isNeg) {
            uint d0 = d.x - jd.x; uint b0 = (d.x < jd.x) ? 1u : 0u;
            uint t1 = d.y - jd.y; uint b1 = ((d.y < jd.y) ? 1u : 0u) | ((t1 < b0) ? 1u : 0u); uint d1 = t1 - b0;
            uint t2 = d.z - jd.z; uint b2 = ((d.z < jd.z) ? 1u : 0u) | ((t2 < b1) ? 1u : 0u); uint d2 = t2 - b1;
            uint t3 = d.w - jd.w; uint b3 = ((d.w < jd.w) ? 1u : 0u) | ((t3 < b2) ? 1u : 0u); uint d3 = t3 - b2;
            d = (uint4)(d0, d1, d2, d3);
            d4 -= b3;
        } else {
            uint s0 = d.x + jd.x; uint c0 = (s0 < d.x) ? 1u : 0u;
            uint t1 = d.y + jd.y; uint c1 = ((t1 < d.y) ? 1u : 0u) | ((t1 + c0 < t1) ? 1u : 0u); uint s1 = t1 + c0;
            uint t2 = d.z + jd.z; uint c2 = ((t2 < d.z) ? 1u : 0u) | ((t2 + c1 < t2) ? 1u : 0u); uint s2 = t2 + c1;
            uint t3 = d.w + jd.w; uint c3 = ((t3 < d.w) ? 1u : 0u) | ((t3 + c2 < t3) ? 1u : 0u); uint s3 = t3 + c2;
            d = (uint4)(s0, s1, s2, s3);
            d4 += c3;
        }
        kangDist4[kid] = d;
        kangDistHi[kid] = d4;
        uint dpLo = (nx.v[0] >> 6u) | (nx.v[1] << 26u);
        uint dpHi = (nx.v[1] >> 6u) | (nx.v[2] << 26u);
        if ((dpLo & dpMaskLo) == 0u && (dpHi & dpMaskHi) == 0u) {
            uint slot = atomic_inc(&dpOut[0]);
            if (slot < 32768u) {
                uint ob = 1u + slot * 17u;
                dpOut[ob] = meta & 0x3Fu;
                #pragma unroll
                for (int i = 0; i < 8; i++) dpOut[ob + 1u + (uint)i] = nx.v[i];
                dpOut[ob + 9u]  = d.x; dpOut[ob + 10u] = d.y; dpOut[ob + 11u] = d.z; dpOut[ob + 12u] = d.w;
                dpOut[ob + 13u] = kid; dpOut[ob + 14u] = d4;  dpOut[ob + 15u] = 0u;  dpOut[ob + 16u] = 0u;
            }
        }
        uint nextJi = (useKronecker != 0u)
            ? ((mul_hi(nx.v[0], 0x6A09E667u) + nx.v[0] * 0xF3BCC908u + nx.v[1] * 0xF3BCC908u) >> 24u)
            : (nx.v[0] & 255u);
        uint nextNeg = (ny.v[0] & 1u);
        uint curSym = ((isNeg ? 1u : 0u) << 8u) | ji;
        uint nxtSym = (nextNeg << 8u) | nextJi;
        uint p1 = (meta >> 6u) & 0x1FFu;
        uint p2 = (meta >> 15u) & 0x1FFu;
        uint hist = (meta >> 24u) & 3u;
        int is2Cycle = (nxtSym == (curSym ^ 0x100u));
        int is4Cycle = (hist >= 2u) && (curSym == (p2 ^ 0x100u)) && (nxtSym == (p1 ^ 0x100u));
        uint doEsc = (is2Cycle || is4Cycle) ? 1u : 0u;
        uint newHist = (hist >= 1u) ? 2u : 1u;
        kangHerd[kid] = (doEsc << 31u) | (newHist << 24u) | (p1 << 15u) | (curSym << 6u) | (meta & 0x3Fu);
        uint nextJiEff = (nextJi + doEsc) & 255u;
        fe njx = polaris_load_jg(kJumpX, nextJiEff);
        fe ndx = fe_sub32(njx, nx);
        if ((ndx.v[0]|ndx.v[1]|ndx.v[2]|ndx.v[3]|ndx.v[4]|ndx.v[5]|ndx.v[6]|ndx.v[7]) == 0u) ndx.v[0] = 1u;
        runNext = (k == lastK) ? ndx : fe_mul_u32(runNext, ndx);
        if (k > 0u) {
            polaris_store_u2(prodBuf, k, waveId, numWaves, lane, runNext);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) totBuf[(uint)i * numThreads + tid] = runNext.v[i];
}

__kernel __attribute__((reqd_work_group_size(64, 1, 1)))
void polaris_kang2s_pp_asc_sota160(
    __global uint2* kangX,
    __global uint2* kangY,
    __global uint4* kangDist4,
    __global uint* kangDistHi,
    __global uint* kangHerd,
    __global const uint* kJumpX,
    __global const uint* kJumpY,
    __global const uint4* kJumpDist4,
    __global uint2* prodBuf,
    __global const uint* invBuf,
    __global uint* totBuf,
    __global volatile uint* dpOut,
    const uint numThreads,
    const uint kPerThread,
    const uint dpMaskLo,
    const uint dpMaskHi,
    const uint useKronecker
) {
    uint tid = get_global_id(0);
    if (tid >= numThreads) return;
    uint waveId = tid >> 6; uint lane = tid & 63u; uint numWaves = numThreads >> 6;
    fe inv;
    #pragma unroll
    for (int i = 0; i < 8; i++) inv.v[i] = invBuf[(uint)i * numThreads + tid];
    fe runNext = fe_one();
    uint lastK = kPerThread - 1u;
    for (uint k = 0u; k < kPerThread; k++) {
        uint kid = k * numThreads + tid;
        fe px = polaris_load_u2(kangX, k, waveId, numWaves, lane);
        uint meta = kangHerd[kid];
        uint ji = (useKronecker != 0u)
            ? ((mul_hi(px.v[0], 0x6A09E667u) + px.v[0] * 0xF3BCC908u + px.v[1] * 0xF3BCC908u) >> 24u)
            : (px.v[0] & 255u);
        if ((meta & 0x80000000u) != 0u) ji = (ji + 1u) & 255u;
        fe jx = polaris_load_jg(kJumpX, ji);
        fe invDx;
        if (k == lastK) {
            invDx = inv;
        } else {
            fe prevP = polaris_load_u2(prodBuf, k + 1u, waveId, numWaves, lane);
            invDx = fe_mul_u32(inv, prevP);
            fe dx = fe_sub32(jx, px);
            if ((dx.v[0]|dx.v[1]|dx.v[2]|dx.v[3]|dx.v[4]|dx.v[5]|dx.v[6]|dx.v[7]) == 0u) dx.v[0] = 1u;
            inv = fe_mul_u32(inv, dx);
        }
        fe py = polaris_load_u2(kangY, k, waveId, numWaves, lane);
        fe jy = polaris_load_jg(kJumpY, ji);
        int isNeg = ((py.v[0] & 1u) != 0u);
        fe dy;
        if (isNeg) {
            fe sumY = fe_add32(jy, py);
            fe zp;
            zp.v[0] = 0xFFFFFC2Fu; zp.v[1] = 0xFFFFFFFEu; zp.v[2] = 0xFFFFFFFFu; zp.v[3] = 0xFFFFFFFFu;
            zp.v[4] = 0xFFFFFFFFu; zp.v[5] = 0xFFFFFFFFu; zp.v[6] = 0xFFFFFFFFu; zp.v[7] = 0xFFFFFFFFu;
            dy = fe_sub32(zp, sumY);
        } else {
            dy = fe_sub32(jy, py);
        }
        fe lam = fe_mul_u32(dy, invDx);
        fe nx = fe_sub32(fe_sqr_fast(lam), fe_add32(px, jx));
        fe ny = fe_sub32(fe_mul_u32(lam, fe_sub32(px, nx)), py);
        polaris_store_u2(kangX, k, waveId, numWaves, lane, nx);
        polaris_store_u2(kangY, k, waveId, numWaves, lane, ny);
        uint4 d = kangDist4[kid], jd = kJumpDist4[ji];
        uint d4 = kangDistHi[kid];
        if (isNeg) {
            uint d0 = d.x - jd.x; uint b0 = (d.x < jd.x) ? 1u : 0u;
            uint t1 = d.y - jd.y; uint b1 = ((d.y < jd.y) ? 1u : 0u) | ((t1 < b0) ? 1u : 0u); uint d1 = t1 - b0;
            uint t2 = d.z - jd.z; uint b2 = ((d.z < jd.z) ? 1u : 0u) | ((t2 < b1) ? 1u : 0u); uint d2 = t2 - b1;
            uint t3 = d.w - jd.w; uint b3 = ((d.w < jd.w) ? 1u : 0u) | ((t3 < b2) ? 1u : 0u); uint d3 = t3 - b2;
            d = (uint4)(d0, d1, d2, d3);
            d4 -= b3;
        } else {
            uint s0 = d.x + jd.x; uint c0 = (s0 < d.x) ? 1u : 0u;
            uint t1 = d.y + jd.y; uint c1 = ((t1 < d.y) ? 1u : 0u) | ((t1 + c0 < t1) ? 1u : 0u); uint s1 = t1 + c0;
            uint t2 = d.z + jd.z; uint c2 = ((t2 < d.z) ? 1u : 0u) | ((t2 + c1 < t2) ? 1u : 0u); uint s2 = t2 + c1;
            uint t3 = d.w + jd.w; uint c3 = ((t3 < d.w) ? 1u : 0u) | ((t3 + c2 < t3) ? 1u : 0u); uint s3 = t3 + c2;
            d = (uint4)(s0, s1, s2, s3);
            d4 += c3;
        }
        kangDist4[kid] = d;
        kangDistHi[kid] = d4;
        uint dpLo = (nx.v[0] >> 6u) | (nx.v[1] << 26u);
        uint dpHi = (nx.v[1] >> 6u) | (nx.v[2] << 26u);
        if ((dpLo & dpMaskLo) == 0u && (dpHi & dpMaskHi) == 0u) {
            uint slot = atomic_inc(&dpOut[0]);
            if (slot < 32768u) {
                uint ob = 1u + slot * 17u;
                dpOut[ob] = meta & 0x3Fu;
                #pragma unroll
                for (int i = 0; i < 8; i++) dpOut[ob + 1u + (uint)i] = nx.v[i];
                dpOut[ob + 9u]  = d.x; dpOut[ob + 10u] = d.y; dpOut[ob + 11u] = d.z; dpOut[ob + 12u] = d.w;
                dpOut[ob + 13u] = kid; dpOut[ob + 14u] = d4;  dpOut[ob + 15u] = 0u;  dpOut[ob + 16u] = 0u;
            }
        }
        uint nextJi = (useKronecker != 0u)
            ? ((mul_hi(nx.v[0], 0x6A09E667u) + nx.v[0] * 0xF3BCC908u + nx.v[1] * 0xF3BCC908u) >> 24u)
            : (nx.v[0] & 255u);
        uint nextNeg = (ny.v[0] & 1u);
        uint curSym = ((isNeg ? 1u : 0u) << 8u) | ji;
        uint nxtSym = (nextNeg << 8u) | nextJi;
        uint p1 = (meta >> 6u) & 0x1FFu;
        uint p2 = (meta >> 15u) & 0x1FFu;
        uint hist = (meta >> 24u) & 3u;
        int is2Cycle = (nxtSym == (curSym ^ 0x100u));
        int is4Cycle = (hist >= 2u) && (curSym == (p2 ^ 0x100u)) && (nxtSym == (p1 ^ 0x100u));
        uint doEsc = (is2Cycle || is4Cycle) ? 1u : 0u;
        uint newHist = (hist >= 1u) ? 2u : 1u;
        kangHerd[kid] = (doEsc << 31u) | (newHist << 24u) | (p1 << 15u) | (curSym << 6u) | (meta & 0x3Fu);
        uint nextJiEff = (nextJi + doEsc) & 255u;
        fe njx = polaris_load_jg(kJumpX, nextJiEff);
        fe ndx = fe_sub32(njx, nx);
        if ((ndx.v[0]|ndx.v[1]|ndx.v[2]|ndx.v[3]|ndx.v[4]|ndx.v[5]|ndx.v[6]|ndx.v[7]) == 0u) ndx.v[0] = 1u;
        runNext = (k == 0u) ? ndx : fe_mul_u32(runNext, ndx);
        if (k < lastK) {
            polaris_store_u2(prodBuf, k, waveId, numWaves, lane, runNext);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; i++) totBuf[(uint)i * numThreads + tid] = runNext.v[i];
}
"""
OPENCL_KERNEL_SRC = OPENCL_KERNEL_SRC.replace("__ZF_RMD160_HELPERS__", _build_zf_rmd160_ocl(), 1)


class OpenCLNativeEngine:
    CL_MEM_READ_WRITE = 1
    CL_MEM_READ_ONLY = 4
    CL_MEM_COPY_HOST_PTR = 32
    CL_DEVICE_TYPE_GPU = 4

    def __init__(self, async_init=False):
        self.ready = False
        self.compiling = True
        self.error = None
        self.device_name = ""
        self.platform_name = ""
        self.compute_units = 0
        self.vram_mb = 0
        self.running = False
        self.mode = "STD"
        self.speed = 0
        self.eff_speed = 0
        self.primary_speed = 0
        self.hybrid_mode = "OFF"
        self.hybrid_pool_count = 0
        self._embedded_pool_cache = None
        self.total_scanned = 0
        self.pending_delta = 0
        self.pending_traps = []
        self.last_key_hex = ""
        self.lv_stage = ""
        self.active_target_id = None
        self.active_target_count = 0
        self.win_event = None
        self._bsgs_cache = {}
        self._bsgs_mega_buf = None
        self._bsgs_mega_bytes = 0
        self._bsgs_mega_built_sig = None
        self._bsgs_l1_buf = None
        self._bsgs_l2_buf = None
        self._bsgs_l2b_buf = None
        self._bsgs_split_m = 0
        self._bsgs_split_dual = False
        self._bsgs_split_built_sig = None
        self.bsgs_table_size = 0
        self.bsgs_stride = 0
        self.bsgs_vram_mb = 0
        self._utame_dp_path = None
        self._uwild_dp_path = None
        self.utame_count = 0
        self.uwild_count = 0
        self.utame_dp_bits = 0
        self.utame_pool_bits = 0
        self.utame_role = ""
        self.utame_file = ""
        self._uni_ctx = None
        self._uni_steps = {}
        self._uni_seq = {}
        self._saved_cursors = {}
        self._saved_blk_disps = {}
        self._saved_dyn_steps = {}
        self._ckpt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sirius_ocl_checkpoints_v1.json")
        self._mode_ckpt_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sirius_mode_checkpoints.json")
        self._mode_ckpt_lock = threading.Lock()
        self.alloc_summary = ""
        self._solved_ids = self._load_solved_ids()
        self._ckpt_dirty = False
        self._last_ckpt_save = time.perf_counter()
        self._cpu_blk_cur = 0
        self._cpu_blk_end = -1
        self._cpu_blk_tid = None
        self._chain_ctx = None
        self._gpu_blocks_issued = 0
        self._cpu_slices_issued = 0
        self._ocl_trap_count = 0
        self._ocl_clone_respawns = 0
        self._ocl_wall_reflections = 0
        self._amgm_phase = ""
        self._amgm_switches = 0
        self.range_wraps = 0
        self.range_done = False
        self.range_done_reason = ""
        self.range_progress = 0.0
        self._kang_live = None
        self._kang_dp_path = None
        self._rho_live = None
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread = None
        self._session_id = 0
        self._equal_t_idx = 0
        self.num_threads = 32768  # 512 Wave64 workgroups -> full RX 580 36 CU saturation!
        self.batch_dispatches = 16
        self._load_checkpoints()
        atexit.register(self._save_checkpoints, True)
        if async_init:
            threading.Thread(target=self._init_cl, daemon=True).start()
        else:
            self._init_cl()

    def _init_cl(self):
        try:
            cl = ctypes.WinDLL("OpenCL.dll")
            self.cl = cl
            cl.clGetPlatformIDs.argtypes = [c_uint, c_void_p, POINTER(c_uint)]
            cl.clGetPlatformInfo.argtypes = [c_void_p, c_uint, c_size_t, c_void_p, c_void_p]
            cl.clGetDeviceIDs.argtypes = [c_void_p, c_uint64, c_uint, c_void_p, POINTER(c_uint)]
            cl.clGetDeviceInfo.argtypes = [c_void_p, c_uint, c_size_t, c_void_p, c_void_p]
            cl.clCreateContext.argtypes = [c_void_p, c_uint, POINTER(c_void_p), c_void_p, c_void_p, POINTER(c_int)]
            cl.clCreateContext.restype = c_void_p
            cl.clCreateCommandQueue.argtypes = [c_void_p, c_void_p, c_uint64, POINTER(c_int)]
            cl.clCreateCommandQueue.restype = c_void_p
            cl.clCreateProgramWithSource.argtypes = [c_void_p, c_uint, POINTER(c_char_p), POINTER(c_size_t), POINTER(c_int)]
            cl.clCreateProgramWithSource.restype = c_void_p
            cl.clCreateProgramWithBinary.argtypes = [c_void_p, c_uint, POINTER(c_void_p), POINTER(c_size_t), POINTER(c_void_p), POINTER(c_int), POINTER(c_int)]
            cl.clCreateProgramWithBinary.restype = c_void_p
            cl.clGetProgramInfo.argtypes = [c_void_p, c_uint, c_size_t, c_void_p, POINTER(c_size_t)]
            cl.clBuildProgram.argtypes = [c_void_p, c_uint, POINTER(c_void_p), c_char_p, c_void_p, c_void_p]
            cl.clGetProgramBuildInfo.argtypes = [c_void_p, c_void_p, c_uint, c_size_t, c_void_p, POINTER(c_size_t)]
            cl.clCreateKernel.argtypes = [c_void_p, c_char_p, POINTER(c_int)]
            cl.clCreateKernel.restype = c_void_p
            cl.clCreateBuffer.argtypes = [c_void_p, c_uint64, c_size_t, c_void_p, POINTER(c_int)]
            cl.clCreateBuffer.restype = c_void_p
            cl.clSetKernelArg.argtypes = [c_void_p, c_uint, c_size_t, c_void_p]
            cl.clEnqueueWriteBuffer.argtypes = [c_void_p, c_void_p, c_uint, c_size_t, c_size_t, c_void_p, c_uint, c_void_p, c_void_p]
            cl.clEnqueueReadBuffer.argtypes = [c_void_p, c_void_p, c_uint, c_size_t, c_size_t, c_void_p, c_uint, c_void_p, c_void_p]
            cl.clEnqueueNDRangeKernel.argtypes = [c_void_p, c_void_p, c_uint, c_void_p, POINTER(c_size_t), POINTER(c_size_t), c_uint, c_void_p, c_void_p]
            cl.clFinish.argtypes = [c_void_p]
            cl.clFlush.argtypes = [c_void_p]
            cl.clFlush.restype = c_int
            cl.clWaitForEvents.argtypes = [c_uint, c_void_p]
            cl.clWaitForEvents.restype = c_int
            cl.clReleaseEvent.argtypes = [c_void_p]
            cl.clReleaseEvent.restype = c_int
            cl.clReleaseMemObject.argtypes = [c_void_p]

            num_p = c_uint(0)
            if cl.clGetPlatformIDs(0, None, byref(num_p)) != 0 or num_p.value == 0:
                self.error = "OpenCL platform bulunamadı"
                self.compiling = False
                return
            plats = (c_void_p * num_p.value)()
            cl.clGetPlatformIDs(num_p.value, plats, None)
            chosen_dev = None
            for p in plats:
                num_d = c_uint(0)
                if cl.clGetDeviceIDs(p, self.CL_DEVICE_TYPE_GPU, 0, None, byref(num_d)) == 0 and num_d.value > 0:
                    devs = (c_void_p * num_d.value)()
                    cl.clGetDeviceIDs(p, self.CL_DEVICE_TYPE_GPU, num_d.value, devs, None)
                    chosen_dev = devs[0]
                    pbuf = create_string_buffer(256)
                    cl.clGetPlatformInfo(p, 0x0902, 256, pbuf, None)
                    self.platform_name = pbuf.value.decode("utf-8", "ignore").strip()
                    break
            if not chosen_dev:
                self.error = "OpenCL GPU aygıtı bulunamadı"
                self.compiling = False
                return

            self.device = chosen_dev
            dbuf = create_string_buffer(256)
            cl.clGetDeviceInfo(chosen_dev, 0x102B, 256, dbuf, None)
            self.device_name = dbuf.value.decode("utf-8", "ignore").strip()
            cus = c_uint(0)
            cl.clGetDeviceInfo(chosen_dev, 0x1002, 4, byref(cus), None)
            self.compute_units = cus.value
            vram = c_uint64(0)
            cl.clGetDeviceInfo(chosen_dev, 0x101F, 8, byref(vram), None)
            self.vram_mb = int(vram.value // (1024 * 1024))

            err = c_int(0)
            dev_arr = (c_void_p * 1)(chosen_dev)
            self.ctx = cl.clCreateContext(None, 1, dev_arr, None, None, byref(err))
            if err.value != 0:
                self.error = f"clCreateContext failed: {err.value}"
                self.compiling = False
                return
            self.queue = cl.clCreateCommandQueue(self.ctx, chosen_dev, 0, byref(err))
            if err.value != 0:
                self.error = f"clCreateCommandQueue failed: {err.value}"
                self.compiling = False
                return

            src_bytes = OPENCL_KERNEL_SRC.encode("utf-8")
            cache_key = hashlib.sha256(src_bytes + self.device_name.encode("utf-8")).hexdigest()[:16]
            cache_path = os.path.join(tempfile.gettempdir(), f"sirius_ocl_{cache_key}.bin")
            loaded_from_cache = False
            if os.path.isfile(cache_path):
                try:
                    with open(cache_path, "rb") as cf:
                        bin_data = cf.read()
                    if len(bin_data) > 64:
                        bin_buf = create_string_buffer(bin_data, len(bin_data))
                        bin_len = c_size_t(len(bin_data))
                        bin_ptr = (c_void_p * 1)(ctypes.addressof(bin_buf))
                        bin_stat = c_int(0)
                        prog_c = cl.clCreateProgramWithBinary(self.ctx, 1, dev_arr, byref(bin_len), bin_ptr, byref(bin_stat), byref(err))
                        if err.value == 0 and bin_stat.value == 0 and prog_c:
                            if cl.clBuildProgram(prog_c, 1, dev_arr, b"-cl-fast-relaxed-math -cl-mad-enable", None, None) == 0:
                                self.prog = prog_c
                                loaded_from_cache = True
                except Exception:
                    loaded_from_cache = False

            if not loaded_from_cache:
                src_ptr = c_char_p(src_bytes)
                src_len = c_size_t(len(src_bytes))
                self.prog = cl.clCreateProgramWithSource(self.ctx, 1, byref(src_ptr), byref(src_len), byref(err))
                if err.value != 0:
                    self.error = f"clCreateProgramWithSource failed: {err.value}"
                    self.compiling = False
                    return
                build_err = cl.clBuildProgram(self.prog, 1, dev_arr, b"-cl-fast-relaxed-math -cl-mad-enable", None, None)
                if build_err != 0:
                    log_sz = c_size_t(0)
                    cl.clGetProgramBuildInfo(self.prog, chosen_dev, 0x1183, 0, None, byref(log_sz))
                    log_buf = create_string_buffer(max(1, log_sz.value))
                    cl.clGetProgramBuildInfo(self.prog, chosen_dev, 0x1183, log_sz.value, log_buf, None)
                    self.error = f"OpenCL build error ({build_err}): {log_buf.value.decode('utf-8', 'ignore')[:600]}"
                    self.compiling = False
                    return
                # Save compiled GCN binary cache for instant (<0.3s) future launches!
                try:
                    bin_sz = (c_size_t * 1)(0)
                    if cl.clGetProgramInfo(self.prog, 0x1165, ctypes.sizeof(bin_sz), bin_sz, None) == 0 and bin_sz[0] > 64:
                        raw_b = create_string_buffer(bin_sz[0])
                        ptrs = (c_void_p * 1)(ctypes.addressof(raw_b))
                        if cl.clGetProgramInfo(self.prog, 0x1166, ctypes.sizeof(ptrs), ptrs, None) == 0:
                            with open(cache_path, "wb") as cf:
                                cf.write(raw_b.raw)
                except Exception:
                    pass

            self.kernel = cl.clCreateKernel(self.prog, b"sirius_scan_64", byref(err))
            if err.value != 0:
                self.error = f"clCreateKernel(sirius_scan_64) failed: {err.value}"
                return
            self.bloom_scan_kernel = cl.clCreateKernel(self.prog, b"sirius_scan_bloom_64", byref(err))
            self.bloom_glv6_kernel = cl.clCreateKernel(self.prog, b"sirius_scan_bloom_glv6_64", byref(err))
            self.bloom_uncomp_kernel = cl.clCreateKernel(self.prog, b"sirius_scan_bloom_uncomp_64", byref(err))
            self.weak2015_kernel = cl.clCreateKernel(self.prog, b"sirius_weak2015_64", byref(err))
            self.braindict_kernel = cl.clCreateKernel(self.prog, b"sirius_braindict_64", byref(err))
            self.bsgs_kernel = cl.clCreateKernel(self.prog, b"sirius_bsgs_64", byref(err))
            self.kang_kernel = cl.clCreateKernel(self.prog, b"sirius_kang_64", byref(err))
            self.shift_kernel = cl.clCreateKernel(self.prog, b"sirius_shift_anchors_64", byref(err))
            self.p4_s1_kernel = cl.clCreateKernel(self.prog, b"polaris_s1_prefix", byref(err))
            self.p4_s2_kernel = cl.clCreateKernel(self.prog, b"polaris_s2_inv", byref(err))
            self.p4_s3a_kernel = cl.clCreateKernel(self.prog, b"polaris_s3a_invdx", byref(err))
            self.p4_s3b_kernel = cl.clCreateKernel(self.prog, b"polaris_s3b_ec", byref(err))
            self.p4_s3b_xonly_kernel = cl.clCreateKernel(self.prog, b"polaris_s3b_xonly", byref(err))
            self.p4_s3c_kernel = cl.clCreateKernel(self.prog, b"polaris_s3c_adv", byref(err))
            self._p4_active_s3b = self.p4_s3b_kernel
            self.p4_s4_single_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_single", byref(err))
            self.p4_s4_bloom_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_bloom", byref(err))
            self.p4_s4_bloom_lean_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_bloom_lean", byref(err))
            self.p4_s4_chain_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_chain", byref(err))
            self.p4_s4_glv6_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_bloom_glv6", byref(err))
            self.p4_s4_glv6_p2sh_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_bloom_glv6_p2sh", byref(err))
            self.p4_s4_hybrid_2x_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_hybrid_2x", byref(err))
            self.p4_s4_hybrid_2x_p2sh_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_hybrid_2x_p2sh", byref(err))
            self.p4_s4_hybrid_6x_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_hybrid_6x", byref(err))
            self.p4_s4_hybrid_6x_p2sh_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_hybrid_6x_p2sh", byref(err))
            self.p4_s4_chain_hyb_2x_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_chain_hyb_2x", byref(err))
            self.p4_s4_chain_hyb_2x_p2sh_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_chain_hyb_2x_p2sh", byref(err))
            self.p4_s4_chain_hyb_6x_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_chain_hyb_6x", byref(err))
            self.p4_s4_chain_hyb_6x_p2sh_kernel = cl.clCreateKernel(self.prog, b"polaris_s4_chain_hyb_6x_p2sh", byref(err))
            self.p4_kang_v3_kernel = cl.clCreateKernel(self.prog, b"polaris_kang_v3", byref(err))
            self.p4_s3_bsgs_kernel = cl.clCreateKernel(self.prog, b"polaris_s3_bsgs_lean", byref(err))
            self.p4_zero_kernel = cl.clCreateKernel(self.prog, b"polaris_zero_u32", byref(err))
            self.p4_bsgs_build_kernel = cl.clCreateKernel(self.prog, b"polaris_bsgs_build_mega", byref(err))
            self.p4_bsgs_mega_kernel = cl.clCreateKernel(self.prog, b"polaris_s3_bsgs_mega", byref(err))
            self.p4_bsgs_build_split_kernel = cl.clCreateKernel(self.prog, b"polaris_bsgs_build_split", byref(err))
            self.p4_bsgs_split_kernel = cl.clCreateKernel(self.prog, b"polaris_s3_bsgs_split", byref(err))
            self.p4_bsgs_build_dual_kernel = cl.clCreateKernel(self.prog, b"polaris_bsgs_build_dual", byref(err))
            self.p4_bsgs_dual_kernel = cl.clCreateKernel(self.prog, b"polaris_s3_bsgs_dual", byref(err))
            self.p4_bsgs_resolve_kernel = cl.clCreateKernel(self.prog, b"polaris_bsgs_resolve", byref(err))
            self.p4_shift_dx_kernel = cl.clCreateKernel(self.prog, b"polaris_shift_dx", byref(err))
            self.p4_shift_add_kernel = cl.clCreateKernel(self.prog, b"polaris_shift_add", byref(err))
            self.p4_chain_bdx_kernel = cl.clCreateKernel(self.prog, b"polaris_chain_build_dx", byref(err))
            self.p4_chain_badd_kernel = cl.clCreateKernel(self.prog, b"polaris_chain_build_add", byref(err))
            self.p4_kinit_dx_kernel = cl.clCreateKernel(self.prog, b"polaris_kang_init_dx", byref(err))
            self.p4_kinit_add_kernel = cl.clCreateKernel(self.prog, b"polaris_kang_init_add", byref(err))
            self.p4_kinit_add_3s_kernel = cl.clCreateKernel(self.prog, b"polaris_kang_init_add_3s", byref(err))
            self.p4_kang3s_fwd_kernel = cl.clCreateKernel(self.prog, b"polaris_kang3s_fwd", byref(err))
            self.p4_kang3s_bwd_kernel = cl.clCreateKernel(self.prog, b"polaris_kang3s_bwd", byref(err))
            self.p4_kang3s_fwd_drift_kernel = cl.clCreateKernel(self.prog, b"polaris_kang3s_fwd_drift", byref(err))
            self.p4_kang3s_bwd_drift_kernel = cl.clCreateKernel(self.prog, b"polaris_kang3s_bwd_drift", byref(err))
            self.p4_kang3s_fwd_sota160_kernel = cl.clCreateKernel(self.prog, b"polaris_kang3s_fwd_sota160", byref(err))
            self.p4_kang3s_bwd_sota160_kernel = cl.clCreateKernel(self.prog, b"polaris_kang3s_bwd_sota160", byref(err))
            self.p4_kang2s_pp_desc_sota160_kernel = cl.clCreateKernel(self.prog, b"polaris_kang2s_pp_desc_sota160", byref(err))
            self.p4_kang2s_pp_asc_sota160_kernel = cl.clCreateKernel(self.prog, b"polaris_kang2s_pp_asc_sota160", byref(err))
            self._p4_half = POLARIS_HALF_MAX if self.vram_mb >= 7168 else (192 if self.vram_mb >= 4096 else (160 if self.vram_mb >= 3072 else (64 if self.vram_mb >= 1536 else 0)))
            self._p4_ready = bool(self._p4_half > 0 and self.p4_s1_kernel and self.p4_s2_kernel and self.p4_s3a_kernel and self.p4_s3b_kernel and self.p4_s3c_kernel and self.p4_s4_single_kernel)
            self._p4_alloc_threads = 0
            self._p4_alloc_half = 0
            self._p4_jX_buf = None
            self._p4_jY_buf = None
            self._p4_prod_buf = None
            self._p4_tot_buf = None
            self._p4_tmp_buf = None
            self._p4_inv_buf = None
            self._p4_outX_buf = None
            self._p4_outP_buf = None
            self._p4_last_j_sig = None
            self._p4_jump_pts = []
            self._p4_stride_pts = {}
            self._custom_bloom_cache = None
            self._wtab_uploaded = False

            # Allocate buffers for Standard / BSGS (up to 73,728 threads on 8GB+ GPUs) & Kangaroo / Rho
            self.max_threads = 73728 if self.vram_mb >= 7168 else 65536
            self.ptX_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, self.max_threads * 32, None, byref(err))
            self.ptY_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, self.max_threads * 32, None, byref(err))
            self.shift_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, 64, None, byref(err))
            self._gpu_anchor = None
            self._gpu_num_threads = 0
            self._gpu_anchor_steps = STEPS_PER_THREAD
            self.jX_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, JUMP_SLOTS * 32, None, byref(err))
            self.jY_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, JUMP_SLOTS * 32, None, byref(err))
            self.out_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, 16, None, byref(err))
            self.out_buf2 = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, 16, None, byref(err))
            self._s4_cand_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, S4_CAND_WORDS * 4, None, byref(err))
            self._s4_cand_buf2 = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, S4_CAND_WORDS * 4, None, byref(err))
            self.bloom_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, BLOOM_WORDS * 4, None, byref(err))
            self._chain_mask_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, 2048 * 4, None, byref(err))
            self._chain_h160_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, 64 * 5 * 4, None, byref(err))
            self._chain_tbl_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, 576 * 16 * 4, None, byref(err))
            self._chain_tbl_steps = 0
            self.bsgs_hit_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, (1 + MAX_BSGS_HITS * 3) * 4, None, byref(err))
            self._bsgs_l2_words = 8388608  # 32 MB Level-2 Bloom (eliminates M=524K hit overflow & CPU stall)
            b2_err = ctypes.c_int(0)
            self.bsgs_bloom_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, (BLOOM_WORDS + self._bsgs_l2_words) * 4, None, byref(b2_err))
            if b2_err.value != 0 or not self.bsgs_bloom_buf:
                self.bsgs_bloom_buf = None
                self._bsgs_l2_words = 0
            self.wTabX_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, 32 * 256 * 32, None, byref(err))
            self.wTabY_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, 32 * 256 * 32, None, byref(err))
            self.dict_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, 65536 * 64, None, byref(err))

            max_kangs = 589824 if self.vram_mb >= 4096 else 131072
            self._kang_base_kangs = max_kangs
            self._kang_vram_cap = 4718592 if self.vram_mb >= 7168 else (2359296 if self.vram_mb >= 4096 else 131072)
            self._max_kangs = max_kangs
            self._kinit_max_t = 65536
            self.kangX_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, max_kangs * 32, None, byref(err))
            self.kangY_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, max_kangs * 32, None, byref(err))
            self.kangD_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, max_kangs * 32, None, byref(err))
            self.kangH_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, max_kangs * 4, None, byref(err))
            self.kJX_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, 256 * 32, None, byref(err))
            self.kJY_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, 256 * 32, None, byref(err))
            self.kJD_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, 256 * 32, None, byref(err))
            self._k3s_jdist4_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, 256 * 16, None, byref(err))
            self._k3s_d4_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, max_kangs * 4, None, byref(err))
            self.dp_out_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, (1 + MAX_DP_OUT * 17) * 4, None, byref(err))
            self._pk_prod_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, max_kangs * 32, None, byref(err))
            self._pk_jidx_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, max_kangs, None, byref(err))
            self._kinit_tbl_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, 2048 * 16 * 4, None, byref(err))
            self._kinit_meta_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, 16 * 4, None, byref(err))
            self._kinit_tot_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, 65536 * 32, None, byref(err))
            self._kinit_tmp_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, 65536 * 32, None, byref(err))
            self._kinit_inv_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, 65536 * 32, None, byref(err))
            self._kinit_off_pt = scalar_mul(0x5A170001)
            self._kinit_neg_off_pt = (self._kinit_off_pt[0], SECP_P - self._kinit_off_pt[1])

            # Precompute jump points 1G..32G
            self._jump_pts = []
            cur = (GX, GY)
            for _ in range(HALF_STEPS):
                self._jump_pts.append(cur)
                cur = pt_add(cur, (GX, GY))
            self._stride_pt = scalar_mul(STEPS_PER_THREAD)
            self._last_j_kpd = 0
            self.ready = True
            self.compiling = False
            print(f"[SiriuS OpenCL] Ready: {self.device_name} ({self.compute_units} CUs, {self.vram_mb} MB VRAM){' [Polaris-4S H=' + str(self._p4_half) + ']' if self._p4_ready else ''}{' [Cache]' if loaded_from_cache else ''}", flush=True)
        except Exception as exc:
            self.error = str(exc)
            self.compiling = False
            print(f"[SiriuS OpenCL] Init failed: {exc}", flush=True)

    def _release_polaris_buffers(self):
        cl = self.cl
        for attr in ("_p4_prod_buf", "_p4_tot_buf", "_p4_tmp_buf", "_p4_inv_buf", "_p4_outX_buf", "_p4_outP_buf"):
            buf = getattr(self, attr, None)
            if buf:
                try:
                    cl.clReleaseMemObject(buf)
                except Exception:
                    pass
                setattr(self, attr, None)
        self._p4_alloc_threads = 0
        self._p4_alloc_half = 0

    def _ensure_kang_buffers(self, req_kangs, req_threads=65536, shrink=False):
        """v237 On-demand Kangaroo/Rho VRAM manager: scales up to 4.72M kangs (8w/SIMD) on 8GB+ GPUs and shrinks cleanly for 536M Mega-BSGS."""
        cl = self.cl
        target_k = min(max(int(req_kangs), self._kang_base_kangs), self._kang_vram_cap)
        if target_k > self._kang_base_kangs and self._p4_alloc_threads > 0:
            self._release_polaris_buffers()
        if (target_k > self._max_kangs) or (shrink and target_k < self._max_kangs):
            k_specs = (
                ("kangX_buf", target_k * 32),
                ("kangY_buf", target_k * 32),
                ("kangD_buf", target_k * 32),
                ("kangH_buf", target_k * 4),
                ("_k3s_d4_buf", target_k * 4),
                ("_pk_prod_buf", target_k * 32),
                ("_pk_jidx_buf", target_k),
            )
            old_bufs = {nm: getattr(self, nm, None) for nm, _ in k_specs}
            for nm, _ in k_specs:
                b = old_bufs[nm]
                if b:
                    try:
                        cl.clReleaseMemObject(b)
                    except Exception:
                        pass
                    setattr(self, nm, None)
            err = ctypes.c_int(0)
            ok = True
            new_bufs = {}
            for nm, sz in k_specs:
                b = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, sz, None, byref(err))
                if err.value != 0 or not b:
                    ok = False
                    break
                new_bufs[nm] = b
            if ok:
                for nm, b in new_bufs.items():
                    setattr(self, nm, b)
                self._max_kangs = target_k
            else:
                for b in new_bufs.values():
                    try:
                        cl.clReleaseMemObject(b)
                    except Exception:
                        pass
                # Safe fallback to compact base allocation
                fb = self._kang_base_kangs
                for nm, mult in (("kangX_buf", 32), ("kangY_buf", 32), ("kangD_buf", 32), ("kangH_buf", 4), ("_k3s_d4_buf", 4), ("_pk_prod_buf", 32), ("_pk_jidx_buf", 1)):
                    setattr(self, nm, cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, fb * mult, None, byref(err)))
                self._max_kangs = fb

        target_t = max(65536, int(req_threads))
        if target_t > self._kinit_max_t:
            new_t = max(target_t, 131072)
            t_names = ("_kinit_tot_buf", "_kinit_tmp_buf", "_kinit_inv_buf")
            for nm in t_names:
                b = getattr(self, nm, None)
                if b:
                    try:
                        cl.clReleaseMemObject(b)
                    except Exception:
                        pass
                    setattr(self, nm, None)
            err = ctypes.c_int(0)
            ok_t = True
            t_new = {}
            for nm in t_names:
                b = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, new_t * 32, None, byref(err))
                if err.value != 0 or not b:
                    ok_t = False
                    break
                t_new[nm] = b
            if ok_t:
                for nm, b in t_new.items():
                    setattr(self, nm, b)
                self._kinit_max_t = new_t
            else:
                for b in t_new.values():
                    try:
                        cl.clReleaseMemObject(b)
                    except Exception:
                        pass
                for nm in t_names:
                    setattr(self, nm, cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, 65536 * 32, None, byref(err)))
                self._kinit_max_t = 65536
        return self._max_kangs, self._kinit_max_t

    def _release_polaris_out_buffers(self):
        cl = self.cl
        for attr in ("_p4_outX_buf", "_p4_outP_buf"):
            buf = getattr(self, attr, None)
            if buf:
                try:
                    cl.clReleaseMemObject(buf)
                except Exception:
                    pass
                setattr(self, attr, None)

    def _ensure_polaris_buffers(self, num_threads, alloc_out=True):
        if not self._p4_ready or self._p4_half <= 0:
            return False
        cl = self.cl
        p4_half = min(self._p4_half, 192) if (not alloc_out) else self._p4_half
        p4_steps = p4_half * 2 + 1
        err = c_int(0)
        if len(self._p4_jump_pts) < self._p4_half:
            pts = list(self._p4_jump_pts)
            cur = pt_add(pts[-1], (GX, GY)) if pts else (GX, GY)
            for _ in range(len(pts), self._p4_half):
                pts.append(cur)
                cur = pt_add(cur, (GX, GY))
            self._p4_jump_pts = pts
        for h_opt in (self._p4_half, min(self._p4_half, 256), min(self._p4_half, 192), min(self._p4_half, 128), min(self._p4_half, 64), min(self._p4_half, 32), min(self._p4_half, 16)):
            if h_opt > 0 and h_opt not in self._p4_stride_pts:
                self._p4_stride_pts[h_opt] = scalar_mul(h_opt * 2 + 1)
        if not self._p4_jX_buf:
            self._p4_jX_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, (self._p4_half + 1) * 32, None, byref(err))
            if err.value != 0 or not self._p4_jX_buf:
                self._p4_ready = False
                return False
            self._p4_jY_buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_ONLY, (self._p4_half + 1) * 32, None, byref(err))
            if err.value != 0 or not self._p4_jY_buf:
                self._p4_ready = False
                return False
        if self._p4_alloc_threads == num_threads and self._p4_alloc_half == p4_half and self._p4_prod_buf:
            if not alloc_out:
                # Release outX/outPar buffers during Mega-BSGS/Las Vegas to stay compact!
                self._release_polaris_out_buffers()
                return True
            if self._p4_outX_buf and self._p4_outP_buf:
                return True
            for attr, nbytes in (("_p4_outX_buf", num_threads * p4_steps * 32), ("_p4_outP_buf", num_threads * p4_steps)):
                if getattr(self, attr, None) is None:
                    buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, nbytes, None, byref(err))
                    if err.value != 0 or not buf:
                        self._release_polaris_out_buffers()
                        if self._p4_half > 192:
                            self._release_polaris_buffers()
                            self._p4_half = 256 if self._p4_half > 256 else 192
                            self._p4_last_j_sig = None
                            return self._ensure_polaris_buffers(num_threads, alloc_out=alloc_out)
                        return False
                    setattr(self, attr, buf)
            return True
        self._release_polaris_buffers()
        specs = [
            ("_p4_prod_buf", num_threads * p4_half * 32),
            ("_p4_tot_buf",  num_threads * 32),
            ("_p4_tmp_buf",  num_threads * 32),
            ("_p4_inv_buf",  num_threads * 32),
        ]
        if alloc_out:
            specs.extend([
                ("_p4_outX_buf", num_threads * p4_steps * 32),
                ("_p4_outP_buf", num_threads * p4_steps),
            ])
        for attr, nbytes in specs:
            buf = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, nbytes, None, byref(err))
            if err.value != 0 or not buf:
                self._release_polaris_buffers()
                if self._p4_half > 192:
                    self._p4_half = 256 if self._p4_half > 256 else 192
                    self._p4_last_j_sig = None
                    print(f"[SiriuS OpenCL] Polaris-4S VRAM step-down -> H={self._p4_half} ({attr} {nbytes // (1024*1024)} MB)", flush=True)
                    return self._ensure_polaris_buffers(num_threads, alloc_out=alloc_out)
                self._p4_ready = False
                print(f"[SiriuS OpenCL] Polaris-4S alloc fallback ({attr}, {nbytes // (1024*1024)} MB, err={err.value})", flush=True)
                return False
            setattr(self, attr, buf)
        self._p4_alloc_threads = num_threads
        self._p4_alloc_half = p4_half
        return True

    def _p4_chunk_for_threads(self, num_threads):
        """v238 CU-Resonant S2 Inversion Chunking: aligns inv WGs to 1x-2x CU multiples (ch=32 at 73k, ch=16 at 36k/55k)."""
        if num_threads >= 65536 and num_threads % 2048 == 0:
            return 32
        if num_threads >= 32768 and num_threads % 1024 == 0:
            return 16
        if num_threads >= 4096 and num_threads % 512 == 0:
            return 8
        return 1

    def _sync_polaris_jump_table(self, num_threads, half_steps=None):
        p4_half = half_steps if half_steps is not None else self._p4_half
        p4_steps = p4_half * 2 + 1
        kpd = num_threads * p4_steps
        sig = (num_threads, p4_half)
        if self._p4_last_j_sig == sig:
            return
        disp_adv = scalar_mul(kpd % SECP_N)
        slots = p4_half + 1
        jx = (c_uint32 * (slots * 8))()
        jy = (c_uint32 * (slots * 8))()
        for s in range(p4_half):
            px, py = self._p4_jump_pts[s]
            x8, y8 = int_to_u32x8(px), int_to_u32x8(py)
            for i in range(8):
                jx[s * 8 + i] = x8[i]
                jy[s * 8 + i] = y8[i]
        dx8, dy8 = int_to_u32x8(disp_adv[0]), int_to_u32x8(disp_adv[1])
        for i in range(8):
            jx[p4_half * 8 + i] = dx8[i]
            jy[p4_half * 8 + i] = dy8[i]
        self.cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, 0, slots * 32, jx, 0, None, None)
        self.cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, 0, slots * 32, jy, 0, None, None)
        self._p4_last_j_sig = sig

    def _set_polaris_args(self, num_threads, half_steps=None, use_bloom=False, use_glv6=False, check_p2sh=0, h_words=None, target2_adj=0, hybrid_mode="OFF", use_chain_mask=False, chain_hybrid_mode="OFF", chain_n_targets=0):
        cl = self.cl
        p4_half = half_steps if half_steps is not None else self._p4_half
        p4_steps = p4_half * 2 + 1
        chunk_sz = self._p4_chunk_for_threads(num_threads)
        k1, k2 = self.p4_s1_kernel, self.p4_s2_kernel
        k3a = self.p4_s3a_kernel
        k3b = self.p4_s3b_xonly_kernel if (use_bloom and use_glv6 and self.p4_s3b_xonly_kernel) else self.p4_s3b_kernel
        k3c = self.p4_s3c_kernel
        self._p4_active_s3b = k3b
        cl.clSetKernelArg(k1, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
        cl.clSetKernelArg(k1, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
        cl.clSetKernelArg(k1, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
        cl.clSetKernelArg(k1, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
        cl.clSetKernelArg(k1, 4, 4, byref(c_uint32(num_threads)))
        cl.clSetKernelArg(k1, 5, 4, byref(c_uint32(p4_half)))

        cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
        cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
        cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
        cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(num_threads)))
        cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(chunk_sz)))

        cl.clSetKernelArg(k3a, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
        cl.clSetKernelArg(k3a, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
        cl.clSetKernelArg(k3a, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
        cl.clSetKernelArg(k3a, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
        cl.clSetKernelArg(k3a, 4, 4, byref(c_uint32(num_threads)))
        cl.clSetKernelArg(k3a, 5, 4, byref(c_uint32(p4_half)))

        cl.clSetKernelArg(k3b, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
        cl.clSetKernelArg(k3b, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
        cl.clSetKernelArg(k3b, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
        cl.clSetKernelArg(k3b, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jY_buf)))
        cl.clSetKernelArg(k3b, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
        cl.clSetKernelArg(k3b, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outX_buf)))
        cl.clSetKernelArg(k3b, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outP_buf)))
        cl.clSetKernelArg(k3b, 7, 4, byref(c_uint32(num_threads)))
        cl.clSetKernelArg(k3b, 8, 4, byref(c_uint32(p4_half)))

        cl.clSetKernelArg(k3c, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
        cl.clSetKernelArg(k3c, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
        cl.clSetKernelArg(k3c, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
        cl.clSetKernelArg(k3c, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jY_buf)))
        cl.clSetKernelArg(k3c, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
        cl.clSetKernelArg(k3c, 5, 4, byref(c_uint32(num_threads)))
        cl.clSetKernelArg(k3c, 6, 4, byref(c_uint32(p4_half)))

        if hybrid_mode in ("2X", "2X_P2SH", "6X", "6X_P2SH"):
            kmap = {
                "2X": self.p4_s4_hybrid_2x_kernel,
                "2X_P2SH": self.p4_s4_hybrid_2x_p2sh_kernel,
                "6X": self.p4_s4_hybrid_6x_kernel,
                "6X_P2SH": self.p4_s4_hybrid_6x_p2sh_kernel,
            }
            k4 = kmap.get(hybrid_mode) or self.p4_s4_hybrid_2x_kernel
            cl.clSetKernelArg(k4, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outX_buf)))
            cl.clSetKernelArg(k4, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outP_buf)))
            cl.clSetKernelArg(k4, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.bloom_buf)))
            cl.clSetKernelArg(k4, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.out_buf)))
            cl.clSetKernelArg(k4, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
            cl.clSetKernelArg(k4, 5, 4, byref(c_uint32(num_threads)))
            cl.clSetKernelArg(k4, 6, 4, byref(c_uint32(p4_steps)))
            cl.clSetKernelArg(k4, 8, 4, byref(c_uint32(h_words[0])))
            cl.clSetKernelArg(k4, 9, 4, byref(c_uint32(h_words[1])))
            cl.clSetKernelArg(k4, 10, 4, byref(c_uint32(h_words[2])))
            cl.clSetKernelArg(k4, 11, 4, byref(c_uint32(h_words[3])))
            cl.clSetKernelArg(k4, 12, 4, byref(c_uint32(h_words[4])))
            cl.clSetKernelArg(k4, 13, 4, byref(c_uint32(target2_adj)))
            return k4, 7, c_size_t(num_threads // chunk_sz)
        if chain_hybrid_mode in ("2X", "2X_P2SH", "6X", "6X_P2SH") and self.p4_s4_chain_hyb_2x_kernel and self._chain_mask_buf and self._chain_h160_buf:
            ckmap = {
                "2X": self.p4_s4_chain_hyb_2x_kernel,
                "2X_P2SH": self.p4_s4_chain_hyb_2x_p2sh_kernel,
                "6X": self.p4_s4_chain_hyb_6x_kernel,
                "6X_P2SH": self.p4_s4_chain_hyb_6x_p2sh_kernel,
            }
            k4 = ckmap.get(chain_hybrid_mode) or self.p4_s4_chain_hyb_2x_kernel
            cl.clSetKernelArg(k4, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outX_buf)))
            cl.clSetKernelArg(k4, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outP_buf)))
            cl.clSetKernelArg(k4, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._chain_mask_buf)))
            cl.clSetKernelArg(k4, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._chain_h160_buf)))
            cl.clSetKernelArg(k4, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.bloom_buf)))
            cl.clSetKernelArg(k4, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.out_buf)))
            cl.clSetKernelArg(k4, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
            cl.clSetKernelArg(k4, 7, 4, byref(c_uint32(num_threads)))
            cl.clSetKernelArg(k4, 8, 4, byref(c_uint32(p4_steps)))
            cl.clSetKernelArg(k4, 10, 4, byref(c_uint32(max(1, int(chain_n_targets)))))
            return k4, 9, c_size_t(num_threads // chunk_sz)
        if use_chain_mask and self.p4_s4_chain_kernel and self._chain_mask_buf:
            k4 = self.p4_s4_chain_kernel
            cl.clSetKernelArg(k4, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outX_buf)))
            cl.clSetKernelArg(k4, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outP_buf)))
            cl.clSetKernelArg(k4, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._chain_mask_buf)))
            cl.clSetKernelArg(k4, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.bloom_buf)))
            cl.clSetKernelArg(k4, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
            cl.clSetKernelArg(k4, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self._s4_cand_buf)))
            cl.clSetKernelArg(k4, 6, 4, byref(c_uint32(num_threads)))
            cl.clSetKernelArg(k4, 7, 4, byref(c_uint32(p4_steps)))
            return k4, 8, c_size_t(num_threads // chunk_sz)
        if use_bloom:
            if use_glv6:
                k4 = self.p4_s4_glv6_p2sh_kernel if (check_p2sh and self.p4_s4_glv6_p2sh_kernel) else self.p4_s4_glv6_kernel
                cl.clSetKernelArg(k4, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outX_buf)))
                cl.clSetKernelArg(k4, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outP_buf)))
                cl.clSetKernelArg(k4, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.bloom_buf)))
                cl.clSetKernelArg(k4, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
                cl.clSetKernelArg(k4, 4, 4, byref(c_uint32(num_threads)))
                cl.clSetKernelArg(k4, 5, 4, byref(c_uint32(p4_steps)))
                cl.clSetKernelArg(k4, 7, 4, byref(c_uint32(1 if check_p2sh else 0)))
                return k4, 6, c_size_t(num_threads // chunk_sz)
            if not check_p2sh and self.p4_s4_bloom_lean_kernel:
                k4 = self.p4_s4_bloom_lean_kernel
                cl.clSetKernelArg(k4, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outX_buf)))
                cl.clSetKernelArg(k4, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outP_buf)))
                cl.clSetKernelArg(k4, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.bloom_buf)))
                cl.clSetKernelArg(k4, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
                cl.clSetKernelArg(k4, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._s4_cand_buf)))
                cl.clSetKernelArg(k4, 5, 4, byref(c_uint32(num_threads)))
                cl.clSetKernelArg(k4, 6, 4, byref(c_uint32(p4_steps)))
                return k4, 7, c_size_t(num_threads // chunk_sz)
            k4 = self.p4_s4_bloom_kernel
            cl.clSetKernelArg(k4, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outX_buf)))
            cl.clSetKernelArg(k4, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outP_buf)))
            cl.clSetKernelArg(k4, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.bloom_buf)))
            cl.clSetKernelArg(k4, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
            cl.clSetKernelArg(k4, 4, 4, byref(c_uint32(num_threads)))
            cl.clSetKernelArg(k4, 5, 4, byref(c_uint32(p4_steps)))
            cl.clSetKernelArg(k4, 7, 4, byref(c_uint32(1 if check_p2sh else 0)))
            return k4, 6, c_size_t(num_threads // chunk_sz)
        else:
            k4 = self.p4_s4_single_kernel
            cl.clSetKernelArg(k4, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outX_buf)))
            cl.clSetKernelArg(k4, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_outP_buf)))
            cl.clSetKernelArg(k4, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._s4_cand_buf)))
            cl.clSetKernelArg(k4, 3, 4, byref(c_uint32(num_threads)))
            cl.clSetKernelArg(k4, 4, 4, byref(c_uint32(p4_steps)))
            cl.clSetKernelArg(k4, 6, 4, byref(c_uint32(target2_adj)))
            return k4, 5, c_size_t(num_threads // chunk_sz)

    def _enqueue_p4_ec(self, g_size, g_inv_size, l_size, s3b_k=None):
        """v252 Polaris-5S 14-bit mad24 EC Pipeline: S1 -> S2 -> S3A(invDx) -> S3B(EC) -> S3C(adv)."""
        cl = self.cl
        cl.clEnqueueNDRangeKernel(self.queue, self.p4_s1_kernel, 1, None, byref(g_size), byref(l_size), 0, None, None)
        cl.clEnqueueNDRangeKernel(self.queue, self.p4_s2_kernel, 1, None, byref(g_inv_size), byref(l_size), 0, None, None)
        cl.clEnqueueNDRangeKernel(self.queue, self.p4_s3a_kernel, 1, None, byref(g_size), byref(l_size), 0, None, None)
        cl.clEnqueueNDRangeKernel(self.queue, s3b_k or self.p4_s3b_kernel, 1, None, byref(g_size), byref(l_size), 0, None, None)
        cl.clEnqueueNDRangeKernel(self.queue, self.p4_s3c_kernel, 1, None, byref(g_size), byref(l_size), 0, None, None)

    @staticmethod
    def _verify_s4_cands(cand_buf, target_bset, decode_key_fn, min_k=1, max_k=SECP_N - 1):
        """v252 Zero-Call CPU verifier: checks ~35 sentinel-4 keys/dispatch in ~0.04ms via C hashlib (zero scalar_mul unless Hash160 matches!)
        plus rare 1-in-4.3B round-76 out2 candidates (bit 31 set). Returns (found_k, matched_h160_hex) or None."""
        cnt = min(MAX_S4_CANDS, int(cand_buf[0]))
        if cnt <= 0 or not target_bset:
            return None
        _sha256 = hashlib.sha256
        _new = hashlib.new
        _pack = struct.pack
        for i in range(cnt):
            ob = 1 + i * 11
            h_tid = int(cand_buf[ob + 8])
            raw_step = int(cand_buf[ob + 9])
            h_disp = int(cand_buf[ob + 10])
            if (raw_step & 0x80000000) != 0:
                h_step = raw_step & 0x7FFFFFFF
                found_k = decode_key_fn(h_disp, h_tid, h_step)
                if min_k <= found_k <= max_k:
                    pt_chk = scalar_mul(found_k)
                    if pt_chk:
                        pub_c = bytes([3 if (pt_chk[1] & 1) else 2]) + pt_chk[0].to_bytes(32, "big")
                        hd = _new("ripemd160", _sha256(pub_c).digest()).digest()
                        if hd in target_bset:
                            return found_k, hd.hex()
            else:
                x_be = _pack(
                    ">8I",
                    cand_buf[ob + 7], cand_buf[ob + 6], cand_buf[ob + 5], cand_buf[ob + 4],
                    cand_buf[ob + 3], cand_buf[ob + 2], cand_buf[ob + 1], cand_buf[ob],
                )
                h2 = _new("ripemd160", _sha256(b"\x02" + x_be).digest()).digest()
                h3 = _new("ripemd160", _sha256(b"\x03" + x_be).digest()).digest()
                if h2 in target_bset or h3 in target_bset:
                    found_k = decode_key_fn(h_disp, h_tid, raw_step)
                    if min_k <= found_k <= max_k:
                        pt_chk = scalar_mul(found_k)
                        if pt_chk:
                            pub_c = bytes([3 if (pt_chk[1] & 1) else 2]) + pt_chk[0].to_bytes(32, "big")
                            hd = _new("ripemd160", _sha256(pub_c).digest()).digest()
                            if hd in target_bset:
                                return found_k, hd.hex()
        return None

    def _sync_jump_table(self, num_threads):
        kpd = num_threads * STEPS_PER_THREAD
        if self._last_j_kpd == kpd:
            return
        disp_adv = scalar_mul(kpd)
        jx = (c_uint32 * (JUMP_SLOTS * 8))()
        jy = (c_uint32 * (JUMP_SLOTS * 8))()
        for s in range(HALF_STEPS):
            px, py = self._jump_pts[s]
            x8, y8 = int_to_u32x8(px), int_to_u32x8(py)
            for i in range(8):
                jx[s * 8 + i] = x8[i]
                jy[s * 8 + i] = y8[i]
        dx8, dy8 = int_to_u32x8(disp_adv[0]), int_to_u32x8(disp_adv[1])
        for i in range(8):
            jx[HALF_STEPS * 8 + i] = dx8[i]
            jy[HALF_STEPS * 8 + i] = dy8[i]
        self.cl.clEnqueueWriteBuffer(self.queue, self.jX_buf, 1, 0, JUMP_SLOTS * 32, jx, 0, None, None)
        self.cl.clEnqueueWriteBuffer(self.queue, self.jY_buf, 1, 0, JUMP_SLOTS * 32, jy, 0, None, None)
        self._last_j_kpd = kpd

    def _upload_anchors(self, start_key, num_threads, half_steps=HALF_STEPS, stride_pt=None):
        steps = half_steps * 2 + 1
        sp = stride_pt if stride_pt is not None else self._stride_pt
        base_pt = scalar_mul((start_key + half_steps) % SECP_N or 1)
        pts = batch_advance_points(base_pt, sp, num_threads)
        px_arr = (c_uint32 * (num_threads * 8))()
        py_arr = (c_uint32 * (num_threads * 8))()
        for t in range(num_threads):
            x8 = int_to_u32x8(pts[t][0])
            y8 = int_to_u32x8(pts[t][1])
            for i in range(8):
                px_arr[i * num_threads + t] = x8[i]
                py_arr[i * num_threads + t] = y8[i]
        self.cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, num_threads * 32, px_arr, 0, None, None)
        self.cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, num_threads * 32, py_arr, 0, None, None)
        self._gpu_anchor = start_key
        self._gpu_num_threads = num_threads
        self._gpu_anchor_steps = steps

    def _move_anchors_to(self, new_anchor, num_threads, half_steps=HALF_STEPS, stride_pt=None):
        steps = half_steps * 2 + 1
        if (
            self._gpu_anchor is None
            or self._gpu_num_threads != num_threads
            or self._gpu_anchor_steps != steps
            or not self.shift_kernel
        ):
            self._upload_anchors(new_anchor, num_threads, half_steps=half_steps, stride_pt=stride_pt)
            return
        delta = (new_anchor - self._gpu_anchor) % SECP_N
        if delta == 0:
            return
        min_safe = num_threads * steps + 64
        if delta <= min_safe or (SECP_N - delta) <= min_safe:
            self._upload_anchors(new_anchor, num_threads, half_steps=half_steps, stride_pt=stride_pt)
            return
        dx_pt = scalar_mul(delta)
        dxy = (c_uint32 * 16)()
        x8, y8 = int_to_u32x8(dx_pt[0]), int_to_u32x8(dx_pt[1])
        for w in range(8):
            dxy[w] = x8[w]
            dxy[8 + w] = y8[w]
        cl = self.cl
        cl.clEnqueueWriteBuffer(self.queue, self.shift_buf, 1, 0, 64, dxy, 0, None, None)
        g_size = c_size_t(num_threads)
        l_size = c_size_t(64)
        if self._p4_ready and self.p4_shift_dx_kernel and self.p4_shift_add_kernel and self._p4_alloc_threads == num_threads and self._p4_tot_buf:
            chunk_sz = self._p4_chunk_for_threads(num_threads)
            g_inv = c_size_t(num_threads // chunk_sz)
            kd, k2, ka = self.p4_shift_dx_kernel, self.p4_s2_kernel, self.p4_shift_add_kernel
            cl.clSetKernelArg(kd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(kd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
            cl.clSetKernelArg(kd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
            cl.clSetKernelArg(kd, 3, 4, byref(c_uint32(num_threads)))
            cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
            cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
            cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
            cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(num_threads)))
            cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(chunk_sz)))
            cl.clSetKernelArg(ka, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(ka, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
            cl.clSetKernelArg(ka, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
            cl.clSetKernelArg(ka, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
            cl.clSetKernelArg(ka, 4, 4, byref(c_uint32(num_threads)))
            cl.clEnqueueNDRangeKernel(self.queue, kd, 1, None, byref(g_size), byref(l_size), 0, None, None)
            cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(g_inv), byref(l_size), 0, None, None)
            cl.clEnqueueNDRangeKernel(self.queue, ka, 1, None, byref(g_size), byref(l_size), 0, None, None)
        else:
            sk = self.shift_kernel
            cl.clSetKernelArg(sk, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(sk, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
            cl.clSetKernelArg(sk, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
            cl.clSetKernelArg(sk, 3, 4, byref(c_uint32(num_threads)))
            cl.clEnqueueNDRangeKernel(self.queue, sk, 1, None, byref(g_size), byref(l_size), 0, None, None)
        self._gpu_anchor = new_anchor

    def _set_common_args(self, num_threads, h_words, target2_adj):
        cl = self.cl
        k = self.kernel
        cl.clSetKernelArg(k, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
        cl.clSetKernelArg(k, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
        cl.clSetKernelArg(k, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.jX_buf)))
        cl.clSetKernelArg(k, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.jY_buf)))
        cl.clSetKernelArg(k, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.out_buf)))
        cl.clSetKernelArg(k, 5, 4, byref(c_uint32(num_threads)))
        cl.clSetKernelArg(k, 7, 4, byref(c_uint32(h_words[0])))
        cl.clSetKernelArg(k, 8, 4, byref(c_uint32(h_words[1])))
        cl.clSetKernelArg(k, 9, 4, byref(c_uint32(h_words[2])))
        cl.clSetKernelArg(k, 10, 4, byref(c_uint32(h_words[3])))
        cl.clSetKernelArg(k, 11, 4, byref(c_uint32(h_words[4])))
        cl.clSetKernelArg(k, 12, 4, byref(c_uint32(target2_adj)))

    def stop(self):
        with self._lock:
            self._session_id += 1
            self.running = False
            self.speed = 0
            self.eff_speed = 0
            self.primary_speed = 0
            self.last_key_hex = ""
            self.lv_stage = ""
            self.hybrid_mode = "OFF"
            self.hybrid_pool_count = 0
            self._uni_ctx = None
            self._chain_ctx = None
            self._ocl_trap_count = 0
            self._ocl_clone_respawns = 0
            self._ocl_wall_reflections = 0
            self.range_wraps = 0
            self.range_done = False
            self.range_done_reason = ""
            self.range_progress = 0.0
            self._kang_live = None
            self._kang_dp_path = None
            self._rho_live = None
        self._stop_ev.set()
        t = self._thread
        if t and t.is_alive() and t is not threading.current_thread():
            t.join(timeout=2.0)
        self._save_checkpoints(force=True)

    def _mark_range_wrap(self, reason="EXACT_100", done=False):
        with self._lock:
            self.range_wraps += 1
            self.range_done_reason = reason
            self.range_progress = 1.0
            if done:
                self.range_done = True

    def _load_embedded_ilave_pool(self):
        """Loads embedded funded BTC wallets ONLY from index_api_ek.html in the SAME directory (never crosses from index.html into api_ek/)."""
        if self._embedded_pool_cache is not None:
            return self._embedded_pool_cache
        base_dir = os.path.dirname(os.path.abspath(__file__))
        candidates = [
            os.path.join(base_dir, "index_api_ek.html"),
        ]
        h160_list = []
        p2sh_list = []
        addr_map = {}
        p2sh_addr_map = {}
        marker = 'const EMBEDDED_CUSTOM_ADDR_STRING = "'
        for p in candidates:
            if not os.path.isfile(p):
                continue
            try:
                with open(p, "r", encoding="utf-8", errors="ignore") as fp:
                    for line in fp:
                        pos = line.find(marker)
                        if pos != -1:
                            s0 = pos + len(marker)
                            s1 = line.find('";', s0)
                            if s1 == -1:
                                s1 = line.rfind('"')
                            raw = line[s0:s1]
                            tokens = raw.replace("\\n", "\n").splitlines()
                            for tok in tokens:
                                addr = tok.strip()
                                if not addr:
                                    continue
                                kind, hx = decode_btc_address_h160(addr)
                                if not hx:
                                    continue
                                if kind == "p2sh":
                                    if hx not in p2sh_addr_map:
                                        p2sh_addr_map[hx] = addr
                                        p2sh_list.append(hx)
                                else:
                                    if hx not in addr_map:
                                        addr_map[hx] = addr
                                        h160_list.append(hx)
                            break
                if h160_list or p2sh_list:
                    print(f"[SiriuS OpenCL] Loaded embedded wallet pool: {len(h160_list)} P2PKH/bc1q + {len(p2sh_list)} P2SH ({len(h160_list) + len(p2sh_list)} total)", flush=True)
                    break
            except Exception:
                pass
        self._embedded_pool_cache = (h160_list, p2sh_list, addr_map, p2sh_addr_map)
        return self._embedded_pool_cache

    def _load_solved_ids(self):
        fallback = set(range(1, 71)) | {75, 80, 85, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135}
        for base in (os.getcwd(), os.path.dirname(os.path.abspath(__file__))):
            p = os.path.join(base, "all_160_puzzles.json")
            if os.path.exists(p):
                try:
                    with open(p, "r", encoding="utf-8") as fp:
                        arr = json.load(fp)
                    ids = {int(x["id"]) for x in arr if isinstance(x, dict) and str(x.get("status", "")).upper() == "SOLVED" and str(x.get("id", "")).isdigit()}
                    if ids:
                        return ids
                except Exception:
                    pass
        return fallback

    def _is_solved_target(self, t_id, tgt=None):
        if isinstance(tgt, dict):
            if tgt.get("solved") is True or str(tgt.get("status", "")).upper() == "SOLVED":
                return True
        try:
            return int(str(t_id).strip()) in self._solved_ids
        except Exception:
            return False

    def _is_solved_key(self, c_key):
        try:
            head = str(c_key).split("|", 1)[0].strip()
            return int(head) in self._solved_ids
        except Exception:
            return False

    def _load_mode_ckpt(self, key):
        with self._mode_ckpt_lock:
            try:
                if not os.path.exists(self._mode_ckpt_path):
                    return None
                with open(self._mode_ckpt_path, "r", encoding="utf-8") as fp:
                    d = json.load(fp)
                return d.get(key) if isinstance(d, dict) else None
            except Exception:
                return None

    def _is_solved_mode_key(self, key, val=None):
        ks = str(key or "").strip()
        if ks.startswith("MASK_"):
            parts = ks.split("_")
            if len(parts) >= 2 and self._is_solved_target(parts[1]):
                return True
        if ks.startswith("BSGS_"):
            parts = ks.split("|")
            if len(parts) >= 2:
                for tid_s in parts[1].split(","):
                    if tid_s.strip() and self._is_solved_target(tid_s.strip()):
                        return True
        if isinstance(val, dict):
            if val.get("solved") is True:
                return True
            tids = val.get("targetIds")
            if isinstance(tids, list) and any(self._is_solved_target(tid) for tid in tids):
                return True
            anchors = val.get("anchors")
            if ks.startswith("CHAIN_") and isinstance(anchors, list) and anchors:
                for a in anchors:
                    try:
                        bl = int(str(a), 16).bit_length()
                        if bl in self._solved_ids:
                            return True
                    except Exception:
                        pass
        return False

    def _save_mode_ckpt(self, key, val):
        if self._is_solved_mode_key(key, val):
            return
        with self._mode_ckpt_lock:
            try:
                d = {}
                if os.path.exists(self._mode_ckpt_path):
                    try:
                        with open(self._mode_ckpt_path, "r", encoding="utf-8") as fp:
                            loaded = json.load(fp)
                        if isinstance(loaded, dict):
                            d = {k: v for k, v in loaded.items() if not self._is_solved_mode_key(k, v)}
                    except Exception:
                        d = {}
                d[key] = val
                tmp_p = self._mode_ckpt_path + f".{os.getpid()}.tmp"
                with open(tmp_p, "w", encoding="utf-8") as fp:
                    json.dump(d, fp, indent=2)
                os.replace(tmp_p, self._mode_ckpt_path)
            except Exception:
                pass

    def _del_mode_ckpt(self, key):
        with self._mode_ckpt_lock:
            try:
                if not os.path.exists(self._mode_ckpt_path):
                    return
                with open(self._mode_ckpt_path, "r", encoding="utf-8") as fp:
                    d = json.load(fp)
                if isinstance(d, dict) and key in d:
                    del d[key]
                    tmp_p = self._mode_ckpt_path + f".{os.getpid()}.tmp"
                    with open(tmp_p, "w", encoding="utf-8") as fp:
                        json.dump(d, fp, indent=2)
                    os.replace(tmp_p, self._mode_ckpt_path)
            except Exception:
                pass

    def _load_checkpoints(self):
        try:
            if not os.path.exists(self._ckpt_path):
                return
            with open(self._ckpt_path, "r", encoding="utf-8") as fp:
                d = json.load(fp)
            if not isinstance(d, dict):
                return
            with self._lock:
                for k, v in (d.get("cursors") or {}).items():
                    if not self._is_solved_key(k):
                        self._saved_cursors[str(k)] = int(v, 16) if isinstance(v, str) and v else None
                for k, v in (d.get("blk_disps") or {}).items():
                    if not self._is_solved_key(k):
                        self._saved_blk_disps[str(k)] = int(v or 0)
                for k, v in (d.get("dyn_steps") or {}).items():
                    if not self._is_solved_key(k):
                        self._saved_dyn_steps[str(k)] = int(v or 0)
                for k, v in (d.get("uni_steps") or {}).items():
                    if not self._is_solved_key(k):
                        self._uni_steps[str(k)] = int(v or 0)
                for k, v in (d.get("uni_seq") or {}).items():
                    if not self._is_solved_key(k) and isinstance(v, str) and v:
                        self._uni_seq[str(k)] = int(v, 16)
        except Exception:
            pass

    def _save_checkpoints(self, force=False):
        now_t = time.perf_counter()
        if not force and (not self._ckpt_dirty or (now_t - self._last_ckpt_save) < 5.0):
            return
        try:
            with self._lock:
                if not self._ckpt_dirty and not force:
                    return
                def _cap(mp):
                    filt = [(k, v) for k, v in mp.items() if not self._is_solved_key(k)]
                    return dict(filt[-256:]) if len(filt) > 256 else dict(filt)
                payload = {
                    "v": 1,
                    "cursors": {k: (f"{v:x}" if isinstance(v, int) else None) for k, v in _cap(self._saved_cursors).items()},
                    "blk_disps": {k: int(v) for k, v in _cap(self._saved_blk_disps).items()},
                    "dyn_steps": {k: int(v) for k, v in _cap(self._saved_dyn_steps).items()},
                    "uni_steps": {k: int(v) for k, v in _cap(self._uni_steps).items()},
                    "uni_seq": {k: f"{v:x}" for k, v in _cap(self._uni_seq).items() if isinstance(v, int)},
                }
                self._ckpt_dirty = False
                self._last_ckpt_save = now_t
            tmp_p = self._ckpt_path + f".{os.getpid()}.tmp"
            with open(tmp_p, "w", encoding="utf-8") as fp:
                json.dump(payload, fp)
            os.replace(tmp_p, self._ckpt_path)
        except Exception:
            pass

    def reset_checkpoints(self):
        with self._lock:
            self._saved_cursors.clear()
            self._saved_blk_disps.clear()
            self._saved_dyn_steps.clear()
            self._uni_steps.clear()
            self._uni_seq.clear()
            self._ckpt_dirty = False
        try:
            if os.path.exists(self._ckpt_path):
                os.unlink(self._ckpt_path)
        except Exception:
            pass

    def _p4_threads_for_intensity(self, intensity):
        """v252 Polaris-5S Wave-Resonant H=512 Thread Geometry: aligns MAX to 24 waves/CU (55,296 on RX 580 -> exact 2x S1/S3A/S3B 12w/CU + exact 1x S4 24w/CU, zero tail waves, -25% VRAM, 490+ Mkey/s!)."""
        lvl = str(intensity or "HIGH").upper()
        if not self._p4_ready:
            fb = {"LOW": 8192, "MEDIUM": 16384, "HIGH": 32768, "ULTRA": 49152, "MAX": 65536}
            return fb.get(lvl, 32768)
        cu = max(1, int(self.compute_units or 0))
        h = max(32, int(self._p4_half or 160))
        bytes_per_t = h * 32 + (h * 2 + 1) * 33
        vram_budget_mb = 3680 if (self.vram_mb >= 7168 and h >= 256) else (1020 if self.vram_mb >= 4096 else 512)
        vram_cap_t = int((vram_budget_mb * 1024 * 1024) // max(1, bytes_per_t)) if self.vram_mb >= 4096 else 32768
        cap_t = min(self.max_threads, vram_cap_t)
        unit = cu * 512  # 8 waves/CU
        if self.vram_mb >= 4096 and 4096 <= unit <= cap_t:
            raw_max_m = max(1, cap_t // unit)
            # Snap MAX to exact multiple of 3*unit (24 waves/CU = LCM(12, 24)) when >= 3*unit fits -> eliminates S4 tail waves!
            max_m = (raw_max_m // 3) * 3 if raw_max_m >= 3 else raw_max_m
            nt_max = max_m * unit
            nt_ultra = max(unit, ((max_m * 2) // 3) * unit) if max_m >= 3 else (max(1, max_m - 1) * unit if max_m >= 2 else unit)
            nt_hi = ((cu * 768) & ~63) if max_m >= 3 else unit  # 12 waves/CU (exact 1x S1/S3A/S3B round!)
            nt_med = unit
            nt_low = max(4096, (unit // 2) & ~63)
            imap = {"LOW": nt_low, "MEDIUM": nt_med, "HIGH": nt_hi, "ULTRA": nt_ultra, "MAX": nt_max}
        else:
            imap = {"LOW": 8192, "MEDIUM": 16384, "HIGH": 32768, "ULTRA": 32768, "MAX": 32768}
        nt = imap.get(lvl, imap["HIGH"])
        return min(self.max_threads, max(64, (nt // 64) * 64))

    def _k3s_geom_for_intensity(self, intensity, span_bits):
        """v237 Polaris-8W CU-Resonant Occupancy & Montgomery Amortization Geometry:
        Unlocks 4-8 waves/SIMD (up to 73,728x64 = 4.72M kangs, +113.6% / 2.14x live on RX 580!) while scaling M to span_bits so M*2^dp << sqrt(W)."""
        lvl = str(intensity or "HIGH").upper()
        cu = max(1, int(self.compute_units or 0))
        u = cu * 64
        vcap = max(self._max_kangs, getattr(self, "_kang_vram_cap", self._max_kangs))
        if self.vram_mb >= 4096 and cu >= 16 and (u % 256) == 0 and u <= 4096:
            # RX 580 (cu=36 -> u=2304):
            #   LOW=9216x16(147k), MED=18432x16(295k), HIGH=36864x32(1.18M, 349M/s),
            #   ULTRA=36864x64(2.36M, 398M/s), MAX=73728x64(4.72M, 433M/s = 2.14x!)
            max_pair = (
                (32 * u, 64) if (span_bits >= 77 and vcap >= 32 * u * 64)
                else ((16 * u, 64) if (span_bits >= 71 and vcap >= 16 * u * 64)
                      else ((16 * u, 32) if (span_bits >= 65 and vcap >= 16 * u * 32) else (16 * u, 16)))
            )
            ultra_pair = (
                (16 * u, 64) if (span_bits >= 71 and vcap >= 16 * u * 64)
                else ((16 * u, 32) if (span_bits >= 65 and vcap >= 16 * u * 32) else (16 * u, 16))
            )
            high_pair = (
                (16 * u, 32) if (span_bits >= 65 and vcap >= 16 * u * 32)
                else (16 * u, 16)
            )
            gmap = {
                "LOW": (4 * u, 16),
                "MEDIUM": (8 * u, 16),
                "HIGH": high_pair,
                "ULTRA": ultra_pair,
                "MAX": max_pair,
            }
            k_threads, k_per = gmap.get(lvl, gmap["HIGH"])
        else:
            kmap3 = {"LOW": 2048, "MEDIUM": 4096, "HIGH": 8192, "ULTRA": 16384, "MAX": 32768}
            k_threads, k_per = kmap3.get(lvl, 8192), 32
        # Strict span_bits DP-overhead guard: keep M * 2^dp << sqrt(W) across all puzzle sizes!
        if span_bits <= 46 and k_threads * k_per > 1024 * 32:
            k_threads, k_per = 1024, 32
        elif span_bits <= 50 and k_threads * k_per > 2048 * 32:
            k_threads, k_per = 2048, 32
        elif span_bits <= 55 and k_threads * k_per > 4 * u * 16:
            k_threads, k_per = (4 * u if (u <= 2304 and (4 * u) % 256 == 0) else 4096), 16
        elif span_bits <= 59 and k_threads * k_per > 8 * u * 16:
            k_threads, k_per = (8 * u if (u <= 2304 and (8 * u) % 256 == 0) else 8192), 16
        elif span_bits <= 64 and k_threads * k_per > 16 * u * 16:
            k_threads, k_per = (16 * u if (u <= 2304 and (16 * u) % 256 == 0) else 16384), 16
        elif span_bits <= 70 and k_threads * k_per > 16 * u * 32:
            k_threads, k_per = (16 * u if (u <= 2304 and (16 * u) % 256 == 0) else 16384), 32
        elif span_bits <= 76 and k_threads * k_per > 16 * u * 64:
            k_threads, k_per = (16 * u if (u <= 2304 and (16 * u) % 256 == 0) else 16384), 64
        max_kt = max(1024, ((vcap // k_per) // 256) * 256)
        k_threads = min(k_threads, max_kt)
        return k_threads, k_per

    def _k3s_chunk_for_threads(self, k_threads):
        """v237 2xCU-Resonant chunkSz selector: aligns polaris_s2_inv to 2*CU WGs (72 WGs on RX 580, ch=8/16 -> inv drops 22.6%->7.3%!)."""
        cu = max(1, int(self.compute_units or 0))
        u = cu * 64
        if cu >= 16 and k_threads >= 4 * u and (k_threads % (2 * u)) == 0:
            ch = k_threads // (2 * u)
            if 1 <= ch <= 16:
                return ch
        if cu >= 16 and k_threads >= u and (k_threads % u) == 0:
            ch = k_threads // u
            if 1 <= ch <= 16:
                return ch
        return 16 if (k_threads >= 32768 and (k_threads % 1024) == 0) else (8 if (k_threads >= 4096 and (k_threads % 512) == 0) else 4)

    def start(self, cfg):
        if not self.ready:
            return {"ok": False, "error": self.error or "OpenCL hazır değil"}
        self.stop()
        self._release_split_bsgs_bufs()
        intensity = str(cfg.get("intensity", "HIGH")).upper()
        self.num_threads = self._p4_threads_for_intensity(intensity)
        targets = cfg.get("targets") or []
        if not targets:
            return {"ok": False, "error": "Hedef listesi boş"}
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = "STD"
            self.win_event = None
            self.pending_delta = 0
            self.pending_traps = []
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.active_target_count = len(targets)
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run_loop, args=(my_sess, targets, cfg), daemon=True)
        self._thread.start()
        return {"ok": True, "threads": self.num_threads, "device": self.device_name, "sessionId": my_sess}

    def _build_hash160_bloom(self, custom_list, extra_h160="", p2sh_list=None):
        p2sh_list = p2sh_list or []
        n = len(custom_list)
        np = len(p2sh_list)
        sig = (n, custom_list[0] if n else "", custom_list[-1] if n else "", np, p2sh_list[0] if np else "", p2sh_list[-1] if np else "")
        if self._custom_bloom_cache and self._custom_bloom_cache[0] == sig:
            base_bloom, h_set, p2sh_set = self._custom_bloom_cache[1], self._custom_bloom_cache[2], self._custom_bloom_cache[3]
        else:
            base_bloom = (c_uint32 * BLOOM_WORDS)()
            h_set = set()
            p2sh_set = set()
            def _ins(raw, dst_set):
                h = str(raw or "").strip().lower().replace("0x", "")
                if len(h) != 40:
                    return
                dst_set.add(h)
                w0 = int(h[0:8], 16)
                w1 = int(h[8:16], 16)
                w2 = int(h[16:24], 16)
                g1 = (w0 ^ ((w1 * 0x9E3779B1) & 0xFFFFFFFF)) & 0xFFFFFFFF
                g2 = (w1 ^ ((w2 * 0x85EBCA6B) & 0xFFFFFFFF)) & 0xFFFFFFFF
                m1 = (1 << (g1 >> 27)) | (1 << ((g1 >> 22) & 31)) | (1 << ((g2 >> 17) & 31))
                m2 = (1 << (g2 >> 27)) | (1 << ((g2 >> 22) & 31)) | (1 << ((g1 >> 17) & 31))
                base_bloom[g1 & 0x7FFFF] |= m1
                base_bloom[g2 & 0x7FFFF] |= m2
            for raw in custom_list:
                _ins(raw, h_set)
            for raw in p2sh_list:
                _ins(raw, p2sh_set)
            self._custom_bloom_cache = (sig, base_bloom, h_set, p2sh_set)
        eh = str(extra_h160 or "").strip().lower().replace("0x", "")
        if len(eh) == 40 and eh not in h_set and eh not in p2sh_set:
            bloom = (c_uint32 * BLOOM_WORDS)()
            ctypes.memmove(bloom, base_bloom, BLOOM_WORDS * 4)
            w0 = int(eh[0:8], 16)
            w1 = int(eh[8:16], 16)
            w2 = int(eh[16:24], 16)
            g1 = (w0 ^ ((w1 * 0x9E3779B1) & 0xFFFFFFFF)) & 0xFFFFFFFF
            g2 = (w1 ^ ((w2 * 0x85EBCA6B) & 0xFFFFFFFF)) & 0xFFFFFFFF
            m1 = (1 << (g1 >> 27)) | (1 << ((g1 >> 22) & 31)) | (1 << ((g2 >> 17) & 31))
            m2 = (1 << (g2 >> 27)) | (1 << ((g2 >> 22) & 31)) | (1 << ((g1 >> 17) & 31))
            bloom[g1 & 0x7FFFF] |= m1
            bloom[g2 & 0x7FFFF] |= m2
            return bloom, h_set, p2sh_set
        return base_bloom, h_set, p2sh_set

    def _set_bloom_scan_args(self, kern, num_threads, check_p2sh=0):
        cl = self.cl
        cl.clSetKernelArg(kern, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
        cl.clSetKernelArg(kern, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
        cl.clSetKernelArg(kern, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.jX_buf)))
        cl.clSetKernelArg(kern, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.jY_buf)))
        cl.clSetKernelArg(kern, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.bloom_buf)))
        cl.clSetKernelArg(kern, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
        cl.clSetKernelArg(kern, 6, 4, byref(c_uint32(num_threads)))
        cl.clSetKernelArg(kern, 8, 4, byref(c_uint32(1 if check_p2sh else 0)))

    def _ensure_wtab_uploaded(self):
        if self._wtab_uploaded:
            return
        P = SECP_P
        wtx = (c_uint32 * (32 * 256 * 8))()
        wty = (c_uint32 * (32 * 256 * 8))()
        j_pts = []  # (slot_idx, jx, jy, jz)
        base_pt = (GX, GY)
        for by in range(32):
            bx, by_y = base_pt
            # d = 1 (affine, z = 1)
            j_pts.append((by * 256 + 1, bx, by_y, 1))
            # d = 2 (Jacobian doubling of affine base_pt)
            by2 = (by_y * by_y) % P
            s = (4 * bx * by2) % P
            m = (3 * bx * bx) % P
            jx = (m * m - 2 * s) % P
            jy = (m * (s - jx) - 8 * by2 * by2) % P
            jz = (2 * by_y) % P
            j_pts.append((by * 256 + 2, jx, jy, jz))
            # d = 3..255 (mixed Jacobian + affine addition)
            for d in range(3, 256):
                z2 = (jz * jz) % P
                z3 = (z2 * jz) % P
                u2 = (bx * z2) % P
                s2 = (by_y * z3) % P
                h = (u2 - jx) % P
                r = (s2 - jy) % P
                h2 = (h * h) % P
                h3 = (h2 * h) % P
                v = (jx * h2) % P
                nx = (r * r - h3 - 2 * v) % P
                ny = (r * (v - nx) - jy * h3) % P
                nz = (jz * h) % P
                jx, jy, jz = nx, ny, nz
                j_pts.append((by * 256 + d, jx, jy, jz))
            if by < 31:
                for _ in range(8):
                    base_pt = pt_add(base_pt, base_pt)
        # Single Montgomery batch modular inversion for all 8,160 points
        n_pts = len(j_pts)
        prods = [0] * n_pts
        acc = 1
        for i, (_, _, _, z) in enumerate(j_pts):
            acc = (acc * z) % P
            prods[i] = acc
        inv = pow(acc, P - 2, P)
        for i in range(n_pts - 1, -1, -1):
            slot, jx, jy, z = j_pts[i]
            iz = (inv * prods[i - 1]) % P if i > 0 else inv
            inv = (inv * z) % P
            iz2 = (iz * iz) % P
            ax = (jx * iz2) % P
            ay = (jy * iz2 * iz) % P
            x8, y8 = int_to_u32x8(ax), int_to_u32x8(ay)
            off = slot * 8
            for k in range(8):
                wtx[off + k] = x8[k]
                wty[off + k] = y8[k]
        self.cl.clEnqueueWriteBuffer(self.queue, self.wTabX_buf, 1, 0, 32 * 256 * 32, wtx, 0, None, None)
        self.cl.clEnqueueWriteBuffer(self.queue, self.wTabY_buf, 1, 0, 32 * 256 * 32, wty, 0, None, None)
        self._wtab_uploaded = True

    def start_braindict(self, cfg):
        if not self.ready or not self.braindict_kernel:
            return {"ok": False, "error": self.error or "OpenCL Sözlük/Mutasyon motoru hazır değil"}
        self.stop()
        self._release_split_bsgs_bufs()
        custom_list = cfg.get("customHash160List") or []
        if not custom_list:
            return {"ok": False, "error": "İlave adres havuzu boş"}
        raw_words = cfg.get("words") or []
        words = []
        seen_w = set()
        for w in raw_words:
            wb = str(w).strip().encode("utf-8", errors="ignore")[:48]
            if wb and wb not in seen_w:
                seen_w.add(wb)
                words.append(wb)
        if not words:
            # Built-in starter crypto + English + Turkish brainwallet dictionary
            starter = [
                "bitcoin", "satoshi", "nakamoto", "satoshinakamoto", "password", "qwerty", "abc123",
                "letmein", "welcome", "monkey", "dragon", "master", "shadow", "sunshine", "princess",
                "admin", "root", "test", "secret", "crypto", "wallet", "money", "gold", "btc", "eth",
                "hodl", "moon", "lambo", "blockchain", "mining", "miner", "genesis", "block", "hash",
                "sha256", "privatekey", "passphrase", "brainwallet", "correct horse battery staple",
                "hello world", "iloveyou", "i love you", "love", "god", "jesus", "allah", "bismillah",
                "freedom", "liberty", "anarchy", "cypherpunk", "hal finney", "nick szabo", "mtgox",
                "silkroad", "bitaddress", "electrum", "armory", "multibit", "coinbase", "kraken",
                "binance", "turkiye", "istanbul", "ankara", "izmir", "antalya", "bursa", "adana",
                "merhaba", "selam", "hayat", "sevgi", "askim", "canim", "trabzon", "galatasaray",
                "fenerbahce", "besiktas", "ataturk", "mustafakemal", "cumhuriyet", "vatan", "bayrak",
                "kripto", "cuzdan", "sifre", "parola", "deneme", "basari", "zengin", "sans", "umut",
                "000000", "111111", "123456", "12345678", "123456789", "qwertyuiop", "asdfghjkl",
                "zxcvbnm", "1q2w3e4r", "zaq12wsx", "trustno1", "starwars", "matrix", "neo", "trinity",
                "morpheus", "cyberpunk", "hacker", "anonymous", "illuminati", "phoenix", "apollo",
                "zeus", "odin", "thor", "atlas", "titan", "alpha", "omega", "delta", "sigma", "nova",
                "sirius", "orion", "cosmos", "galaxy", "universe", "quantum", "infinity", "eternity",
            ]
            words = [s.encode("utf-8") for s in starter]
        intensity = str(cfg.get("intensity", "HIGH")).upper()
        wmap = {"LOW": 16384, "MEDIUM": 32768, "HIGH": 65536, "ULTRA": 98304, "MAX": 131072}
        w_threads = wmap.get(intensity, 65536)
        mut_level = str(cfg.get("mutLevel", "YEARS")).upper()
        mut_count = {"NONE": 1, "BASIC": 11, "YEARS": 88, "FULL": 1088}.get(mut_level, 88)
        double_sha = 1 if cfg.get("doubleSha") else 0
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = "BRAINDICT"
            self.win_event = None
            self.pending_delta = 0
            self.pending_traps = []
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.active_target_id = "ilave"
            self.active_target_count = len(custom_list)
        self._stop_ev.clear()
        self._thread = threading.Thread(
            target=self._run_braindict_loop,
            args=(my_sess, custom_list, words, mut_count, double_sha, w_threads, cfg),
            daemon=True,
        )
        self._thread.start()
        return {
            "ok": True,
            "mode": "BRAINDICT",
            "words": len(words),
            "mutCount": mut_count,
            "totalCands": len(words) * mut_count,
            "doubleSha": bool(double_sha),
            "threads": w_threads,
            "device": self.device_name,
            "sessionId": my_sess,
        }

    def _mutate_braindict_py(self, word_bytes, mut_idx):
        b = bytearray(word_bytes[:48])
        if mut_idx == 1:
            for i in range(len(b)):
                if 97 <= b[i] <= 122:
                    b[i] -= 32
        elif mut_idx == 2 and len(b) > 0:
            if 97 <= b[0] <= 122:
                b[0] -= 32
        elif mut_idx == 3:
            b.extend(b"!")
        elif mut_idx == 4:
            b.extend(b"1")
        elif mut_idx == 5:
            b.extend(b"123")
        elif mut_idx == 6:
            b.extend(b"1234")
        elif mut_idx == 7:
            b.extend(b"12345")
        elif mut_idx == 8:
            b.extend(b"123456")
        elif mut_idx == 9:
            b.extend(b"?")
        elif mut_idx == 10:
            b.extend(b".")
        elif 11 <= mut_idx <= 87:
            b.extend(str(1950 + (mut_idx - 11)).encode("ascii"))
        elif mut_idx >= 88:
            b.extend(str(mut_idx - 88).encode("ascii"))
        return bytes(b)

    def _run_braindict_loop(self, my_sess, custom_list, words, mut_count, double_sha, w_threads, cfg):
        cl = self.cl
        self._ensure_wtab_uploaded()
        p2sh_list = cfg.get("customP2shHash160List") or []
        bloom_arr, custom_hset, custom_p2sh_set = self._build_hash160_bloom(custom_list, "", p2sh_list)
        cl.clEnqueueWriteBuffer(self.queue, self.bloom_buf, 1, 0, BLOOM_WORDS * 4, bloom_arr, 0, None, None)

        k = self.braindict_kernel
        cl.clSetKernelArg(k, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.wTabX_buf)))
        cl.clSetKernelArg(k, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.wTabY_buf)))
        cl.clSetKernelArg(k, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.bloom_buf)))
        cl.clSetKernelArg(k, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
        cl.clSetKernelArg(k, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.dict_buf)))
        cl.clSetKernelArg(k, 5, 4, byref(c_uint32(w_threads)))
        cl.clSetKernelArg(k, 8, 4, byref(c_uint32(mut_count)))
        cl.clSetKernelArg(k, 9, 4, byref(c_uint32(double_sha)))
        cl.clSetKernelArg(k, 11, 4, byref(c_uint32(1 if custom_p2sh_set else 0)))

        g_size = c_size_t(w_threads)
        l_size = c_size_t(64)
        zero_cnt = (c_uint32 * 1)(0)
        hits_buf = (c_uint32 * (1 + MAX_BSGS_HITS * 3))()
        chunk_max = 65536
        batch_disps = 4

        for w_start in range(0, len(words), chunk_max):
            if self._stop_ev.is_set():
                return
            chunk = words[w_start:w_start + chunk_max]
            n_w = len(chunk)
            packed = bytearray(n_w * 64)
            for idx_w, wb in enumerate(chunk):
                off = idx_w * 64
                packed[off] = len(wb)
                packed[off + 1:off + 1 + len(wb)] = wb
            raw_arr = (c_uint8 * len(packed)).from_buffer(packed)
            cl.clEnqueueWriteBuffer(self.queue, self.dict_buf, 1, 0, len(packed), raw_arr, 0, None, None)

            total_cands = n_w * mut_count
            cl.clSetKernelArg(k, 7, 8, byref(c_uint64(total_cands)))
            cur_c = 0
            while cur_c < total_cands and not self._stop_ev.is_set():
                with self._lock:
                    if not self.running or my_sess != self._session_id:
                        return
                rem = total_cands - cur_c
                b_disp = min(batch_disps, max(1, (rem + w_threads - 1) // w_threads))
                t0 = time.perf_counter()
                cl.clEnqueueWriteBuffer(self.queue, self.bsgs_hit_buf, 0, 0, 4, zero_cnt, 0, None, None)
                for d in range(b_disp):
                    bc = cur_c + d * w_threads
                    cl.clSetKernelArg(k, 6, 8, byref(c_uint64(bc)))
                    cl.clSetKernelArg(k, 10, 4, byref(c_uint32(d)))
                    cl.clEnqueueNDRangeKernel(self.queue, k, 1, None, byref(g_size), byref(l_size), 0, None, None)
                cl.clEnqueueReadBuffer(self.queue, self.bsgs_hit_buf, 1, 0, (1 + MAX_BSGS_HITS * 3) * 4, hits_buf, 0, None, None)
                dt = max(1e-4, time.perf_counter() - t0)

                done_now = min(rem, b_disp * w_threads)
                spd = int(done_now / dt)
                if dt < 0.050 and batch_disps < 16:
                    batch_disps = min(16, batch_disps + 1)
                elif dt > 0.150 and batch_disps > 1:
                    batch_disps = max(1, batch_disps >> 1)

                h_cnt = min(MAX_BSGS_HITS, int(hits_buf[0]))
                for b_i in range(h_cnt):
                    ob = 1 + b_i * 3
                    h_tid = int(hits_buf[ob])
                    h_disp = int(hits_buf[ob + 2])
                    cand_i = cur_c + h_disp * w_threads + h_tid
                    if cand_i >= total_cands:
                        continue
                    wi = cand_i // mut_count
                    mi = cand_i % mut_count
                    pw_bytes = self._mutate_braindict_py(chunk[wi], mi)
                    digest = hashlib.sha256(pw_bytes).digest()
                    if double_sha:
                        digest = hashlib.sha256(digest).digest()
                    priv_k = int.from_bytes(digest, "big") % SECP_N
                    if priv_k <= 0 or priv_k >= SECP_N:
                        continue
                    pt_chk = scalar_mul(priv_k)
                    if not pt_chk:
                        continue
                    pub_c = bytes([3 if (pt_chk[1] & 1) else 2]) + pt_chk[0].to_bytes(32, "big")
                    hc_bytes = hashlib.new("ripemd160", hashlib.sha256(pub_c).digest()).digest()
                    hc = hc_bytes.hex()
                    pub_u = b"\x04" + pt_chk[0].to_bytes(32, "big") + pt_chk[1].to_bytes(32, "big")
                    hu = hashlib.new("ripemd160", hashlib.sha256(pub_u).digest()).hexdigest()
                    hp2sh = hashlib.new("ripemd160", hashlib.sha256(b"\x00\x14" + hc_bytes).digest()).hexdigest() if custom_p2sh_set else ""
                    matched_h = hc if hc in custom_hset else (hu if hu in custom_hset else (hp2sh if (hp2sh and hp2sh in custom_p2sh_set) else None))
                    if matched_h:
                        pw_str = pw_bytes.decode("utf-8", errors="replace")
                        tag = "SHA256x2" if double_sha else "SHA256"
                        with self._lock:
                            self.win_event = {
                                "keyHex": f"{priv_k:064x}",
                                "target": {"id": "ilave", "addr": matched_h, "reward": f'🧠 Sözlük Brainwallet ({tag} "{pw_str}")'},
                                "algo": "BRAINDICT_GPU",
                                "speed": spd,
                            }
                            self.running = False
                            self.speed = 0
                        return

                sample_wi = min(n_w - 1, (cur_c + done_now - 1) // mut_count)
                sample_mi = (cur_c + done_now - 1) % mut_count
                sample_pw = self._mutate_braindict_py(chunk[sample_wi], sample_mi).decode("utf-8", errors="replace")
                cur_c += done_now
                with self._lock:
                    self.speed = spd
                    self.eff_speed = spd * (3 if custom_p2sh_set else 2)
                    self.total_scanned += done_now
                    self.pending_delta += done_now
                    self.last_key_hex = sample_pw[:40]
        if not self._stop_ev.is_set():
            with self._lock:
                if my_sess == self._session_id:
                    self.range_wraps += 1
                    self.range_done = True
                    self.range_done_reason = "EXACT_100"
                    self.range_progress = 1.0
        with self._lock:
            self.running = False
            self.speed = 0

    def start_weak2015(self, cfg):
        if not self.ready or not self.weak2015_kernel:
            return {"ok": False, "error": self.error or "OpenCL 2015 Weak Hunter hazır değil"}
        self.stop()
        self._release_split_bsgs_bufs()
        custom_list = cfg.get("customHash160List") or []
        if not custom_list:
            return {"ok": False, "error": "İlave adres havuzu boş"}
        intensity = str(cfg.get("intensity", "HIGH")).upper()
        wmap = {"LOW": 16384, "MEDIUM": 32768, "HIGH": 65536, "ULTRA": 98304, "MAX": 131072}
        w_threads = wmap.get(intensity, 65536)
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = "WEAK2015"
            self.win_event = None
            self.pending_delta = 0
            self.pending_traps = []
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.active_target_id = "ilave"
            self.active_target_count = len(custom_list)
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run_weak2015_loop, args=(my_sess, custom_list, w_threads, cfg), daemon=True)
        self._thread.start()
        return {"ok": True, "mode": "WEAK2015", "threads": w_threads, "device": self.device_name, "sessionId": my_sess}

    def _derive_weak2015_priv(self, val, seed_mode):
        if seed_mode in (0, 4):
            h = hashlib.sha256(str(val).encode("ascii")).digest()
            return int.from_bytes(h, "big") % SECP_N
        if seed_mode == 1:
            h = hashlib.sha256(struct.pack("<I", val & 0xFFFFFFFF)).digest()
            return int.from_bytes(h, "big") % SECP_N
        if seed_mode == 2:
            h = hashlib.sha256(struct.pack(">I", val & 0xFFFFFFFF)).digest()
            return int.from_bytes(h, "big") % SECP_N
        # seed_mode == 3: glibc LCG srand(val) -> 32 bytes
        st = val & 0xFFFFFFFF
        out = bytearray(32)
        for i in range(32):
            st = (st * 1103515245 + 12345) & 0x7FFFFFFF
            out[i] = (st >> 16) & 0xFF
        return int.from_bytes(out, "big") % SECP_N

    def _run_weak2015_loop(self, my_sess, custom_list, w_threads, cfg):
        cl = self.cl
        self._ensure_wtab_uploaded()
        p2sh_list = cfg.get("customP2shHash160List") or []
        bloom_arr, custom_hset, custom_p2sh_set = self._build_hash160_bloom(custom_list, "", p2sh_list)
        cl.clEnqueueWriteBuffer(self.queue, self.bloom_buf, 1, 0, BLOOM_WORDS * 4, bloom_arr, 0, None, None)

        k = self.weak2015_kernel
        cl.clSetKernelArg(k, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.wTabX_buf)))
        cl.clSetKernelArg(k, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.wTabY_buf)))
        cl.clSetKernelArg(k, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.bloom_buf)))
        cl.clSetKernelArg(k, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
        cl.clSetKernelArg(k, 4, 4, byref(c_uint32(w_threads)))
        cl.clSetKernelArg(k, 8, 4, byref(c_uint32(1 if custom_p2sh_set else 0)))

        # Modes: (seedMode, startVal, endVal, label)
        # 2009-01-03 (1231006505) .. 2016-01-01 (1451606400) + numeric brainwallets
        req_mode = cfg.get("weakMode")
        if req_mode is not None:
            sm = int(req_mode)
            s0 = int(cfg.get("startVal", 1231006505 if sm < 4 else 0))
            s1 = int(cfg.get("endVal", 1451606400 if sm < 4 else (1 << 40)))
            stages = [(sm, s0, s1, f"WEAK2015_M{sm}")]
        else:
            stages = [
                (0, 1231006505, 1451606400, "2015-TS-ASCII"),
                (1, 1231006505, 1451606400, "2015-TS-LE32"),
                (2, 1231006505, 1451606400, "2015-TS-BE32"),
                (3, 1231006505, 1451606400, "2015-GLIBC-LCG"),
                (4, 0, 10**12, "2015-BRAIN-NUM"),
            ]

        g_size = c_size_t(w_threads)
        l_size = c_size_t(64)
        zero_cnt = (c_uint32 * 1)(0)
        hits_buf = (c_uint32 * (1 + MAX_BSGS_HITS * 3))()
        batch_disps = 4

        use_wckpt = (req_mode is None and bool(cfg.get("persistCkpt", True)))
        wckpt_key = "WEAK2015_ILAVE"
        w_res = self._load_mode_ckpt(wckpt_key) if use_wckpt else None
        w_start_st = int(w_res.get("stageIdx", 0)) if isinstance(w_res, dict) else 0
        w_res_v = int(w_res.get("curV", 0)) if isinstance(w_res, dict) else None
        w_last_t = time.perf_counter()
        cur_w_st = w_start_st
        cur_v = 0

        try:
          for st_i, (seed_mode, start_v, end_v, label) in enumerate(stages):
            if st_i < w_start_st:
                continue
            cur_w_st = st_i
            cur_v = w_res_v if (st_i == w_start_st and w_res_v is not None and start_v <= w_res_v <= end_v) else start_v
            w_res_v = None
            cl.clSetKernelArg(k, 6, 4, byref(c_uint32(seed_mode)))
            while cur_v <= end_v and not self._stop_ev.is_set():
                with self._lock:
                    if not self.running or my_sess != self._session_id:
                        return
                rem = end_v - cur_v + 1
                b_disp = min(batch_disps, max(1, (rem + w_threads - 1) // w_threads))
                t0 = time.perf_counter()
                cl.clEnqueueWriteBuffer(self.queue, self.bsgs_hit_buf, 0, 0, 4, zero_cnt, 0, None, None)
                for d in range(b_disp):
                    bv = cur_v + d * w_threads
                    cl.clSetKernelArg(k, 5, 8, byref(c_uint64(bv)))
                    cl.clSetKernelArg(k, 7, 4, byref(c_uint32(d)))
                    cl.clEnqueueNDRangeKernel(self.queue, k, 1, None, byref(g_size), byref(l_size), 0, None, None)
                cl.clEnqueueReadBuffer(self.queue, self.bsgs_hit_buf, 1, 0, (1 + MAX_BSGS_HITS * 3) * 4, hits_buf, 0, None, None)
                dt = max(1e-4, time.perf_counter() - t0)

                batch_seeds = b_disp * w_threads
                spd = int(batch_seeds / dt)
                if dt < 0.050 and batch_disps < 16:
                    batch_disps = min(16, batch_disps + 1)
                elif dt > 0.150 and batch_disps > 1:
                    batch_disps = max(1, batch_disps >> 1)

                h_cnt = min(MAX_BSGS_HITS, int(hits_buf[0]))
                for b_i in range(h_cnt):
                    ob = 1 + b_i * 3
                    h_tid = int(hits_buf[ob])
                    raw_m = int(hits_buf[ob + 1])
                    h_disp = int(hits_buf[ob + 2])
                    hit_val = cur_v + h_disp * w_threads + h_tid
                    priv_k = self._derive_weak2015_priv(hit_val, raw_m & 0xFF)
                    if priv_k <= 0 or priv_k >= SECP_N:
                        continue
                    pt_chk = scalar_mul(priv_k)
                    if not pt_chk:
                        continue
                    pub_c = bytes([3 if (pt_chk[1] & 1) else 2]) + pt_chk[0].to_bytes(32, "big")
                    hc_bytes = hashlib.new("ripemd160", hashlib.sha256(pub_c).digest()).digest()
                    hc = hc_bytes.hex()
                    pub_u = b"\x04" + pt_chk[0].to_bytes(32, "big") + pt_chk[1].to_bytes(32, "big")
                    hu = hashlib.new("ripemd160", hashlib.sha256(pub_u).digest()).hexdigest()
                    hp2sh = hashlib.new("ripemd160", hashlib.sha256(b"\x00\x14" + hc_bytes).digest()).hexdigest() if custom_p2sh_set else ""
                    matched_h = hc if hc in custom_hset else (hu if hu in custom_hset else (hp2sh if (hp2sh and hp2sh in custom_p2sh_set) else None))
                    if matched_h:
                        with self._lock:
                            self.win_event = {
                                "keyHex": f"{priv_k:064x}",
                                "target": {"id": "ilave", "addr": matched_h, "reward": f"🎯 {label} (seed={hit_val})"},
                                "algo": label,
                                "speed": spd,
                            }
                            self.running = False
                            self.speed = 0
                        return

                cur_v += batch_seeds
                if use_wckpt and (time.perf_counter() - w_last_t) >= 5.0:
                    self._save_mode_ckpt(wckpt_key, {"stageIdx": cur_w_st, "curV": cur_v, "label": label})
                    w_last_t = time.perf_counter()
                with self._lock:
                    self.speed = spd
                    self.eff_speed = spd * 2
                    self.total_scanned += batch_seeds
                    self.pending_delta += batch_seeds
                    self.last_key_hex = f"{cur_v:x}"
        finally:
            if use_wckpt and cur_v > 0:
                self._save_mode_ckpt(wckpt_key, {"stageIdx": cur_w_st, "curV": cur_v})
        if not self._stop_ev.is_set():
            with self._lock:
                if my_sess == self._session_id:
                    self.range_wraps += 1
                    self.range_done = True
                    self.range_done_reason = "EXACT_100"
                    self.range_progress = 1.0
                    self.running = False
                    self.speed = 0

    def _run_loop(self, my_sess, targets, cfg):
        cl = self.cl
        num_threads = self.num_threads
        kpd = num_threads * STEPS_PER_THREAD
        self._sync_jump_table(num_threads)
        g_size = c_size_t(num_threads)
        l_size = c_size_t(64)
        zero_hit = (c_uint32 * 4)(0, 0, 0, 0)
        out_hit = (c_uint32 * 4)(0, 0, 0, 0)
        bloom_hits_buf = (c_uint32 * (1 + MAX_BSGS_HITS * 3))()
        custom_list = cfg.get("customHash160List") or []
        p2sh_list = cfg.get("customP2shHash160List") or []
        use_bloom = bool(custom_list or p2sh_list) and (self.bloom_scan_kernel is not None)
        scan_uncomp = bool(cfg.get("scanUncompressed"))
        custom_hset = set()
        custom_p2sh_set = set()
        last_bloom_h160 = None

        # Method 3: Zero-Waste Dual-Duty Hybrid Mode (#71 target + free -P / 5 GLV conjugates against 23,667 BTC wallets!)
        req_hybrid = str(cfg.get("hybridIlaveMode") or "OFF").upper().strip()
        if cfg.get("hybridIncludeP2sh"):
            if req_hybrid == "2X":
                req_hybrid = "2X_P2SH"
            elif req_hybrid == "6X":
                req_hybrid = "6X_P2SH"
        if req_hybrid not in ("2X", "2X_P2SH", "6X", "6X_P2SH"):
            req_hybrid = "OFF"
        hybrid_wants_p2sh = req_hybrid.endswith("_P2SH")
        hybrid_c_list, hybrid_p_list = [], []
        hybrid_addr_map, hybrid_p2sh_addr_map = {}, {}
        hybrid_hset, hybrid_p2sh_set = set(), set()
        hybrid_bloom_uploaded = False
        if req_hybrid != "OFF" and not scan_uncomp and self._p4_ready and self.p4_s4_hybrid_2x_kernel:
            if custom_list or p2sh_list:
                hybrid_c_list = list(custom_list)
                hybrid_p_list = list(p2sh_list) if hybrid_wants_p2sh else []
                # Still grab address lookup map from embedded pool if available for clean win display
                _, _, hybrid_addr_map, hybrid_p2sh_addr_map = self._load_embedded_ilave_pool()
            else:
                ec_list, ep_list, hybrid_addr_map, hybrid_p2sh_addr_map = self._load_embedded_ilave_pool()
                hybrid_c_list = ec_list
                hybrid_p_list = ep_list if hybrid_wants_p2sh else []
            if hybrid_c_list or hybrid_p_list:
                h_bloom_arr, hybrid_hset, hybrid_p2sh_set = self._build_hash160_bloom(hybrid_c_list, "", hybrid_p_list)
                cl.clEnqueueWriteBuffer(self.queue, self.bloom_buf, 1, 0, BLOOM_WORDS * 4, h_bloom_arr, 0, None, None)
                hybrid_bloom_uploaded = True
                last_bloom_h160 = "__HYBRID__"
            else:
                req_hybrid = "OFF"

        use_persist = (not bool(cfg.get("exactStart"))) and bool(cfg.get("persistCkpt", True))
        tmp_cursors = {}
        tmp_blk_disps = {}
        tmp_dyn_steps = {}
        algo_steps = {}
        std_cov_keys = {}
        std_blks_done = {}
        sel_algo = str(cfg.get("selectedAlgorithm") or "AUTO")
        is_auto_algo = (sel_algo == "AUTO")
        is_equal_sweep = (sel_algo == "MULTI_EQUAL_SWEEP")
        t_idx = (self._equal_t_idx % len(targets)) if (is_equal_sweep and len(targets) > 1) else 0
        batch_disps = 4 if (is_equal_sweep and len(targets) > 1) else 8
        p4_batch_disps = 2
        auto_list = cfg.get("autoAlgoList") or [
            "STEINHAUS_PRIME_HILBERT", "SEQ_BLOCK_JUMP", "NOVA_V2_SIMD",
            "NOVA_V2_FEISTEL", "NOVA_ORBIT_D6", "GLV_6X_BIDIR",
            "ALIGNED_PERM", "ROBERTS_R_SEQUENCE", "HULL_DOBELL_LCG"
        ]
        auto_idx = 0
        target_slice_sec = max(0.5, float(cfg.get("multiPuzzleSwitchMs") or 1000) / 1000.0)
        target_slice_start = time.perf_counter()
        auto_slice_start = time.perf_counter()
        dyn_slice_start = time.perf_counter()
        last_wall_t = time.perf_counter()
        is_dynamic = (str(cfg.get("stdBaseStrategy") or "") == "DYNAMIC" or float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0) == -7.0)
        dyn_dwell_sec = max(2.0, float(cfg.get("seedDynamicIntervalMs") or 15000) / 1000.0) if (str(cfg.get("seedDynamicIntervalMode") or "AUTO") != "AUTO" and cfg.get("seedDynamicIntervalMs")) else 15.0
        seed_hex = str(cfg.get("sessionSeedHex") or "").strip().lower()
        try:
            seed64 = int(seed_hex[-16:] or "0", 16) & MASK64
        except Exception:
            seed64 = 0x9E3779B97F4A7C15
        epoch = max(0, int(cfg.get("seedEpoch") or 0))

        while not self._stop_ev.is_set():
            with self._lock:
                if not self.running or my_sess != self._session_id:
                    return
            cur_algo = auto_list[auto_idx % len(auto_list)] if is_auto_algo else sel_algo
            algo_mode, is_block_jump = ocl_resolve_algo_mode(cur_algo)
            tgt = targets[t_idx % len(targets)]
            t_id = tgt.get("id")
            h160 = str(tgt.get("targetHash160") or "").strip().lower().replace("0x", "")
            is_ilave_tgt = (str(t_id).lower() == "ilave")
            if len(h160) != 40 and not (use_bloom and is_ilave_tgt):
                t_idx += 1
                if t_idx >= len(targets):
                    return
                continue
            min_k = max(1, int(tgt.get("start", "1"), 16))
            max_k = min(SECP_N - 1, int(tgt.get("end", "1"), 16))
            if max_k < STEPS_PER_THREAD or max_k < min_k:
                t_idx += 1
                if t_idx >= len(targets):
                    return
                continue

            h_words = hash160_hex_to_u32x5(h160) if len(h160) == 40 else (0, 0, 0, 0, 0)
            target2_adj = (bswap32(h_words[2]) - 0x10325476) & 0xFFFFFFFF
            use_hybrid = (
                req_hybrid != "OFF"
                and hybrid_bloom_uploaded
                and len(h160) == 40
                and not is_ilave_tgt
                and not scan_uncomp
            )
            eff_use_bloom = use_bloom and not use_hybrid
            if use_hybrid and last_bloom_h160 != "__HYBRID__":
                h_bloom_arr, hybrid_hset, hybrid_p2sh_set = self._build_hash160_bloom(hybrid_c_list, "", hybrid_p_list)
                cl.clEnqueueWriteBuffer(self.queue, self.bloom_buf, 1, 0, BLOOM_WORDS * 4, h_bloom_arr, 0, None, None)
                last_bloom_h160 = "__HYBRID__"
            elif eff_use_bloom and last_bloom_h160 != (h160 if len(h160) == 40 else ""):
                bloom_arr, custom_hset, custom_p2sh_set = self._build_hash160_bloom(custom_list, h160 if len(h160) == 40 else "", p2sh_list)
                cl.clEnqueueWriteBuffer(self.queue, self.bloom_buf, 1, 0, BLOOM_WORDS * 4, bloom_arr, 0, None, None)
                last_bloom_h160 = h160 if len(h160) == 40 else ""
            span = max_k - min_k + 1
            will_glv6 = eff_use_bloom and (not scan_uncomp) and (span >= (1 << 254) or is_ilave_tgt)
            if use_hybrid:
                if req_hybrid == "6X_P2SH":
                    p4_half = min(self._p4_half, 32)
                elif req_hybrid in ("6X", "2X_P2SH"):
                    p4_half = min(self._p4_half, 64)
                else:
                    p4_half = min(self._p4_half, 128)
                for h_try in (p4_half, 64, 32):
                    if h_try <= p4_half and span >= num_threads * (h_try * 2 + 1) * 2:
                        p4_half = h_try
                        break
            elif will_glv6 and custom_p2sh_set:
                p4_half = min(self._p4_half, 32)
            elif will_glv6 or (eff_use_bloom and custom_p2sh_set):
                p4_half = min(self._p4_half, 64)
            else:
                p4_half = self._p4_half
                if p4_half > 0 and span < num_threads * (p4_half * 2 + 1) * 2:
                    for h_try in (256, 192, 128, 64, 32):
                        if h_try <= p4_half and span >= num_threads * (h_try * 2 + 1) * 2:
                            p4_half = h_try
                            break
            p4_steps = p4_half * 2 + 1
            p4_kpd = num_threads * p4_steps
            use_p4 = (
                self._p4_ready
                and p4_half > 0
                and not (eff_use_bloom and scan_uncomp)
                and span >= p4_kpd * 2
                and max_k >= p4_steps
                and self._ensure_polaris_buffers(num_threads)
            )
            if use_p4 and p4_half > self._p4_half:
                p4_half = self._p4_half
                p4_steps = p4_half * 2 + 1
                p4_kpd = num_threads * p4_steps
            if use_hybrid and not use_p4:
                use_hybrid = False
                eff_use_bloom = use_bloom
                if eff_use_bloom and last_bloom_h160 != (h160 if len(h160) == 40 else ""):
                    bloom_arr, custom_hset, custom_p2sh_set = self._build_hash160_bloom(custom_list, h160 if len(h160) == 40 else "", p2sh_list)
                    cl.clEnqueueWriteBuffer(self.queue, self.bloom_buf, 1, 0, BLOOM_WORDS * 4, bloom_arr, 0, None, None)
                    last_bloom_h160 = h160 if len(h160) == 40 else ""
            eff_half = p4_half if use_p4 else HALF_STEPS
            eff_steps = p4_steps if use_p4 else STEPS_PER_THREAD
            eff_stride_pt = self._p4_stride_pts[eff_half] if use_p4 else self._stride_pt
            kpd = num_threads * eff_steps
            is_small = span <= 268435456
            if use_p4:
                if is_equal_sweep and len(targets) > 1:
                    ALGO_BLOCK_DISPS = 1
                elif span >= (1 << 36):
                    ALGO_BLOCK_DISPS = 16 if eff_half >= 384 else (32 if eff_half >= 128 else 48)
                else:
                    ALGO_BLOCK_DISPS = 4 if eff_half >= 64 else 8
                if use_hybrid and req_hybrid == "6X_P2SH":
                    batch_disps = 1
                elif eff_use_bloom:
                    batch_disps = 1
                elif eff_half >= 384:
                    batch_disps = max(1, min(3, p4_batch_disps))
                else:
                    batch_disps = max(2, min(6, p4_batch_disps))
            else:
                ALGO_BLOCK_DISPS = 4 if (is_equal_sweep and len(targets) > 1) else 8
            algo_blk_sz = kpd * ALGO_BLOCK_DISPS
            algo_num_blks = (span + algo_blk_sz - 1) // algo_blk_sz
            strat_s = str(cfg.get("stdBaseStrategy") or "START_0")
            strat_r = float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0)
            is_t4d_strat = (strat_s == "TENSOR_4D" or strat_r == -10.0)
            is_fano7_strat = (strat_s == "FANO_7D" or strat_r == -12.0)
            is_lee19_strat = (strat_s == "LEE_19D" or strat_r == -11.0)
            is_twin26_strat = (strat_s == "TWIN_26D" or strat_r == -13.0)
            if is_t4d_strat:
                algo_mode = "TENSOR_4D"
                is_block_jump = True
            elif is_fano7_strat:
                algo_mode = "FANO_7D"
                is_block_jump = True
            elif is_lee19_strat:
                algo_mode = "LEE_19D"
                is_block_jump = True
            elif is_twin26_strat:
                algo_mode = "TWIN_26D"
                is_block_jump = True
            active_block_jump = (is_block_jump and not is_small and not is_dynamic and not cfg.get("exactStart") and algo_num_blks >= 2)

            # Separate persistent cursor per (target, algo_mode) so AUTO never resets or overlaps!
            persist_tgt = use_persist and not self._is_solved_target(t_id, tgt)
            cursors = self._saved_cursors if persist_tgt else tmp_cursors
            blk_disps = self._saved_blk_disps if persist_tgt else tmp_blk_disps
            dyn_steps = self._saved_dyn_steps if persist_tgt else tmp_dyn_steps
            c_key = f"{t_id}|{min_k:x}|{max_k:x}|{algo_mode}"
            cur_d_step = dyn_steps.get(c_key, 0)
            base_step0 = (algo_num_blks >> 1) + (epoch * 131)
            has_explicit_strat = not (strat_s in ("START_0", "") and strat_r == 0.0)
            if is_t4d_strat and active_block_jump:
                with self._lock:
                    self.alloc_summary = f"4B-CRT+R₄ Makro-Blok ({algo_num_blks:,} blok)"
            elif is_fano7_strat and active_block_jump:
                with self._lock:
                    self.alloc_summary = f"7B-Fano Makro-Blok ({algo_num_blks:,} blok)"
            elif is_lee19_strat and active_block_jump:
                with self._lock:
                    self.alloc_summary = f"19B-Lee Makro-Blok ({algo_num_blks:,} blok)"
            elif is_twin26_strat and active_block_jump:
                with self._lock:
                    self.alloc_summary = f"26B-İkizkod CRT-133 ({algo_num_blks:,} blok)"
            else:
                with self._lock:
                    self.alloc_summary = ""
            strat_blk_shift = 0
            seed_anchor0 = min_k
            if active_block_jump and has_explicit_strat:
                seed_anchor0 = ocl_compute_seed_anchor(cfg, min_k, max_k, kpd, cur_d_step)
                pb0 = ocl_compute_block_index(algo_mode, base_step0, algo_num_blks, seed64 ^ (min_k & MASK64))
                seed_blk0 = max(0, min(algo_num_blks - 1, (seed_anchor0 - min_k) // algo_blk_sz))
                strat_blk_shift = (seed_blk0 - pb0) % algo_num_blks
            with self._lock:
                self._uni_ctx = {
                    "c_key": c_key, "t_id": t_id, "min_k": min_k, "max_k": max_k,
                    "algo_mode": algo_mode, "active_block_jump": active_block_jump,
                    "algo_blk_sz": algo_blk_sz, "algo_num_blks": algo_num_blks,
                    "seed64": seed64, "epoch": epoch, "kpd": kpd,
                    "strat_blk_shift": strat_blk_shift,
                    "is_small": is_small, "is_dynamic": is_dynamic, "cfg": cfg,
                }
                anchor = cursors.get(c_key)
                cur_a_step = self._uni_steps.get(c_key, algo_steps.get(c_key, 0)) if persist_tgt else algo_steps.get(c_key, 0)
                if anchor is None or anchor < min_k or anchor > max_k:
                    if cfg.get("exactStart"):
                        anchor = min_k
                    elif active_block_jump:
                        step_idx = cur_a_step + base_step0
                        pb = (ocl_compute_block_index(algo_mode, step_idx, algo_num_blks, seed64 ^ (min_k & MASK64)) + strat_blk_shift) % algo_num_blks
                        anchor = seed_anchor0 if (cur_a_step == 0 and has_explicit_strat) else min(max_k, min_k + pb * algo_blk_sz)
                        if persist_tgt:
                            self._uni_steps[c_key] = cur_a_step + 1
                        algo_steps[c_key] = cur_a_step + 1
                        self._gpu_blocks_issued += 1
                    else:
                        seq_cur = self._uni_seq.get(c_key)
                        if seq_cur is None or seq_cur < min_k or seq_cur > max_k:
                            anchor = ocl_compute_seed_anchor(cfg, min_k, max_k, kpd, cur_d_step)
                        else:
                            anchor = seq_cur
                        self._uni_seq[c_key] = min(max_k + 1, anchor + algo_blk_sz)
                        self._gpu_blocks_issued += 1

            if use_p4:
                self._sync_polaris_jump_table(num_threads, half_steps=eff_half)
            else:
                self._sync_jump_table(num_threads)
            self._move_anchors_to(anchor, num_threads, half_steps=eff_half, stride_pt=eff_stride_pt)
            use_bloom_uncomp = eff_use_bloom and scan_uncomp and (self.bloom_uncomp_kernel is not None)
            use_bloom_glv6 = (
                eff_use_bloom
                and (not scan_uncomp)
                and (use_p4 or not custom_p2sh_set)
                and (span >= (1 << 254) or is_ilave_tgt)
                and ((self.p4_s4_glv6_kernel is not None) if use_p4 else (self.bloom_glv6_kernel is not None))
            )
            p4_s4_kern = None
            p4_s4_disp_arg = 5
            g_inv_size = c_size_t(1024)
            if use_p4:
                p4_s4_kern, p4_s4_disp_arg, g_inv_size = self._set_polaris_args(
                    num_threads,
                    half_steps=eff_half,
                    use_bloom=eff_use_bloom,
                    use_glv6=use_bloom_glv6,
                    check_p2sh=1 if custom_p2sh_set else 0,
                    h_words=h_words,
                    target2_adj=target2_adj,
                    hybrid_mode=req_hybrid if use_hybrid else "OFF",
                )
            else:
                active_bloom_kern = self.bloom_uncomp_kernel if use_bloom_uncomp else (self.bloom_glv6_kernel if use_bloom_glv6 else self.bloom_scan_kernel)
                if eff_use_bloom:
                    self._set_bloom_scan_args(active_bloom_kern, num_threads, 1 if custom_p2sh_set else 0)
                else:
                    self._set_common_args(num_threads, h_words, target2_adj)
            with self._lock:
                self.active_target_id = t_id
                self.hybrid_mode = req_hybrid if use_hybrid else "OFF"
                self.hybrid_pool_count = (len(hybrid_hset) + len(hybrid_p2sh_set)) if use_hybrid else 0
            last_wall_t = time.perf_counter()

            disps_in_block = blk_disps.get(c_key, 0) if (cursors.get(c_key) is not None) else 0
            use_blk_cap = active_block_jump or (not is_small and not is_dynamic and not cfg.get("exactStart"))
            # v238/v252 Zero-Bubble Double-Buffered Async Pipeline + Zero-Call S4 for Pure Single-Target Polaris-4S (#71-#74):
            # Keeps 1 batch in-flight on GPU while host reads/checks the previous batch (0.0ms PowerPlay idle bubbles!).
            if use_p4 and not use_hybrid and not eff_use_bloom and self._s4_cand_buf2:
                cand_bufs = (self._s4_cand_buf, self._s4_cand_buf2)
                host_cands = ((c_uint32 * S4_CAND_WORDS)(), (c_uint32 * S4_CAND_WORDS)())
                target_bset_s = {bytes.fromhex(h160)} if len(h160) == 40 else set()
                slot = 0
                inflight = None  # (sl, ev, b_anchor, b_disp, b_keys, b_rem)
                block_done = False
                end_flags = (False, False, False, False, False)
                s3b_k = self._p4_active_s3b or self.p4_s3b_kernel

                def _drain_ev(inf_obj):
                    if inf_obj is not None:
                        cl.clWaitForEvents(1, byref(inf_obj[1]))
                        cl.clReleaseEvent(inf_obj[1])

                while True:
                    with self._lock:
                        still_ok = self.running and (my_sess == self._session_id)
                    if self._stop_ev.is_set() or not still_ok:
                        _drain_ev(inflight)
                        return

                    next_inf = None
                    if not block_done:
                        rem = max_k - anchor + 1
                        b_disp = min(batch_disps, max(1, (rem + kpd - 1) // kpd))
                        if use_blk_cap:
                            b_disp = min(b_disp, max(1, ALGO_BLOCK_DISPS - disps_in_block))
                        ob = cand_bufs[slot]
                        cl.clEnqueueWriteBuffer(self.queue, ob, 0, 0, 4, zero_hit, 0, None, None)
                        cl.clSetKernelArg(p4_s4_kern, 2, ctypes.sizeof(c_void_p), byref(c_void_p(ob)))
                        for d in range(b_disp):
                            self._enqueue_p4_ec(g_size, g_inv_size, l_size, s3b_k)
                            cl.clSetKernelArg(p4_s4_kern, p4_s4_disp_arg, 4, byref(c_uint32(d)))
                            cl.clEnqueueNDRangeKernel(self.queue, p4_s4_kern, 1, None, byref(g_size), byref(l_size), 0, None, None)
                        ev = c_void_p()
                        cl.clEnqueueReadBuffer(self.queue, ob, 0, 0, S4_CAND_WORDS * 4, host_cands[slot], 0, None, byref(ev))
                        cl.clFlush(self.queue)
                        b_keys = b_disp * kpd
                        next_inf = (slot, ev, anchor, b_disp, b_keys, rem)
                        slot ^= 1
                        anchor += b_keys
                        self._gpu_anchor = anchor
                        disps_in_block += b_disp
                        now_sub = time.perf_counter()
                        h_end = anchor > max_k
                        h_blk = use_blk_cap and disps_in_block >= ALGO_BLOCK_DISPS
                        h_dyn = is_dynamic and not is_small and (now_sub - dyn_slice_start) >= dyn_dwell_sec
                        h_slc = len(targets) > 1 and (now_sub - target_slice_start) >= target_slice_sec
                        h_aut = is_auto_algo and not is_dynamic and not is_small and (now_sub - auto_slice_start) >= 15.0
                        if h_end or h_blk or h_dyn or h_slc or h_aut:
                            block_done = True
                            end_flags = (h_end, h_blk, h_dyn, h_slc, h_aut)

                    if inflight is None:
                        inflight = next_inf
                        if not block_done:
                            continue
                        next_inf = None

                    sl, ev_w, inf_anchor, inf_bdisp, inf_keys, inf_rem = inflight
                    cl.clWaitForEvents(1, byref(ev_w))
                    cl.clReleaseEvent(ev_w)
                    now_after = time.perf_counter()
                    wall_dt = max(1e-4, now_after - last_wall_t)
                    last_wall_t = now_after
                    spd = int(inf_keys / wall_dt)

                    max_bdisp = 3 if eff_half >= 384 else 6
                    if wall_dt < 0.190 and batch_disps < max_bdisp:
                        batch_disps = min(max_bdisp, batch_disps + 1)
                    elif wall_dt > 0.480 and batch_disps > 1:
                        batch_disps = max(1, batch_disps >> 1)
                    p4_batch_disps = batch_disps

                    s4_hit = self._verify_s4_cands(
                        host_cands[sl], target_bset_s,
                        lambda d, t, s: inf_anchor + d * kpd + t * eff_steps + s,
                        min_k, max_k,
                    )
                    if s4_hit is not None:
                        found_k, _ = s4_hit
                        _drain_ev(next_inf)
                        with self._lock:
                            self.win_event = {
                                "keyHex": f"{found_k:064x}",
                                "target": tgt,
                                "algo": cur_algo,
                                "speed": spd,
                            }
                            self.running = False
                            self.speed = 0
                        return

                    sample_off = ((disps_in_block * 104729 + int(wall_dt * 1e6) * 65 + cur_a_step * 9973) % max(1, min(inf_keys, inf_rem)))
                    disp_k = min(max_k, inf_anchor + sample_off)
                    next_cur = inf_anchor + inf_keys
                    cursors[c_key] = next_cur if next_cur <= max_k else min_k
                    std_cov_keys[c_key] = std_cov_keys.get(c_key, 0) + inf_keys
                    std_wrapped_now = (not active_block_jump) and (std_cov_keys[c_key] >= span)
                    if std_wrapped_now:
                        std_cov_keys[c_key] = 0
                    std_prog_now = (
                        min(0.999, (std_blks_done.get(c_key, 0) + (disps_in_block / float(max(1, ALGO_BLOCK_DISPS)))) / float(max(1, algo_num_blks)))
                        if active_block_jump
                        else (1.0 if std_wrapped_now else min(0.999, std_cov_keys[c_key] / float(max(1, span))))
                    )
                    with self._lock:
                        self.speed = spd
                        self.eff_speed = spd
                        self.primary_speed = spd
                        self.total_scanned += inf_keys
                        self.pending_delta += inf_keys
                        self.last_key_hex = f"{disp_k:x}"
                        self.range_progress = std_prog_now
                        if std_wrapped_now:
                            self.range_wraps += 1
                            self.range_done_reason = "EXACT_100"
                        if persist_tgt:
                            self._ckpt_dirty = True
                    if persist_tgt and (now_after - self._last_ckpt_save) >= 5.0:
                        self._save_checkpoints(force=False)

                    inflight = next_inf
                    if block_done and inflight is None:
                        hit_end, hit_blk, hit_dyn, hit_slice, hit_auto = end_flags
                        now_p = now_after
                        if active_block_jump and (hit_blk or hit_end):
                            std_blks_done[c_key] = std_blks_done.get(c_key, 0) + 1
                            if std_blks_done[c_key] >= algo_num_blks:
                                std_blks_done[c_key] = 0
                                self._mark_range_wrap("EXACT_100")
                        if hit_dyn:
                            cursors[c_key] = None
                            blk_disps[c_key] = 0
                            dyn_steps[c_key] = cur_d_step + 1
                            dyn_slice_start = now_p
                        elif hit_blk or (active_block_jump and hit_end):
                            cursors[c_key] = None
                            blk_disps[c_key] = 0
                        elif hit_end:
                            cursors[c_key] = min_k
                            blk_disps[c_key] = 0
                            with self._lock:
                                self._uni_seq[c_key] = min_k
                        else:
                            blk_disps[c_key] = disps_in_block
                        if len(targets) > 1 and (hit_slice or hit_end or (is_equal_sweep and hit_blk)):
                            t_idx += 1
                            if is_equal_sweep:
                                self._equal_t_idx = t_idx % len(targets)
                            target_slice_start = now_p
                        if is_auto_algo and (hit_auto or hit_end):
                            auto_idx += 1
                            auto_slice_start = now_p
                        break
                continue

            use_p4_s4_cand = bool(use_p4 and ((not use_hybrid and not eff_use_bloom) or (eff_use_bloom and p4_s4_kern == self.p4_s4_bloom_lean_kernel)))
            s4_cand_host = (c_uint32 * S4_CAND_WORDS)() if use_p4_s4_cand else None
            s4_bset_fb = None
            if use_p4_s4_cand:
                s4_bset_fb = {bytes.fromhex(h160)} if len(h160) == 40 else set()
                if eff_use_bloom and custom_hset:
                    s4_bset_fb.update(bytes.fromhex(h) for h in custom_hset if len(h) == 40)

            while not self._stop_ev.is_set():
                with self._lock:
                    if not self.running or my_sess != self._session_id:
                        return
                rem = max_k - anchor + 1
                b_disp = min(batch_disps, max(1, (rem + kpd - 1) // kpd))
                if use_blk_cap:
                    b_disp = min(b_disp, max(1, ALGO_BLOCK_DISPS - disps_in_block))
                t0 = time.perf_counter()
                if use_p4:
                    s3b_k = self._p4_active_s3b or self.p4_s3b_kernel
                    if use_hybrid:
                        cl.clEnqueueWriteBuffer(self.queue, self.out_buf, 0, 0, 16, zero_hit, 0, None, None)
                        cl.clEnqueueWriteBuffer(self.queue, self.bsgs_hit_buf, 0, 0, 4, zero_hit, 0, None, None)
                    elif eff_use_bloom:
                        cl.clEnqueueWriteBuffer(self.queue, self.bsgs_hit_buf, 0, 0, 4, zero_hit, 0, None, None)
                        if use_p4_s4_cand:
                            cl.clEnqueueWriteBuffer(self.queue, self._s4_cand_buf, 0, 0, 4, zero_hit, 0, None, None)
                    else:
                        cl.clEnqueueWriteBuffer(self.queue, self._s4_cand_buf, 0, 0, 4, zero_hit, 0, None, None)
                    for d in range(b_disp):
                        self._enqueue_p4_ec(g_size, g_inv_size, l_size, s3b_k)
                        cl.clSetKernelArg(p4_s4_kern, p4_s4_disp_arg, 4, byref(c_uint32(d)))
                        cl.clEnqueueNDRangeKernel(self.queue, p4_s4_kern, 1, None, byref(g_size), byref(l_size), 0, None, None)
                    if use_hybrid:
                        cl.clEnqueueReadBuffer(self.queue, self.out_buf, 0, 0, 16, out_hit, 0, None, None)
                        cl.clEnqueueReadBuffer(self.queue, self.bsgs_hit_buf, 1, 0, (1 + MAX_BSGS_HITS * 3) * 4, bloom_hits_buf, 0, None, None)
                    elif eff_use_bloom:
                        if use_p4_s4_cand:
                            cl.clEnqueueReadBuffer(self.queue, self._s4_cand_buf, 0, 0, S4_CAND_WORDS * 4, s4_cand_host, 0, None, None)
                        cl.clEnqueueReadBuffer(self.queue, self.bsgs_hit_buf, 1, 0, (1 + MAX_BSGS_HITS * 3) * 4, bloom_hits_buf, 0, None, None)
                    else:
                        cl.clEnqueueReadBuffer(self.queue, self._s4_cand_buf, 1, 0, S4_CAND_WORDS * 4, s4_cand_host, 0, None, None)
                elif eff_use_bloom:
                    cl.clEnqueueWriteBuffer(self.queue, self.bsgs_hit_buf, 0, 0, 4, zero_hit, 0, None, None)
                    for d in range(b_disp):
                        cl.clSetKernelArg(active_bloom_kern, 7, 4, byref(c_uint32(d)))
                        cl.clEnqueueNDRangeKernel(self.queue, active_bloom_kern, 1, None, byref(g_size), byref(l_size), 0, None, None)
                    cl.clEnqueueReadBuffer(self.queue, self.bsgs_hit_buf, 1, 0, (1 + MAX_BSGS_HITS * 3) * 4, bloom_hits_buf, 0, None, None)
                else:
                    cl.clEnqueueWriteBuffer(self.queue, self.out_buf, 0, 0, 16, zero_hit, 0, None, None)
                    for d in range(b_disp):
                        cl.clSetKernelArg(self.kernel, 6, 4, byref(c_uint32(d)))
                        cl.clEnqueueNDRangeKernel(self.queue, self.kernel, 1, None, byref(g_size), byref(l_size), 0, None, None)
                    cl.clEnqueueReadBuffer(self.queue, self.out_buf, 1, 0, 16, out_hit, 0, None, None)
                now_after = time.perf_counter()
                dt = max(1e-4, now_after - t0)
                wall_dt = max(dt, now_after - last_wall_t)
                last_wall_t = now_after

                batch_keys = b_disp * kpd
                if use_hybrid:
                    eff_mult = 6 if req_hybrid.startswith("6X") else 2
                else:
                    eff_mult = 6 if use_bloom_glv6 else (2 if use_bloom_uncomp else 1)
                self._gpu_anchor = anchor + batch_keys
                disps_in_block += b_disp
                primary_spd = int(batch_keys / wall_dt)
                spd = int((batch_keys * eff_mult) / wall_dt)
                # Adaptive batching: keep GPU queue saturated (Polaris-4S targets 180-420ms to avoid WDDM drain stalls!)
                max_bdisp = 2 if (use_hybrid and req_hybrid == "6X_P2SH") else (6 if use_p4 else 32)
                grow_th = 0.180 if use_p4 else 0.045
                shrink_th = 0.420 if use_p4 else 0.140
                if dt < grow_th and batch_disps < max_bdisp:
                    batch_disps = min(max_bdisp, batch_disps + (1 if use_p4 else 2))
                elif dt > shrink_th and batch_disps > 1:
                    batch_disps = max(1, batch_disps >> 1)

                if use_hybrid:
                    # 1) Primary target win (+P, exact round-76 early-abort match!)
                    if out_hit[0] == 1:
                        h_tid = int(out_hit[1])
                        h_step = int(out_hit[2])
                        h_disp = int(out_hit[3])
                        found_k = anchor + h_disp * kpd + h_tid * eff_steps + h_step
                        if min_k <= found_k <= max_k:
                            pt_chk = scalar_mul(found_k)
                            if pt_chk:
                                pub_c = bytes([3 if (pt_chk[1] & 1) else 2]) + pt_chk[0].to_bytes(32, "big")
                                hc = hashlib.new("ripemd160", hashlib.sha256(pub_c).digest()).hexdigest()
                                if hc == h160:
                                    with self._lock:
                                        self.win_event = {
                                            "keyHex": f"{found_k:064x}",
                                            "target": tgt,
                                            "algo": f"{cur_algo}_HYBRID_{req_hybrid}",
                                            "speed": spd,
                                        }
                                        self.running = False
                                        self.speed = 0
                                    return
                    # 2) Free Conjugate real-wallet win (-k or ±λk / ±λ²k against 23,667 BTC wallet Bloom!)
                    bh_cnt = min(MAX_BSGS_HITS, int(bloom_hits_buf[0]))
                    glv_labels = ("+k", "-k", "+λk", "-λk", "+λ²k", "-λ²k")
                    for b_i in range(bh_cnt):
                        ob = 1 + b_i * 3
                        h_tid = int(bloom_hits_buf[ob])
                        raw_step = int(bloom_hits_buf[ob + 1])
                        h_step = raw_step & 0x7FF
                        h_var = (raw_step >> 12) & 0x07
                        h_disp = int(bloom_hits_buf[ob + 2])
                        if h_var < 1 or h_var >= 6:
                            continue
                        base_k = anchor + h_disp * kpd + h_tid * eff_steps + h_step
                        k0 = base_k % SECP_N
                        if h_var == 1:
                            found_k = (SECP_N - k0) % SECP_N
                        elif h_var == 2:
                            found_k = (k0 * SECP_LAMBDA) % SECP_N
                        elif h_var == 3:
                            found_k = (SECP_N - (k0 * SECP_LAMBDA) % SECP_N) % SECP_N
                        elif h_var == 4:
                            found_k = (k0 * SECP_LAMBDA2) % SECP_N
                        else:
                            found_k = (SECP_N - (k0 * SECP_LAMBDA2) % SECP_N) % SECP_N
                        if 1 <= found_k < SECP_N:
                            pt_chk = scalar_mul(found_k)
                            if pt_chk:
                                pub_c = bytes([3 if (pt_chk[1] & 1) else 2]) + pt_chk[0].to_bytes(32, "big")
                                hc_bytes = hashlib.new("ripemd160", hashlib.sha256(pub_c).digest()).digest()
                                hc = hc_bytes.hex()
                                hp2sh = hashlib.new("ripemd160", hashlib.sha256(b"\x00\x14" + hc_bytes).digest()).hexdigest() if hybrid_p2sh_set else ""
                                matched_h = hc if hc in hybrid_hset else (hp2sh if (hp2sh and hp2sh in hybrid_p2sh_set) else None)
                                if matched_h:
                                    is_p2sh_hit = (matched_h == hp2sh and matched_h != hc)
                                    real_addr = (hybrid_p2sh_addr_map.get(matched_h) if is_p2sh_hit else hybrid_addr_map.get(matched_h)) or matched_h
                                    p_tag = " · 3... P2SH" if is_p2sh_hit else ""
                                    with self._lock:
                                        self.win_event = {
                                            "keyHex": f"{found_k:064x}",
                                            "target": {"id": "ilave", "addr": real_addr, "reward": f"♻️ Hibrit Yan-Av ({glv_labels[h_var]}{p_tag} · {len(hybrid_hset)+len(hybrid_p2sh_set)} Cüzdan)"},
                                            "algo": f"HYBRID_{req_hybrid}",
                                            "speed": spd,
                                        }
                                        self.running = False
                                        self.speed = 0
                                    return
                elif eff_use_bloom:
                    bh_cnt = min(MAX_BSGS_HITS, int(bloom_hits_buf[0]))
                    step_mask = 0x7FF if use_p4 else 0xFF
                    var_shift = 12 if use_p4 else 8
                    for b_i in range(bh_cnt):
                        ob = 1 + b_i * 3
                        h_tid = int(bloom_hits_buf[ob])
                        raw_step = int(bloom_hits_buf[ob + 1])
                        h_step = raw_step & step_mask
                        h_var = (raw_step >> var_shift) & 0x07
                        h_disp = int(bloom_hits_buf[ob + 2])
                        base_k = anchor + h_disp * kpd + h_tid * eff_steps + h_step
                        if use_bloom_glv6:
                            k0 = base_k % SECP_N
                            k1 = (SECP_N - k0) % SECP_N
                            kl = (k0 * SECP_LAMBDA) % SECP_N
                            kl2 = (k0 * SECP_LAMBDA2) % SECP_N
                            glv_map = (k0, k1, kl, (SECP_N - kl) % SECP_N, kl2, (SECP_N - kl2) % SECP_N)
                            fk_main = glv_map[h_var] if h_var < 6 else k0
                            cand_ks = (fk_main, (SECP_N - fk_main) % SECP_N) if use_p4 else (fk_main,)
                        else:
                            cand_ks = (base_k,)
                        for found_k in cand_ks:
                            if 1 <= found_k < SECP_N and (use_bloom_glv6 or (min_k <= found_k <= max_k)):
                                pt_chk = scalar_mul(found_k)
                                if pt_chk:
                                    pub_c = bytes([3 if (pt_chk[1] & 1) else 2]) + pt_chk[0].to_bytes(32, "big")
                                    hc_bytes = hashlib.new("ripemd160", hashlib.sha256(pub_c).digest()).digest()
                                    hc = hc_bytes.hex()
                                    hu = ""
                                    if use_bloom_uncomp:
                                        pub_u = b"\x04" + pt_chk[0].to_bytes(32, "big") + pt_chk[1].to_bytes(32, "big")
                                        hu = hashlib.new("ripemd160", hashlib.sha256(pub_u).digest()).hexdigest()
                                    hp2sh = hashlib.new("ripemd160", hashlib.sha256(b"\x00\x14" + hc_bytes).digest()).hexdigest() if custom_p2sh_set else ""
                                    if len(h160) == 40 and (hc == h160 or (hu and hu == h160)):
                                        with self._lock:
                                            self.win_event = {
                                                "keyHex": f"{found_k:064x}",
                                                "target": tgt,
                                                "algo": cur_algo,
                                                "speed": spd,
                                            }
                                            self.running = False
                                            self.speed = 0
                                        return
                                    matched_h = hc if hc in custom_hset else (hu if (hu and hu in custom_hset) else (hp2sh if (hp2sh and hp2sh in custom_p2sh_set) else None))
                                    if matched_h:
                                        tag = " (3... P2SH-SegWit)" if (matched_h == hp2sh and matched_h != hc) else (" (Uncompressed)" if (matched_h == hu and matched_h != hc) else (" (GLV-6x)" if use_bloom_glv6 else ""))
                                        with self._lock:
                                            self.win_event = {
                                                "keyHex": f"{found_k:064x}",
                                                "target": {"id": "ilave", "addr": matched_h, "reward": f"🎯 İlave Havuz{tag}"},
                                                "algo": cur_algo,
                                                "speed": spd,
                                            }
                                            self.running = False
                                            self.speed = 0
                                        return
                    if use_p4_s4_cand and s4_cand_host is not None:
                        s4_bhit = self._verify_s4_cands(
                            s4_cand_host, s4_bset_fb,
                            lambda d, t, s: anchor + d * kpd + t * eff_steps + s,
                            min_k, max_k,
                        )
                        if s4_bhit is not None:
                            found_k, matched_hex = s4_bhit
                            with self._lock:
                                self.win_event = {
                                    "keyHex": f"{found_k:064x}",
                                    "target": tgt if (len(h160) == 40 and matched_hex == h160) else {"id": "ilave", "addr": matched_hex, "reward": "🎯 İlave Havuz"},
                                    "algo": cur_algo,
                                    "speed": spd,
                                }
                                self.running = False
                                self.speed = 0
                            return
                elif use_p4_s4_cand and s4_cand_host is not None:
                    s4_shit = self._verify_s4_cands(
                        s4_cand_host, s4_bset_fb,
                        lambda d, t, s: anchor + d * kpd + t * eff_steps + s,
                        min_k, max_k,
                    )
                    if s4_shit is not None:
                        found_k, _ = s4_shit
                        with self._lock:
                            self.win_event = {
                                "keyHex": f"{found_k:064x}",
                                "target": tgt,
                                "algo": cur_algo,
                                "speed": spd,
                            }
                            self.running = False
                            self.speed = 0
                        return
                elif out_hit[0] == 1:
                    h_tid = int(out_hit[1])
                    h_step = int(out_hit[2])
                    h_disp = int(out_hit[3])
                    found_k = anchor + h_disp * kpd + h_tid * eff_steps + h_step
                    if min_k <= found_k <= max_k:
                        pt_chk = scalar_mul(found_k)
                        if pt_chk:
                            pub_c = bytes([3 if (pt_chk[1] & 1) else 2]) + pt_chk[0].to_bytes(32, "big")
                            if hashlib.new("ripemd160", hashlib.sha256(pub_c).digest()).hexdigest() == h160:
                                with self._lock:
                                    self.win_event = {
                                        "keyHex": f"{found_k:064x}",
                                        "target": tgt,
                                        "algo": cur_algo,
                                        "speed": spd,
                                    }
                                    self.running = False
                                    self.speed = 0
                                return

                sample_off = ((disps_in_block * 104729 + int(dt * 1e6) * 65 + cur_a_step * 9973) % max(1, min(batch_keys, rem)))
                disp_k = min(max_k, anchor + sample_off)
                anchor += batch_keys
                cursors[c_key] = anchor if anchor <= max_k else min_k
                std_cov_keys[c_key] = std_cov_keys.get(c_key, 0) + batch_keys
                std_wrapped_now = (not active_block_jump) and (std_cov_keys[c_key] >= span)
                if std_wrapped_now:
                    std_cov_keys[c_key] = 0
                std_prog_now = (
                    min(0.999, (std_blks_done.get(c_key, 0) + (disps_in_block / float(max(1, ALGO_BLOCK_DISPS)))) / float(max(1, algo_num_blks)))
                    if active_block_jump
                    else (1.0 if std_wrapped_now else min(0.999, std_cov_keys[c_key] / float(max(1, span))))
                )
                with self._lock:
                    self.speed = spd
                    self.eff_speed = spd
                    self.primary_speed = primary_spd
                    self.total_scanned += batch_keys * eff_mult
                    self.pending_delta += batch_keys * eff_mult
                    self.last_key_hex = f"{disp_k:x}"
                    self.range_progress = std_prog_now
                    if std_wrapped_now:
                        self.range_wraps += 1
                        self.range_done_reason = "EXACT_100"
                    if persist_tgt:
                        self._ckpt_dirty = True

                now_p = time.perf_counter()
                if persist_tgt and (now_p - self._last_ckpt_save) >= 5.0:
                    self._save_checkpoints(force=False)
                hit_end = anchor > max_k
                hit_blk = use_blk_cap and disps_in_block >= ALGO_BLOCK_DISPS
                hit_dyn = is_dynamic and not is_small and (now_p - dyn_slice_start) >= dyn_dwell_sec
                hit_slice = len(targets) > 1 and (now_p - target_slice_start) >= target_slice_sec
                hit_auto = is_auto_algo and not is_dynamic and not is_small and (now_p - auto_slice_start) >= 15.0
                if hit_end or hit_blk or hit_dyn or hit_slice or hit_auto:
                    if active_block_jump and (hit_blk or hit_end):
                        std_blks_done[c_key] = std_blks_done.get(c_key, 0) + 1
                        if std_blks_done[c_key] >= algo_num_blks:
                            std_blks_done[c_key] = 0
                            self._mark_range_wrap("EXACT_100")
                    if hit_dyn:
                        cursors[c_key] = None
                        blk_disps[c_key] = 0
                        dyn_steps[c_key] = cur_d_step + 1
                        dyn_slice_start = now_p
                    elif hit_blk or (active_block_jump and hit_end):
                        cursors[c_key] = None
                        blk_disps[c_key] = 0
                    elif hit_end:
                        cursors[c_key] = min_k
                        blk_disps[c_key] = 0
                        with self._lock:
                            self._uni_seq[c_key] = min_k
                    else:
                        blk_disps[c_key] = disps_in_block
                    if len(targets) > 1 and (hit_slice or hit_end or (is_equal_sweep and hit_blk)):
                        t_idx += 1
                        if is_equal_sweep:
                            self._equal_t_idx = t_idx % len(targets)
                        target_slice_start = now_p
                    if is_auto_algo and (hit_auto or hit_end):
                        auto_idx += 1
                        auto_slice_start = now_p
                    break

    def claim_cpu_slice(self, slice_size=4194304):
        """Unified CPU+OpenCL work-stealing: carves a 0%-overlap slice for STD or PUZZLE_CHAIN."""
        with self._lock:
            sz = max(65536, min(33554432, int(slice_size or 4194304)))
            if self.running and self.mode == "PUZZLE_CHAIN" and self._chain_ctx:
                ctx = self._chain_ctx
                tgts = ctx["targets"]
                n_l = len(tgts)
                if n_l == 0:
                    return {"ok": False}
                L = ctx["next_lane"] % n_l
                ctx["next_lane"] += 1
                tgt = tgts[L]
                t_min, t_max = tgt["start"], tgt["end"]
                t_span = t_max - t_min + 1
                if t_span < 4096:
                    return {"ok": False}
                eff_sz = min(sz, max(4096, t_span // 8))
                gpu_lo = ctx["gpu_anchors"][L]
                gpu_hi = min(t_max, gpu_lo + ctx["gpu_guard"])
                c_hi = ctx["cpu_hi"][L]
                # Skip past live GPU window [gpu_lo .. gpu_hi] for strict 0% overlap!
                if c_hi >= gpu_lo and (c_hi - eff_sz + 1) <= gpu_hi:
                    c_hi = gpu_lo - 1
                if c_hi < t_min:
                    c_hi = t_max
                    if c_hi >= gpu_lo and (c_hi - eff_sz + 1) <= gpu_hi:
                        c_hi = gpu_lo - 1
                    if c_hi < t_min:
                        return {"ok": False}
                s_max = c_hi
                s_min = max(t_min, s_max - eff_sz + 1)
                if s_min <= gpu_hi and s_max >= gpu_lo:
                    if gpu_hi + 1 <= s_max:
                        s_min = gpu_hi + 1
                    else:
                        return {"ok": False}
                ctx["cpu_hi"][L] = s_min - 1
                self._cpu_slices_issued += 1
                return {
                    "ok": True,
                    "targetId": tgt["id"],
                    "targetAddr": tgt.get("addr", ""),
                    "targetHash160": tgt.get("targetHash160", ""),
                    "reward": tgt.get("reward", ""),
                    "minHex": f"{s_min:x}",
                    "maxHex": f"{s_max:x}",
                    "size": int(s_max - s_min + 1),
                    "gpuBlocks": self._gpu_blocks_issued,
                    "cpuSlices": self._cpu_slices_issued,
                }
            if not self.running or self.mode != "STD" or not self._uni_ctx:
                return {"ok": False}
            u = self._uni_ctx
            c_key = u["c_key"]
            min_k, max_k = u["min_k"], u["max_k"]
            # If current CPU-owned block is exhausted or from another target, claim the next unified block!
            if self._cpu_blk_tid != c_key or self._cpu_blk_cur > self._cpu_blk_end:
                if u["active_block_jump"]:
                    step = self._uni_steps.get(c_key, 0)
                    self._uni_steps[c_key] = step + 1
                    step_idx = step + (u["algo_num_blks"] >> 1) + (u["epoch"] * 131)
                    pb = (ocl_compute_block_index(u["algo_mode"], step_idx, u["algo_num_blks"], u["seed64"] ^ (min_k & MASK64)) + u.get("strat_blk_shift", 0)) % u["algo_num_blks"]
                    b_start = min(max_k, min_k + pb * u["algo_blk_sz"])
                    b_end = min(max_k, b_start + u["algo_blk_sz"] - 1)
                else:
                    seq_cur = self._uni_seq.get(c_key, min_k)
                    if seq_cur > max_k:
                        seq_cur = min_k
                    b_start = seq_cur
                    b_end = min(max_k, b_start + max(sz * 4, u["algo_blk_sz"]) - 1)
                    self._uni_seq[c_key] = b_end + 1
                self._cpu_blk_cur = b_start
                self._cpu_blk_end = b_end
                self._cpu_blk_tid = c_key
            s_min = self._cpu_blk_cur
            s_max = min(self._cpu_blk_end, s_min + sz - 1)
            self._cpu_blk_cur = s_max + 1
            self._cpu_slices_issued += 1
            return {
                "ok": True,
                "targetId": u["t_id"],
                "minHex": f"{s_min:x}",
                "maxHex": f"{s_max:x}",
                "size": int(s_max - s_min + 1),
                "gpuBlocks": self._gpu_blocks_issued,
                "cpuSlices": self._cpu_slices_issued,
            }

    def inject_traps(self, data):
        """Unified CPU+OpenCL Kangaroo/Rho trap injection: checks CPU DP traps against live OpenCL GPU DP table!"""
        traps_in = (data or {}).get("traps") or []
        if not traps_in:
            return {"ok": True, "added": 0}
        with self._lock:
            if not self.running:
                return {"ok": False}
            if self.mode in ("KANGAROO", "UTAME_POOL") and self._kang_live is not None:
                kl = self._kang_live
                tame_traps, wild_traps, mid, min_k, max_k, Qx, Qy, cfg = kl
                added = 0
                for tr in traps_in[:128]:
                    try:
                        xv = int(str(tr.get("x", "0")).replace("0x", ""), 16)
                        dv = int(str(tr.get("d", "0")))
                        is_w = (str(tr.get("herd", "TAME")).upper() != "TAME")
                    except Exception:
                        continue
                    cands = []
                    if not is_w:
                        if xv in wild_traps:
                            wd = wild_traps[xv]
                            cands = [mid + dv - wd, mid - dv + wd, mid + dv + wd, mid - dv - wd]
                        elif len(tame_traps) < 2000000:
                            tame_traps[xv] = dv
                            added += 1
                    else:
                        if xv in tame_traps:
                            td = tame_traps[xv]
                            cands = [mid + td - dv, mid - td + dv, mid + td + dv, mid - td - dv]
                        elif xv in wild_traps:
                            wd2 = wild_traps[xv]
                            for diff in (wd2 - dv, dv - wd2, wd2 + dv, -(wd2 + dv)):
                                if (diff & 1) == 0:
                                    cands.append(mid + (diff >> 1))
                        elif len(wild_traps) < 2000000:
                            wild_traps[xv] = dv
                            added += 1
                    for c in cands:
                        if min_k <= c <= max_k:
                            pt = scalar_mul(c)
                            if pt and pt[0] == Qx and pt[1] == Qy:
                                self.win_event = {
                                    "keyHex": f"{c:064x}",
                                    "target": {"id": cfg.get("id"), "addr": cfg.get("addr"), "reward": cfg.get("reward")},
                                    "algo": "KANGAROO_UNIFIED_CPU_OCL",
                                    "speed": self.speed,
                                }
                                self.running = False
                                self.speed = 0
                                return {"ok": True, "added": added, "solved": True}
                return {"ok": True, "added": added}
            if self.mode in ("RHO", "UTAME_RHO") and self._rho_live is not None:
                traps_map, targets, try_solve_rho = self._rho_live
                added = 0
                for tr in traps_in[:128]:
                    try:
                        xv = int(str(tr.get("x", "0")).replace("0x", ""), 16)
                        av = int(str(tr.get("a", "0")).replace("0x", ""), 16) % SECP_N
                        bv = int(tr.get("b", 0))
                        ti = int(tr.get("ti", 0))
                        if ti < 0 or ti >= len(targets):
                            continue
                        cx, br = canon_glv_py(xv)
                        dp_key = cx & ((1 << 128) - 1)
                        cur_t = (av, bv, ti, br)
                    except Exception:
                        continue
                    prev = traps_map.get(dp_key)
                    if prev is not None:
                        sol_k, sol_tgt = try_solve_rho(prev, cur_t)
                        if sol_k:
                            self.win_event = {
                                "keyHex": f"{sol_k:064x}",
                                "target": {"id": sol_tgt["id"], "addr": sol_tgt["addr"], "reward": sol_tgt["reward"]},
                                "algo": "MULTI_TARGET_RHO",
                                "speed": self.speed,
                            }
                            self.running = False
                            self.speed = 0
                            return {"ok": True, "added": added, "solved": True}
                    elif len(traps_map) < 2000000:
                        traps_map[dp_key] = cur_t
                        added += 1
                return {"ok": True, "added": added}
            return {"ok": True, "added": 0}

    # ==================== EXTERNAL DP POOL EXPORT / IMPORT (.dpbin / .txt / .json) ====================
    def _dp_cache_dir(self):
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "dp_cache")

    def list_dp_files(self):
        dp_dir = self._dp_cache_dir()
        files = []
        if os.path.isdir(dp_dir):
            try:
                for fn in sorted(os.listdir(dp_dir)):
                    if not fn.endswith(".dpbin"):
                        continue
                    fp = os.path.join(dp_dir, fn)
                    if not os.path.isfile(fp):
                        continue
                    st = os.stat(fp)
                    rec_sz = 52 if fn.startswith("rho_") else 65
                    files.append({
                        "name": fn,
                        "sizeBytes": st.st_size,
                        "trapCount": st.st_size // rec_sz,
                        "mtime": int(st.st_mtime),
                    })
            except Exception:
                pass
        with self._lock:
            live_traps = self._ocl_trap_count
            live_mode = self.mode if self.running else ""
            live_tid = self.active_target_id if self.running else None
            live_file = os.path.basename(self._kang_dp_path) if self._kang_dp_path else ""
        return {
            "ok": True,
            "files": files,
            "liveTraps": live_traps,
            "liveMode": live_mode,
            "liveTargetId": live_tid,
            "liveFile": live_file,
        }

    def export_dp_bytes(self, filename=None):
        """Exports a saved dp_cache/*.dpbin file or current live Kangaroo DPs in 65-byte .dpbin format."""
        dp_dir = self._dp_cache_dir()
        if filename:
            safe_fn = os.path.basename(str(filename).strip())
            if not safe_fn.endswith(".dpbin") or "/" in safe_fn or "\\" in safe_fn or ".." in safe_fn:
                return None, None, "Geçersiz DP dosya adı"
            fp = os.path.join(dp_dir, safe_fn)
            if not os.path.isfile(fp):
                return None, None, "DP dosyası bulunamadı"
            try:
                with open(fp, "rb") as f:
                    return safe_fn, f.read(), None
            except Exception as ex:
                return None, None, str(ex)
        with self._lock:
            kl = self._kang_live
            if kl is None:
                return None, None, "Aktif Kanguru oturumu yok; listeden kayıtlı bir .dpbin dosyası seçin"
            tame_snap = list(kl[0].items())
            wild_snap = list(kl[1].items())
            cfg = kl[7]
            pid = str(cfg.get("id") or "custom")
        MASK256 = (1 << 256) - 1
        out = bytearray()
        for xv, dv in tame_snap:
            out.append(0)
            out.extend(xv.to_bytes(32, "big"))
            out.extend((dv & MASK256).to_bytes(32, "big"))
        for xv, dv in wild_snap:
            out.append(1)
            out.extend(xv.to_bytes(32, "big"))
            out.extend((dv & MASK256).to_bytes(32, "big"))
        safe_id = "".join(ch for ch in pid if ch.isalnum() or ch in ("_", "-"))[:24] or "custom"
        return f"sirius_kang_{safe_id}_{len(tame_snap)+len(wild_snap)}dp.dpbin", bytes(out), None

    def _parse_dp_import_records(self, data):
        """Parses external DPs from 65-byte .dpbin (base64), JSON list, or text lines (x:d:herd / x d herd)."""
        parsed = []
        raw_b = None
        if isinstance(data, dict) and data.get("b64"):
            try:
                raw_b = base64.b64decode(str(data["b64"]))
            except Exception:
                return None, "Base64 DP verisi çözülemedi"
        if raw_b is not None:
            if len(raw_b) >= 65 and (len(raw_b) % 65) == 0 and raw_b[0] in (0, 1):
                mv = memoryview(raw_b)
                _fb = int.from_bytes
                n_rec = len(mv) // 65
                for ri in range(n_rec):
                    off = ri * 65
                    iw = mv[off]
                    if iw not in (0, 1):
                        continue
                    xv = _fb(mv[off + 1:off + 33], "big")
                    dv = _fb(mv[off + 33:off + 65], "big")
                    if (dv >> 255) == 1:
                        dv -= (1 << 256)
                    if 0 < xv < SECP_P:
                        parsed.append((iw, xv, dv))
                return parsed, None
            try:
                txt = raw_b.decode("utf-8", errors="ignore")
            except Exception:
                return None, "Desteklenmeyen DP dosya biçimi"
            data = {"text": txt}

        recs = (data or {}).get("records")
        txt = (data or {}).get("text")
        if recs is None and txt:
            s_t = str(txt).strip()
            if s_t.startswith("[") or s_t.startswith("{"):
                try:
                    jobj = json.loads(s_t)
                    recs = jobj if isinstance(jobj, list) else (jobj.get("traps") or jobj.get("records") or [])
                except Exception:
                    recs = None
        if isinstance(recs, list):
            for it in recs:
                if not isinstance(it, dict):
                    continue
                try:
                    xs = str(it.get("x", "")).strip().lower().replace("0x", "")
                    if not xs:
                        continue
                    xv = int(xs, 16)
                    ds = str(it.get("d", "0")).strip().lower()
                    if ds.startswith("-0x"):
                        dv = -int(ds[3:], 16)
                    elif ds.startswith("0x"):
                        dv = int(ds[2:], 16)
                    elif any(c in ds for c in "abcdef"):
                        dv = int(ds, 16)
                    else:
                        dv = int(ds, 10)
                    h_raw = str(it.get("herd", it.get("type", "0"))).strip().upper()
                    iw = 0 if h_raw in ("0", "T", "TAME") else 1
                    if 0 < xv < SECP_P:
                        parsed.append((iw, xv, dv))
                except Exception:
                    continue
            return parsed, None
        if txt:
            for line in str(txt).splitlines():
                ln = line.strip()
                if not ln or ln.startswith("#") or ln.startswith("//"):
                    continue
                parts = [p for p in re.split(r"[\s,;:|]+", ln) if p]
                if len(parts) < 2:
                    continue
                try:
                    xv = int(parts[0].lower().replace("0x", ""), 16)
                    ds = parts[1].lower()
                    if ds.startswith("-0x"):
                        dv = -int(ds[3:], 16)
                    elif ds.startswith("0x"):
                        dv = int(ds[2:], 16)
                    elif any(c in ds for c in "abcdef"):
                        dv = int(ds, 16)
                    else:
                        dv = int(ds, 10)
                    h_raw = parts[2].upper() if len(parts) >= 3 else "0"
                    iw = 0 if h_raw in ("0", "T", "TAME") else 1
                    if 0 < xv < SECP_P:
                        parsed.append((iw, xv, dv))
                except Exception:
                    continue
            return parsed, None
        return [], "İçe aktarılacak DP verisi bulunamadı"

    def import_dp_payload(self, data):
        """Imports external DPs into live Kangaroo or a saved unsolved .dpbin file and immediately checks collisions!"""
        records, err_msg = self._parse_dp_import_records(data)
        if err_msg:
            return {"ok": False, "error": err_msg}
        if not records:
            return {"ok": False, "error": "Geçerli DP kaydı bulunamadı"}

        MASK256 = (1 << 256) - 1
        with self._lock:
            kl = self._kang_live if (self.running and self.mode in ("KANGAROO", "UTAME_POOL")) else None
            dp_path = self._kang_dp_path if kl is not None else None
            ut_path = self._utame_dp_path if (kl is not None and self.mode == "UTAME_POOL") else None
            uw_path = self._uwild_dp_path if (kl is not None and self.mode == "UTAME_POOL") else None
        if kl is not None:
            tame_traps, wild_traps, mid, min_k, max_k, Qx, Qy, cfg = kl
            imp_t = 0
            imp_w = 0
            dups = 0
            solved_k = None
            new_bytes = bytearray()
            new_tame_bytes = bytearray()
            new_wild_bytes = bytearray()
            checked_imp = set()

            def _chk_cands(cands):
                for c in cands:
                    if min_k <= c <= max_k and c not in checked_imp:
                        if len(checked_imp) < 8192:
                            checked_imp.add(c)
                        pt = scalar_mul(c)
                        if pt and pt[0] == Qx and pt[1] == Qy:
                            return c
                return None

            for iw, xv, dv in records:
                if iw == 0:
                    if xv in wild_traps:
                        wd = wild_traps[xv]
                        solved_k = _chk_cands([mid + dv - wd, mid - dv + wd, mid + dv + wd, mid - dv - wd])
                        if solved_k:
                            break
                    if xv in tame_traps:
                        dups += 1
                    elif len(tame_traps) < 4000000:
                        tame_traps[xv] = dv
                        imp_t += 1
                        if ut_path:
                            new_tame_bytes.append(0)
                            new_tame_bytes.extend(xv.to_bytes(32, "big"))
                            new_tame_bytes.extend((dv & MASK256).to_bytes(32, "big"))
                        elif dp_path:
                            new_bytes.append(0)
                            new_bytes.extend(xv.to_bytes(32, "big"))
                            new_bytes.extend((dv & MASK256).to_bytes(32, "big"))
                else:
                    if xv in tame_traps:
                        td = tame_traps[xv]
                        solved_k = _chk_cands([mid + td - dv, mid - td + dv, mid + td + dv, mid - td - dv])
                        if solved_k:
                            break
                    if xv in wild_traps:
                        wd2 = wild_traps[xv]
                        if wd2 != dv and wd2 != -dv:
                            cands = []
                            for diff in (wd2 - dv, dv - wd2, wd2 + dv, -(wd2 + dv)):
                                if diff != 0 and (diff & 1) == 0:
                                    cands.append(mid + (diff >> 1))
                            solved_k = _chk_cands(cands)
                            if solved_k:
                                break
                        dups += 1
                    elif len(wild_traps) < 4000000:
                        wild_traps[xv] = dv
                        imp_w += 1
                        if uw_path:
                            new_wild_bytes.append(1)
                            new_wild_bytes.extend(xv.to_bytes(32, "big"))
                            new_wild_bytes.extend((dv & MASK256).to_bytes(32, "big"))
                        elif dp_path:
                            new_bytes.append(1)
                            new_bytes.extend(xv.to_bytes(32, "big"))
                            new_bytes.extend((dv & MASK256).to_bytes(32, "big"))

            if ut_path and new_tame_bytes:
                try:
                    with open(ut_path, "ab") as fdp:
                        fdp.write(new_tame_bytes)
                except Exception:
                    pass
            if uw_path and new_wild_bytes and not solved_k:
                try:
                    with open(uw_path, "ab") as fdp:
                        fdp.write(new_wild_bytes)
                except Exception:
                    pass
            if dp_path and new_bytes and not solved_k:
                try:
                    with open(dp_path, "ab") as fdp:
                        fdp.write(new_bytes)
                except Exception:
                    pass
            with self._lock:
                self._ocl_trap_count = len(tame_traps) + len(wild_traps)
                if self.mode == "UTAME_POOL":
                    self.utame_count = len(tame_traps)
                    self.uwild_count = len(wild_traps)
                if solved_k:
                    self.win_event = {
                        "keyHex": f"{solved_k:064x}",
                        "target": {"id": cfg.get("id"), "addr": cfg.get("addr"), "reward": cfg.get("reward")},
                        "algo": "KANGAROO_OPENCL_DP_IMPORT",
                        "speed": self.speed,
                    }
                    self.running = False
                    self.speed = 0
            return {
                "ok": True,
                "mode": "LIVE_MERGE",
                "importedTame": imp_t,
                "importedWild": imp_w,
                "duplicatesSkipped": dups,
                "totalTraps": len(tame_traps) + len(wild_traps),
                "solved": bool(solved_k),
                "keyHex": f"{solved_k:064x}" if solved_k else None,
            }

        target_file = str((data or {}).get("targetFile") or "").strip()
        if not target_file:
            return {"ok": False, "error": "Aktif Kanguru oturumu yok; hedef .dpbin dosyası seçin veya Kanguru avını başlatın"}
        safe_fn = os.path.basename(target_file)
        if not (safe_fn.startswith("kang_") or safe_fn.startswith("utame_")) or not safe_fn.endswith(".dpbin") or ".." in safe_fn:
            return {"ok": False, "error": "Sadece kang_*.dpbin veya utame_*.dpbin dosyaları dış DP ile birleştirilebilir"}
        is_utame_file = safe_fn.startswith("utame_")
        m_id = re.match(r"kang_(\d+)_", safe_fn)
        if m_id and int(m_id.group(1)) in self._solved_ids:
            return {"ok": False, "error": "Çözülmüş bulmacalar için DP dosyasına yazma kapalıdır"}
        fp = os.path.join(self._dp_cache_dir(), safe_fn)
        if not os.path.isfile(fp):
            return {"ok": False, "error": f"Hedef dosya bulunamadı: {safe_fn}"}
        exist_t, exist_w = {}, {}
        try:
            with open(fp, "rb") as fdp:
                raw0 = fdp.read()
            mv = memoryview(raw0)
            _fb = int.from_bytes
            for ri in range(len(mv) // 65):
                off = ri * 65
                iw0 = mv[off]
                xv0 = _fb(mv[off + 1:off + 33], "big")
                dv0 = _fb(mv[off + 33:off + 65], "big")
                if (dv0 >> 255) == 1:
                    dv0 -= (1 << 256)
                if iw0 == 0:
                    exist_t[xv0] = dv0
                else:
                    exist_w[xv0] = dv0
        except Exception as ex:
            return {"ok": False, "error": str(ex)}
        imp_t = imp_w = dups = collisions = 0
        add_bytes = bytearray()
        for iw, xv, dv in records:
            if iw == 0:
                if xv in exist_w:
                    collisions += 1
                if xv in exist_t:
                    dups += 1
                else:
                    exist_t[xv] = dv
                    imp_t += 1
                    add_bytes.append(0)
                    add_bytes.extend(xv.to_bytes(32, "big"))
                    add_bytes.extend((dv & MASK256).to_bytes(32, "big"))
            else:
                if is_utame_file:
                    continue
                if xv in exist_t:
                    collisions += 1
                if xv in exist_w:
                    dups += 1
                else:
                    exist_w[xv] = dv
                    imp_w += 1
                    add_bytes.append(1)
                    add_bytes.extend(xv.to_bytes(32, "big"))
                    add_bytes.extend((dv & MASK256).to_bytes(32, "big"))
        if add_bytes:
            with open(fp, "ab") as fdp:
                fdp.write(add_bytes)
        return {
            "ok": True,
            "mode": "FILE_MERGE",
            "file": safe_fn,
            "importedTame": imp_t,
            "importedWild": imp_w,
            "duplicatesSkipped": dups,
            "collisionsDetected": collisions,
            "totalTraps": len(exist_t) + len(exist_w),
            "solved": False,
        }

    # ==================== NATIVE OPENCL BSGS (X-ONLY + 2-LEVEL 2MB L2 + 32MB BLOOM) ====================
    def _get_or_build_bsgs_baby(self, M):
        if M in self._bsgs_cache:
            return self._bsgs_cache[M]
        pts = batch_advance_points((GX, GY), (GX, GY), M)
        l2_w = self._bsgs_l2_words if getattr(self, "bsgs_bloom_buf", None) else 0
        l2_mask = (l2_w - 1) if l2_w else 0
        bloom = (c_uint32 * (BLOOM_WORDS + l2_w))()
        baby_map = {0: 0}
        for j_idx in range(M):
            x = pts[j_idx][0]
            lo32 = x & 0xFFFFFFFF
            hi32 = (x >> 32) & 0xFFFFFFFF
            g1 = (lo32 ^ ((hi32 * 0x9E3779B1) & 0xFFFFFFFF)) & 0xFFFFFFFF
            g2 = (hi32 ^ ((lo32 * 0x85EBCA6B) & 0xFFFFFFFF)) & 0xFFFFFFFF
            bmask = (1 << (g1 >> 27)) | (1 << (g2 >> 27)) | (1 << ((g2 >> 22) & 31)) | (1 << ((g1 >> 22) & 31))
            bloom[g1 & 0x7FFFF] |= bmask
            if l2_mask:
                g3 = (((lo32 * 0xC2B2AE35) & 0xFFFFFFFF) ^ ((hi32 * 0x27D4EB2F) & 0xFFFFFFFF)) & 0xFFFFFFFF
                g4 = (((hi32 * 0x165667B1) & 0xFFFFFFFF) ^ ((lo32 * 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF
                bm2 = (1 << (g3 >> 27)) | (1 << (g4 >> 27)) | (1 << ((g3 >> 22) & 31)) | (1 << ((g4 >> 22) & 31)) | (1 << ((g4 >> 17) & 31))
                bloom[BLOOM_WORDS + (g3 & l2_mask)] |= bm2
            x64 = lo32 | (hi32 << 32)
            if x64 not in baby_map:
                baby_map[x64] = j_idx + 1
        if len(self._bsgs_cache) >= 4:
            self._bsgs_cache.pop(next(iter(self._bsgs_cache)))
        self._bsgs_cache[M] = (bloom, baby_map)
        return bloom, baby_map

    def _choose_mega_bsgs_tier(self, max_span, intensity, req_max_m=0):
        """Selects optimal Split-Buffer / Dual-Bank Ultra-BSGS M (v235: up to M=536M 4,608 MB Dual-Bank GDDR5, S=1.074B keys/giant-step, FP=2.6e-15)."""
        vram = self.vram_mb or 0
        can_dual = bool(getattr(self, "p4_bsgs_build_dual_kernel", None) and getattr(self, "p4_bsgs_dual_kernel", None))
        # Dual-Bank 536M uses 4,608 MB (512 MB L1 + 2,048 MB L2a + 2,048 MB L2b) — verified 133 GB/s pure GDDR5 on 8GB RX 580!
        if vram >= 7168 and can_dual and intensity in ("MAX", "ULTRA"):
            vram_cap_m = 536870912
        elif vram >= 6144:
            vram_cap_m = 268435456 if intensity in ("MAX", "ULTRA", "HIGH") else 134217728
        elif vram >= 4096:
            vram_cap_m = 134217728
        elif vram >= 3072:
            vram_cap_m = 67108864
        elif vram >= 1536:
            vram_cap_m = 16777216
        else:
            vram_cap_m = 4194304

        if req_max_m and req_max_m >= 65536:
            max_allow = 536870912 if (vram >= 7168 and can_dual) else 268435456
            p = 1
            while (p << 1) <= req_max_m and (p << 1) <= max_allow:
                p <<= 1
            if vram >= 6144:
                vram_cap_m = min(max_allow, p)
            else:
                vram_cap_m = min(vram_cap_m, p)

        # Match baby table size to search span: <=2^56 gets 134M (~1.2s), <=2^58 gets 268M (~2.5s), >2^58 gets full 536M Dual-Bank (4.5 GB, ~650-780 Pkey/s!)
        if max_span <= (1 << 34):
            target_m = 262144        # 2.5 MB VRAM, S = 524K
        elif max_span <= (1 << 40):
            target_m = 1048576       # 10 MB VRAM, S = 2.1M
        elif max_span <= (1 << 45):
            target_m = 4194304       # 40 MB VRAM, S = 8.4M
        elif max_span <= (1 << 49):
            target_m = 16777216      # 160 MB VRAM, S = 33.5M
        elif max_span <= (1 << 53):
            target_m = 33554432      # 320 MB VRAM, S = 67.1M
        elif max_span <= (1 << 56):
            target_m = 134217728     # 1,280 MB VRAM, S = 268.4M
        elif max_span <= (1 << 58):
            target_m = 268435456     # 2,560 MB VRAM (512MB L1 + 2048MB L2..L5), S = 536.9M
        else:
            target_m = 536870912     # 4,608 MB Dual-Bank VRAM (512MB L1 + 2048MB L2a + 2048MB L2b), S = 1,073.7M!

        M = max(262144, min(vram_cap_m, target_m))
        l1_words = (M >> 2) if M >= 536870912 else (M >> 1)
        return M, l1_words, (M << 1)

    def _release_split_bsgs_bufs(self):
        cl = self.cl
        for attr in ("_bsgs_l1_buf", "_bsgs_l2_buf", "_bsgs_l2b_buf", "_bsgs_mega_buf"):
            buf = getattr(self, attr, None)
            if buf:
                try:
                    cl.clReleaseMemObject(buf)
                except Exception:
                    pass
                setattr(self, attr, None)
        self._bsgs_split_m = 0
        self._bsgs_split_dual = False
        self._bsgs_split_built_sig = None
        self._bsgs_mega_bytes = 0
        self._bsgs_mega_built_sig = None

    def _ensure_split_bsgs_bufs(self, M):
        """Lazily allocates (and reuses across runs!) Split-Buffer or 536M Dual-Bank (L1 512MB + L2a 2048MB + L2b 2048MB) Ultra-Bloom."""
        cl = self.cl
        err1 = c_int(0)
        err2 = c_int(0)
        err3 = c_int(0)
        can_dual = bool(getattr(self, "p4_bsgs_build_dual_kernel", None) and getattr(self, "p4_bsgs_dual_kernel", None))
        cur_m = M if (M < 536870912 or can_dual) else 268435456
        while cur_m >= 262144:
            is_dual = (cur_m >= 536870912 and can_dual)
            l1_words = (cur_m >> 2) if is_dual else (cur_m >> 1)
            l2_words = cur_m << 1
            if self._bsgs_l1_buf and self._bsgs_l2_buf and (not is_dual or self._bsgs_l2b_buf) and self._bsgs_split_m == cur_m and self._bsgs_split_dual == is_dual:
                return cur_m, l1_words, l2_words, is_dual
            self._release_split_bsgs_bufs()
            if is_dual:
                bank_bytes = (l2_words >> 1) * 4  # 2,048 MB per bank (fits cleanly inside WDDM single-alloc & uint32 index!)
                b1 = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, l1_words * 4, None, byref(err1))
                b2a = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, bank_bytes, None, byref(err2)) if (err1.value == 0 and b1) else None
                b2b = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, bank_bytes, None, byref(err3)) if (err2.value == 0 and b2a) else None
                if err1.value == 0 and err2.value == 0 and err3.value == 0 and b1 and b2a and b2b:
                    self._bsgs_l1_buf = b1
                    self._bsgs_l2_buf = b2a
                    self._bsgs_l2b_buf = b2b
                    self._bsgs_split_m = cur_m
                    self._bsgs_split_dual = True
                    self._bsgs_split_built_sig = None
                    return cur_m, l1_words, l2_words, True
                for bx in (b1, b2a, b2b):
                    if bx:
                        try:
                            cl.clReleaseMemObject(bx)
                        except Exception:
                            pass
                mb_tot = ((l1_words + l2_words) * 4) // (1024 * 1024)
                print(f"[SiriuS OpenCL] Dual-Bank 536M alloc fallback ({mb_tot} MB, err={err1.value}/{err2.value}/{err3.value})", flush=True)
            else:
                b1 = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, l1_words * 4, None, byref(err1))
                b2 = cl.clCreateBuffer(self.ctx, self.CL_MEM_READ_WRITE, l2_words * 4, None, byref(err2)) if (err1.value == 0 and b1) else None
                if err1.value == 0 and err2.value == 0 and b1 and b2:
                    self._bsgs_l1_buf = b1
                    self._bsgs_l2_buf = b2
                    self._bsgs_l2b_buf = None
                    self._bsgs_split_m = cur_m
                    self._bsgs_split_dual = False
                    self._bsgs_split_built_sig = None
                    return cur_m, l1_words, l2_words, False
                for bx in (b1, b2):
                    if bx:
                        try:
                            cl.clReleaseMemObject(bx)
                        except Exception:
                            pass
                mb_tot = ((l1_words + l2_words) * 4) // (1024 * 1024)
                print(f"[SiriuS OpenCL] Split-BSGS alloc fallback ({mb_tot} MB, err1={err1.value}, err2={err2.value})", flush=True)
            cur_m >>= 1
        return 0, 0, 0, False

    # ==================== v249 UNIVERSAL TAME-DP POOL (EUROCRYPT 2018: S * T^2 = W) ====================
    @staticmethod
    def _build_sidon_b2_jumps(mean_j, n_jumps):
        """Deterministic 128-bit SplitMix64 stratified mixed-parity zero-4-cycle B2 Sidon jump table."""
        _sm_st = (0x51D04256A11E9E37 ^ (mean_j & MASK64) ^ ((mean_j >> 64) & MASK64)) & MASK64
        def _sm_u64():
            nonlocal _sm_st
            _sm_st = (_sm_st + 0x9E3779B97F4A7C15) & MASK64
            z = _sm_st
            z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
            z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
            return z ^ (z >> 31)
        j_lo = max(1, (mean_j * 5) // 100)
        j_hi = max(j_lo + n_jumps * 4, (mean_j * 195) // 100)
        j_span = j_hi - j_lo
        jumps = []
        seen_j = set()
        for i in range(n_jumps):
            b_lo = j_lo + (i * j_span) // n_jumps
            b_hi = j_lo + ((i + 1) * j_span) // n_jumps
            bw = max(1, b_hi - b_lo + 1)
            r128 = (_sm_u64() << 64) | _sm_u64()
            jv = b_lo + (r128 % bw)
            while jv in seen_j:
                jv += 1
            seen_j.add(jv)
            jumps.append(jv)
        for i in range(n_jumps - 1, 0, -1):
            sw_i = _sm_u64() % (i + 1)
            jumps[i], jumps[sw_i] = jumps[sw_i], jumps[i]
        return jumps

    @staticmethod
    def _utame_canonical_params(pool_bits, dp_override=None):
        """Canonical target/slider/intensity-independent parameters for Universal Tame-DP Pool of bit-width `pool_bits`.
        For pool_bits >= 60 (e.g. #140), canon_m_ref=4,718,592 and dp_bits=24 match legacy _sidon115_m4608k_dp24 bit-for-bit!
        """
        pool_bits = max(12, min(175, int(pool_bits)))
        canon_span = (1 << (pool_bits - 1)) - 1
        canon_half = max(1, canon_span >> 1)
        canon_m_ref = 4718592 if pool_bits >= 60 else (589824 if pool_bits >= 50 else 65536)
        c_diff = 2.2
        exp_j = 0.75 * math.log2(float(max(4, canon_span))) - 0.5 * math.log2(float(canon_m_ref))
        mean_j = max(16, int((2.0 ** min(116.0, exp_j)) * c_diff))
        mean_j = min(mean_j, max(64, canon_span >> 3), (1 << 118))
        min_dp_c = max(6, canon_m_ref.bit_length() - 9)
        opt_dp_c = int(math.floor(0.5 * pool_bits - math.log2(float(canon_m_ref)) - 3.5))
        dp_bits = max(min_dp_c, min(24, opt_dp_c))
        if dp_override:
            dp_bits = max(4, min(40, int(dp_override)))
        return pool_bits, canon_span, canon_half, canon_m_ref, mean_j, dp_bits

    def _utame_seed_from_legacy(self, dp_dir, pool_bits, dp_bits, utame_path):
        """Read-only migration: if a Universal Tame Pool file doesn't exist yet for `pool_bits >= 60`,
        extracts bit-identical Tame DPs (herd == 0) from any matching full-range legacy `m4608k` sidon115 file."""
        if pool_bits < 60 or os.path.exists(utame_path):
            return 0
        lo_hex = f"{(1 << (pool_bits - 1)):x}"
        hi_hex = f"{((1 << pool_bits) - 1):x}"
        legacy_fn = f"kang_{pool_bits}_{lo_hex}_{hi_hex}_sidon115_m4608k_dp{dp_bits}.dpbin"
        legacy_fp = os.path.join(dp_dir, legacy_fn)
        if not os.path.isfile(legacy_fp):
            return 0
        try:
            with open(legacy_fp, "rb") as fl:
                raw = fl.read()
            mv = memoryview(raw)
            n_rec = len(mv) // 65
            seen_x = set()
            out_b = bytearray()
            for ri in range(n_rec):
                off = ri * 65
                if mv[off] != 0:
                    continue
                xb = bytes(mv[off + 1:off + 33])
                if xb in seen_x:
                    continue
                seen_x.add(xb)
                out_b.extend(mv[off:off + 65])
            if out_b:
                with open(utame_path, "wb") as fu:
                    fu.write(out_b)
                print(f"[SiriuS Evrensel Tame-DP] Seeded {len(seen_x):,} existing Tame DPs (read-only) from {legacy_fn} -> {os.path.basename(utame_path)}", flush=True)
                return len(seen_x)
        except Exception as ex:
            print(f"[SiriuS Evrensel Tame-DP] Legacy seed note: {ex}", flush=True)
        return 0

    def list_utame_pools(self):
        """Lists all persistent Universal Tame-DP Pool files (`utame_b*.dpbin`) and live pool telemetry."""
        dp_dir = self._dp_cache_dir()
        pools = []
        if os.path.isdir(dp_dir):
            try:
                for fn in sorted(os.listdir(dp_dir)):
                    m = re.match(r"^utame_b(\d+)_([a-z0-9]+)_dp(\d+)\.dpbin$", fn)
                    if not m:
                        continue
                    fp = os.path.join(dp_dir, fn)
                    if not os.path.isfile(fp):
                        continue
                    st = os.stat(fp)
                    pb = int(m.group(1))
                    dpb = int(m.group(3))
                    cnt = st.st_size // 65
                    pools.append({
                        "name": fn,
                        "poolBits": pb,
                        "jumpTag": m.group(2),
                        "dpBits": dpb,
                        "tameCount": cnt,
                        "implicitPoints": cnt * (1 << dpb),
                        "sizeBytes": st.st_size,
                        "mtime": int(st.st_mtime),
                    })
            except Exception:
                pass
        with self._lock:
            live = {
                "active": bool(self.running and self.mode in ("UTAME_POOL", "UTAME_RHO")),
                "mode": self.mode if self.running else "",
                "poolBits": self.utame_pool_bits,
                "dpBits": self.utame_dp_bits,
                "tameCount": self.utame_count,
                "wildCount": self.uwild_count,
                "implicitPoints": self.utame_count * (1 << self.utame_dp_bits) if self.utame_dp_bits > 0 else 0,
                "role": self.utame_role,
                "file": self.utame_file,
            }
        return {"ok": True, "pools": pools, "live": live}

    def start_bsgs(self, cfg):
        if not self.ready or not self.bsgs_kernel:
            return {"ok": False, "error": self.error or "OpenCL BSGS hazır değil"}
        self.stop()
        self._gpu_anchor = None

        # Support BOTH multi-target ("targets": [...]) AND single-target ("pubHex", "start", "end")!
        raw_targets = cfg.get("targets") if isinstance(cfg.get("targets"), list) and len(cfg.get("targets")) > 0 else [cfg]
        targets = []
        seen_ids = set()
        for rt in raw_targets:
            if len(targets) >= 32:
                break
            pub_hex = rt.get("pubHex") or rt.get("pub") or rt.get("pubKey") or ""
            q_pt = parse_pubkey_hex(pub_hex)
            if not q_pt:
                continue
            min_k = max(1, int(str(rt.get("start", "1")).replace("0x", ""), 16))
            max_k = min(SECP_N - 1, int(str(rt.get("end", "1")).replace("0x", ""), 16))
            if max_k < min_k:
                continue
            tid_str = str(rt.get("id") or len(targets))
            if tid_str in seen_ids:
                continue
            seen_ids.add(tid_str)
            targets.append({
                "id": rt.get("id") or tid_str,
                "addr": rt.get("addr") or "",
                "reward": rt.get("reward") or "",
                "pubHex": pub_hex,
                "q_pt": q_pt,
                "min_k": min_k,
                "max_k": max_k,
                "span": max_k - min_k + 1,
                "solved": rt.get("solved"),
                "status": rt.get("status"),
            })
        if not targets:
            return {"ok": False, "error": "Geçersiz açık anahtar (pubHex)"}

        intensity = str(cfg.get("intensity", "HIGH")).upper()
        imap = {"LOW": 8192, "MEDIUM": 16384, "HIGH": 32768, "ULTRA": 32768, "MAX": 32768} if self._p4_ready else {"LOW": 8192, "MEDIUM": 16384, "HIGH": 32768, "ULTRA": 49152, "MAX": 65536}
        self.num_threads = imap.get(intensity, 32768)
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = "LAS_VEGAS" if cfg.get("lvMode") else "BSGS"
            self.win_event = None
            self.pending_delta = 0
            self.pending_traps = []
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.last_key_hex = ""
            self.lv_stage = "TABLO" if cfg.get("lvMode") else ""
            m_lbl = "LV" if cfg.get("lvMode") else "BSGS"
            self.active_target_id = targets[0]["id"] if len(targets) == 1 else f"{m_lbl}x{len(targets)}"
            self.active_target_count = len(targets)
            self.bsgs_table_size = 0
            self.bsgs_stride = 0
            self.bsgs_vram_mb = 0
        self._stop_ev.clear()
        can_mega = bool(
            self._p4_ready
            and self._p4_half > 0
            and self.p4_zero_kernel
            and self.p4_bsgs_build_split_kernel
            and self.p4_bsgs_split_kernel
            and self.p4_bsgs_resolve_kernel
            and self.p4_chain_bdx_kernel
            and self.p4_chain_badd_kernel
            and self._chain_tbl_buf
        )
        if can_mega:
            self._thread = threading.Thread(target=self._run_mega_bsgs_loop, args=(my_sess, targets, intensity, cfg), daemon=True)
        else:
            t0 = targets[0]
            self._thread = threading.Thread(target=self._run_bsgs_loop, args=(my_sess, t0["q_pt"], t0["min_k"], t0["max_k"], cfg), daemon=True)
        self._thread.start()
        return {"ok": True, "mode": "BSGS", "mega": can_mega, "targets": [str(t["id"]) for t in targets], "device": self.device_name, "sessionId": my_sess}

    def _run_mega_bsgs_loop(self, my_sess, targets, intensity, cfg):
        """100% GPU Split-Buffer Ultra-BSGS v234 (CU-Resonant 55K H=192, Stratified QMC-BSGS, Fixed Feistel/Weyl, Koopman Multi-Target, Farey+Prime Las Vegas)."""
        if self._max_kangs > getattr(self, "_kang_base_kangs", 589824):
            self._ensure_kang_buffers(self._kang_base_kangs, 65536, shrink=True)
        cl = self.cl
        orig_targets = list(targets)
        min_span = min(t["span"] for t in orig_targets)
        max_span = max(t["span"] for t in orig_targets)
        req_max_m = int(cfg.get("maxTableSize") or 0)

        # v234/v238 CU-Resonant Anti-Aliasing Geometry for Mega-BSGS (capped at H=192 / 55,296 to preserve 536M split-table VRAM budget!)
        eff_half = min(self._p4_half, 192)
        eff_steps = eff_half * 2 + 1
        bsgs_t_cap = min(55296, self._p4_threads_for_intensity(intensity)) if self.vram_mb >= 6144 else min(self.num_threads, 32768)
        req_threads = min(self.max_threads, max(64, bsgs_t_cap))

        # v234 Koopman EV-Weighted Virtual Lanes for Unequal-Span Multi-Target Mega-BSGS
        bsgs_lanes = []  # (orig_idx, tgt, sub_idx, sub_cnt)
        if not cfg.get("exactStart") and 2 <= len(orig_targets) <= 12 and max_span > min_span * 2 and req_threads >= 1024:
            min_bl = max(1, min_span.bit_length())
            sc_b = []
            for t in orig_targets:
                rew_m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(t.get("reward") or ""))
                rew_v = float(rew_m.group(1)) if rew_m else max(1.0, float(t.get("id") or 10) / 10.0)
                db = max(0, min(60, t["span"].bit_length() - min_bl))
                sc_b.append(rew_v / float(1 << db))
            total_vl = 16 if len(orig_targets) <= 8 else min(32, len(orig_targets) * 2)
            vl_cnts = [1] * len(orig_targets)
            for _ in range(total_vl - len(orig_targets)):
                bi_v = max(range(len(orig_targets)), key=lambda i: sc_b[i] / vl_cnts[i])
                vl_cnts[bi_v] += 1
            for oi, (t, ci) in enumerate(zip(orig_targets, vl_cnts)):
                for si in range(ci):
                    bsgs_lanes.append((oi, t, si, ci))
            koop_lbl = ", ".join(f"#{t['id']}:{100.0 * c / total_vl:.0f}%" for t, c in zip(orig_targets, vl_cnts))
        else:
            for oi, t in enumerate(orig_targets):
                bsgs_lanes.append((oi, t, 0, 1))
            koop_lbl = ""

        n_lanes = len(bsgs_lanes)
        groups = max(1, req_threads // n_lanes)
        active_threads = groups * n_lanes
        eff_threads = max(64, ((active_threads + 63) // 64) * 64)
        if eff_threads > req_threads:
            groups = max(1, req_threads // n_lanes)
            active_threads = groups * n_lanes
            eff_threads = max(64, (req_threads // 64) * 64)
        if not self._ensure_polaris_buffers(eff_threads, alloc_out=False):
            t0 = orig_targets[0]
            self._run_bsgs_loop(my_sess, t0["q_pt"], t0["min_k"], t0["max_k"], cfg)
            return

        want_m, _, _ = self._choose_mega_bsgs_tier(max_span, intensity, req_max_m)
        M, l1_words, l2_words, is_dual = self._ensure_split_bsgs_bufs(want_m)
        if M <= 0 or not self._bsgs_l1_buf or not self._bsgs_l2_buf or (is_dual and not self._bsgs_l2b_buf):
            t0 = orig_targets[0]
            self._run_bsgs_loop(my_sess, t0["q_pt"], t0["min_k"], t0["max_k"], cfg)
            return

        S = 2 * M + 1
        l1_mask = l1_words - 1
        q_words = l2_words >> 2
        q_mask = q_words - 1
        vram_mb_used = ((l1_words + l2_words) * 4) // (1024 * 1024)

        for t in orig_targets:
            t["total_giants"] = (t["span"] + S - 1) // S + 1
        min_total_giants = min(t["total_giants"] for t in orig_targets)

        gpd_all = eff_threads * eff_steps
        lane_gpd = groups * eff_steps
        chunk_sz = 8 if (eff_threads >= 4096 and eff_threads % 512 == 0) else (16 if eff_threads % 1024 == 0 else 1)
        g_size = c_size_t(eff_threads)
        l_size = c_size_t(64)
        g_inv = c_size_t(eff_threads // chunk_sz)
        k1, k2 = self.p4_s1_kernel, self.p4_s2_kernel
        kbx, kba = self.p4_chain_bdx_kernel, self.p4_chain_badd_kernel
        k_zero = self.p4_zero_kernel
        k_build = self.p4_bsgs_build_dual_kernel if is_dual else self.p4_bsgs_build_split_kernel
        k_scan = self.p4_bsgs_dual_kernel if is_dual else self.p4_bsgs_split_kernel
        k_res = self.p4_bsgs_resolve_kernel

        CHAIN_OFF1 = (1 << 200) + 0x5A3C7E911B2D4F63
        CHAIN_OFF2 = (1 << 201) + 0x3141592653589793
        base_baby_pt = scalar_mul((1 + eff_half - CHAIN_OFF1 - CHAIN_OFF2) % SECP_N)

        def set_s1_s2_args():
            cl.clSetKernelArg(k1, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(k1, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
            cl.clSetKernelArg(k1, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
            cl.clSetKernelArg(k1, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
            cl.clSetKernelArg(k1, 4, 4, byref(c_uint32(eff_threads)))
            cl.clSetKernelArg(k1, 5, 4, byref(c_uint32(eff_half)))
            cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
            cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
            cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
            cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(eff_threads)))
            cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(chunk_sz)))

        def gpu_upload_stride_tbl(stride_pt):
            t_lo = batch_advance_points(scalar_mul(CHAIN_OFF1), stride_pt, 256)
            s256 = stride_pt
            for _ in range(8):
                s256 = pt_add(s256, s256)
            t_hi = batch_advance_points(scalar_mul(CHAIN_OFF2), s256, 256)
            t_arr = (c_uint32 * (512 * 16))()
            for idx_t, pt_t in enumerate(t_lo):
                x8, y8 = int_to_u32x8(pt_t[0]), int_to_u32x8(pt_t[1])
                bo = idx_t * 16
                for w in range(8):
                    t_arr[bo + w] = x8[w]
                    t_arr[bo + 8 + w] = y8[w]
            for idx_t, pt_t in enumerate(t_hi):
                x8, y8 = int_to_u32x8(pt_t[0]), int_to_u32x8(pt_t[1])
                bo = (256 + idx_t) * 16
                for w in range(8):
                    t_arr[bo + w] = x8[w]
                    t_arr[bo + 8 + w] = y8[w]
            cl.clEnqueueWriteBuffer(self.queue, self._chain_tbl_buf, 1, 64 * 16 * 4, 512 * 16 * 4, t_arr, 0, None, None)
            self._chain_tbl_steps = -1

        def gpu_build_lane_anchors(lane_base_pts, lanes_cnt, act_t):
            l_arr = (c_uint32 * (lanes_cnt * 16))()
            for L, pt_b in enumerate(lane_base_pts):
                p_use = pt_b if pt_b is not None else scalar_mul(1)
                x8, y8 = int_to_u32x8(p_use[0]), int_to_u32x8(p_use[1])
                bo = L * 16
                for w in range(8):
                    l_arr[bo + w] = x8[w]
                    l_arr[bo + 8 + w] = y8[w]
            # Blocking write (<=2 KB) prevents Python GC before GPU DMA!
            cl.clEnqueueWriteBuffer(self.queue, self._chain_tbl_buf, 1, 0, lanes_cnt * 16 * 4, l_arr, 0, None, None)
            set_s1_s2_args()
            cl.clSetKernelArg(kbx, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._chain_tbl_buf)))
            cl.clSetKernelArg(kbx, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(kbx, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
            cl.clSetKernelArg(kbx, 3, 4, byref(c_uint32(eff_threads)))
            cl.clSetKernelArg(kbx, 4, 4, byref(c_uint32(lanes_cnt)))
            cl.clSetKernelArg(kbx, 5, 4, byref(c_uint32(act_t)))
            cl.clSetKernelArg(kba, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._chain_tbl_buf)))
            cl.clSetKernelArg(kba, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(kba, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
            cl.clSetKernelArg(kba, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
            cl.clSetKernelArg(kba, 4, 4, byref(c_uint32(eff_threads)))
            cl.clSetKernelArg(kba, 5, 4, byref(c_uint32(lanes_cnt)))
            cl.clSetKernelArg(kba, 6, 4, byref(c_uint32(act_t)))
            for stg in (0, 1):
                cl.clSetKernelArg(kbx, 6, 4, byref(c_uint32(stg)))
                cl.clSetKernelArg(kba, 7, 4, byref(c_uint32(stg)))
                cl.clEnqueueNDRangeKernel(self.queue, kbx, 1, None, byref(g_size), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(g_inv), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, kba, 1, None, byref(g_size), byref(l_size), 0, None, None)

        # ---- STEP 1: Build (or 0.00s reuse!) 100% GPU Baby-Step Mega-Bloom (1G .. M*G) ----
        with self._lock:
            self.bsgs_table_size = M
            self.bsgs_stride = S
            self.bsgs_vram_mb = vram_mb_used
            _bs_extra = f" · {koop_lbl}" if koop_lbl else f" · {len(orig_targets)} hedef"
            _db_tag = " Dual-Bank" if is_dual else ""
            self.alloc_summary = f"Mega-BSGS M={M//1048576 if M>=1048576 else M//1024}{'M' if M>=1048576 else 'K'} ({vram_mb_used}MB{_db_tag} VRAM{_bs_extra})"

        baby_disps = (M + gpd_all - 1) // gpd_all
        built_sig = (M, l1_words, l2_words, is_dual)
        if self._bsgs_split_built_sig != built_sig:
            t_b0 = time.perf_counter()
            self._sync_polaris_jump_table(eff_threads, half_steps=eff_half)
            gpu_upload_stride_tbl(self._p4_stride_pts[eff_half])
            cl.clSetKernelArg(k_zero, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l1_buf)))
            cl.clSetKernelArg(k_zero, 1, 4, byref(c_uint32(l1_words // 4)))
            cl.clEnqueueNDRangeKernel(self.queue, k_zero, 1, None, byref(c_size_t(65536)), byref(l_size), 0, None, None)
            if is_dual:
                bank_u4 = (l2_words >> 1) // 4
                cl.clSetKernelArg(k_zero, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l2_buf)))
                cl.clSetKernelArg(k_zero, 1, 4, byref(c_uint32(bank_u4)))
                cl.clEnqueueNDRangeKernel(self.queue, k_zero, 1, None, byref(c_size_t(65536)), byref(l_size), 0, None, None)
                cl.clSetKernelArg(k_zero, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l2b_buf)))
                cl.clSetKernelArg(k_zero, 1, 4, byref(c_uint32(bank_u4)))
                cl.clEnqueueNDRangeKernel(self.queue, k_zero, 1, None, byref(c_size_t(65536)), byref(l_size), 0, None, None)
            else:
                cl.clSetKernelArg(k_zero, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l2_buf)))
                cl.clSetKernelArg(k_zero, 1, 4, byref(c_uint32(l2_words // 4)))
                cl.clEnqueueNDRangeKernel(self.queue, k_zero, 1, None, byref(c_size_t(65536)), byref(l_size), 0, None, None)
            cl.clFinish(self.queue)
            time.sleep(0.005)
            gpu_build_lane_anchors([base_baby_pt], 1, eff_threads)
            set_s1_s2_args()
            cl.clSetKernelArg(k_build, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(k_build, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
            cl.clSetKernelArg(k_build, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
            cl.clSetKernelArg(k_build, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jY_buf)))
            cl.clSetKernelArg(k_build, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
            cl.clSetKernelArg(k_build, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
            cl.clSetKernelArg(k_build, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l1_buf)))
            cl.clSetKernelArg(k_build, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l2_buf)))
            cl.clSetKernelArg(k_build, 8, 4, byref(c_uint32(eff_threads)))
            cl.clSetKernelArg(k_build, 9, 4, byref(c_uint32(eff_half)))
            cl.clSetKernelArg(k_build, 11, 4, byref(c_uint32(M)))
            cl.clSetKernelArg(k_build, 12, 4, byref(c_uint32(l1_mask)))
            cl.clSetKernelArg(k_build, 13, 4, byref(c_uint32(q_words)))
            cl.clSetKernelArg(k_build, 14, 4, byref(c_uint32(q_mask)))
            if is_dual:
                cl.clSetKernelArg(k_build, 15, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l2b_buf)))
            for bd in range(baby_disps):
                if self._stop_ev.is_set():
                    return
                cl.clEnqueueNDRangeKernel(self.queue, k1, 1, None, byref(g_size), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(g_inv), byref(l_size), 0, None, None)
                cl.clSetKernelArg(k_build, 10, 4, byref(c_uint32(1 + bd * gpd_all)))
                cl.clEnqueueNDRangeKernel(self.queue, k_build, 1, None, byref(g_size), byref(l_size), 0, None, None)
                # v248 WDDM TDR Shield: flush every ~100ms dispatch so Windows DWM stays responsive!
                cl.clFinish(self.queue)
                time.sleep(0.005)
            self._bsgs_split_built_sig = built_sig
            print(f"[SiriuS {'Dual-Bank' if is_dual else 'Split'}-BSGS] GPU Baby Table built: M={M:,} (S={S:,}, {vram_mb_used} MB VRAM) in {(time.perf_counter()-t_b0)*1000:.0f} ms", flush=True)

        if self._stop_ev.is_set():
            return

        # ---- STEP 2: Giant-Step Jump Table -(s+1)*S*G & Stratified QMC-BSGS / Contiguous Dispatch Advance ----
        base_strat = str(cfg.get("baseStrategy") or cfg.get("stdBaseStrategy") or "START_0").upper()
        pos_ratios = {
            "START_0": 0.0,
            "CENTER": 0.50,
            "START_50": 0.50,
        }
        seed_hex_b = str(cfg.get("sessionSeedHex") or "").strip().lower()
        if cfg.get("seed64"):
            seed64 = int(cfg["seed64"]) & MASK64
        elif seed_hex_b:
            try:
                seed64 = int(seed_hex_b[-16:], 16) & MASK64
            except Exception:
                seed64 = int.from_bytes(os.urandom(8), "big")
        else:
            seed64 = int.from_bytes(os.urandom(8), "big")
        seed64 ^= (max(0, int(cfg.get("seedEpoch") or 0)) * OCL_PHI64) & MASK64

        qmc_eligible_strats = ("FEISTEL_PRP", "HEX_FREQ_FULL", "MSB9_EMP83", "DYNAMIC", "SEQ_BLOCK_PERM")
        use_qmc_bsgs = (
            not cfg.get("exactStart")
            and base_strat in qmc_eligible_strats
            and min_total_giants >= max(eff_steps * 16, groups * eff_steps * 4)
        )
        perm_mode_bsgs = "STEINHAUS_WEYL" if base_strat == "DYNAMIC" else "FEISTEL_PRP"
        if use_qmc_bsgs:
            qmc_g_stride = max(eff_steps, (min_total_giants + groups - 1) // max(1, groups))
            BLK_DISPS = 16
            qmc_g_blk = eff_steps * BLK_DISPS
            disp_adv_g = eff_steps
            thread_stride_g = qmc_g_stride
            with self._lock:
                self.alloc_summary = f"Mega-BSGS QMC M={M//1048576 if M>=1048576 else M//1024}{'M' if M>=1048576 else 'K'} ({vram_mb_used}MB{_db_tag} VRAM{_bs_extra})"
        else:
            qmc_g_stride = eff_steps
            BLK_DISPS = 64
            qmc_g_blk = lane_gpd * BLK_DISPS
            disp_adv_g = lane_gpd
            thread_stride_g = eff_steps

        sx, sy = scalar_mul(S)
        neg_sg = (sx, SECP_P - sy)
        slots = eff_half + 1
        g_jx = (c_uint32 * (slots * 8))()
        g_jy = (c_uint32 * (slots * 8))()
        cj = neg_sg
        for s in range(eff_half):
            x8, y8 = int_to_u32x8(cj[0]), int_to_u32x8(cj[1])
            for w in range(8):
                g_jx[s * 8 + w] = x8[w]
                g_jy[s * 8 + w] = y8[w]
            if s + 1 < eff_half:
                cj = pt_add(cj, neg_sg)
        dx_pt = scalar_mul((disp_adv_g * S) % SECP_N or 1)
        neg_disp = (dx_pt[0], SECP_P - dx_pt[1])
        x8, y8 = int_to_u32x8(neg_disp[0]), int_to_u32x8(neg_disp[1])
        for w in range(8):
            g_jx[eff_half * 8 + w] = x8[w]
            g_jy[eff_half * 8 + w] = y8[w]

        neg_stride_pt = scalar_mul((thread_stride_g * S) % SECP_N or 1)
        neg_stride = (neg_stride_pt[0], SECP_P - neg_stride_pt[1])

        def activate_giant_tables():
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, 0, slots * 32, g_jx, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, 0, slots * 32, g_jy, 0, None, None)
            self._p4_last_j_sig = None
            gpu_upload_stride_tbl(neg_stride)

        def upload_giant_anchors(lane_giants):
            lane_pts = []
            for L, (oi, tgt, _, _) in enumerate(bsgs_lanes):
                c0_sc = (tgt["min_k"] + M + (lane_giants[L] + eff_half) * S + CHAIN_OFF1 + CHAIN_OFF2) % SECP_N
                c0_pt = scalar_mul(c0_sc or 1)
                Qx, Qy = tgt["q_pt"]
                if c0_pt and Qx == c0_pt[0] and Qy == c0_pt[1]:
                    lane_pts.append(scalar_mul(1))
                else:
                    lane_pts.append(pt_add(tgt["q_pt"], (c0_pt[0], SECP_P - c0_pt[1])))
            gpu_build_lane_anchors(lane_pts, n_lanes, active_threads)

        def gpu_resolve_baby(target_x_int):
            """Exact GPU baby-step resolver (0B Python RAM, stops early on match!)."""
            tx8 = int_to_u32x8(target_x_int)
            self._sync_polaris_jump_table(eff_threads, half_steps=eff_half)
            gpu_upload_stride_tbl(self._p4_stride_pts[eff_half])
            gpu_build_lane_anchors([base_baby_pt], 1, eff_threads)
            set_s1_s2_args()
            out4 = (c_uint32 * 4)(0, 0, 0, 0)
            cl.clEnqueueWriteBuffer(self.queue, self.out_buf, 1, 0, 16, out4, 0, None, None)
            cl.clSetKernelArg(k_res, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(k_res, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
            cl.clSetKernelArg(k_res, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
            cl.clSetKernelArg(k_res, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jY_buf)))
            cl.clSetKernelArg(k_res, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
            cl.clSetKernelArg(k_res, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
            cl.clSetKernelArg(k_res, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self.out_buf)))
            cl.clSetKernelArg(k_res, 7, 4, byref(c_uint32(eff_threads)))
            cl.clSetKernelArg(k_res, 8, 4, byref(c_uint32(eff_half)))
            cl.clSetKernelArg(k_res, 10, 4, byref(c_uint32(M)))
            cl.clSetKernelArg(k_res, 11, 4, byref(c_uint32(tx8[0])))
            cl.clSetKernelArg(k_res, 12, 4, byref(c_uint32(tx8[1])))
            cl.clSetKernelArg(k_res, 13, 4, byref(c_uint32(tx8[2])))
            cl.clSetKernelArg(k_res, 14, 4, byref(c_uint32(tx8[3])))
            for rd in range(baby_disps):
                if self._stop_ev.is_set():
                    return 0
                cl.clEnqueueNDRangeKernel(self.queue, k1, 1, None, byref(g_size), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(g_inv), byref(l_size), 0, None, None)
                cl.clSetKernelArg(k_res, 9, 4, byref(c_uint32(1 + rd * gpd_all)))
                cl.clEnqueueNDRangeKernel(self.queue, k_res, 1, None, byref(g_size), byref(l_size), 0, None, None)
                cl.clEnqueueReadBuffer(self.queue, self.out_buf, 1, 0, 16, out4, 0, None, None)
                if out4[0] == 1:
                    return int(out4[1])
            return 0

        if cfg.get("hybridBsgsKang"):
            with self._lock:
                self.lv_stage = "HYB_BSGS" if float(cfg.get("maxScanSeconds") or 0.0) > 0.0 else "HYB_BSGS_FULL"

        # ---- STEP 2.2 (v240): 4D HYPERCUBE TENSOR-CRT GIANT-STEP ENGINE (baseStrategy == "TENSOR_4D") ----
        if base_strat == "TENSOR_4D" and not cfg.get("lvMode") and not cfg.get("exactStart"):
            t4d_states = []
            all_t4d_ok = True
            for oi, tgt in enumerate(orig_targets):
                plan_g = _select_4d_tensor_geometry(0, max(0, tgt["total_giants"] - 1), eff_threads, eff_half)
                if plan_g is None:
                    all_t4d_ok = False
                    break
                t_seed = (seed64 ^ (oi * 0xBF58476D1CE4E5B9)) & MASK64
                is_sol = self._is_solved_target(tgt["id"], tgt)
                pers = bool(cfg.get("persistCkpt", True)) and not is_sol
                ck_k = f"BSGS_4D|{tgt['id']}|{tgt['min_k']:x}|{tgt['max_k']:x}|{M}|{plan_g.tile_dims}|{plan_g.num_threads}"
                st_step_done = 0
                st_tail_cur = plan_g.covered_keys
                if pers:
                    sv = self._load_mode_ckpt(ck_k)
                    if isinstance(sv, dict):
                        sd = int(sv.get("stepDone") or 0)
                        if 0 <= sd <= plan_g.macro_cells:
                            st_step_done = sd
                        if isinstance(sv.get("seed64"), int):
                            t_seed = int(sv["seed64"]) & MASK64
                        tc = sv.get("tailCur")
                        if isinstance(tc, int) and plan_g.covered_keys <= tc <= tgt["total_giants"]:
                            st_tail_cur = tc
                        if st_step_done > 0:
                            print(f"[SiriuS Mega-BSGS 4D-CRT] Resuming #{tgt['id']} step={st_step_done}/{plan_g.macro_cells}", flush=True)
                t4d_states.append({
                    "tgt": tgt,
                    "plan": plan_g,
                    "seed64": t_seed,
                    "ck_key": ck_k,
                    "persist": pers,
                    "step_done": st_step_done,
                    "disp_in_slab": 0,
                    "tail_cur": st_tail_cur,
                    "done_full": False,
                    "last_save": time.perf_counter(),
                    "j_cache": None,
                    "anc_cache": None,
                })

            if all_t4d_ok and t4d_states:
                zero_cnt_4d = (c_uint32 * 1)(0)
                hits_buf_4d = (c_uint32 * (1 + MAX_BSGS_HITS * 3))()
                m_str_4d = f"{M // 1048576}M" if M >= 1048576 else f"{M // 1024}K"
                slice_sec_4d = max(0.5, float(cfg.get("multiPuzzleSwitchMs") or 1000) / 1000.0) if len(t4d_states) > 1 else 1e9

                def _emit_bsgs_4d_win(tgt_w, key_int, g_spd_w, eff_spd_w, st_w):
                    if st_w["persist"]:
                        self._del_mode_ckpt(st_w["ck_key"])
                    with self._lock:
                        self.win_event = {
                            "keyHex": f"{key_int:064x}",
                            "target": {"id": tgt_w["id"], "addr": tgt_w["addr"], "reward": tgt_w["reward"]},
                            "algo": "MEGA_BSGS_4D_TENSOR",
                            "speed": g_spd_w,
                            "effSpeed": eff_spd_w,
                        }
                        self.running = False
                        self.speed = 0
                        self.eff_speed = 0

                def _set_scan_args_4d(plan_g):
                    nt_4d = plan_g.num_threads
                    h_4d = plan_g.H
                    ch_4d = 8 if (nt_4d >= 4096 and nt_4d % 512 == 0) else (16 if nt_4d % 1024 == 0 else 1)
                    cl.clSetKernelArg(k1, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                    cl.clSetKernelArg(k1, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
                    cl.clSetKernelArg(k1, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
                    cl.clSetKernelArg(k1, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                    cl.clSetKernelArg(k1, 4, 4, byref(c_uint32(nt_4d)))
                    cl.clSetKernelArg(k1, 5, 4, byref(c_uint32(h_4d)))
                    cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                    cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
                    cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                    cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(nt_4d)))
                    cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(ch_4d)))
                    cl.clSetKernelArg(k_scan, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                    cl.clSetKernelArg(k_scan, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
                    cl.clSetKernelArg(k_scan, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
                    cl.clSetKernelArg(k_scan, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jY_buf)))
                    cl.clSetKernelArg(k_scan, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
                    cl.clSetKernelArg(k_scan, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                    cl.clSetKernelArg(k_scan, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l1_buf)))
                    cl.clSetKernelArg(k_scan, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l2_buf)))
                    cl.clSetKernelArg(k_scan, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
                    cl.clSetKernelArg(k_scan, 9, 4, byref(c_uint32(nt_4d)))
                    cl.clSetKernelArg(k_scan, 10, 4, byref(c_uint32(h_4d)))
                    cl.clSetKernelArg(k_scan, 12, 4, byref(c_uint32(l1_mask)))
                    cl.clSetKernelArg(k_scan, 13, 4, byref(c_uint32(q_words)))
                    cl.clSetKernelArg(k_scan, 14, 4, byref(c_uint32(q_mask)))
                    if is_dual:
                        cl.clSetKernelArg(k_scan, 15, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l2b_buf)))
                    return c_size_t(nt_4d), c_size_t(nt_4d // ch_4d), ch_4d

                def _upload_bsgs_4d_jumps(plan_g, st_g):
                    if st_g["j_cache"] is not None:
                        jx_4, jy_4, sl_4 = st_g["j_cache"]
                    else:
                        sl_4 = plan_g.H + 1
                        sc_list = [((d * S) % SECP_N) or 1 for d in plan_g.jump_deltas]
                        sc_list.append(((plan_g.disp_adv_delta * S) % SECP_N) or 1)
                        pos_pts = batch_scalar_mul(sc_list)
                        jx_4 = (c_uint32 * (sl_4 * 8))()
                        jy_4 = (c_uint32 * (sl_4 * 8))()
                        for s_i, pt_s in enumerate(pos_pts):
                            x8, y8 = int_to_u32x8(pt_s[0]), int_to_u32x8((SECP_P - pt_s[1]) % SECP_P)
                            bo = s_i * 8
                            for w in range(8):
                                jx_4[bo + w] = x8[w]
                                jy_4[bo + w] = y8[w]
                        st_g["j_cache"] = (jx_4, jy_4, sl_4)
                    cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, 0, sl_4 * 32, jx_4, 0, None, None)
                    cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, 0, sl_4 * 32, jy_4, 0, None, None)
                    self._p4_last_j_sig = None

                def _upload_bsgs_4d_anchors(target_g, plan_g, st_g, force_rebuild=False):
                    if not force_rebuild and st_g["anc_cache"] is not None:
                        cg, px_a, py_a = st_g["anc_cache"]
                        cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, plan_g.num_threads * 32, px_a, 0, None, None)
                        cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, plan_g.num_threads * 32, py_a, 0, None, None)
                        self._gpu_anchor = None
                        return ("OK", cg)
                    tgt_a = st_g["tgt"]
                    Qx_a, Qy_a = tgt_a["q_pt"]
                    c0_sc = tgt_a["min_k"] + M + target_g * S
                    c0_pt = scalar_mul((c0_sc % SECP_N) or 1)
                    if c0_pt and c0_pt[0] == Qx_a and c0_pt[1] == Qy_a and tgt_a["min_k"] <= c0_sc <= tgt_a["max_k"]:
                        return ("WIN", c0_sc)
                    base_pt = pt_add(tgt_a["q_pt"], (c0_pt[0], SECP_P - c0_pt[1]))
                    pts = build_4d_tensor_points(base_pt, plan_g, scalar_mult=-S)
                    nt_a = plan_g.num_threads
                    px_a = (c_uint32 * (nt_a * 8))()
                    py_a = (c_uint32 * (nt_a * 8))()
                    for tid_i, pt_v in enumerate(pts):
                        if pt_v is None:
                            g_ex = target_g + plan_g.thread_offset(tid_i)
                            ex_sc = tgt_a["min_k"] + M + g_ex * S
                            if tgt_a["min_k"] <= ex_sc <= tgt_a["max_k"]:
                                chk_ex = scalar_mul((ex_sc % SECP_N) or 1)
                                if chk_ex and chk_ex[0] == Qx_a and chk_ex[1] == Qy_a:
                                    return ("WIN", ex_sc)
                            continue
                        x8, y8 = int_to_u32x8(pt_v[0]), int_to_u32x8(pt_v[1])
                        for w in range(8):
                            px_a[w * nt_a + tid_i] = x8[w]
                            py_a[w * nt_a + tid_i] = y8[w]
                    if len(t4d_states) <= 8:
                        st_g["anc_cache"] = (target_g, px_a, py_a)
                    cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, nt_a * 32, px_a, 0, None, None)
                    cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, nt_a * 32, py_a, 0, None, None)
                    self._gpu_anchor = None
                    return ("OK", target_g)

                def _shift_bsgs_4d_anchors(cur_g, new_g, plan_g, st_g):
                    dg = new_g - cur_g
                    if dg == 0:
                        return ("OK", new_g)
                    if plan_g.num_threads <= 1024 or not (self.p4_shift_dx_kernel and self.p4_shift_add_kernel and self.shift_buf):
                        return _upload_bsgs_4d_anchors(new_g, plan_g, st_g, force_rebuild=True)
                    delta_sc = (-dg * S) % SECP_N
                    if delta_sc == 0:
                        return ("OK", new_g)
                    d_pt = scalar_mul(delta_sc)
                    dx8, dy8 = int_to_u32x8(d_pt[0]), int_to_u32x8(d_pt[1])
                    d_arr = (c_uint32 * 16)(*(list(dx8) + list(dy8)))
                    cl.clEnqueueWriteBuffer(self.queue, self.shift_buf, 1, 0, 64, d_arr, 0, None, None)
                    nt_s = plan_g.num_threads
                    ch_s = 8 if (nt_s >= 4096 and nt_s % 512 == 0) else (16 if nt_s % 1024 == 0 else 1)
                    g_p = c_size_t(nt_s)
                    gi_p = c_size_t(nt_s // ch_s)
                    kd, ka = self.p4_shift_dx_kernel, self.p4_shift_add_kernel
                    cl.clSetKernelArg(kd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                    cl.clSetKernelArg(kd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                    cl.clSetKernelArg(kd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                    cl.clSetKernelArg(kd, 3, 4, byref(c_uint32(nt_s)))
                    cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                    cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
                    cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                    cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(nt_s)))
                    cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(ch_s)))
                    cl.clSetKernelArg(ka, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                    cl.clSetKernelArg(ka, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
                    cl.clSetKernelArg(ka, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                    cl.clSetKernelArg(ka, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                    cl.clSetKernelArg(ka, 4, 4, byref(c_uint32(nt_s)))
                    cl.clEnqueueNDRangeKernel(self.queue, kd, 1, None, byref(g_p), byref(l_size), 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(gi_p), byref(l_size), 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, ka, 1, None, byref(g_p), byref(l_size), 0, None, None)
                    return ("OK", new_g)

                def _sweep_bsgs_4d_tail(st_g):
                    """100.000% deterministic tail giant-step sweep for [covered_keys, total_giants)."""
                    tgt_t = st_g["tgt"]
                    Qx_t, Qy_t = tgt_t["q_pt"]
                    tail_hi = tgt_t["total_giants"]
                    tail_cur = st_g["tail_cur"]
                    if tail_cur >= tail_hi:
                        return False
                    # Prepare 1-lane 1D giant table with disp_adv = gpd_all
                    tl_jx = (c_uint32 * (slots * 8))()
                    tl_jy = (c_uint32 * (slots * 8))()
                    ctypes.memmove(tl_jx, g_jx, eff_half * 32)
                    ctypes.memmove(tl_jy, g_jy, eff_half * 32)
                    adv_pt = scalar_mul((gpd_all * S) % SECP_N or 1)
                    ax8, ay8 = int_to_u32x8(adv_pt[0]), int_to_u32x8((SECP_P - adv_pt[1]) % SECP_P)
                    for w in range(8):
                        tl_jx[eff_half * 8 + w] = ax8[w]
                        tl_jy[eff_half * 8 + w] = ay8[w]
                    s1_pt = scalar_mul((eff_steps * S) % SECP_N or 1)
                    neg_s1 = (s1_pt[0], SECP_P - s1_pt[1])

                    def _arm_tail(g_pos):
                        cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, 0, slots * 32, tl_jx, 0, None, None)
                        cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, 0, slots * 32, tl_jy, 0, None, None)
                        self._p4_last_j_sig = None
                        gpu_upload_stride_tbl(neg_s1)
                        c0_t = (tgt_t["min_k"] + M + (g_pos + eff_half) * S + CHAIN_OFF1 + CHAIN_OFF2) % SECP_N
                        c0p_t = scalar_mul(c0_t or 1)
                        b_t = scalar_mul(1) if (c0p_t and c0p_t[0] == Qx_t and c0p_t[1] == Qy_t) else pt_add(tgt_t["q_pt"], (c0p_t[0], SECP_P - c0p_t[1]))
                        gpu_build_lane_anchors([b_t], 1, eff_threads)
                        set_s1_s2_args()
                        cl.clSetKernelArg(k_scan, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                        cl.clSetKernelArg(k_scan, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
                        cl.clSetKernelArg(k_scan, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
                        cl.clSetKernelArg(k_scan, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jY_buf)))
                        cl.clSetKernelArg(k_scan, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
                        cl.clSetKernelArg(k_scan, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                        cl.clSetKernelArg(k_scan, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l1_buf)))
                        cl.clSetKernelArg(k_scan, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l2_buf)))
                        cl.clSetKernelArg(k_scan, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
                        cl.clSetKernelArg(k_scan, 9, 4, byref(c_uint32(eff_threads)))
                        cl.clSetKernelArg(k_scan, 10, 4, byref(c_uint32(eff_half)))
                        cl.clSetKernelArg(k_scan, 12, 4, byref(c_uint32(l1_mask)))
                        cl.clSetKernelArg(k_scan, 13, 4, byref(c_uint32(q_words)))
                        cl.clSetKernelArg(k_scan, 14, 4, byref(c_uint32(q_mask)))
                        if is_dual:
                            cl.clSetKernelArg(k_scan, 15, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l2b_buf)))

                    _arm_tail(tail_cur)
                    while tail_cur < tail_hi and not self._stop_ev.is_set():
                        t0_tl = time.perf_counter()
                        cl.clEnqueueWriteBuffer(self.queue, self.bsgs_hit_buf, 0, 0, 4, zero_cnt_4d, 0, None, None)
                        cl.clEnqueueNDRangeKernel(self.queue, k1, 1, None, byref(g_size), byref(l_size), 0, None, None)
                        cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(g_inv), byref(l_size), 0, None, None)
                        cl.clSetKernelArg(k_scan, 11, 4, byref(c_uint32(0)))
                        cl.clEnqueueNDRangeKernel(self.queue, k_scan, 1, None, byref(g_size), byref(l_size), 0, None, None)
                        cl.clEnqueueReadBuffer(self.queue, self.bsgs_hit_buf, 1, 0, (1 + MAX_BSGS_HITS * 3) * 4, hits_buf_4d, 0, None, None)
                        dt_tl = max(1e-4, time.perf_counter() - t0_tl)
                        g_spd_tl = int(gpd_all / dt_tl)
                        eff_spd_tl = int((gpd_all * S) / dt_tl)
                        h_cnt_tl = min(MAX_BSGS_HITS, int(hits_buf_4d[0]))
                        need_rearm = False
                        for hi in range(h_cnt_tl):
                            ob = 1 + hi * 3
                            tid_h = int(hits_buf_4d[ob])
                            step_h = int(hits_buf_4d[ob + 1])
                            g_idx = tail_cur + tid_h * eff_steps + step_h
                            if g_idx < 0 or g_idx >= tail_hi:
                                continue
                            c_sc = tgt_t["min_k"] + M + g_idx * S
                            cpt_t = scalar_mul((c_sc % SECP_N) or 1)
                            if cpt_t and cpt_t[0] == Qx_t and cpt_t[1] == Qy_t and tgt_t["min_k"] <= c_sc <= tgt_t["max_k"]:
                                _emit_bsgs_4d_win(tgt_t, c_sc, g_spd_tl, eff_spd_tl, st_g)
                                return True
                            cand_pt = pt_add(tgt_t["q_pt"], (cpt_t[0], SECP_P - cpt_t[1]))
                            if cand_pt is None:
                                continue
                            need_rearm = True
                            b_hit = gpu_resolve_baby(cand_pt[0])
                            if b_hit > 0:
                                for cand_k in (c_sc + b_hit, c_sc - b_hit):
                                    if tgt_t["min_k"] <= cand_k <= tgt_t["max_k"]:
                                        chk = scalar_mul(cand_k)
                                        if chk and chk[0] == Qx_t and chk[1] == Qy_t:
                                            _emit_bsgs_4d_win(tgt_t, cand_k, g_spd_tl, eff_spd_tl, st_g)
                                            return True
                        tail_cur += gpd_all
                        st_g["tail_cur"] = min(tail_hi, tail_cur)
                        with self._lock:
                            self.speed = g_spd_tl
                            self.eff_speed = eff_spd_tl
                            self.total_scanned += gpd_all * S
                            self.pending_delta += gpd_all * S
                            self.last_key_hex = f"{min(tgt_t['max_k'], tgt_t['min_k'] + M + st_g['tail_cur'] * S):x}"
                        if need_rearm and tail_cur < tail_hi:
                            _arm_tail(tail_cur)
                    return False

                def _save_bsgs_4d_ckpt(st_g, force=False):
                    if not st_g["persist"]:
                        return
                    now_c = time.perf_counter()
                    if not force and (now_c - st_g["last_save"]) < 10.0:
                        return
                    st_g["last_save"] = now_c
                    self._save_mode_ckpt(st_g["ck_key"], {
                        "stepDone": st_g["step_done"],
                        "seed64": st_g["seed64"],
                        "tailCur": st_g["tail_cur"],
                        "targetId": str(st_g["tgt"]["id"]),
                        "tableM": M,
                        "totalScanned": self.total_scanned,
                    })

                t4_idx = 0
                batch_disps_4d = 8 if len(t4d_states) == 1 else 1
                active_st_4d = None
                try:
                    while not self._stop_ev.is_set():
                        with self._lock:
                            if not self.running or my_sess != self._session_id:
                                return
                        if all(s["done_full"] for s in t4d_states):
                            for s in t4d_states:
                                if s["persist"]:
                                    self._del_mode_ckpt(s["ck_key"])
                            with self._lock:
                                self.range_wraps += 1
                                self.range_done = True
                                self.range_done_reason = "EXACT_100"
                                self.range_progress = 1.0
                                self.running = False
                                self.speed = 0
                                self.eff_speed = 0
                            return

                        st_g = t4d_states[t4_idx % len(t4d_states)]
                        if st_g["done_full"]:
                            t4_idx += 1
                            continue
                        active_st_4d = st_g
                        tgt = st_g["tgt"]
                        plan_g = st_g["plan"]
                        t_seed = st_g["seed64"]
                        Qx, Qy = tgt["q_pt"]

                        with self._lock:
                            self.active_target_id = tgt["id"]
                            self.alloc_summary = (
                                f"Mega-BSGS 4D-CRT {plan_g.blk_dims[0]}×{plan_g.blk_dims[1]}×{plan_g.blk_dims[2]}×{plan_g.blk_dims[3]} "
                                f"· M={m_str_4d} ({vram_mb_used}MB{_db_tag} · H={plan_g.H})"
                            )

                        if st_g["step_done"] >= plan_g.macro_cells:
                            if _sweep_bsgs_4d_tail(st_g):
                                return
                            st_g["done_full"] = True
                            t4_idx += 1
                            continue

                        _upload_bsgs_4d_jumps(plan_g, st_g)
                        slab_g0 = plan_g.macro_anchor(st_g["step_done"], t_seed)
                        want_g = slab_g0 + st_g["disp_in_slab"] * plan_g.disp_adv_delta
                        st_anc, val_anc = _upload_bsgs_4d_anchors(want_g, plan_g, st_g)
                        if st_anc == "WIN":
                            _emit_bsgs_4d_win(tgt, val_anc, 0, 0, st_g)
                            return
                        cur_gpu_g = val_anc
                        if cur_gpu_g != want_g:
                            st_sh, val_sh = _shift_bsgs_4d_anchors(cur_gpu_g, want_g, plan_g, st_g)
                            if st_sh == "WIN":
                                _emit_bsgs_4d_win(tgt, val_sh, 0, 0, st_g)
                                return
                            cur_gpu_g = val_sh
                        g_sz_4d, g_inv_4d, _ = _set_scan_args_4d(plan_g)
                        slice_t0 = time.perf_counter()

                        while not self._stop_ev.is_set():
                            with self._lock:
                                if not self.running or my_sess != self._session_id:
                                    return
                            if st_g["step_done"] >= plan_g.macro_cells:
                                if _sweep_bsgs_4d_tail(st_g):
                                    return
                                st_g["done_full"] = True
                                t4_idx += 1
                                break

                            slab_g0 = plan_g.macro_anchor(st_g["step_done"], t_seed)
                            want_g = slab_g0 + st_g["disp_in_slab"] * plan_g.disp_adv_delta
                            if cur_gpu_g != want_g:
                                st_sh, val_sh = _shift_bsgs_4d_anchors(cur_gpu_g, want_g, plan_g, st_g)
                                if st_sh == "WIN":
                                    _emit_bsgs_4d_win(tgt, val_sh, 0, 0, st_g)
                                    return
                                cur_gpu_g = val_sh
                                g_sz_4d, g_inv_4d, _ = _set_scan_args_4d(plan_g)

                            rem_disps = max(1, plan_g.slab_disps - st_g["disp_in_slab"])
                            b_disp = 1 if len(t4d_states) > 1 else max(1, min(batch_disps_4d, rem_disps))
                            b_base_g = cur_gpu_g
                            t0_4 = time.perf_counter()
                            cl.clEnqueueWriteBuffer(self.queue, self.bsgs_hit_buf, 0, 0, 4, zero_cnt_4d, 0, None, None)
                            for d in range(b_disp):
                                cl.clEnqueueNDRangeKernel(self.queue, k1, 1, None, byref(g_sz_4d), byref(l_size), 0, None, None)
                                cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(g_inv_4d), byref(l_size), 0, None, None)
                                cl.clSetKernelArg(k_scan, 11, 4, byref(c_uint32(d)))
                                cl.clEnqueueNDRangeKernel(self.queue, k_scan, 1, None, byref(g_sz_4d), byref(l_size), 0, None, None)
                            cl.clEnqueueReadBuffer(self.queue, self.bsgs_hit_buf, 1, 0, (1 + MAX_BSGS_HITS * 3) * 4, hits_buf_4d, 0, None, None)
                            dt_4 = max(1e-4, time.perf_counter() - t0_4)

                            batch_giants_4 = b_disp * plan_g.kpd
                            g_spd_4 = int(batch_giants_4 / dt_4)
                            eff_keys_4 = batch_giants_4 * S
                            eff_spd_4 = int(eff_keys_4 / dt_4)

                            if len(t4d_states) == 1 and b_disp == batch_disps_4d:
                                if dt_4 < 0.180 and batch_disps_4d < 16:
                                    batch_disps_4d = min(16, batch_disps_4d + 2)
                                elif dt_4 > 0.380 and batch_disps_4d > 1:
                                    batch_disps_4d = max(1, batch_disps_4d >> 1)

                            h_cnt_4 = min(MAX_BSGS_HITS, int(hits_buf_4d[0]))
                            need_restore_4 = False
                            for hi in range(h_cnt_4):
                                ob = 1 + hi * 3
                                tid_h = int(hits_buf_4d[ob])
                                if tid_h >= plan_g.num_threads:
                                    continue
                                step_h = int(hits_buf_4d[ob + 1])
                                disp_h = int(hits_buf_4d[ob + 2])
                                g_idx = plan_g.decode_key(b_base_g, disp_h, tid_h, step_h)
                                if g_idx < 0 or g_idx >= tgt["total_giants"]:
                                    continue
                                center_sc = tgt["min_k"] + M + g_idx * S
                                cpt = scalar_mul((center_sc % SECP_N) or 1)
                                if cpt and cpt[0] == Qx and cpt[1] == Qy and tgt["min_k"] <= center_sc <= tgt["max_k"]:
                                    _emit_bsgs_4d_win(tgt, center_sc, g_spd_4, eff_spd_4, st_g)
                                    return
                                cand_pt = pt_add(tgt["q_pt"], (cpt[0], SECP_P - cpt[1]))
                                if cand_pt is None:
                                    continue
                                need_restore_4 = True
                                b_hit = gpu_resolve_baby(cand_pt[0])
                                if b_hit > 0:
                                    for cand_k in (center_sc + b_hit, center_sc - b_hit):
                                        if tgt["min_k"] <= cand_k <= tgt["max_k"]:
                                            chk = scalar_mul(cand_k)
                                            if chk and chk[0] == Qx and chk[1] == Qy:
                                                _emit_bsgs_4d_win(tgt, cand_k, g_spd_4, eff_spd_4, st_g)
                                                return

                            cur_gpu_g += b_disp * plan_g.disp_adv_delta
                            st_g["disp_in_slab"] += b_disp
                            if st_g["disp_in_slab"] >= plan_g.slab_disps:
                                st_g["disp_in_slab"] = 0
                                st_g["step_done"] += 1
                                _save_bsgs_4d_ckpt(st_g, force=False)

                            sample_tid = (st_g["step_done"] * 9973 + st_g["disp_in_slab"] * 104729) % plan_g.num_threads
                            sample_step = (st_g["step_done"] * 37 + st_g["disp_in_slab"] * 71) % plan_g.steps_per_thread
                            sample_g = min(tgt["total_giants"] - 1, max(0, plan_g.decode_key(b_base_g, 0, sample_tid, sample_step)))
                            disp_k_4 = min(tgt["max_k"], tgt["min_k"] + M + sample_g * S)
                            with self._lock:
                                self.speed = g_spd_4
                                self.eff_speed = eff_spd_4
                                self.total_scanned += eff_keys_4
                                self.pending_delta += eff_keys_4
                                self.last_key_hex = f"{disp_k_4:x}"
                                self.range_progress = min(0.999, (st_g["step_done"] + st_g["disp_in_slab"] / float(max(1, plan_g.slab_disps))) / float(max(1, plan_g.macro_cells)))

                            if need_restore_4:
                                _upload_bsgs_4d_jumps(plan_g, st_g)
                                st_ra, val_ra = _upload_bsgs_4d_anchors(cur_gpu_g, plan_g, st_g)
                                if st_ra == "WIN":
                                    _emit_bsgs_4d_win(tgt, val_ra, g_spd_4, eff_spd_4, st_g)
                                    return
                                if val_ra != cur_gpu_g:
                                    st_sh, val_sh = _shift_bsgs_4d_anchors(val_ra, cur_gpu_g, plan_g, st_g)
                                    if st_sh == "WIN":
                                        _emit_bsgs_4d_win(tgt, val_sh, g_spd_4, eff_spd_4, st_g)
                                        return
                                    cur_gpu_g = val_sh
                                g_sz_4d, g_inv_4d, _ = _set_scan_args_4d(plan_g)

                            if len(t4d_states) > 1 and (time.perf_counter() - slice_t0) >= slice_sec_4d:
                                t4_idx += 1
                                break
                finally:
                    self._p4_last_j_sig = None
                    self._gpu_anchor = None
                    if active_st_4d is not None:
                        _save_bsgs_4d_ckpt(active_st_4d, force=True)
                return

        # ---- STEP 2.3 (v242/v253/v254): 19D LEE, 7D FANO & 26D TWIN-CODE CROSS-POLYTOPE GIANT-STEP ENGINE ----
        if base_strat in ("LEE_19D", "FANO_7D", "TWIN_26D") and not cfg.get("lvMode") and not cfg.get("exactStart"):
            is_bsgs_f7 = (base_strat == "FANO_7D")
            is_bsgs_t26 = (base_strat == "TWIN_26D")
            _sel_star_fn = _select_26d_twin_geometry if is_bsgs_t26 else (_select_7d_fano_star_geometry if is_bsgs_f7 else _select_19d_lee_geometry)
            _perm_star_fn = ocl_twin26_block_permute if is_bsgs_t26 else (ocl_fano7_block_permute if is_bsgs_f7 else ocl_lee19_block_permute)
            _seed_salt_star = 0x5457494E32364437 if is_bsgs_t26 else (0x46414E4F37443135 if is_bsgs_f7 else 0x4C45453139443339)
            _ck_pfx_star = "BSGS_26T" if is_bsgs_t26 else ("BSGS_7F" if is_bsgs_f7 else "BSGS_19L")
            _algo_tag_star = "MEGA_BSGS_26D_TWIN" if is_bsgs_t26 else ("MEGA_BSGS_7D_FANO" if is_bsgs_f7 else "MEGA_BSGS_19D_LEE")
            _lbl_star = "26B-İkizkod" if is_bsgs_t26 else ("7B-Fano" if is_bsgs_f7 else "19B-Lee")
            l19_states = []
            all_l19_ok = True
            for oi, tgt in enumerate(orig_targets):
                plan_l = _sel_star_fn(0, max(0, tgt["total_giants"] - 1), eff_threads, eff_half, allow_neg_centers=True)
                if plan_l is None:
                    all_l19_ok = False
                    break
                t_seed = (seed64 ^ (oi * _seed_salt_star)) & MASK64
                is_sol = self._is_solved_target(tgt["id"], tgt)
                pers = bool(cfg.get("persistCkpt", True)) and not is_sol
                ck_k = f"{_ck_pfx_star}|{tgt['id']}|{tgt['min_k']:x}|{tgt['max_k']:x}|{M}|{plan_l.stack_radius}|{plan_l.num_threads}"
                st_step_done = 0
                if pers:
                    sv = self._load_mode_ckpt(ck_k)
                    if isinstance(sv, dict):
                        sd = int(sv.get("stepDone") or 0)
                        if 0 <= sd <= plan_l.num_blks:
                            st_step_done = sd
                        if isinstance(sv.get("seed64"), int):
                            t_seed = int(sv["seed64"]) & MASK64
                l19_states.append({
                    "tgt": tgt, "plan": plan_l, "seed64": t_seed, "ck_key": ck_k, "persist": pers,
                    "step_done": st_step_done, "disp_in_slab": 0, "done_full": False,
                    "last_save": time.perf_counter(), "j_cache": None, "anc_cache": None,
                })

            if all_l19_ok and l19_states:
                zero_cnt_19 = (c_uint32 * 1)(0)
                hits_buf_19 = (c_uint32 * (1 + MAX_BSGS_HITS * 3))()
                m_str_19 = f"{M // 1048576}M" if M >= 1048576 else f"{M // 1024}K"
                slice_sec_19 = max(0.5, float(cfg.get("multiPuzzleSwitchMs") or 1000) / 1000.0) if len(l19_states) > 1 else 1e9

                def _emit_bsgs_19_win(tgt_w, key_int, g_spd_w, eff_spd_w, st_w):
                    if st_w["persist"]:
                        self._del_mode_ckpt(st_w["ck_key"])
                    with self._lock:
                        self.win_event = {
                            "keyHex": f"{key_int:064x}",
                            "target": {"id": tgt_w["id"], "addr": tgt_w["addr"], "reward": tgt_w["reward"]},
                            "algo": _algo_tag_star,
                            "speed": g_spd_w,
                            "effSpeed": eff_spd_w,
                        }
                        self.running = False
                        self.speed = 0
                        self.eff_speed = 0

                def _set_scan_args_19(plan_l):
                    nt_l = plan_l.num_threads
                    h_l = plan_l.H
                    ch_l = 8 if (nt_l >= 4096 and nt_l % 512 == 0) else (16 if nt_l % 1024 == 0 else 1)
                    cl.clSetKernelArg(k1, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                    cl.clSetKernelArg(k1, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
                    cl.clSetKernelArg(k1, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
                    cl.clSetKernelArg(k1, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                    cl.clSetKernelArg(k1, 4, 4, byref(c_uint32(nt_l)))
                    cl.clSetKernelArg(k1, 5, 4, byref(c_uint32(h_l)))
                    cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                    cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
                    cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                    cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(nt_l)))
                    cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(ch_l)))
                    cl.clSetKernelArg(k_scan, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                    cl.clSetKernelArg(k_scan, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
                    cl.clSetKernelArg(k_scan, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
                    cl.clSetKernelArg(k_scan, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jY_buf)))
                    cl.clSetKernelArg(k_scan, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
                    cl.clSetKernelArg(k_scan, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                    cl.clSetKernelArg(k_scan, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l1_buf)))
                    cl.clSetKernelArg(k_scan, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l2_buf)))
                    cl.clSetKernelArg(k_scan, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
                    cl.clSetKernelArg(k_scan, 9, 4, byref(c_uint32(nt_l)))
                    cl.clSetKernelArg(k_scan, 10, 4, byref(c_uint32(h_l)))
                    cl.clSetKernelArg(k_scan, 12, 4, byref(c_uint32(l1_mask)))
                    cl.clSetKernelArg(k_scan, 13, 4, byref(c_uint32(q_words)))
                    cl.clSetKernelArg(k_scan, 14, 4, byref(c_uint32(q_mask)))
                    if is_dual:
                        cl.clSetKernelArg(k_scan, 15, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l2b_buf)))
                    return c_size_t(nt_l), c_size_t(nt_l // ch_l), ch_l

                def _upload_bsgs_19_jumps(plan_l, st_l):
                    if st_l["j_cache"] is not None:
                        jx_l, jy_l, sl_l = st_l["j_cache"]
                    else:
                        sl_l = plan_l.H + 1
                        sc_list = [((d * S) % SECP_N) or 1 for d in plan_l.jump_deltas]
                        sc_list.append(((plan_l.disp_adv_delta * S) % SECP_N) or 1)
                        pos_pts = batch_scalar_mul(sc_list)
                        jx_l = (c_uint32 * (sl_l * 8))()
                        jy_l = (c_uint32 * (sl_l * 8))()
                        for s_i, pt_s in enumerate(pos_pts):
                            x8, y8 = int_to_u32x8(pt_s[0]), int_to_u32x8((SECP_P - pt_s[1]) % SECP_P)
                            bo = s_i * 8
                            for w in range(8):
                                jx_l[bo + w] = x8[w]
                                jy_l[bo + w] = y8[w]
                        st_l["j_cache"] = (jx_l, jy_l, sl_l)
                    cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, 0, sl_l * 32, jx_l, 0, None, None)
                    cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, 0, sl_l * 32, jy_l, 0, None, None)
                    self._p4_last_j_sig = None

                def _upload_bsgs_19_anchors(target_g, plan_l, st_l, force_rebuild=False):
                    if not force_rebuild and st_l["anc_cache"] is not None:
                        cg, px_a, py_a = st_l["anc_cache"]
                        cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, plan_l.num_threads * 32, px_a, 0, None, None)
                        cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, plan_l.num_threads * 32, py_a, 0, None, None)
                        self._gpu_anchor = None
                        return ("OK", cg)
                    tgt_a = st_l["tgt"]
                    Qx_a, Qy_a = tgt_a["q_pt"]
                    c0_sc = tgt_a["min_k"] + M + target_g * S
                    c0_pt = scalar_mul((c0_sc % SECP_N) or 1)
                    if c0_pt and c0_pt[0] == Qx_a and c0_pt[1] == Qy_a and tgt_a["min_k"] <= c0_sc <= tgt_a["max_k"]:
                        return ("WIN", c0_sc)
                    base_pt = pt_add(tgt_a["q_pt"], (c0_pt[0], SECP_P - c0_pt[1]))
                    sp_pos = scalar_mul(((plan_l.thread_stride * S) % SECP_N) or 1)
                    neg_sp = (sp_pos[0], SECP_P - sp_pos[1])
                    nt_a = plan_l.num_threads
                    pts = batch_advance_points(base_pt, neg_sp, nt_a)
                    px_a = (c_uint32 * (nt_a * 8))()
                    py_a = (c_uint32 * (nt_a * 8))()
                    for tid_i, pt_v in enumerate(pts):
                        if pt_v is None:
                            g_ex = target_g + tid_i * plan_l.thread_stride
                            ex_sc = tgt_a["min_k"] + M + g_ex * S
                            if tgt_a["min_k"] <= ex_sc <= tgt_a["max_k"]:
                                chk_ex = scalar_mul((ex_sc % SECP_N) or 1)
                                if chk_ex and chk_ex[0] == Qx_a and chk_ex[1] == Qy_a:
                                    return ("WIN", ex_sc)
                            continue
                        x8, y8 = int_to_u32x8(pt_v[0]), int_to_u32x8(pt_v[1])
                        for w in range(8):
                            px_a[w * nt_a + tid_i] = x8[w]
                            py_a[w * nt_a + tid_i] = y8[w]
                    if len(l19_states) <= 8:
                        st_l["anc_cache"] = (target_g, px_a, py_a)
                    cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, nt_a * 32, px_a, 0, None, None)
                    cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, nt_a * 32, py_a, 0, None, None)
                    self._gpu_anchor = None
                    return ("OK", target_g)

                def _shift_bsgs_19_anchors(cur_g, new_g, plan_l, st_l):
                    dg = new_g - cur_g
                    if dg == 0:
                        return ("OK", new_g)
                    if plan_l.num_threads <= 1024 or not (self.p4_shift_dx_kernel and self.p4_shift_add_kernel and self.shift_buf):
                        return _upload_bsgs_19_anchors(new_g, plan_l, st_l, force_rebuild=True)
                    delta_sc = (-dg * S) % SECP_N
                    if delta_sc == 0:
                        return ("OK", new_g)
                    d_pt = scalar_mul(delta_sc)
                    dx8, dy8 = int_to_u32x8(d_pt[0]), int_to_u32x8(d_pt[1])
                    d_arr = (c_uint32 * 16)(*(list(dx8) + list(dy8)))
                    cl.clEnqueueWriteBuffer(self.queue, self.shift_buf, 1, 0, 64, d_arr, 0, None, None)
                    nt_s = plan_l.num_threads
                    ch_s = 8 if (nt_s >= 4096 and nt_s % 512 == 0) else (16 if nt_s % 1024 == 0 else 1)
                    g_p = c_size_t(nt_s)
                    gi_p = c_size_t(nt_s // ch_s)
                    kd, ka = self.p4_shift_dx_kernel, self.p4_shift_add_kernel
                    cl.clSetKernelArg(kd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                    cl.clSetKernelArg(kd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                    cl.clSetKernelArg(kd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                    cl.clSetKernelArg(kd, 3, 4, byref(c_uint32(nt_s)))
                    cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                    cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
                    cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                    cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(nt_s)))
                    cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(ch_s)))
                    cl.clSetKernelArg(ka, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                    cl.clSetKernelArg(ka, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
                    cl.clSetKernelArg(ka, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                    cl.clSetKernelArg(ka, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                    cl.clSetKernelArg(ka, 4, 4, byref(c_uint32(nt_s)))
                    cl.clEnqueueNDRangeKernel(self.queue, kd, 1, None, byref(g_p), byref(l_size), 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(gi_p), byref(l_size), 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, ka, 1, None, byref(g_p), byref(l_size), 0, None, None)
                    return ("OK", new_g)

                def _save_bsgs_19_ckpt(st_l, force=False):
                    if not st_l["persist"]:
                        return
                    now_c = time.perf_counter()
                    if not force and (now_c - st_l["last_save"]) < 10.0:
                        return
                    st_l["last_save"] = now_c
                    self._save_mode_ckpt(st_l["ck_key"], {
                        "stepDone": st_l["step_done"], "seed64": st_l["seed64"],
                        "targetId": str(st_l["tgt"]["id"]), "tableM": M, "totalScanned": self.total_scanned,
                    })

                l19_idx = 0
                batch_disps_19 = 8 if len(l19_states) == 1 else 1
                active_st_19 = None
                try:
                    while not self._stop_ev.is_set():
                        with self._lock:
                            if not self.running or my_sess != self._session_id:
                                return
                        if all(s["done_full"] for s in l19_states):
                            for s in l19_states:
                                if s["persist"]:
                                    self._del_mode_ckpt(s["ck_key"])
                            with self._lock:
                                self.range_wraps += 1
                                self.range_done = True
                                self.range_done_reason = "EXACT_100"
                                self.range_progress = 1.0
                                self.running = False
                                self.speed = 0
                                self.eff_speed = 0
                            return
                        st_l = l19_states[l19_idx % len(l19_states)]
                        if st_l["done_full"]:
                            l19_idx += 1
                            continue
                        active_st_19 = st_l
                        tgt = st_l["tgt"]
                        plan_l = st_l["plan"]
                        t_seed = st_l["seed64"]
                        Qx, Qy = tgt["q_pt"]

                        with self._lock:
                            self.active_target_id = tgt["id"]
                            self.alloc_summary = (
                                f"Mega-BSGS {_lbl_star} {plan_l.stack_len}×{plan_l.M_mod} · M={m_str_19} ({vram_mb_used}MB{_db_tag} · H={plan_l.H})"
                            )

                        if st_l["step_done"] >= plan_l.num_blks:
                            st_l["done_full"] = True
                            l19_idx += 1
                            continue

                        _upload_bsgs_19_jumps(plan_l, st_l)
                        blk_i = _perm_star_fn(st_l["step_done"], plan_l.num_blks, t_seed)
                        want_g = plan_l.block_anchor(blk_i) + st_l["disp_in_slab"] * plan_l.disp_adv_delta
                        st_anc, val_anc = _upload_bsgs_19_anchors(want_g, plan_l, st_l)
                        if st_anc == "WIN":
                            _emit_bsgs_19_win(tgt, val_anc, 0, 0, st_l)
                            return
                        cur_gpu_g = val_anc
                        if cur_gpu_g != want_g:
                            st_sh, val_sh = _shift_bsgs_19_anchors(cur_gpu_g, want_g, plan_l, st_l)
                            if st_sh == "WIN":
                                _emit_bsgs_19_win(tgt, val_sh, 0, 0, st_l)
                                return
                            cur_gpu_g = val_sh
                        g_sz_19, g_inv_19, _ = _set_scan_args_19(plan_l)
                        slice_t0 = time.perf_counter()

                        while not self._stop_ev.is_set():
                            with self._lock:
                                if not self.running or my_sess != self._session_id:
                                    return
                            if st_l["step_done"] >= plan_l.num_blks:
                                st_l["done_full"] = True
                                l19_idx += 1
                                break
                            blk_i = _perm_star_fn(st_l["step_done"], plan_l.num_blks, t_seed)
                            want_g = plan_l.block_anchor(blk_i) + st_l["disp_in_slab"] * plan_l.disp_adv_delta
                            if cur_gpu_g != want_g:
                                st_sh, val_sh = _shift_bsgs_19_anchors(cur_gpu_g, want_g, plan_l, st_l)
                                if st_sh == "WIN":
                                    _emit_bsgs_19_win(tgt, val_sh, 0, 0, st_l)
                                    return
                                cur_gpu_g = val_sh
                                g_sz_19, g_inv_19, _ = _set_scan_args_19(plan_l)

                            rem_disps = max(1, plan_l.slab_disps - st_l["disp_in_slab"])
                            b_disp = 1 if len(l19_states) > 1 else max(1, min(batch_disps_19, rem_disps))
                            b_base_g = cur_gpu_g
                            t0_l = time.perf_counter()
                            cl.clEnqueueWriteBuffer(self.queue, self.bsgs_hit_buf, 0, 0, 4, zero_cnt_19, 0, None, None)
                            for d in range(b_disp):
                                cl.clEnqueueNDRangeKernel(self.queue, k1, 1, None, byref(g_sz_19), byref(l_size), 0, None, None)
                                cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(g_inv_19), byref(l_size), 0, None, None)
                                cl.clSetKernelArg(k_scan, 11, 4, byref(c_uint32(d)))
                                cl.clEnqueueNDRangeKernel(self.queue, k_scan, 1, None, byref(g_sz_19), byref(l_size), 0, None, None)
                            cl.clEnqueueReadBuffer(self.queue, self.bsgs_hit_buf, 1, 0, (1 + MAX_BSGS_HITS * 3) * 4, hits_buf_19, 0, None, None)
                            dt_l = max(1e-4, time.perf_counter() - t0_l)

                            batch_giants_l = b_disp * plan_l.kpd
                            g_spd_l = int(batch_giants_l / dt_l)
                            eff_keys_l = batch_giants_l * S
                            eff_spd_l = int(eff_keys_l / dt_l)
                            if len(l19_states) == 1 and b_disp == batch_disps_19:
                                if dt_l < 0.180 and batch_disps_19 < 16:
                                    batch_disps_19 = min(16, batch_disps_19 + 2)
                                elif dt_l > 0.380 and batch_disps_19 > 1:
                                    batch_disps_19 = max(1, batch_disps_19 >> 1)

                            h_cnt_l = min(MAX_BSGS_HITS, int(hits_buf_19[0]))
                            need_restore_l = False
                            for hi in range(h_cnt_l):
                                ob = 1 + hi * 3
                                tid_h = int(hits_buf_19[ob])
                                if tid_h >= plan_l.num_threads:
                                    continue
                                step_h = int(hits_buf_19[ob + 1])
                                disp_h = int(hits_buf_19[ob + 2])
                                g_idx = plan_l.decode_key(b_base_g, disp_h, tid_h, step_h)
                                if g_idx < 0 or g_idx >= tgt["total_giants"]:
                                    continue
                                center_sc = tgt["min_k"] + M + g_idx * S
                                cpt = scalar_mul((center_sc % SECP_N) or 1)
                                if cpt and cpt[0] == Qx and cpt[1] == Qy and tgt["min_k"] <= center_sc <= tgt["max_k"]:
                                    _emit_bsgs_19_win(tgt, center_sc, g_spd_l, eff_spd_l, st_l)
                                    return
                                cand_pt = pt_add(tgt["q_pt"], (cpt[0], SECP_P - cpt[1]))
                                if cand_pt is None:
                                    continue
                                need_restore_l = True
                                b_hit = gpu_resolve_baby(cand_pt[0])
                                if b_hit > 0:
                                    for cand_k in (center_sc + b_hit, center_sc - b_hit):
                                        if tgt["min_k"] <= cand_k <= tgt["max_k"]:
                                            chk = scalar_mul(cand_k)
                                            if chk and chk[0] == Qx and chk[1] == Qy:
                                                _emit_bsgs_19_win(tgt, cand_k, g_spd_l, eff_spd_l, st_l)
                                                return

                            cur_gpu_g += b_disp * plan_l.disp_adv_delta
                            st_l["disp_in_slab"] += b_disp
                            if st_l["disp_in_slab"] >= plan_l.slab_disps:
                                st_l["disp_in_slab"] = 0
                                st_l["step_done"] += 1
                                _save_bsgs_19_ckpt(st_l, force=False)

                            sample_tid = (st_l["step_done"] * 9973 + st_l["disp_in_slab"] * 104729) % plan_l.num_threads
                            sample_step = (st_l["step_done"] * 37 + st_l["disp_in_slab"] * 71) % plan_l.steps_per_thread
                            sample_g = min(tgt["total_giants"] - 1, max(0, plan_l.decode_key(b_base_g, 0, sample_tid, sample_step)))
                            disp_k_l = min(tgt["max_k"], tgt["min_k"] + M + sample_g * S)
                            with self._lock:
                                self.speed = g_spd_l
                                self.eff_speed = eff_spd_l
                                self.total_scanned += eff_keys_l
                                self.pending_delta += eff_keys_l
                                self.last_key_hex = f"{disp_k_l:x}"
                                self.range_progress = min(0.999, (st_l["step_done"] + st_l["disp_in_slab"] / float(max(1, plan_l.slab_disps))) / float(max(1, plan_l.num_blks)))

                            if need_restore_l:
                                _upload_bsgs_19_jumps(plan_l, st_l)
                                st_ra, val_ra = _upload_bsgs_19_anchors(cur_gpu_g, plan_l, st_l)
                                if st_ra == "WIN":
                                    _emit_bsgs_19_win(tgt, val_ra, g_spd_l, eff_spd_l, st_l)
                                    return
                                if val_ra != cur_gpu_g:
                                    st_sh, val_sh = _shift_bsgs_19_anchors(val_ra, cur_gpu_g, plan_l, st_l)
                                    if st_sh == "WIN":
                                        _emit_bsgs_19_win(tgt, val_sh, g_spd_l, eff_spd_l, st_l)
                                        return
                                    cur_gpu_g = val_sh
                                g_sz_19, g_inv_19, _ = _set_scan_args_19(plan_l)

                            if len(l19_states) > 1 and (time.perf_counter() - slice_t0) >= slice_sec_19:
                                l19_idx += 1
                                break
                finally:
                    self._p4_last_j_sig = None
                    self._gpu_anchor = None
                    if active_st_19 is not None:
                        _save_bsgs_19_ckpt(active_st_19, force=True)
                return

        # ---- STEP 3: Seed / Feistel / Stratified QMC Giant-Step Order & Persistent Checkpoint (NEVER for solved puzzles!) ----
        blk_giants = qmc_g_blk
        if use_qmc_bsgs:
            lane_num_blks = [max(1, ((max(qmc_g_blk, (qmc_g_stride + sub_cnt - 1) // max(1, sub_cnt)) + qmc_g_blk - 1) // max(1, qmc_g_blk)) * max(1, (tgt["total_giants"] + min_total_giants - 1) // max(1, min_total_giants))) for (_, tgt, _, sub_cnt) in bsgs_lanes]
            use_feistel = True
        else:
            lane_num_blks = [max(1, (tgt["total_giants"] + blk_giants - 1) // blk_giants) for (_, tgt, _, _) in bsgs_lanes]
            use_feistel = (
                not cfg.get("exactStart")
                and base_strat in qmc_eligible_strats
                and max(lane_num_blks) >= 3
            )
        max_num_blks = max(lane_num_blks)
        pos_ratio = 0.0 if cfg.get("exactStart") else pos_ratios.get(base_strat, 0.0)
        start_blks = [(int(pos_ratio * nb) + (sub_idx * nb) // max(1, sub_cnt)) % nb for nb, (_, _, sub_idx, sub_cnt) in zip(lane_num_blks, bsgs_lanes)]

        any_solved = any(self._is_solved_target(t["id"], t) for t in orig_targets)
        persist_bsgs = bool(cfg.get("persistCkpt", True)) and not cfg.get("exactStart") and not any_solved
        qmc_tag = "QMC" if use_qmc_bsgs else "SEQ"
        ckpt_key = f"BSGS_{qmc_tag}|{','.join(str(t['id']) for t in orig_targets)}|{orig_targets[0]['min_k']:x}|{orig_targets[0]['max_k']:x}|{base_strat}|{M}"
        blk_step = 0
        if persist_bsgs:
            saved = self._load_mode_ckpt(ckpt_key)
            if isinstance(saved, dict) and isinstance(saved.get("blkStep"), int) and 0 <= saved["blkStep"] < max_num_blks:
                blk_step = saved["blkStep"]
                print(f"[SiriuS Mega-BSGS] Resuming checkpoint blkStep={blk_step}/{max_num_blks} ({ckpt_key[:40]}...)", flush=True)

        def giants_for_step(step_i):
            res_g = []
            for L, (oi, tgt, sub_idx, sub_cnt) in enumerate(bsgs_lanes):
                if use_qmc_bsgs:
                    sub_gw = max(qmc_g_blk, (qmc_g_stride + sub_cnt - 1) // max(1, sub_cnt))
                    sub_goff = sub_idx * sub_gw
                    sub_nb = max(1, (sub_gw + qmc_g_blk - 1) // max(1, qmc_g_blk))
                    n_macro = max(1, (tgt["total_giants"] + min_total_giants - 1) // max(1, min_total_giants))
                    sub_step = step_i // n_macro
                    bi = ocl_compute_block_index(perm_mode_bsgs, sub_step % sub_nb, sub_nb, (seed64 ^ (L * 0x9E3779B97F4A7C15)) & MASK64)
                    macro_i = ocl_compute_block_index("STEINHAUS_WEYL", step_i % n_macro, n_macro, (seed64 ^ (oi * 0xBF58476D1CE4E5B9)) & MASK64) if n_macro > 1 else 0
                    g_val = macro_i * min_total_giants + sub_goff + bi * qmc_g_blk
                    res_g.append(g_val)
                else:
                    nb = lane_num_blks[L]
                    si = step_i % nb
                    if use_feistel and nb >= 3:
                        # v234 FIX: pass resolved perm_mode_bsgs ("FEISTEL_PRP" or "STEINHAUS_WEYL") instead of unmatched "NOVA_V2_FEISTEL"!
                        bi = ocl_compute_block_index(perm_mode_bsgs, si, nb, (seed64 ^ (L * 0x9E3779B97F4A7C15)) & MASK64)
                    else:
                        bi = (start_blks[L] + si) % nb
                    res_g.append(bi * blk_giants)
            return res_g

        def set_scan_args():
            set_s1_s2_args()
            cl.clSetKernelArg(k_scan, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(k_scan, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
            cl.clSetKernelArg(k_scan, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
            cl.clSetKernelArg(k_scan, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jY_buf)))
            cl.clSetKernelArg(k_scan, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
            cl.clSetKernelArg(k_scan, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
            cl.clSetKernelArg(k_scan, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l1_buf)))
            cl.clSetKernelArg(k_scan, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l2_buf)))
            cl.clSetKernelArg(k_scan, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
            cl.clSetKernelArg(k_scan, 9, 4, byref(c_uint32(eff_threads)))
            cl.clSetKernelArg(k_scan, 10, 4, byref(c_uint32(eff_half)))
            cl.clSetKernelArg(k_scan, 12, 4, byref(c_uint32(l1_mask)))
            cl.clSetKernelArg(k_scan, 13, 4, byref(c_uint32(q_words)))
            cl.clSetKernelArg(k_scan, 14, 4, byref(c_uint32(q_mask)))
            if is_dual:
                cl.clSetKernelArg(k_scan, 15, ctypes.sizeof(c_void_p), byref(c_void_p(self._bsgs_l2b_buf)))

        activate_giant_tables()
        set_scan_args()

        zero_cnt = (c_uint32 * 1)(0)
        hits_buf = (c_uint32 * (1 + MAX_BSGS_HITS * 3))()

        # ---- STEP 2.5 (Algorithm 4): LAS VEGAS STRUCTURAL ALGEBRAIC SUBSPACE SWEEP ----
        if cfg.get("lvMode") and not self._stop_ev.is_set():
            def lv_probe_batch(tgt, q_eff, mult_u, centers_list, stage_tag):
                """Probes arbitrary centers on GPU: each center covers ±(eff_half*S + M) keys in ONE dispatch!"""
                if not centers_list or self._stop_ev.is_set():
                    return False
                with self._lock:
                    self.lv_stage = stage_tag
                    self.active_target_id = tgt["id"]
                Qx_t, Qy_t = tgt["q_pt"]
                # Precompute 2^e * G for fast sparse-sum or use scalar_mul for general centers
                n_c = len(centers_list)
                pos = 0
                while pos < n_c and not self._stop_ev.is_set():
                    chunk = centers_list[pos:pos + eff_threads]
                    pos += len(chunk)
                    pts_c = [None] * len(chunk)
                    miss_idx = []
                    miss_sc = []
                    for ci, (sc, pt_pre) in enumerate(chunk):
                        if pt_pre is not None:
                            pts_c[ci] = pt_pre
                        else:
                            miss_idx.append(ci)
                            miss_sc.append(sc % SECP_N or 1)
                    if miss_sc:
                        b_pts = batch_scalar_mul(miss_sc)
                        for j, ci in enumerate(miss_idx):
                            pts_c[ci] = b_pts[j]
                    # Batch-compute P_i = q_eff - c_i * G
                    neg_pts = [(p[0], SECP_P - p[1]) if p is not None else None for p in pts_c]
                    q_list = [q_eff] * len(chunk)
                    diff_pts = batch_add_pairs(q_list, neg_pts)
                    # Check immediate exact hits (diff_pts[i] is None -> c_i == k/u!)
                    for idx_c, dp in enumerate(diff_pts):
                        if dp is None:
                            cand_k = (chunk[idx_c][0] * mult_u) % SECP_N
                            if tgt["min_k"] <= cand_k <= tgt["max_k"]:
                                chk = scalar_mul(cand_k)
                                if chk and chk[0] == Qx_t and chk[1] == Qy_t:
                                    with self._lock:
                                        self.win_event = {
                                            "keyHex": f"{cand_k:064x}",
                                            "target": {"id": tgt["id"], "addr": tgt["addr"], "reward": tgt["reward"]},
                                            "algo": f"LAS_VEGAS_{stage_tag}",
                                            "speed": 0, "effSpeed": 0,
                                        }
                                        self.running = False
                                        self.speed = 0
                                        self.eff_speed = 0
                                    return True
                    # Upload chunk into ptX/ptY (padded to eff_threads with valid dummy point)
                    ptx_a = (c_uint32 * (eff_threads * 8))()
                    pty_a = (c_uint32 * (eff_threads * 8))()
                    dummy_pt = next((p for p in diff_pts if p is not None), (GX, GY))
                    for tid_i in range(eff_threads):
                        pt_v = diff_pts[tid_i] if (tid_i < len(chunk) and diff_pts[tid_i] is not None) else dummy_pt
                        x8, y8 = int_to_u32x8(pt_v[0]), int_to_u32x8(pt_v[1])
                        for w in range(8):
                            ptx_a[w * eff_threads + tid_i] = x8[w]
                            pty_a[w * eff_threads + tid_i] = y8[w]
                    cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, eff_threads * 32, ptx_a, 0, None, None)
                    cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, eff_threads * 32, pty_a, 0, None, None)
                    t_lv0 = time.perf_counter()
                    cl.clEnqueueWriteBuffer(self.queue, self.bsgs_hit_buf, 1, 0, 4, zero_cnt, 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, k1, 1, None, byref(g_size), byref(l_size), 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(g_inv), byref(l_size), 0, None, None)
                    cl.clSetKernelArg(k_scan, 11, 4, byref(c_uint32(0)))
                    cl.clEnqueueNDRangeKernel(self.queue, k_scan, 1, None, byref(g_size), byref(l_size), 0, None, None)
                    cl.clEnqueueReadBuffer(self.queue, self.bsgs_hit_buf, 1, 0, (1 + MAX_BSGS_HITS * 3) * 4, hits_buf, 0, None, None)
                    dt_lv = max(1e-4, time.perf_counter() - t_lv0)
                    cov_giants = len(chunk) * eff_steps
                    cov_keys = cov_giants * S
                    disp_lv_k = (chunk[-1][0] * mult_u) % SECP_N
                    if disp_lv_k < tgt["min_k"] or disp_lv_k > tgt["max_k"]:
                        disp_lv_k = max(tgt["min_k"], min(tgt["max_k"], disp_lv_k))
                    with self._lock:
                        self.speed = int(cov_giants / dt_lv)
                        self.eff_speed = int(cov_keys / dt_lv)
                        self.total_scanned += cov_keys
                        self.pending_delta += cov_keys
                        self.last_key_hex = f"{disp_lv_k:x}"
                    h_cnt_lv = min(MAX_BSGS_HITS, int(hits_buf[0]))
                    need_rest = False
                    for bi in range(h_cnt_lv):
                        ob = 1 + bi * 3
                        h_tid = int(hits_buf[ob])
                        h_step = int(hits_buf[ob + 1])
                        if h_tid >= len(chunk) or h_step >= eff_steps:
                            continue
                        v_center = chunk[h_tid][0] + (h_step - eff_half) * S
                        if v_center <= 0:
                            continue
                        cpt = scalar_mul(v_center % SECP_N or 1)
                        if cpt and cpt[0] == q_eff[0] and cpt[1] == q_eff[1]:
                            cand_k = (v_center * mult_u) % SECP_N
                            if tgt["min_k"] <= cand_k <= tgt["max_k"]:
                                chk = scalar_mul(cand_k)
                                if chk and chk[0] == Qx_t and chk[1] == Qy_t:
                                    with self._lock:
                                        self.win_event = {
                                            "keyHex": f"{cand_k:064x}",
                                            "target": {"id": tgt["id"], "addr": tgt["addr"], "reward": tgt["reward"]},
                                            "algo": f"LAS_VEGAS_{stage_tag}",
                                            "speed": self.speed, "effSpeed": self.eff_speed,
                                        }
                                        self.running = False
                                        self.speed = 0
                                        self.eff_speed = 0
                                    return True
                        cand_pt = pt_add(q_eff, (cpt[0], SECP_P - cpt[1]))
                        if cand_pt is None:
                            continue
                        need_rest = True
                        b_hit = gpu_resolve_baby(cand_pt[0])
                        if b_hit > 0:
                            for v_cand in (v_center + b_hit, v_center - b_hit):
                                if v_cand <= 0:
                                    continue
                                cand_k = (v_cand * mult_u) % SECP_N
                                if tgt["min_k"] <= cand_k <= tgt["max_k"]:
                                    chk = scalar_mul(cand_k)
                                    if chk and chk[0] == Qx_t and chk[1] == Qy_t:
                                        with self._lock:
                                            self.win_event = {
                                                "keyHex": f"{cand_k:064x}",
                                                "target": {"id": tgt["id"], "addr": tgt["addr"], "reward": tgt["reward"]},
                                                "algo": f"LAS_VEGAS_{stage_tag}",
                                                "speed": self.speed, "effSpeed": self.eff_speed,
                                            }
                                            self.running = False
                                            self.speed = 0
                                            self.eff_speed = 0
                                        return True
                    if need_rest:
                        activate_giant_tables()
                        set_scan_args()
                return False

            def lv_probe_smooth_packed(tgt, items_q_sc_u):
                """Packs ALL Stage-3 smooth-factor (q_lift, sc, u_fac) candidates into a SINGLE GPU dispatch (~0.3s total)!"""
                if not items_q_sc_u or self._stop_ev.is_set():
                    return False
                with self._lock:
                    self.lv_stage = "SMOOTH"
                    self.active_target_id = tgt["id"]
                Qx_t, Qy_t = tgt["q_pt"]
                pos = 0
                n_it = len(items_q_sc_u)
                while pos < n_it and not self._stop_ev.is_set():
                    chunk = items_q_sc_u[pos:pos + eff_threads]
                    pos += len(chunk)
                    sc_list = [(it[1] % SECP_N) or 1 for it in chunk]
                    pts_c = batch_scalar_mul(sc_list)
                    neg_pts = [(p[0], SECP_P - p[1]) if p is not None else None for p in pts_c]
                    q_list = [it[0] for it in chunk]
                    diff_pts = batch_add_pairs(q_list, neg_pts)
                    for idx_c, dp in enumerate(diff_pts):
                        if dp is None:
                            cand_k = (chunk[idx_c][1] * chunk[idx_c][2]) % SECP_N
                            if tgt["min_k"] <= cand_k <= tgt["max_k"]:
                                chk = scalar_mul(cand_k)
                                if chk and chk[0] == Qx_t and chk[1] == Qy_t:
                                    with self._lock:
                                        self.win_event = {
                                            "keyHex": f"{cand_k:064x}",
                                            "target": {"id": tgt["id"], "addr": tgt["addr"], "reward": tgt["reward"]},
                                            "algo": "LAS_VEGAS_SMOOTH",
                                            "speed": 0, "effSpeed": 0,
                                        }
                                        self.running = False
                                        self.speed = 0
                                        self.eff_speed = 0
                                    return True
                    ptx_a = (c_uint32 * (eff_threads * 8))()
                    pty_a = (c_uint32 * (eff_threads * 8))()
                    dummy_pt = next((p for p in diff_pts if p is not None), (GX, GY))
                    for tid_i in range(eff_threads):
                        pt_v = diff_pts[tid_i] if (tid_i < len(chunk) and diff_pts[tid_i] is not None) else dummy_pt
                        x8, y8 = int_to_u32x8(pt_v[0]), int_to_u32x8(pt_v[1])
                        for w in range(8):
                            ptx_a[w * eff_threads + tid_i] = x8[w]
                            pty_a[w * eff_threads + tid_i] = y8[w]
                    cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, eff_threads * 32, ptx_a, 0, None, None)
                    cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, eff_threads * 32, pty_a, 0, None, None)
                    t_lv0 = time.perf_counter()
                    cl.clEnqueueWriteBuffer(self.queue, self.bsgs_hit_buf, 1, 0, 4, zero_cnt, 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, k1, 1, None, byref(g_size), byref(l_size), 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(g_inv), byref(l_size), 0, None, None)
                    cl.clSetKernelArg(k_scan, 11, 4, byref(c_uint32(0)))
                    cl.clEnqueueNDRangeKernel(self.queue, k_scan, 1, None, byref(g_size), byref(l_size), 0, None, None)
                    cl.clEnqueueReadBuffer(self.queue, self.bsgs_hit_buf, 1, 0, (1 + MAX_BSGS_HITS * 3) * 4, hits_buf, 0, None, None)
                    dt_lv = max(1e-4, time.perf_counter() - t_lv0)
                    cov_giants = len(chunk) * eff_steps
                    cov_keys = cov_giants * S
                    disp_sm_k = max(tgt["min_k"], min(tgt["max_k"], (chunk[-1][1] * chunk[-1][2]) % SECP_N))
                    with self._lock:
                        self.speed = int(cov_giants / dt_lv)
                        self.eff_speed = int(cov_keys / dt_lv)
                        self.total_scanned += cov_keys
                        self.pending_delta += cov_keys
                        self.last_key_hex = f"{disp_sm_k:x}"
                    h_cnt_lv = min(MAX_BSGS_HITS, int(hits_buf[0]))
                    need_rest = False
                    for bi in range(h_cnt_lv):
                        ob = 1 + bi * 3
                        h_tid = int(hits_buf[ob])
                        h_step = int(hits_buf[ob + 1])
                        if h_tid >= len(chunk) or h_step >= eff_steps:
                            continue
                        q_eff_i, sc_i, u_i = chunk[h_tid]
                        v_center = sc_i + (h_step - eff_half) * S
                        if v_center <= 0:
                            continue
                        cpt = scalar_mul(v_center % SECP_N or 1)
                        if cpt and cpt[0] == q_eff_i[0] and cpt[1] == q_eff_i[1]:
                            cand_k = (v_center * u_i) % SECP_N
                            if tgt["min_k"] <= cand_k <= tgt["max_k"]:
                                chk = scalar_mul(cand_k)
                                if chk and chk[0] == Qx_t and chk[1] == Qy_t:
                                    with self._lock:
                                        self.win_event = {
                                            "keyHex": f"{cand_k:064x}",
                                            "target": {"id": tgt["id"], "addr": tgt["addr"], "reward": tgt["reward"]},
                                            "algo": "LAS_VEGAS_SMOOTH",
                                            "speed": self.speed, "effSpeed": self.eff_speed,
                                        }
                                        self.running = False
                                        self.speed = 0
                                        self.eff_speed = 0
                                    return True
                        cand_pt = pt_add(q_eff_i, (cpt[0], SECP_P - cpt[1]))
                        if cand_pt is None:
                            continue
                        need_rest = True
                        b_hit = gpu_resolve_baby(cand_pt[0])
                        if b_hit > 0:
                            for v_cand in (v_center + b_hit, v_center - b_hit):
                                if v_cand <= 0:
                                    continue
                                cand_k = (v_cand * u_i) % SECP_N
                                if tgt["min_k"] <= cand_k <= tgt["max_k"]:
                                    chk = scalar_mul(cand_k)
                                    if chk and chk[0] == Qx_t and chk[1] == Qy_t:
                                        with self._lock:
                                            self.win_event = {
                                                "keyHex": f"{cand_k:064x}",
                                                "target": {"id": tgt["id"], "addr": tgt["addr"], "reward": tgt["reward"]},
                                                "algo": "LAS_VEGAS_SMOOTH",
                                                "speed": self.speed, "effSpeed": self.eff_speed,
                                            }
                                            self.running = False
                                            self.speed = 0
                                            self.eff_speed = 0
                                        return True
                    if need_rest:
                        activate_giant_tables()
                        set_scan_args()
                return False

            # Build power-of-2 point table 2^e * G once (<3ms)
            p2_pts = [None] * 257
            p2_neg = [None] * 257
            cur_p2 = (GX, GY)
            for e_i in range(257):
                p2_pts[e_i] = cur_p2
                p2_neg[e_i] = (cur_p2[0], SECP_P - cur_p2[1])
                cur_p2 = pt_add(cur_p2, cur_p2)

            rad_keys = eff_half * S
            rad_bits = max(16, rad_keys.bit_length() - 1)
            for tgt in targets:
                if self._stop_ev.is_set():
                    break
                tmin, tmax = tgt["min_k"], tgt["max_k"]
                b_top = max(2, tmax.bit_length())
                hi_bit = b_top - 1
                base_hi = 1 << hi_bit
                base_pt = p2_pts[hi_bit]

                # Stage 1: Sparse-Bit / Low-NAF upper centers (2-term & 3-term ±2^i ±2^j, each covering ±42.9B keys!)
                s1_centers = []
                seen_c = set()
                if tmin <= base_hi <= tmax:
                    s1_centers.append((base_hi, base_pt))
                    seen_c.add(base_hi)
                lo_e = max(0, min(hi_bit - 1, rad_bits))
                # 2-term: base_hi + 2^i and 2^b - 2^i
                a2_l, b2_l, sc2_l = [], [], []
                for e1 in range(lo_e, hi_bit):
                    v_p = base_hi + (1 << e1)
                    if tmin <= v_p <= tmax and v_p not in seen_c:
                        seen_c.add(v_p); a2_l.append(base_pt); b2_l.append(p2_pts[e1]); sc2_l.append(v_p)
                    v_m = (1 << b_top) - (1 << e1)
                    if tmin <= v_m <= tmax and v_m not in seen_c:
                        seen_c.add(v_m); a2_l.append(p2_pts[b_top]); b2_l.append(p2_neg[e1]); sc2_l.append(v_m)
                pts2 = batch_add_pairs(a2_l, b2_l)
                s1_centers.extend(zip(sc2_l, pts2))
                # 3-term signed NAF: (base_hi + 2^e1) ± 2^e2 and (2^b - 2^e1) ± 2^e2
                a3_l, b3_l, sc3_l = [], [], []
                for idx2, (v2, pt2) in enumerate(zip(sc2_l, pts2)):
                    for e2 in range(lo_e, hi_bit):
                        for sgn2, p2e in ((1, p2_pts[e2]), (-1, p2_neg[e2])):
                            v3 = v2 + sgn2 * (1 << e2)
                            if tmin <= v3 <= tmax and v3 not in seen_c:
                                seen_c.add(v3); a3_l.append(pt2); b3_l.append(p2e); sc3_l.append(v3)
                                if len(sc3_l) >= 16384:
                                    break
                        if len(sc3_l) >= 16384:
                            break
                    if len(sc3_l) >= 16384:
                        break
                pts3 = batch_add_pairs(a3_l, b3_l)
                s1_centers.extend(zip(sc3_l, pts3))
                if lv_probe_batch(tgt, tgt["q_pt"], 1, s1_centers, "SPARSE_NAF"):
                    return

                # Stage 2: Algebraic Constants (pi, e, phi, sqrt2/3/5), Repeated-Hex, Powers, Fibonacci/Lucas!
                s2_scalars = set()
                hex_len = max(1, (b_top + 3) // 4)
                for nib in "0123456789abcdef":
                    v_rep = int(nib * hex_len, 16)
                    if tmin <= v_rep <= tmax:
                        s2_scalars.add(v_rep)
                for pat in ("0123456789abcdef", "fedcba9876543210", "deadbeef", "cafebabe", "13371337", "42424242", "a5a5a5a5", "5a5a5a5a"):
                    s_rep = (pat * ((hex_len // len(pat)) + 2))[:hex_len]
                    for shift_p in range(min(4, len(pat))):
                        v_p = int((pat[shift_p:] + s_rep)[:hex_len], 16)
                        if tmin <= v_p <= tmax:
                            s2_scalars.add(v_p)
                # Powers p^m in [tmin, tmax]
                for base_p in (3, 5, 6, 7, 10, 11, 12, 13, 15, 17, 19, 23, 29, 31):
                    val = base_p
                    while val <= tmax:
                        if val >= tmin:
                            s2_scalars.add(val)
                        val *= base_p
                # Fibonacci & Lucas in [tmin, tmax]
                for fa, fb in ((0, 1), (2, 1)):
                    while fb <= tmax:
                        if fb >= tmin:
                            s2_scalars.add(fb)
                        fa, fb = fb, fa + fb
                # Mathematical constants scaled to [tmin, tmax] + Farey rational fractions p/q (q <= 64, ~1250 exact splits!)
                consts = (math.pi, math.e, (1.0 + math.sqrt(5.0)) * 0.5, math.sqrt(2.0), math.sqrt(3.0), math.sqrt(5.0), math.log(2.0))
                t_span_i = max(1, tmax - tmin)
                for cv in consts:
                    frac_c = cv - math.floor(cv)
                    for num_q in range(1, 13):
                        for den_q in range(1, 13):
                            if math.gcd(num_q, den_q) != 1:
                                continue
                            f_r = (frac_c * num_q / den_q) % 1.0
                            v_c = tmin + int(t_span_i * int(f_r * 1000000000000) // 1000000000000)
                            if tmin <= v_c <= tmax:
                                s2_scalars.add(v_c)
                for q_den in range(2, 65):
                    for p_num in range(1, q_den):
                        if math.gcd(p_num, q_den) == 1:
                            v_f = tmin + (t_span_i * p_num) // q_den
                            if tmin <= v_f <= tmax:
                                s2_scalars.add(v_f)
                if s2_scalars:
                    s2_list = [(sc, None) for sc in sorted(s2_scalars) if sc not in seen_c]
                    if lv_probe_batch(tgt, tgt["q_pt"], 1, s2_list, "PATTERN"):
                        return

                # Stage 3 (v234): Extended Prime (all primes <= 509) & Smooth-Factor Lift u^-1 * Q_t (Jacobian fast-mul, 1 GPU dispatch!)
                def _pt_mul_jac_lv(pt_in, k_sc):
                    rx, ry, rz = 0, 1, 0
                    ax, ay, az = pt_in[0], pt_in[1], 1
                    kk = k_sc % SECP_N
                    while kk > 0:
                        if kk & 1:
                            if rz == 0:
                                rx, ry, rz = ax, ay, az
                            else:
                                z1z1 = (rz * rz) % SECP_P; z2z2 = (az * az) % SECP_P
                                u1 = (rx * z2z2) % SECP_P; u2 = (ax * z1z1) % SECP_P
                                s1 = (ry * az * z2z2) % SECP_P; s2 = (ay * rz * z1z1) % SECP_P
                                if u1 == u2:
                                    if s1 != s2:
                                        rx, ry, rz = 0, 1, 0
                                    else:
                                        yy = (ry * ry) % SECP_P; s_d = (4 * rx * yy) % SECP_P
                                        m_d = (3 * rx * rx) % SECP_P
                                        nx_d = (m_d * m_d - 2 * s_d) % SECP_P
                                        ny_d = (m_d * (s_d - nx_d) - 8 * yy * yy) % SECP_P
                                        nz_d = (2 * ry * rz) % SECP_P
                                        rx, ry, rz = nx_d, ny_d, nz_d
                                else:
                                    h_d = (u2 - u1) % SECP_P; r_d = (s2 - s1) % SECP_P
                                    hh = (h_d * h_d) % SECP_P; hhh = (h_d * hh) % SECP_P; v_d = (u1 * hh) % SECP_P
                                    nx_d = (r_d * r_d - hhh - 2 * v_d) % SECP_P
                                    ny_d = (r_d * (v_d - nx_d) - s1 * hhh) % SECP_P
                                    nz_d = (rz * az * h_d) % SECP_P
                                    rx, ry, rz = nx_d, ny_d, nz_d
                        # Double (ax, ay, az)
                        yy = (ay * ay) % SECP_P; s_d = (4 * ax * yy) % SECP_P
                        m_d = (3 * ax * ax) % SECP_P
                        nx_d = (m_d * m_d - 2 * s_d) % SECP_P
                        ny_d = (m_d * (s_d - nx_d) - 8 * yy * yy) % SECP_P
                        nz_d = (2 * ay * az) % SECP_P
                        ax, ay, az = nx_d, ny_d, nz_d
                        kk >>= 1
                    if rz == 0:
                        return None
                    zi = pow(rz, -1, SECP_P); z2 = (zi * zi) % SECP_P
                    return ((rx * z2) % SECP_P, (ry * z2 * zi) % SECP_P)

                _primes509 = [n for n in range(2, 510) if all(n % d != 0 for d in range(2, int(n ** 0.5) + 1))]
                _smooth_extra = [4, 6, 8, 9, 10, 12, 14, 15, 16, 18, 20, 24, 25, 27, 30, 32, 36, 42, 48, 50, 60, 64, 72, 81, 100, 120, 125, 128, 144, 200, 240, 255, 256, 360, 504, 512, 720, 1000, 1024, 2048, 4096, 5040, 8192, 10000, 16384, 32768, 65536, 65537]
                smooth_us = sorted(set(_primes509 + _smooth_extra))
                with self._lock:
                    self.lv_stage = "SMOOTH"
                packed_smooth = []
                for u_fac in smooth_us:
                    if self._stop_ev.is_set():
                        break
                    u_inv = pow(u_fac, -1, SECP_N)
                    q_lift = _pt_mul_jac_lv(tgt["q_pt"], u_inv)
                    if q_lift is None:
                        continue
                    v_lo = max(1, (tmin + u_fac - 1) // u_fac)
                    v_hi = max(v_lo, tmax // u_fac)
                    v_mid = (v_lo + v_hi) >> 1
                    seen_v = set()
                    for vc in (v_lo, v_mid, v_hi, 1 << max(1, v_lo.bit_length() - 1), 1 << max(1, v_hi.bit_length() - 1)):
                        if v_lo <= vc <= v_hi and vc not in seen_v:
                            seen_v.add(vc)
                            packed_smooth.append((q_lift, vc, u_fac))
                if packed_smooth and lv_probe_smooth_packed(tgt, packed_smooth):
                    return
            # Restore standard giant-step anchors before Stage 4 (Endless 205 Pkey/s Feistel Monte Carlo sweep!)
            with self._lock:
                self.lv_stage = "MONTE_CARLO"
                self.active_target_id = targets[0]["id"] if len(targets) == 1 else f"LVx{len(targets)}"
            activate_giant_tables()
            set_scan_args()

        cur_lane_giants = giants_for_step(blk_step)
        upload_giant_anchors(cur_lane_giants)
        batch_disps = 8 if max_num_blks > 1 else min(8, max(1, (targets[0]["total_giants"] + lane_gpd - 1) // lane_gpd))
        disps_in_blk = 0
        lane_giants_scanned = [0] * n_lanes
        qmc_b_disp_g = int(seed64 % max(1, groups))
        last_ckpt_t = time.perf_counter()
        max_scan_sec = float(cfg.get("maxScanSeconds") or 0.0)
        keep_sess_on_done = bool(cfg.get("keepSessionOnDone"))
        scan_start_t = time.perf_counter()

        def save_bsgs_ckpt(force=False):
            nonlocal last_ckpt_t
            if not persist_bsgs:
                return
            now = time.perf_counter()
            if not force and (now - last_ckpt_t) < 10.0:
                return
            last_ckpt_t = now
            self._save_mode_ckpt(ckpt_key, {
                "blkStep": blk_step,
                "targetIds": [str(t["id"]) for t in targets],
                "tableM": M,
                "totalScanned": self.total_scanned,
            })

        try:
            cl.clFinish(self.queue)
            while not self._stop_ev.is_set():
                with self._lock:
                    if not self.running or my_sess != self._session_id:
                        return
                rem_blk = BLK_DISPS - disps_in_blk
                b_disp = max(1, min(batch_disps, rem_blk)) if (use_feistel or use_qmc_bsgs) else batch_disps
                t0 = time.perf_counter()
                cl.clEnqueueWriteBuffer(self.queue, self.bsgs_hit_buf, 0, 0, 4, zero_cnt, 0, None, None)
                for d in range(b_disp):
                    cl.clEnqueueNDRangeKernel(self.queue, k1, 1, None, byref(g_size), byref(l_size), 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(g_inv), byref(l_size), 0, None, None)
                    cl.clSetKernelArg(k_scan, 11, 4, byref(c_uint32(d)))
                    cl.clEnqueueNDRangeKernel(self.queue, k_scan, 1, None, byref(g_size), byref(l_size), 0, None, None)
                cl.clEnqueueReadBuffer(self.queue, self.bsgs_hit_buf, 1, 0, (1 + MAX_BSGS_HITS * 3) * 4, hits_buf, 0, None, None)
                dt = max(1e-4, time.perf_counter() - t0)

                batch_giants_total = b_disp * active_threads * eff_steps
                g_spd = int(batch_giants_total / dt)
                eff_keys = batch_giants_total * S
                eff_spd = int(eff_keys / dt)

                if b_disp == batch_disps:
                    if dt < 0.180 and batch_disps < 16:
                        batch_disps = min(16, batch_disps + 2)
                    elif dt > 0.380 and batch_disps > 1:
                        batch_disps = max(1, batch_disps >> 1)

                h_cnt = min(MAX_BSGS_HITS, int(hits_buf[0]))
                need_restore = False
                for hi in range(h_cnt):
                    ob = 1 + hi * 3
                    tid_h = int(hits_buf[ob])
                    if tid_h >= active_threads:
                        continue
                    step_h = int(hits_buf[ob + 1])
                    disp_h = int(hits_buf[ob + 2])
                    lane = tid_h % n_lanes
                    grp = tid_h // n_lanes
                    tgt = bsgs_lanes[lane][1]
                    if use_qmc_bsgs:
                        g_idx = cur_lane_giants[lane] + grp * qmc_g_stride + disp_h * eff_steps + step_h
                    else:
                        g_idx = cur_lane_giants[lane] + disp_h * lane_gpd + grp * eff_steps + step_h
                    if g_idx > tgt["total_giants"]:
                        continue
                    center_sc = tgt["min_k"] + M + g_idx * S
                    Qx, Qy = tgt["q_pt"]
                    cpt = scalar_mul(center_sc % SECP_N)
                    if cpt and cpt[0] == Qx and cpt[1] == Qy and tgt["min_k"] <= center_sc <= tgt["max_k"]:
                        win_k_out = (tgt["reflectFrom"] - center_sc) if tgt.get("reflectFrom") is not None else center_sc
                        if persist_bsgs:
                            self._del_mode_ckpt(ckpt_key)
                        win_tag = "MEGA_BSGS_QMC" if use_qmc_bsgs else ("MEGA_BSGS_MULTI" if len(orig_targets) > 1 else "MEGA_BSGS")
                        with self._lock:
                            self.win_event = {
                                "keyHex": f"{win_k_out:064x}",
                                "target": {"id": tgt["id"], "addr": tgt["addr"], "reward": tgt["reward"]},
                                "algo": win_tag,
                                "speed": g_spd,
                                "effSpeed": eff_spd,
                            }
                            self.running = False
                            self.speed = 0
                            self.eff_speed = 0
                        return
                    cand_pt = pt_add(tgt["q_pt"], (cpt[0], SECP_P - cpt[1]))
                    if cand_pt is None:
                        continue
                    need_restore = True
                    b_hit = gpu_resolve_baby(cand_pt[0])
                    if b_hit > 0:
                        for cand_k in (center_sc + b_hit, center_sc - b_hit):
                            if tgt["min_k"] <= cand_k <= tgt["max_k"]:
                                chk = scalar_mul(cand_k)
                                if chk and chk[0] == Qx and chk[1] == Qy:
                                    win_k_out = (tgt["reflectFrom"] - cand_k) if tgt.get("reflectFrom") is not None else cand_k
                                    if persist_bsgs:
                                        self._del_mode_ckpt(ckpt_key)
                                    win_tag = "MEGA_BSGS_QMC" if use_qmc_bsgs else ("MEGA_BSGS_MULTI" if len(orig_targets) > 1 else "MEGA_BSGS")
                                    with self._lock:
                                        self.win_event = {
                                            "keyHex": f"{win_k_out:064x}",
                                            "target": {"id": tgt["id"], "addr": tgt["addr"], "reward": tgt["reward"]},
                                            "algo": win_tag,
                                            "speed": g_spd,
                                            "effSpeed": eff_spd,
                                        }
                                        self.running = False
                                        self.speed = 0
                                        self.eff_speed = 0
                                    return

                # Advance giant cursor
                adv = b_disp * disp_adv_g
                for L in range(n_lanes):
                    cur_lane_giants[L] += adv
                disps_in_blk += b_disp
                for _Li in range(n_lanes):
                    lane_giants_scanned[_Li] += b_disp * lane_gpd

                if use_qmc_bsgs:
                    qmc_b_disp_g = (qmc_b_disp_g + (max(1, (groups * 618033) // 1000000) | 1)) % max(1, groups)
                    cur_k0 = min(orig_targets[0]["max_k"], orig_targets[0]["min_k"] + M + (cur_lane_giants[0] + qmc_b_disp_g * qmc_g_stride) * S)
                else:
                    cur_k0 = min(orig_targets[0]["max_k"], orig_targets[0]["min_k"] + M + cur_lane_giants[0] * S)
                bsgs_prog = (
                    min(0.999, (blk_step + (disps_in_blk / float(max(1, BLK_DISPS)))) / float(max(1, max_num_blks)))
                    if max_num_blks > 1
                    else min(0.999, min(lane_giants_scanned[_Li] / float(max(1, bsgs_lanes[_Li][1]["total_giants"])) for _Li in range(n_lanes)))
                )
                with self._lock:
                    self.speed = g_spd
                    self.eff_speed = eff_spd
                    self.total_scanned += eff_keys
                    self.pending_delta += eff_keys
                    self.last_key_hex = f"{cur_k0:x}"
                    self.range_progress = bsgs_prog

                if max_scan_sec > 0.0 and (time.perf_counter() - scan_start_t) >= max_scan_sec:
                    if not keep_sess_on_done:
                        with self._lock:
                            self.running = False
                            self.speed = 0
                            self.eff_speed = 0
                    return

                # Single-block exact 100.000% finish: avoids overscanning remainder of BLK_DISPS on compact windows!
                if max_num_blks <= 1 and all(lane_giants_scanned[_Li] >= bsgs_lanes[_Li][1]["total_giants"] for _Li in range(n_lanes)):
                    if persist_bsgs:
                        self._del_mode_ckpt(ckpt_key)
                    with self._lock:
                        self.range_wraps += 1
                        self.range_done = True
                        self.range_done_reason = "EXACT_100"
                        self.range_progress = 1.0
                        if not keep_sess_on_done:
                            self.running = False
                            self.speed = 0
                            self.eff_speed = 0
                    return

                # Handle block transition / wrap-around / deterministic exhaustion
                need_reanchor = need_restore
                if disps_in_blk >= BLK_DISPS:
                    blk_step += disps_in_blk // BLK_DISPS
                    disps_in_blk %= BLK_DISPS
                    save_bsgs_ckpt(force=False)
                    if blk_step >= max_num_blks:
                        if persist_bsgs:
                            self._del_mode_ckpt(ckpt_key)
                        with self._lock:
                            self.range_wraps += 1
                            self.range_done = True
                            self.range_done_reason = "EXACT_100"
                            self.range_progress = 1.0
                            if not keep_sess_on_done:
                                self.running = False
                                self.speed = 0
                                self.eff_speed = 0
                        return
                    if use_feistel or use_qmc_bsgs:
                        cur_lane_giants = giants_for_step(blk_step)
                        need_reanchor = True
                if not use_feistel and not use_qmc_bsgs:
                    for L in range(n_lanes):
                        if cur_lane_giants[L] >= bsgs_lanes[L][1]["total_giants"]:
                            cur_lane_giants[L] = 0
                            need_reanchor = True
                    # Check if single/all lanes completed deterministic full pass
                    if all(blk_step >= nb for nb in lane_num_blks) or all(lane_giants_scanned[_Li] >= bsgs_lanes[_Li][1]["total_giants"] for _Li in range(n_lanes)):
                        if persist_bsgs:
                            self._del_mode_ckpt(ckpt_key)
                        with self._lock:
                            self.range_wraps += 1
                            self.range_done = True
                            self.range_done_reason = "EXACT_100"
                            self.range_progress = 1.0
                            if not keep_sess_on_done:
                                self.running = False
                                self.speed = 0
                                self.eff_speed = 0
                        return

                if need_reanchor:
                    if need_restore:
                        activate_giant_tables()
                    upload_giant_anchors(cur_lane_giants)
                    set_scan_args()
        finally:
            save_bsgs_ckpt(force=True)

    def _run_bsgs_loop(self, my_sess, q_pt, min_k, max_k, cfg):
        cl = self.cl
        span = max_k - min_k + 1
        max_m = min(1048576, max(256, int(cfg.get("maxTableSize") or 524288)))
        ideal_m = int(((span >> 1) + 1) ** 0.5) + 1 if span < (1 << 44) else max_m
        M = max(64, min(max_m, ideal_m))
        S = M * 2
        total_giants = (span + S - 1) // S + 1

        bloom, baby_map = self._get_or_build_bsgs_baby(M)
        if self._stop_ev.is_set():
            return
        use_l2_bloom = bool(getattr(self, "bsgs_bloom_buf", None) and self._bsgs_l2_words > 0 and len(bloom) == BLOOM_WORDS + self._bsgs_l2_words)
        if use_l2_bloom:
            cl.clEnqueueWriteBuffer(self.queue, self.bsgs_bloom_buf, 1, 0, len(bloom) * 4, bloom, 0, None, None)
        else:
            cl.clEnqueueWriteBuffer(self.queue, self.bloom_buf, 1, 0, BLOOM_WORDS * 4, bloom, 0, None, None)

        num_threads = self.num_threads
        use_p4_bsgs = (
            self._p4_ready
            and self.p4_s3_bsgs_kernel is not None
            and self._p4_half > 0
            and total_giants >= 4096
        )
        eff_half = min(self._p4_half, 192) if use_p4_bsgs else HALF_STEPS
        eff_steps = eff_half * 2 + 1
        needed_t = (total_giants + eff_steps - 1) // eff_steps
        if needed_t < num_threads:
            num_threads = max(64, ((int(needed_t) + 63) // 64) * 64)
        if use_p4_bsgs and not self._ensure_polaris_buffers(num_threads):
            use_p4_bsgs = False
            eff_half = HALF_STEPS
            eff_steps = STEPS_PER_THREAD
        gpd = num_threads * eff_steps

        # jumpX/Y = -(s+1)*S*G (s=0..eff_half-1), slot eff_half = -gpd*S*G
        sx, sy = scalar_mul(S)
        neg_sg = (sx, SECP_P - sy)
        slots = eff_half + 1
        jx = (c_uint32 * (slots * 8))()
        jy = (c_uint32 * (slots * 8))()
        cur_j = neg_sg
        for s in range(eff_half):
            x8, y8 = int_to_u32x8(cur_j[0]), int_to_u32x8(cur_j[1])
            for i in range(8):
                jx[s * 8 + i] = x8[i]
                jy[s * 8 + i] = y8[i]
            if s + 1 < eff_half:
                cur_j = pt_add(cur_j, neg_sg)
        dx_pt = scalar_mul((gpd * S) % SECP_N)
        neg_disp = (dx_pt[0], SECP_P - dx_pt[1])
        dx8, dy8 = int_to_u32x8(neg_disp[0]), int_to_u32x8(neg_disp[1])
        for i in range(8):
            jx[eff_half * 8 + i] = dx8[i]
            jy[eff_half * 8 + i] = dy8[i]
        if use_p4_bsgs:
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, 0, slots * 32, jx, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, 0, slots * 32, jy, 0, None, None)
            self._p4_last_j_sig = None
        else:
            cl.clEnqueueWriteBuffer(self.queue, self.jX_buf, 1, 0, slots * 32, jx, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.jY_buf, 1, 0, slots * 32, jy, 0, None, None)
            self._last_j_kpd = 0

        neg_stride_pt = scalar_mul((eff_steps * S) % SECP_N)
        neg_stride = (neg_stride_pt[0], SECP_P - neg_stride_pt[1])
        Qx, Qy = q_pt

        def upload_bsgs_anchors(g_start):
            c0_sc = (min_k + M + (g_start + eff_half) * S) % SECP_N
            c0 = scalar_mul(c0_sc)
            pt0 = None if (c0 and Qx == c0[0] and Qy == c0[1]) else pt_add(q_pt, (c0[0], SECP_P - c0[1]))
            pts = batch_advance_points(pt0, neg_stride, num_threads)
            px_arr = (c_uint32 * (num_threads * 8))()
            py_arr = (c_uint32 * (num_threads * 8))()
            for t in range(num_threads):
                pt = pts[t] or (0, 0)
                x8, y8 = int_to_u32x8(pt[0]), int_to_u32x8(pt[1])
                for i in range(8):
                    px_arr[i * num_threads + t] = x8[i]
                    py_arr[i * num_threads + t] = y8[i]
            cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, num_threads * 32, px_arr, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, num_threads * 32, py_arr, 0, None, None)

        giant_base = (total_giants >> 1) if (total_giants > gpd * 4 and not cfg.get("exactStart")) else 0
        wrapped = False
        bsgs_cov_giants = 0
        upload_bsgs_anchors(giant_base)

        g_size = c_size_t(num_threads)
        l_size = c_size_t(64)
        zero_cnt = (c_uint32 * 1)(0)
        hits_buf = (c_uint32 * (1 + MAX_BSGS_HITS * 3))()
        if use_p4_bsgs:
            chunk_sz = 8 if (num_threads >= 4096 and num_threads % 512 == 0) else (16 if num_threads % 1024 == 0 else 1)
            g_inv_b = c_size_t(num_threads // chunk_sz)
            k1, k2, k3 = self.p4_s1_kernel, self.p4_s2_kernel, self.p4_s3_bsgs_kernel
            cl.clSetKernelArg(k1, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(k1, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
            cl.clSetKernelArg(k1, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
            cl.clSetKernelArg(k1, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
            cl.clSetKernelArg(k1, 4, 4, byref(c_uint32(num_threads)))
            cl.clSetKernelArg(k1, 5, 4, byref(c_uint32(eff_half)))
            cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
            cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
            cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
            cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(num_threads)))
            cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(chunk_sz)))
            cl.clSetKernelArg(k3, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(k3, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
            cl.clSetKernelArg(k3, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jX_buf)))
            cl.clSetKernelArg(k3, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_jY_buf)))
            cl.clSetKernelArg(k3, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_prod_buf)))
            cl.clSetKernelArg(k3, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
            cl.clSetKernelArg(k3, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_bloom_buf if use_l2_bloom else self.bloom_buf)))
            cl.clSetKernelArg(k3, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
            cl.clSetKernelArg(k3, 8, 4, byref(c_uint32(num_threads)))
            cl.clSetKernelArg(k3, 9, 4, byref(c_uint32(eff_half)))
            cl.clSetKernelArg(k3, 11, 4, byref(c_uint32((self._bsgs_l2_words - 1) if use_l2_bloom else 0)))
            batch_disps = 2
        else:
            k = self.bsgs_kernel
            cl.clSetKernelArg(k, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(k, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
            cl.clSetKernelArg(k, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.jX_buf)))
            cl.clSetKernelArg(k, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.jY_buf)))
            cl.clSetKernelArg(k, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_bloom_buf if use_l2_bloom else self.bloom_buf)))
            cl.clSetKernelArg(k, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.bsgs_hit_buf)))
            cl.clSetKernelArg(k, 6, 4, byref(c_uint32(num_threads)))
            cl.clSetKernelArg(k, 8, 4, byref(c_uint32(0x7FFFF)))
            batch_disps = 8

        while not self._stop_ev.is_set():
            with self._lock:
                if not self.running or my_sess != self._session_id:
                    return
            t0 = time.perf_counter()
            cl.clEnqueueWriteBuffer(self.queue, self.bsgs_hit_buf, 0, 0, 4, zero_cnt, 0, None, None)
            if use_p4_bsgs:
                for d in range(batch_disps):
                    cl.clEnqueueNDRangeKernel(self.queue, k1, 1, None, byref(g_size), byref(l_size), 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(g_inv_b), byref(l_size), 0, None, None)
                    cl.clSetKernelArg(k3, 10, 4, byref(c_uint32(d)))
                    cl.clEnqueueNDRangeKernel(self.queue, k3, 1, None, byref(g_size), byref(l_size), 0, None, None)
            else:
                for d in range(batch_disps):
                    cl.clSetKernelArg(k, 7, 4, byref(c_uint32(d)))
                    cl.clEnqueueNDRangeKernel(self.queue, k, 1, None, byref(g_size), byref(l_size), 0, None, None)
            cl.clEnqueueReadBuffer(self.queue, self.bsgs_hit_buf, 1, 0, (1 + MAX_BSGS_HITS * 3) * 4, hits_buf, 0, None, None)
            dt = max(1e-4, time.perf_counter() - t0)

            batch_giants = batch_disps * gpd
            g_spd = int(batch_giants / dt)
            eff_keys = batch_giants * S
            eff_spd = int(eff_keys / dt)

            max_bd = 8 if use_p4_bsgs else 32
            if dt < (0.120 if use_p4_bsgs else 0.045) and batch_disps < max_bd:
                batch_disps = min(max_bd, batch_disps + (1 if use_p4_bsgs else 2))
            elif dt > (0.280 if use_p4_bsgs else 0.120) and batch_disps > 1:
                batch_disps = max(1, batch_disps >> 1)

            h_cnt = min(MAX_BSGS_HITS, int(hits_buf[0]))
            for b in range(h_cnt):
                ob = 1 + b * 3
                g_idx = giant_base + int(hits_buf[ob + 2]) * gpd + int(hits_buf[ob]) * eff_steps + int(hits_buf[ob + 1])
                if g_idx > total_giants:
                    continue
                center_sc = min_k + M + g_idx * S
                c_pt = scalar_mul(center_sc % SECP_N)
                cand_pt = None if (c_pt and Qx == c_pt[0] and Qy == c_pt[1]) else pt_add(q_pt, (c_pt[0], SECP_P - c_pt[1]))
                cand_x = 0 if cand_pt is None else cand_pt[0]
                j_hit = baby_map.get(cand_x & 0xFFFFFFFFFFFFFFFF)
                if j_hit is not None:
                    for cand_k in (center_sc + j_hit, center_sc - j_hit):
                        if min_k <= cand_k <= max_k:
                            chk = scalar_mul(cand_k)
                            if chk and chk[0] == Qx and chk[1] == Qy:
                                with self._lock:
                                    self.win_event = {
                                        "keyHex": f"{cand_k:064x}",
                                        "target": {"id": cfg.get("id"), "addr": cfg.get("addr"), "reward": cfg.get("reward")},
                                        "algo": "BSGS_BLOOM",
                                        "speed": g_spd,
                                        "effSpeed": eff_spd,
                                    }
                                    self.running = False
                                    self.speed = 0
                                    self.eff_speed = 0
                                return

            cur_k = min(max_k, min_k + M + (giant_base + batch_giants) * S)
            giant_base += batch_giants
            bsgs_cov_giants += batch_giants
            with self._lock:
                self.speed = g_spd
                self.eff_speed = eff_spd
                self.total_scanned += eff_keys
                self.pending_delta += eff_keys
                self.last_key_hex = f"{cur_k:x}"
                self.range_progress = min(0.999, bsgs_cov_giants / float(max(1, total_giants)))

            if bsgs_cov_giants >= total_giants:
                with self._lock:
                    self.range_wraps += 1
                    self.range_done = True
                    self.range_done_reason = "EXACT_100"
                    self.range_progress = 1.0
                    self.running = False
                    self.speed = 0
                    self.eff_speed = 0
                return

            if giant_base >= total_giants:
                if not wrapped:
                    wrapped = True
                    giant_base = 0
                    upload_bsgs_anchors(0)
                else:
                    with self._lock:
                        self.range_wraps += 1
                        self.range_done = True
                        self.range_done_reason = "EXACT_100"
                        self.range_progress = 1.0
                        self.running = False
                        self.speed = 0
                        self.eff_speed = 0
                    return

    # ==================== GPU BATCHED-AFFINE KANGAROO / RHO HERD INITIALIZER ====================
    def _gpu_init_herd(self, base_pt, step_pt, d0_int, step_d_int, count, dst_offset, total_kangs, herd_meta, k3s_threads=0):
        """Initializes `count` kangaroos P[j]=base_pt+j*step_pt directly in GPU VRAM in ~3-12ms (1000x faster than CPU!)."""
        if count <= 0:
            return True
        use_3s_add = bool(k3s_threads > 0 and self.p4_kinit_add_3s_kernel)
        if not (self.p4_kinit_dx_kernel and (self.p4_kinit_add_3s_kernel if use_3s_add else self.p4_kinit_add_kernel) and self.p4_s2_kernel and self._kinit_tbl_buf and self._kinit_tot_buf):
            return False
        # v237 Chunked GPU herd init: supports unlimited herd sizes (e.g. 4.72M+ kangaroos!) in <=524,288 GPU-batched slices.
        if count > 524288:
            cur_base = base_pt
            cur_d0 = d0_int
            cur_dst = dst_offset
            rem = count
            step_512k = None
            while rem > 0:
                sub = min(524288, rem)
                if not self._gpu_init_herd(cur_base, step_pt, cur_d0, step_d_int, sub, cur_dst, total_kangs, herd_meta, k3s_threads=k3s_threads):
                    return False
                rem -= sub
                if rem > 0:
                    if step_512k is None:
                        step_512k = step_pt
                        for _ in range(19):  # 2^19 = 524,288
                            step_512k = pt_add(step_512k, step_512k)
                    cur_base = pt_add(cur_base, step_512k)
                    if cur_base is None:
                        return False
                    cur_d0 += sub * step_d_int
                    cur_dst += sub
            return True
        base_off = pt_add(base_pt, self._kinit_off_pt)
        if base_off is None:
            return False
        cl = self.cl
        n_lo = min(count, 512)
        n_hi = (count + 511) >> 9
        a_pts = batch_advance_points(base_off, step_pt, n_lo)
        step512 = step_pt
        for _ in range(9):
            step512 = pt_add(step512, step512)
        b_pts = batch_advance_points(self._kinit_neg_off_pt, step512, n_hi)

        tbl = (c_uint32 * (2048 * 16))()
        for j_lo, pt in enumerate(a_pts):
            x8, y8 = int_to_u32x8(pt[0]), int_to_u32x8(pt[1])
            off = j_lo * 16
            for w in range(8):
                tbl[off + w] = x8[w]
                tbl[off + 8 + w] = y8[w]
        for j_hi, pt in enumerate(b_pts):
            x8, y8 = int_to_u32x8(pt[0]), int_to_u32x8(pt[1])
            off = (512 + j_hi) * 16
            for w in range(8):
                tbl[off + w] = x8[w]
                tbl[off + 8 + w] = y8[w]
        cl.clEnqueueWriteBuffer(self.queue, self._kinit_tbl_buf, 1, 0, (512 + n_hi) * 64, tbl, 0, None, None)

        if not use_3s_add:
            MASK256 = (1 << 256) - 1
            meta = (c_uint32 * 16)()
            d0_u = int_to_u32x8(d0_int & MASK256)
            sd_u = int_to_u32x8(step_d_int & MASK256)
            for w in range(8):
                meta[w] = d0_u[w]
                meta[8 + w] = sd_u[w]
            cl.clEnqueueWriteBuffer(self.queue, self._kinit_meta_buf, 1, 0, 64, meta, 0, None, None)

        kdx = self.p4_kinit_dx_kernel
        k2 = self.p4_s2_kernel
        kadd = self.p4_kinit_add_3s_kernel if use_3s_add else self.p4_kinit_add_kernel
        l_sz = c_size_t(64)
        j_base = 0
        while j_base < count:
            slice_cnt = min(65536, count - j_base)
            chunk_sz = 8 if slice_cnt >= 4096 else 16
            align = chunk_sz * 64
            n_pad = min(65536, ((slice_cnt + align - 1) // align) * align)
            if n_pad < slice_cnt:
                n_pad = 65536
                chunk_sz = 8
            g_pad = c_size_t(n_pad)
            g_inv = c_size_t(n_pad // chunk_sz)

            cl.clSetKernelArg(kdx, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tbl_buf)))
            cl.clSetKernelArg(kdx, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(kdx, 2, 4, byref(c_uint32(n_pad)))
            cl.clSetKernelArg(kdx, 3, 4, byref(c_uint32(slice_cnt)))
            cl.clSetKernelArg(kdx, 4, 4, byref(c_uint32(j_base)))
            cl.clEnqueueNDRangeKernel(self.queue, kdx, 1, None, byref(g_pad), byref(l_sz), 0, None, None)

            cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tmp_buf)))
            cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
            cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(n_pad)))
            cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(chunk_sz)))
            cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(g_inv), byref(l_sz), 0, None, None)

            if use_3s_add:
                cl.clSetKernelArg(kadd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tbl_buf)))
                cl.clSetKernelArg(kadd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
                cl.clSetKernelArg(kadd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
                cl.clSetKernelArg(kadd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
                cl.clSetKernelArg(kadd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
                cl.clSetKernelArg(kadd, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
                cl.clSetKernelArg(kadd, 6, 4, byref(c_uint32(n_pad)))
                cl.clSetKernelArg(kadd, 7, 4, byref(c_uint32(slice_cnt)))
                cl.clSetKernelArg(kadd, 8, 4, byref(c_uint32(j_base)))
                cl.clSetKernelArg(kadd, 9, 4, byref(c_uint32(dst_offset)))
                cl.clSetKernelArg(kadd, 10, 4, byref(c_uint32(k3s_threads)))
                cl.clSetKernelArg(kadd, 11, 4, byref(c_uint32(herd_meta)))
            else:
                cl.clSetKernelArg(kadd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tbl_buf)))
                cl.clSetKernelArg(kadd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
                cl.clSetKernelArg(kadd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_meta_buf)))
                cl.clSetKernelArg(kadd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
                cl.clSetKernelArg(kadd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
                cl.clSetKernelArg(kadd, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
                cl.clSetKernelArg(kadd, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
                cl.clSetKernelArg(kadd, 7, 4, byref(c_uint32(n_pad)))
                cl.clSetKernelArg(kadd, 8, 4, byref(c_uint32(slice_cnt)))
                cl.clSetKernelArg(kadd, 9, 4, byref(c_uint32(j_base)))
                cl.clSetKernelArg(kadd, 10, 4, byref(c_uint32(dst_offset)))
                cl.clSetKernelArg(kadd, 11, 4, byref(c_uint32(total_kangs)))
                cl.clSetKernelArg(kadd, 12, 4, byref(c_uint32(herd_meta)))
            cl.clEnqueueNDRangeKernel(self.queue, kadd, 1, None, byref(g_pad), byref(l_sz), 0, None, None)
            j_base += slice_cnt
        cl.clFinish(self.queue)
        return True

    def _respawn_k3s_kang(self, kid, k_threads, pt, herd_meta, use_160=False, keep_bufs=None):
        """Enqueues async Wave64 AoSoA64 VRAM teleport for a merged dead-clone `kid` (caller flushes once via clFinish!)."""
        if pt is None:
            return False
        cl = self.cl
        step = kid // k_threads
        tid = kid % k_threads
        wave_id = tid >> 6
        lane = tid & 63
        num_waves = k_threads >> 6
        b = (((step * num_waves + wave_id) * 4) << 6) | lane
        x8 = int_to_u32x8(pt[0])
        y8 = int_to_u32x8(pt[1])
        blk = 0 if keep_bufs is not None else 1
        # Pack all 4 (x, y) uint2 pairs + zero_d + zero_d4 + herd_meta into persistent ctypes buffers until clFinish!
        px_arr = (c_uint32 * 8)(*x8)
        py_arr = (c_uint32 * 8)(*y8)
        zero_d = (c_uint32 * 4)(0, 0, 0, 0)
        zero_d4 = (c_uint32 * 1)(0)
        hm = (c_uint32 * 1)(herd_meta & 0x3F)
        if keep_bufs is not None:
            keep_bufs.extend((px_arr, py_arr, zero_d, zero_d4, hm))
        px_base = ctypes.addressof(px_arr)
        py_base = ctypes.addressof(py_arr)
        for chunk in range(4):
            off_b = (b + chunk * 64) * 8
            cl.clEnqueueWriteBuffer(self.queue, self.kangX_buf, blk, off_b, 8, c_void_p(px_base + chunk * 8), 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.kangY_buf, blk, off_b, 8, c_void_p(py_base + chunk * 8), 0, None, None)
        cl.clEnqueueWriteBuffer(self.queue, self.kangD_buf, blk, kid * 16, 16, zero_d, 0, None, None)
        if use_160 and self._k3s_d4_buf:
            cl.clEnqueueWriteBuffer(self.queue, self._k3s_d4_buf, blk, kid * 4, 4, zero_d4, 0, None, None)
        cl.clEnqueueWriteBuffer(self.queue, self.kangH_buf, blk, kid * 4, 4, hm, 0, None, None)
        return True

    # ==================== NATIVE OPENCL UNIVERSAL TAME-DP POOL (v249 — EUROCRYPT 2018: S * T^2 = W) ====================
    def start_universal_tame_pool(self, cfg):
        """Starts the Universal Tame-DP Pool engine (target/slider/intensity-independent Tame DPs + 100% Wild / Dual / 100% Tame roles)."""
        if not self.ready or not self.kang_kernel:
            return {"ok": False, "error": self.error or "OpenCL Evrensel Tame-DP motoru hazır değil"}
        self.stop()
        self._release_split_bsgs_bufs()
        self._gpu_anchor = None

        role = str(cfg.get("role") or "DUAL").upper()
        raw_targets = cfg.get("targets") if isinstance(cfg.get("targets"), list) and len(cfg.get("targets")) > 0 else [cfg]
        targets = []
        seen_ids = set()
        for rt in raw_targets:
            if len(targets) >= 32:
                break
            pub_hex = rt.get("pubHex") or rt.get("pub") or rt.get("pubKey") or ""
            q_pt = parse_pubkey_hex(pub_hex) if pub_hex else None
            if not q_pt:
                if role == "TAME" and len(raw_targets) == 1:
                    # Offline Universal Tame Pool builder doesn't require a target pubkey!
                    q_pt = (GX, GY)
                else:
                    continue
            min_k = max(1, int(str(rt.get("start", "1")).replace("0x", ""), 16))
            max_k = min(SECP_N - 1, int(str(rt.get("end", "1")).replace("0x", ""), 16))
            if max_k <= min_k:
                continue
            tid_str = str(rt.get("id") or len(targets))
            if tid_str in seen_ids:
                continue
            seen_ids.add(tid_str)
            targets.append({
                "id": rt.get("id") or tid_str,
                "addr": rt.get("addr") or "",
                "reward": rt.get("reward") or "",
                "pubHex": pub_hex,
                "q_pt": q_pt,
                "min_k": min_k,
                "max_k": max_k,
                "span": max_k - min_k + 1,
                "solved": rt.get("solved"),
                "status": rt.get("status"),
            })
        if not targets:
            return {"ok": False, "error": "Geçersiz açık anahtar (pubHex) veya aralık"}

        intensity = str(cfg.get("intensity", "HIGH")).upper()
        min_span = min(t["span"] for t in targets)
        raw_span_bits = max(2, min_span.bit_length())
        puz_bits_cfg = int(cfg.get("puzzleBits") or 0)
        if not puz_bits_cfg and len(targets) == 1:
            puz_bits_cfg = targets[0]["max_k"].bit_length()
        if cfg.get("poolBits"):
            pool_bits = int(cfg["poolBits"])
        elif puz_bits_cfg >= raw_span_bits and (puz_bits_cfg - raw_span_bits) <= 4:
            # Slider crop >= 6.25% of puzzle -> snap to canonical puzzle bit-width so 100% of Universal Tame DPs stay reusable!
            pool_bits = puz_bits_cfg
        else:
            pool_bits = raw_span_bits
        pool_bits, _, _, _, _, canon_dp = self._utame_canonical_params(pool_bits, cfg.get("dpBits"))

        can_k3s = bool(
            self.p4_kang3s_fwd_kernel
            and self.p4_kang3s_bwd_kernel
            and self.p4_s2_kernel
            and self.p4_kinit_add_3s_kernel
            and self._k3s_jdist4_buf
            and self._pk_prod_buf
            and self._kinit_tot_buf
            and pool_bits <= 175
        )
        if can_k3s:
            k_threads, k_per = self._k3s_geom_for_intensity(intensity, pool_bits)
            alloc_k, alloc_t = self._ensure_kang_buffers(k_threads * k_per, k_threads)
            max_kt = max(1024, ((alloc_k // k_per) // 256) * 256)
            k_threads = min(k_threads, max_kt, (alloc_t // 256) * 256)
        else:
            kmap = {"LOW": 1024, "MEDIUM": 2048, "HIGH": 4096, "ULTRA": 6144, "MAX": 8192}
            k_threads = kmap.get(intensity, 4096)
            k_per = 64 if (self.p4_kang_v3_kernel and self._pk_prod_buf and self._max_kangs >= 524288 and pool_bits >= 56) else KANG_PER_THREAD

        is_multi = (len(targets) > 1 and role != "TAME")
        mode_name = "UTAME_RHO" if is_multi else "UTAME_POOL"
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = mode_name
            self.win_event = None
            self.pending_delta = 0
            self.pending_traps = []
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.last_key_hex = ""
            self.lv_stage = f"UTAME_{role}"
            self.active_target_id = targets[0]["id"] if not is_multi else "+".join(str(t["id"]) for t in targets[:5]) + (f"+({len(targets) - 5})" if len(targets) > 5 else "")
            self.active_target_count = len(targets) if is_multi else 1
            self.bsgs_table_size = 0
            self.bsgs_stride = 0
            self.bsgs_vram_mb = 0
            self._ocl_trap_count = 0
            self._amgm_phase = ""
            self._amgm_switches = 0
            self.utame_count = 0
            self.uwild_count = 0
            self.utame_dp_bits = canon_dp
            self.utame_pool_bits = pool_bits
            self.utame_role = role
            self.utame_file = f"utame_b{pool_bits}_sidon115_dp{canon_dp}.dpbin"
            self.alloc_summary = f"Evrensel Tame-DP (B={pool_bits}b · {role} · DP={canon_dp})"
        self._stop_ev.clear()

        if not is_multi:
            t0 = targets[0]
            ut_cfg = dict(cfg)
            ut_cfg["id"] = t0["id"]
            ut_cfg["addr"] = t0["addr"]
            ut_cfg["reward"] = t0["reward"]
            ut_cfg["useUtame"] = True
            ut_cfg["poolBits"] = pool_bits
            ut_cfg["jumpMode"] = "SIDON_B2"
            ut_cfg["pureTwoHerd"] = True
            ut_cfg["role"] = role
            self._thread = threading.Thread(
                target=self._run_kang_loop,
                args=(my_sess, t0["q_pt"], t0["min_k"], t0["max_k"], k_threads, k_per, ut_cfg),
                daemon=True,
            )
        else:
            rho_targets = [
                {"id": t["id"], "addr": t["addr"], "reward": t["reward"], "pt": t["q_pt"], "min": t["min_k"], "max": t["max_k"]}
                for t in targets[:32]
            ]
            ut_rho_cfg = dict(cfg)
            ut_rho_cfg["rhoMode"] = "SOTA_SHARED"
            ut_rho_cfg["useUtame"] = True
            ut_rho_cfg["poolBits"] = pool_bits
            ut_rho_cfg["role"] = role
            self._thread = threading.Thread(
                target=self._run_rho_loop,
                args=(my_sess, rho_targets, k_threads, k_per, ut_rho_cfg),
                daemon=True,
            )
        self._thread.start()
        return {
            "ok": True,
            "mode": mode_name,
            "poolBits": pool_bits,
            "dpBits": canon_dp,
            "role": role,
            "kangs": k_threads * k_per,
            "kPerThread": k_per,
            "targets": [str(t["id"]) for t in targets],
            "device": self.device_name,
            "sessionId": my_sess,
        }

    # ==================== NATIVE OPENCL KANGAROO (0-BARRIER SOTA 3-HERD) ====================
    def start_kangaroo(self, cfg):
        if not self.ready or not self.kang_kernel:
            return {"ok": False, "error": self.error or "OpenCL Kangaroo hazır değil"}
        self.stop()
        self._release_split_bsgs_bufs()
        q_pt = parse_pubkey_hex(cfg.get("pubHex") or "")
        if not q_pt:
            return {"ok": False, "error": "Geçersiz açık anahtar"}
        min_k = max(1, int(str(cfg.get("start", "1")).replace("0x", ""), 16))
        max_k = min(SECP_N - 1, int(str(cfg.get("end", "1")).replace("0x", ""), 16))
        if max_k <= min_k:
            return {"ok": False, "error": "Geçersiz aralık"}
        span_bits = max(2, (max_k - min_k).bit_length())
        intensity = str(cfg.get("intensity", "HIGH")).upper()
        can_k3s = bool(
            self.p4_kang3s_fwd_kernel
            and self.p4_kang3s_bwd_kernel
            and self.p4_s2_kernel
            and self.p4_kinit_add_3s_kernel
            and self._k3s_jdist4_buf
            and self._pk_prod_buf
            and self._kinit_tot_buf
            and span_bits <= 230
        )
        if can_k3s:
            k_threads, k_per = self._k3s_geom_for_intensity(intensity, span_bits)
            alloc_k, alloc_t = self._ensure_kang_buffers(k_threads * k_per, k_threads)
            max_kt = max(1024, ((alloc_k // k_per) // 256) * 256)
            k_threads = min(k_threads, max_kt, (alloc_t // 256) * 256)
        else:
            kmap = {"LOW": 1024, "MEDIUM": 2048, "HIGH": 4096, "ULTRA": 6144, "MAX": 8192}
            k_threads = kmap.get(intensity, 4096)
            k_per = 64 if (self.p4_kang_v3_kernel and self._pk_prod_buf and self._max_kangs >= 524288 and span_bits >= 56) else KANG_PER_THREAD
            if span_bits <= 46 and k_threads > 1024:
                k_threads = 1024
            elif span_bits <= 50 and k_threads > 2048:
                k_threads = 2048
            elif span_bits <= 55 and k_threads > 4096:
                k_threads = 4096
            elif span_bits <= 59 and k_threads > 8192:
                k_threads = 8192
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = "KANGAROO"
            self.win_event = None
            self.pending_delta = 0
            self.pending_traps = []
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.active_target_id = cfg.get("id")
            self.active_target_count = 1
            self._amgm_phase = ""
            self._amgm_switches = 0
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run_kang_loop, args=(my_sess, q_pt, min_k, max_k, k_threads, k_per, cfg), daemon=True)
        self._thread.start()
        return {"ok": True, "mode": "KANGAROO", "kangs": k_threads * k_per, "kPerThread": k_per, "device": self.device_name, "sessionId": my_sess}

    def _run_kang_loop(self, my_sess, q_pt, min_k, max_k, k_threads, k_per, cfg):
        cl = self.cl
        total_kangs = k_threads * k_per
        span = max_k - min_k
        mid = (min_k + max_k) >> 1
        span_bits = max(2, span.bit_length())
        kang_budget_factor = max(0.5, min(5.0, float(cfg.get("autoBudgetFactor") or 2.0)))
        kang_budget_steps = max(total_kangs, (math.isqrt(max(1, span + 1)) * int(round(kang_budget_factor * 1000))) // 1000)
        kang_sess_steps = 0
        kang_budget_next = kang_budget_steps
        # POLARIS-SOTA-160 (v230): J256 Golden-Sidon Equivalence-Class (±J, P~-P) + 160-bit signed Δd!
        # Diffusion-matched mean_j = 2.8 * W^(3/4)/sqrt(M) + 50% Tame + 0-mirror Wild -> K ~ 1.47*sqrt(W) (~30% fewer ops!)
        # Auto-falls back to DRIFT-3S (+J) if span_bits > 175 or caller explicitly requests sotaNeg=False.
        use_sota_neg = 1 if (cfg.get("sotaNeg", True) and span_bits <= 175) else 0
        j_scale = float(cfg.get("jumpScale") or 0.50)
        j_mode = str(cfg.get("jumpMode") or "EXP15").upper()
        prior_mode = str(cfg.get("priorMode") or "UNIFORM").upper()
        is_sidon_b2 = j_mode in ("SIDON_B2", "SIDON_MIXED")
        if (j_mode == "SOTA_UNIFORM" or is_sidon_b2) and not cfg.get("jumpScale"):
            j_scale = 0.50
        elif j_mode == "LEVY_PARETO" and not cfg.get("jumpScale"):
            j_scale = 0.50
        can_sota160 = bool(
            use_sota_neg
            and self.p4_kang3s_fwd_sota160_kernel
            and self.p4_kang3s_bwd_sota160_kernel
            and self.p4_s2_kernel
            and self.p4_kinit_add_3s_kernel
            and self._k3s_jdist4_buf
            and self._k3s_d4_buf
            and self._pk_prod_buf
            and self._kinit_tot_buf
            and k_per in (16, 32, 64)
            and k_threads >= 1024
            and k_threads % 256 == 0
        )
        n_jumps = 256 if can_sota160 else 64
        use_utame = bool(cfg.get("useUtame") and use_sota_neg and can_sota160)
        utame_pool_bits = 0
        utame_canon_span = span
        utame_canon_half = max(1, span >> 1)
        utame_dp_canon = None
        if use_utame:
            is_sidon_b2 = True
            utame_pool_bits, utame_canon_span, utame_canon_half, _, mean_j, utame_dp_canon = self._utame_canonical_params(
                int(cfg.get("poolBits") or span_bits), cfg.get("dpBits")
            )
        elif use_sota_neg:
            # Exact continuous diffusion scaling: mean_j = c_diff * W^(3/4) / sqrt(M) -> sigma/Delta_Tame = c*sqrt(K) (scale-invariant!)
            # v236 SIDON_B2 optimal diffusion scale c_diff = 2.2 (proven +5.54 sigma / 0 4-cycles at #140 scale!)
            c_diff = float(cfg.get("sotaDiffScale") or (2.2 if is_sidon_b2 else 2.8))
            exp_j = 0.75 * math.log2(float(max(4, span))) - 0.5 * math.log2(float(max(1, total_kangs)))
            mean_j = max(16, int((2.0 ** min(116.0, exp_j)) * c_diff))
            mean_j = min(mean_j, max(64, span >> 3), (1 << 118))
        elif span_bits < 100:
            mean_j = max(16, int((span ** 0.5) * j_scale))
            mean_j = min(mean_j, max(64, span >> 3), (1 << 118))
        else:
            mean_j = max(16, int((1 << (span_bits // 2)) * j_scale))
            mean_j = min(mean_j, max(64, span >> 3), (1 << 118))
        if is_sidon_b2:
            jumps = self._build_sidon_b2_jumps(mean_j, n_jumps)
        else:
            if j_mode == "SOTA_UNIFORM":
                # Golden-Sidon low-discrepancy weights in [0.15 .. 1.85]*mean_j (kept intact for legacy _sota115 DP cache!)
                phi = 0.6180339887498949
                raw_w = [max(1, int(round((0.15 + 1.70 * (((i + 1) * phi) % 1.0)) * 100000.0))) for i in range(n_jumps)]
            elif j_mode == "LEVY_PARETO":
                # Heavy-tail truncated Levy-Flight / Pareto (alpha=1.45): dense local jumps + power-law tail
                raw_w = [max(1, int(round((0.08 + 0.42 * (((1.0 - (i + 0.5) / (n_jumps + 1.5)) ** (-1.0 / 1.45)) - 1.0)) * 10000.0))) for i in range(n_jumps)]
            elif j_mode == "UNIFORM":
                raw_w = [max(1, int(round((0.05 + 1.90 * (i / max(1, n_jumps - 1))) * 1000.0))) for i in range(n_jumps)]
            elif j_mode == "EXP6":
                raw_w = [max(1, int(round((2.0 ** (i * 6.0 / max(1, n_jumps - 1))) * 64.0))) for i in range(n_jumps)]
            elif j_mode == "EXP10":
                raw_w = [max(1, int(round((2.0 ** (i * 10.0 / max(1, n_jumps - 1))) * 32.0))) for i in range(n_jumps)]
            else:
                raw_w = [max(1, int(round((2.0 ** (i * 15.0 / max(1, n_jumps - 1))) * 16.0))) for i in range(n_jumps)]
            sum_w = sum(raw_w)
            _sf_st = (0x51D04256A11E9E37 ^ (mean_j & MASK64) ^ ((mean_j >> 64) & MASK64)) & MASK64
            for _ch in j_mode:
                _sf_st = ((_sf_st * 1315423911) ^ ord(_ch) ^ 0xA0761D6478BD642F) & MASK64
            def _sf_u64():
                nonlocal _sf_st
                _sf_st = (_sf_st + 0x9E3779B97F4A7C15) & MASK64
                z = _sf_st
                z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
                z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
                return z ^ (z >> 31)
            jumps = []
            seen_j = set()
            for i in range(n_jumps):
                base_j = max(1, (raw_w[i] * mean_j * n_jumps) // sum_w)
                if use_sota_neg and base_j >= 32:
                    # v245 Sidon 128-bit micro-jitter (±3.1%): preserves exact jump profile while destroying 100% of J_a+J_b=J_c+J_d lattice cycles!
                    jit_half = max(1, base_j >> 5)
                    r128 = (_sf_u64() << 64) | _sf_u64()
                    jv = max(1, base_j - jit_half + (r128 % (2 * jit_half + 1)))
                    while jv in seen_j:
                        jv += 1
                else:
                    jv = base_j
                    if jv > 1 and (jv & 1) == 0:
                        jv |= 1
                    while jv in seen_j:
                        jv += 2
                seen_j.add(jv)
                jumps.append(jv)

        kjx = (c_uint32 * (n_jumps * 8))()
        kjy = (c_uint32 * (n_jumps * 8))()
        kjd = (c_uint32 * (n_jumps * 8))()
        kjd4 = (c_uint32 * (n_jumps * 4))()
        for i in range(n_jumps):
            jp = scalar_mul(jumps[i])
            x8, y8, d8 = int_to_u32x8(jp[0]), int_to_u32x8(jp[1]), int_to_u32x8(jumps[i])
            for w in range(8):
                kjx[i * 8 + w] = x8[w]
                kjy[i * 8 + w] = y8[w]
                kjd[i * 8 + w] = d8[w]
            for w in range(4):
                kjd4[i * 4 + w] = d8[w]
        cl.clEnqueueWriteBuffer(self.queue, self.kJX_buf, 1, 0, n_jumps * 32, kjx, 0, None, None)
        cl.clEnqueueWriteBuffer(self.queue, self.kJY_buf, 1, 0, n_jumps * 32, kjy, 0, None, None)
        cl.clEnqueueWriteBuffer(self.queue, self.kJD_buf, 1, 0, n_jumps * 32, kjd, 0, None, None)
        use_k3s = bool(
            self.p4_kang3s_fwd_kernel
            and self.p4_kang3s_bwd_kernel
            and self.p4_s2_kernel
            and self.p4_kinit_add_3s_kernel
            and self._k3s_jdist4_buf
            and self._pk_prod_buf
            and self._kinit_tot_buf
            and k_per in (16, 32, 64)
            and k_threads >= 1024
            and k_threads % 256 == 0
            and max(jumps) < (1 << 120)
        )
        if use_k3s:
            cl.clEnqueueWriteBuffer(self.queue, self._k3s_jdist4_buf, 1, 0, n_jumps * 16, kjd4, 0, None, None)

        # SOTA 3-Herd: Q' = Q - mid*G (role: DUAL/MIXED, TAME, or WILD)
        mid_pt = scalar_mul(mid)
        q_prime = pt_add(q_pt, (mid_pt[0], SECP_P - mid_pt[1]))
        if q_prime is None:
            # Key is exactly the interval midpoint (Q == mid*G): nothing to hunt.
            with self._lock:
                self.win_event = {
                    "keyHex": f"{mid:064x}",
                    "target": {"id": cfg.get("id"), "addr": cfg.get("addr"), "reward": cfg.get("reward")},
                    "algo": "KANGAROO_OPENCL",
                    "speed": 0,
                }
                self.running = False
                self.speed = 0
            return
        q_prime_neg = (q_prime[0], SECP_P - q_prime[1])

        pure_two_herd = bool(use_sota_neg and (cfg.get("pureTwoHerd") or is_sidon_b2))
        role = str(cfg.get("role") or "DUAL").upper()
        half_span = utame_canon_half if use_utame else max(1, span >> 1)

        # Persistent DP Store (loaded BEFORE herd sizing so v251 AM-GM Bang-Singular knows exact preloaded Tame vs Wild DP balance!)
        _kang_id_raw = cfg.get("id")
        _kang_is_solved = self._is_solved_target(_kang_id_raw, cfg)
        if not _kang_is_solved and (not _kang_id_raw or not str(_kang_id_raw).strip().isdigit()):
            _kang_is_solved = (max_k.bit_length() in self._solved_ids)
        persist_dp = bool(cfg.get("persistDp", True)) and not _kang_is_solved
        if use_utame and utame_dp_canon is not None:
            dp_bits = utame_dp_canon
        else:
            min_dp_cpu = max(6, total_kangs.bit_length() - 9)
            opt_dp = int(math.floor(0.5 * span_bits - math.log2(max(1, total_kangs)) - 3.5))
            dp_bits = max(min_dp_cpu, min(24, opt_dp))
            if cfg.get("dpBits"):
                dp_bits = max(4, min(40, int(cfg["dpBits"])))
        dp_cache_path = None
        utame_path = None
        uwild_path = None
        loaded_tame_dps = {}
        loaded_wild_dps = {}

        def _load_dpbin_into(fpath, dst_tame, dst_wild, only_herd=None):
            if not fpath or not os.path.isfile(fpath):
                return 0
            with open(fpath, "rb") as fdp:
                raw = fdp.read()
            mv = memoryview(raw)
            n_rec = len(mv) // 65
            _fb = int.from_bytes
            loaded = 0
            for ri in range(n_rec):
                off = ri * 65
                iw = mv[off]
                if only_herd is not None and iw != only_herd:
                    continue
                xv = _fb(mv[off + 1:off + 33], "big")
                dv = _fb(mv[off + 33:off + 65], "big")
                if (dv >> 255) == 1:
                    dv -= (1 << 256)
                if iw == 0:
                    if xv not in dst_tame:
                        dst_tame[xv] = dv
                        loaded += 1
                else:
                    if xv not in dst_wild:
                        dst_wild[xv] = dv
                        loaded += 1
            return loaded

        if use_utame:
            # v249 Universal Tame-DP Pool: target/slider/intensity-independent Tame file + target-specific Wild file!
            try:
                custom_ut = cfg.get("utamePath")
                if custom_ut:
                    utame_path = str(custom_ut)
                    os.makedirs(os.path.dirname(os.path.abspath(utame_path)), exist_ok=True)
                elif bool(cfg.get("persistDp", True)) and (not _kang_is_solved or (role == "TAME" and utame_pool_bits >= 60)):
                    dp_dir = self._dp_cache_dir()
                    os.makedirs(dp_dir, exist_ok=True)
                    utame_path = os.path.join(dp_dir, f"utame_b{utame_pool_bits}_sidon115_dp{dp_bits}.dpbin")
                    self._utame_seed_from_legacy(dp_dir, utame_pool_bits, dp_bits, utame_path)
                    if role != "TAME" and not _kang_is_solved:
                        safe_id = "".join(ch for ch in str(cfg.get("id") or "custom") if ch.isalnum() or ch in ("_", "-"))[:24] or "custom"
                        uwild_path = os.path.join(dp_dir, f"uwild_{safe_id}_{mid:x}_b{utame_pool_bits}_sidon115_dp{dp_bits}.dpbin")
                n_ut = _load_dpbin_into(utame_path, loaded_tame_dps, loaded_wild_dps, only_herd=0)
                n_uw = _load_dpbin_into(uwild_path, loaded_tame_dps, loaded_wild_dps, only_herd=1)
                if n_ut > 0 or n_uw > 0:
                    print(f"[SiriuS Evrensel Tame-DP] Loaded {n_ut:,} Universal Tame DPs ({n_ut * (1 << dp_bits):,} implicit pts) + {n_uw:,} Wild DPs [B={utame_pool_bits}b, dp={dp_bits}]", flush=True)
            except Exception as ex:
                print(f"[SiriuS Evrensel Tame-DP] Load warning: {ex}", flush=True)
        elif persist_dp:
            try:
                dp_dir = self._dp_cache_dir()
                os.makedirs(dp_dir, exist_ok=True)
                safe_id = "".join(ch for ch in str(cfg.get("id") or "custom") if ch.isalnum() or ch in ("_", "-"))[:24] or "custom"
                if is_sidon_b2:
                    j_tag = "_sidon115"
                elif use_sota_neg:
                    j_tag = "_sota115sf" if j_mode == "SOTA_UNIFORM" else ("_levysf" if (j_mode == "LEVY_PARETO" or prior_mode != "UNIFORM") else "_sf")
                else:
                    j_tag = "_sota115" if j_mode == "SOTA_UNIFORM" else ("_levy" if (j_mode == "LEVY_PARETO" or prior_mode != "UNIFORM") else "")
                m_tag = f"_m{total_kangs // 1024}k" if (use_sota_neg and total_kangs > 589824) else ""
                dp_cache_path = os.path.join(dp_dir, f"kang_{safe_id}_{min_k:x}_{max_k:x}{j_tag}{m_tag}_dp{dp_bits}.dpbin")
                n_ld = _load_dpbin_into(dp_cache_path, loaded_tame_dps, loaded_wild_dps)
                if n_ld > 0:
                    print(f"[SiriuS Kangaroo DP] Loaded {len(loaded_tame_dps)} Tame + {len(loaded_wild_dps)} Wild DPs from {os.path.basename(dp_cache_path)}")
            except Exception as ex:
                print(f"[SiriuS Kangaroo DP] Load warning: {ex}")

        # v251 Pontryagin / AM-GM Optimal Bang-Singular Herd Control:
        # d/dt [T(t)*W(t)] = T(t) + p_T(t)*(W(t) - T(t)) -> 0T/100W while T > W, 100T/0W while W > T, then seamless 50T/50W Singular Arc!
        # Cold Start (0 preloaded) remains exact 50T/50W global optimum; Warm/Imbalanced pools cut steps up to -26.4% (verified on RX 580).
        amgm_enabled = bool(cfg.get("amgmAutoBalance", True))
        amgm_phase = None
        amgm_switches = 0
        eff_role = role
        if (
            role == "DUAL"
            and amgm_enabled
            and use_sota_neg
            and pure_two_herd
            and use_k3s
            and (k_per % 2 == 0)
            and self.p4_kinit_dx_kernel
        ):
            n_lt = len(loaded_tame_dps)
            n_lw = len(loaded_wild_dps)
            if n_lt >= 32 and n_lt > int(n_lw * 1.25) and (n_lt - n_lw) >= 32:
                eff_role = "WILD"
                amgm_phase = "TO_DUAL_FROM_WILD"
                print(f"[SiriuS AM-GM Bang-Singular] Tame surplus ({n_lt:,}T vs {n_lw:,}W) -> Phase 1: 0T/100W Wild Catch-Up until W >= T", flush=True)
            elif n_lw >= 32 and n_lw > int(n_lt * 1.25) and (n_lw - n_lt) >= 32:
                eff_role = "TAME"
                amgm_phase = "TO_DUAL_FROM_TAME"
                print(f"[SiriuS AM-GM Bang-Singular] Wild surplus ({n_lw:,}W vs {n_lt:,}T) -> Phase 1: 100T/0W Tame Catch-Up until T >= W", flush=True)

        if eff_role == "TAME":
            tame_cnt = total_kangs
            wild_cnt = 0
            w1_cnt = 0
            w2_cnt = 0
        elif eff_role == "WILD":
            tame_cnt = 0
            wild_cnt = total_kangs
            w1_cnt = wild_cnt if pure_two_herd else (wild_cnt // 2)
            w2_cnt = wild_cnt - w1_cnt
        else:
            # v236 SIDON_B2 Pure 2-Herd: 50% Tame [0, W/2] + 50% Wild1 (+Q') eliminates near-zero Wild1/-Wild2 mirror clones!
            # Legacy SOTA-160: 50% Tame + 25% +Q' + 25% -Q' (preserved for _sota115 DP cache).
            tame_cnt = (total_kangs // 2) if use_sota_neg else (total_kangs // 3)
            wild_cnt = total_kangs - tame_cnt
            w1_cnt = wild_cnt if pure_two_herd else (wild_cnt // 2)
            w2_cnt = wild_cnt - w1_cnt

        # In SOTA-160 (±J), Tames span [0, +half_span] (canonical full B-bit half-span in Universal Tame Pool!).
        # In Drifting +J (DRIFT-3S), Tames span full [-W/2, +W/2].
        t_step = max(1, (span if not use_sota_neg else half_span) // max(1, tame_cnt)) if tame_cnt > 0 else 1
        if eff_role == "WILD" and use_utame:
            # v251 Universal Tame-DP 100% Wild (and AM-GM Phase 1): W/16 band keeps 96.9% of Wilds inside [-H_B, +H_B]!
            w_band_k = max(16, span >> 4)
            w_step = max(2, w_band_k // max(1, w1_cnt)) if wild_cnt > 0 else 2
            w_start_d = -(w_band_k >> 1) + w_step
        elif eff_role == "WILD":
            w_step = max(1, span // max(1, w1_cnt))
            w_start_d = -half_span + w_step
        elif use_sota_neg:
            # Spread Wild1/Wild2 across [-W/32, +W/32] (width W/16) so 131K parallel Wilds don't self-merge into clones!
            w_band_k = max(1, span >> 4)
            w_step = max(2, w_band_k // max(1, w1_cnt)) if wild_cnt > 0 else 2
            w_start_d = -(w_band_k >> 1) + w_step
        else:
            w_band_k = max(1, span >> 4)
            w_step = max(1, w_band_k // max(1, max(1, w1_cnt))) if wild_cnt > 0 else 1
            w_start_d = -(w_band_k >> 1) + w_step

        # Kangaroo Base Strategy offset for Tame herd (relative to mid, in [-span/2, +span/2])
        bstrat = str(cfg.get("baseStrategy") or "START_0").upper()
        use_r4_kang = (bstrat == "TENSOR_4D")
        use_fano7_kang = (bstrat == "FANO_7D")
        use_lee19_kang = (bstrat == "LEE_19D")
        use_twin26_kang = (bstrat == "TWIN_26D")
        use_multi_kang = (use_r4_kang or use_fano7_kang or use_lee19_kang or use_twin26_kang)
        _multi_off_fn = _twin26_multiscale_offset if use_twin26_kang else (_lee19_multiscale_offset if use_lee19_kang else (_fano7_multiscale_offset if use_fano7_kang else _r4_multiscale_offset))
        r4_seed_hex = str(cfg.get("sessionSeedHex") or "").strip().lower()
        if cfg.get("seed64"):
            r4_seed = int(cfg["seed64"]) & MASK64
        elif r4_seed_hex:
            try:
                r4_seed = int(r4_seed_hex[-16:], 16) & MASK64
            except Exception:
                r4_seed = int.from_bytes(os.urandom(8), "big")
        else:
            r4_seed = int.from_bytes(os.urandom(8), "big")
        r4_seed ^= ((min_k & MASK64) ^ ((max_k & MASK64) * OCL_PHI64)) & MASK64
        if loaded_tame_dps or loaded_wild_dps:
            r4_seed ^= int.from_bytes(os.urandom(8), "big")
        r4_resp_idx = 64

        strat_pcts = {
            "CENTER": 0.50,
            "MSB9_EMP83": 0.24,
        }
        if use_utame:
            # Universal Tame-DP Pool: Tames always cover canonical [0, +utame_canon_half] cleanly (TENSOR_4D / LEE_19D stratify inside it!)
            t_base_off = 0
        elif bstrat in strat_pcts:
            t_base_off = int(span * strat_pcts[bstrat]) - half_span
        elif bstrat == "HEX_FREQ_FULL":
            t_base_off = (int.from_bytes(os.urandom(8), "big") % max(1, half_span)) - (half_span >> 1)
        elif bstrat == "FEISTEL_PRP":
            nb = min(65536, max(2, span >> 10))
            fb = ocl_feistel_permute(int.from_bytes(os.urandom(4), "big") % nb, nb, 0x9E3779B97F4A7C15 ^ (min_k & MASK64))
            t_base_off = ((fb * half_span) // nb) - (half_span >> 1)
        else:
            # START_0 / TENSOR_4D: balanced SOTA tame placement (TENSOR_4D stratifies via 4D Roberts-R4 below)
            t_base_off = 0

        if loaded_tame_dps or loaded_wild_dps:
            # Add fresh trail jitter on resume so new kangaroos don't re-walk already-cached DP trails
            t_base_off += (int.from_bytes(os.urandom(8), "big") % max(1, t_step))
            w_start_d += (int.from_bytes(os.urandom(8), "big") % max(1, w_step))
        # Break Wild1/Wild2 negative-mirror symmetry so Wild2[j] NEVER equals -Wild1[i] (0 mirror twins!)
        w2_start_d = w_start_d + max(1, w_step // 3)
        if w_step >= 2 and ((w_start_d + w2_start_d) % w_step) == 0:
            w2_start_d += 1
        t_start_d = (-half_span + t_base_off + t_step) if not use_sota_neg else (t_base_off + t_step)
        if t_start_d == 0:
            t_start_d = t_step
        t_step_pt = scalar_mul(t_step % SECP_N or 1)
        w_step_pt = scalar_mul(w_step % SECP_N or 1)

        w_start_pt = scalar_mul(w_start_d % SECP_N or 1)
        w2_start_pt = scalar_mul(w2_start_d % SECP_N or 1)
        t_base_pt = scalar_mul(t_start_d % SECP_N or 1) if tame_cnt > 0 else None
        w1_base_pt = pt_add(q_prime, w_start_pt) if w1_cnt > 0 else None
        w2_base_pt = pt_add(q_prime_neg, w2_start_pt) if w2_cnt > 0 else None
        MASK256 = (1 << 256) - 1
        gpu_init_ok = True
        k3s_init_t = k_threads if use_k3s else 0
        herd_d0_ranges = []
        use_bayes_prior = (tame_cnt >= 64 and prior_mode in ("BAYES_CORE", "EMP83_CORE", "BETA_CENTER") and half_span >= 1024)
        use_r4_tame = bool(use_multi_kang and not use_bayes_prior and tame_cnt >= 64 and half_span >= 256)
        use_r4_wild = bool(use_multi_kang and w1_cnt >= 32 and w_step >= 2)
        if tame_cnt > 0:
            if use_bayes_prior:
                # 3-Stratum Symmetric Bayesian Placement across [-W/2, +W/2] (60% core [-W/4,+W/4], 25% mid, 15% outer)
                c1 = int(tame_cnt * 0.60)
                c2 = int(tame_cnt * 0.25)
                c3 = tame_cnt - c1 - c2
                if not use_sota_neg:
                    c2a = c2 >> 1; c2b = c2 - c2a
                    c3a = c3 >> 1; c3b = c3 - c3a
                    r_core = max(1, half_span)        # [-W/4, +W/4] width W/2
                    r_mid = max(1, half_span >> 2)    # width W/8 per side
                    r_out = max(1, half_span - (half_span >> 1) - r_mid)
                    strata_t = [
                        (-(half_span >> 1), r_core, c1, 0),
                        (-(half_span >> 1) - r_mid, r_mid, c2a, c1),
                        ((half_span >> 1), r_mid, c2b, c1 + c2a),
                        (-half_span, r_out, c3a, c1 + c2),
                        ((half_span >> 1) + r_mid, r_out, c3b, c1 + c2 + c3a),
                    ]
                else:
                    r1 = max(1, half_span >> 1)
                    r2 = max(1, half_span >> 2)
                    r3 = max(1, half_span - r1 - r2)
                    strata_t = [
                        (0, r1, c1, 0),
                        (r1, r2, c2, c1),
                        (r1 + r2, r3, c3, c1 + c2),
                    ]
                for st_lo, st_len, st_cnt, st_off in strata_t:
                    if st_cnt <= 0:
                        continue
                    s_step = max(1, st_len // max(1, st_cnt))
                    s_jit = (int.from_bytes(os.urandom(8), "big") % max(1, s_step)) if (loaded_tame_dps or loaded_wild_dps) else 0
                    s_d0 = t_base_off + st_lo + s_step + s_jit
                    if s_d0 == 0:
                        s_d0 = s_step
                    herd_d0_ranges.append((st_off, st_off + st_cnt, s_d0, s_step))
                    gpu_init_ok = gpu_init_ok and self._gpu_init_herd(
                        scalar_mul(s_d0 % SECP_N or 1), scalar_mul(s_step % SECP_N or 1),
                        s_d0, s_step, st_cnt, st_off, total_kangs, 0, k3s_threads=k3s_init_t
                    )
            elif use_r4_tame:
                # v240/v242/v253/v254 4D Roberts-R4 (16), 7D Fano (14), 19D Lee (19), or 26D Twin-Code (19T x 7W, gcd=1!) Tame Placement
                # Preserves exact uniform density over [0, W/2] (C_1 ~= 1.19) & 100% .dpbin compatibility!
                t_dom_lo = 0 if use_sota_neg else -half_span
                t_dom_len = half_span if use_sota_neg else span
                n_st4 = 19 if (use_lee19_kang or use_twin26_kang) else (14 if use_fano7_kang else 16)
                st_cop = 7 if (use_lee19_kang or use_twin26_kang) else (5 if use_fano7_kang else 11)
                st_off = 0
                for m_idx in range(n_st4):
                    st_cnt = (tame_cnt // n_st4) + (1 if m_idx < (tame_cnt % n_st4) else 0)
                    if st_cnt <= 0:
                        continue
                    cell = (m_idx * st_cop) % n_st4  # coprime order: adjacent GPU waves span distant strata
                    st_lo = t_dom_lo + (cell * t_dom_len) // n_st4
                    st_hi = t_dom_lo + ((cell + 1) * t_dom_len) // n_st4
                    st_len = max(1, st_hi - st_lo)
                    s_step = max(1, st_len // max(1, st_cnt))
                    s_jit = _multi_off_fn(m_idx + 1, s_step, r4_seed)
                    s_d0 = st_lo + s_jit
                    if use_sota_neg and s_d0 <= 0:
                        s_d0 = 1
                    elif s_d0 == 0:
                        s_d0 = 1
                    elif s_d0 < 0 and ((-s_d0) % s_step) == 0 and ((-s_d0) // s_step) < st_cnt:
                        s_d0 += 1
                    herd_d0_ranges.append((st_off, st_off + st_cnt, s_d0, s_step))
                    gpu_init_ok = gpu_init_ok and self._gpu_init_herd(
                        scalar_mul(s_d0 % SECP_N or 1), scalar_mul(s_step % SECP_N or 1),
                        s_d0, s_step, st_cnt, st_off, total_kangs, 0, k3s_threads=k3s_init_t
                    )
                    st_off += st_cnt
            else:
                herd_d0_ranges.append((0, tame_cnt, t_start_d, t_step))
                gpu_init_ok = gpu_init_ok and self._gpu_init_herd(t_base_pt, t_step_pt, t_start_d, t_step, tame_cnt, 0, total_kangs, 0, k3s_threads=k3s_init_t)
        if w1_cnt > 0 and gpu_init_ok:
            if use_r4_wild:
                w_dom_len = (max(16, span >> 4) if use_utame else span) if eff_role == "WILD" else max(16, span >> 4)
                w_dom_lo = -(w_dom_len >> 1)
                n_w4 = 7 if (use_fano7_kang or use_twin26_kang) else 8
                st_off = tame_cnt
                for m_idx in range(n_w4):
                    st_cnt = (w1_cnt // n_w4) + (1 if m_idx < (w1_cnt % n_w4) else 0)
                    if st_cnt <= 0:
                        continue
                    cell = (m_idx * (3 if (use_fano7_kang or use_twin26_kang) else 5)) % n_w4
                    st_lo = w_dom_lo + (cell * w_dom_len) // n_w4
                    st_hi = w_dom_lo + ((cell + 1) * w_dom_len) // n_w4
                    st_len = max(2, st_hi - st_lo)
                    s_step = max(2 if w2_cnt > 0 else 1, st_len // max(1, st_cnt))
                    if w2_cnt > 0:
                        s_step = max(2, (s_step + 1) & ~1)
                    s_jit = _multi_off_fn(17 + m_idx, s_step, r4_seed)
                    s_d0 = st_lo + s_jit
                    if w2_cnt > 0:
                        s_d0 = s_d0 & ~1  # Even offsets for Wild1 -> 0 mirror twins with odd Wild2!
                        if s_d0 == 0:
                            s_d0 = 2
                    elif s_d0 == 0:
                        s_d0 = 1
                    w1_s_pt = pt_add(q_prime, scalar_mul(s_d0 % SECP_N or 1))
                    if w1_s_pt is None:
                        cand_w = mid - s_d0
                        if min_k <= cand_w <= max_k:
                            chk_w = scalar_mul(cand_w)
                            if chk_w and chk_w[0] == q_pt[0] and chk_w[1] == q_pt[1]:
                                with self._lock:
                                    self.win_event = {"keyHex": f"{cand_w:064x}", "target": {"id": cfg.get("id"), "addr": cfg.get("addr"), "reward": cfg.get("reward")}, "algo": "KANGAROO_OPENCL", "speed": 0}
                                    self.running = False
                                    self.speed = 0
                                return
                        s_d0 += 2
                        w1_s_pt = pt_add(q_prime, scalar_mul(s_d0 % SECP_N or 1))
                    herd_d0_ranges.append((st_off, st_off + st_cnt, s_d0, s_step))
                    gpu_init_ok = gpu_init_ok and self._gpu_init_herd(
                        w1_s_pt, scalar_mul(s_step % SECP_N or 1),
                        s_d0, s_step, st_cnt, st_off, total_kangs, 1, k3s_threads=k3s_init_t
                    )
                    st_off += st_cnt
            else:
                herd_d0_ranges.append((tame_cnt, tame_cnt + w1_cnt, w_start_d, w_step))
                gpu_init_ok = gpu_init_ok and self._gpu_init_herd(w1_base_pt, w_step_pt, w_start_d, w_step, w1_cnt, tame_cnt, total_kangs, 1, k3s_threads=k3s_init_t)
        if w2_cnt > 0 and gpu_init_ok:
            if use_r4_wild:
                w_dom_len = span if eff_role == "WILD" else max(16, span >> 4)
                w_dom_lo = -(w_dom_len >> 1)
                n_w4 = 7 if (use_fano7_kang or use_twin26_kang) else 8
                st_off = tame_cnt + w1_cnt
                for m_idx in range(n_w4):
                    st_cnt = (w2_cnt // n_w4) + (1 if m_idx < (w2_cnt % n_w4) else 0)
                    if st_cnt <= 0:
                        continue
                    cell = (m_idx * (5 if (use_fano7_kang or use_twin26_kang) else 3)) % n_w4
                    st_lo = w_dom_lo + (cell * w_dom_len) // n_w4
                    st_hi = w_dom_lo + ((cell + 1) * w_dom_len) // n_w4
                    st_len = max(2, st_hi - st_lo)
                    s_step = max(2, ((st_len // max(1, st_cnt)) + 1) & ~1)
                    s_jit = _multi_off_fn(25 + m_idx, s_step, r4_seed)
                    s_d0 = (st_lo + s_jit) | 1  # Odd offsets for Wild2 -> 0 mirror twins with even Wild1!
                    w2_s_pt = pt_add(q_prime_neg, scalar_mul(s_d0 % SECP_N or 1))
                    if w2_s_pt is None:
                        cand_w = mid + s_d0
                        if min_k <= cand_w <= max_k:
                            chk_w = scalar_mul(cand_w)
                            if chk_w and chk_w[0] == q_pt[0] and chk_w[1] == q_pt[1]:
                                with self._lock:
                                    self.win_event = {"keyHex": f"{cand_w:064x}", "target": {"id": cfg.get("id"), "addr": cfg.get("addr"), "reward": cfg.get("reward")}, "algo": "KANGAROO_OPENCL", "speed": 0}
                                    self.running = False
                                    self.speed = 0
                                return
                        s_d0 += 2
                        w2_s_pt = pt_add(q_prime_neg, scalar_mul(s_d0 % SECP_N or 1))
                    herd_d0_ranges.append((st_off, st_off + st_cnt, s_d0, s_step))
                    gpu_init_ok = gpu_init_ok and self._gpu_init_herd(
                        w2_s_pt, scalar_mul(s_step % SECP_N or 1),
                        s_d0, s_step, st_cnt, st_off, total_kangs, 1, k3s_threads=k3s_init_t
                    )
                    st_off += st_cnt
            else:
                herd_d0_ranges.append((tame_cnt + w1_cnt, tame_cnt + w1_cnt + w2_cnt, w2_start_d, w_step))
                gpu_init_ok = gpu_init_ok and self._gpu_init_herd(w2_base_pt, w_step_pt, w2_start_d, w_step, w2_cnt, tame_cnt + w1_cnt, total_kangs, 1, k3s_threads=k3s_init_t)
        if use_multi_kang and gpu_init_ok:
            _wn = 7 if (use_fano7_kang or use_twin26_kang) else 8
            _w_lbl = f"{_wn}W1+{_wn}W2" if w2_cnt > 0 else (f"{_wn}W·AM-GM" if amgm_phase == "TO_DUAL_FROM_WILD" else ("0W·AM-GM" if amgm_phase == "TO_DUAL_FROM_TAME" else f"{_wn}W"))
            _amgm_lbl = "AM-GM %100 Wild" if amgm_phase == "TO_DUAL_FROM_WILD" else ("AM-GM %100 Tame" if amgm_phase == "TO_DUAL_FROM_TAME" else role)
            _u_pfx = f"Evrensel Tame-DP (B={utame_pool_bits}b · {_amgm_lbl}) · " if use_utame else ""
            with self._lock:
                if use_twin26_kang:
                    self.alloc_summary = f"{_u_pfx}Kanguru 26B-İkizkod ({total_kangs // 1024:,}K · 19T+{_w_lbl} · DP={dp_bits})"
                elif use_lee19_kang:
                    self.alloc_summary = f"{_u_pfx}Kanguru 19B-Lee ({total_kangs // 1024:,}K · 19T+{_w_lbl} · DP={dp_bits})"
                elif use_fano7_kang:
                    self.alloc_summary = f"{_u_pfx}Kanguru 7B-Fano ({total_kangs // 1024:,}K · 14T+{_w_lbl} · DP={dp_bits})"
                else:
                    self.alloc_summary = f"{_u_pfx}Kanguru 4B-R₄ ({total_kangs // 1024:,}K · 16T+{_w_lbl} · DP={dp_bits})"

        if not gpu_init_ok:
            use_k3s = False
            amgm_phase = None
            tame_pts = batch_advance_points(t_base_pt, t_step_pt, tame_cnt) if tame_cnt > 0 else []
            w1_pts = batch_advance_points(w1_base_pt, w_step_pt, w1_cnt) if w1_cnt > 0 else []
            w2_pts = batch_advance_points(w2_base_pt, w_step_pt, w2_cnt) if w2_cnt > 0 else []

            kx_arr = (c_uint32 * (total_kangs * 8))()
            ky_arr = (c_uint32 * (total_kangs * 8))()
            kd_arr = (c_uint32 * (total_kangs * 8))()
            kh_arr = (c_uint32 * total_kangs)()

            ti = w1i = w2i = 0
            td, w1d, w2d = t_start_d, w_start_d, w2_start_d
            for k_idx in range(total_kangs):
                pick = k_idx % 3
                if (pick == 0 and ti >= tame_cnt) or (pick == 1 and w1i >= w1_cnt) or (pick == 2 and w2i >= w2_cnt):
                    pick = 1 if w1i < w1_cnt else (2 if w2i < w2_cnt else 0)
                if pick == 0:
                    kh_arr[k_idx] = 0
                    pt, dist = tame_pts[ti], td & MASK256
                    ti += 1
                    td += t_step
                elif pick == 1:
                    kh_arr[k_idx] = 1
                    pt, dist = w1_pts[w1i], w1d & MASK256
                    w1i += 1
                    w1d += w_step
                else:
                    kh_arr[k_idx] = 1
                    pt, dist = w2_pts[w2i], w2d & MASK256
                    w2i += 1
                    w2d += w_step
                x8, y8, d8 = int_to_u32x8(pt[0]), int_to_u32x8(pt[1]), int_to_u32x8(dist)
                for w in range(8):
                    kx_arr[w * total_kangs + k_idx] = x8[w]
                    ky_arr[w * total_kangs + k_idx] = y8[w]
                    kd_arr[w * total_kangs + k_idx] = d8[w]

            cl.clEnqueueWriteBuffer(self.queue, self.kangX_buf, 1, 0, total_kangs * 32, kx_arr, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.kangY_buf, 1, 0, total_kangs * 32, ky_arr, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.kangD_buf, 1, 0, total_kangs * 32, kd_arr, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.kangH_buf, 1, 0, total_kangs * 4, kh_arr, 0, None, None)

        dp_mask = (1 << dp_bits) - 1
        dp_lo = dp_mask & 0xFFFFFFFF
        dp_hi = (dp_mask >> 32) & 0xFFFFFFFF
        exp_dp_step = total_kangs / (1 << dp_bits)
        max_stp_k = 16 if (use_k3s and total_kangs >= 3000000) else (24 if (use_k3s and total_kangs >= 1500000) else (32 if (use_k3s and (k_threads >= 12288 or k_per >= 32)) else (16 if k_per >= 64 else (32 if k_per >= 32 else 128))))
        steps_disp = max(1, min(max_stp_k, int((MAX_DP_OUT * 0.5) / max(1.0, exp_dp_step))))
        steps_disp_cap = steps_disp
        use_kronecker = 1 if str(cfg.get("herdMode") or "") == "KRONECKER_LATTICE" else 0

        use_sota160 = bool(use_k3s and can_sota160)
        use_pp_sota160 = bool(use_sota160 and self.p4_kang2s_pp_desc_sota160_kernel and self.p4_kang2s_pp_asc_sota160_kernel)
        pp_need_prime = True
        pp_step_parity = 0
        kpp_desc = None
        kpp_asc = None
        use_drift_3s = bool(use_k3s and not use_sota_neg and self.p4_kang3s_fwd_drift_kernel and self.p4_kang3s_bwd_drift_kernel)
        k3s_ch = self._k3s_chunk_for_threads(k_threads)
        g_inv_k = c_size_t(k_threads // k3s_ch)
        if use_sota160:
            zero_d4 = (c_uint32 * total_kangs)()
            cl.clEnqueueWriteBuffer(self.queue, self._k3s_d4_buf, 1, 0, total_kangs * 4, zero_d4, 0, None, None)
            kfwd = self.p4_kang3s_fwd_sota160_kernel
            ks2 = self.p4_s2_kernel
            kbwd = self.p4_kang3s_bwd_sota160_kernel
            cl.clSetKernelArg(kfwd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(kfwd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(kfwd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(kfwd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(kfwd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(kfwd, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(kfwd, 6, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(kfwd, 7, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(kfwd, 8, 4, byref(c_uint32(use_kronecker)))
            cl.clSetKernelArg(ks2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(ks2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tmp_buf)))
            cl.clSetKernelArg(ks2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
            cl.clSetKernelArg(ks2, 3, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(ks2, 4, 4, byref(c_uint32(k3s_ch)))
            if use_pp_sota160:
                kpp_desc = self.p4_kang2s_pp_desc_sota160_kernel
                kpp_asc = self.p4_kang2s_pp_asc_sota160_kernel
                for _kpp in (kpp_desc, kpp_asc):
                    cl.clSetKernelArg(_kpp, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
                    cl.clSetKernelArg(_kpp, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
                    cl.clSetKernelArg(_kpp, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
                    cl.clSetKernelArg(_kpp, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._k3s_d4_buf)))
                    cl.clSetKernelArg(_kpp, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
                    cl.clSetKernelArg(_kpp, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
                    cl.clSetKernelArg(_kpp, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJY_buf)))
                    cl.clSetKernelArg(_kpp, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._k3s_jdist4_buf)))
                    cl.clSetKernelArg(_kpp, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
                    cl.clSetKernelArg(_kpp, 9, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
                    cl.clSetKernelArg(_kpp, 10, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
                    cl.clSetKernelArg(_kpp, 11, ctypes.sizeof(c_void_p), byref(c_void_p(self.dp_out_buf)))
                    cl.clSetKernelArg(_kpp, 12, 4, byref(c_uint32(k_threads)))
                    cl.clSetKernelArg(_kpp, 13, 4, byref(c_uint32(k_per)))
                    cl.clSetKernelArg(_kpp, 14, 4, byref(c_uint32(dp_lo)))
                    cl.clSetKernelArg(_kpp, 15, 4, byref(c_uint32(dp_hi)))
                    cl.clSetKernelArg(_kpp, 16, 4, byref(c_uint32(use_kronecker)))
            cl.clSetKernelArg(kbwd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(kbwd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
            cl.clSetKernelArg(kbwd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
            cl.clSetKernelArg(kbwd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._k3s_d4_buf)))
            cl.clSetKernelArg(kbwd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(kbwd, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(kbwd, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJY_buf)))
            cl.clSetKernelArg(kbwd, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._k3s_jdist4_buf)))
            cl.clSetKernelArg(kbwd, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(kbwd, 9, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
            cl.clSetKernelArg(kbwd, 10, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(kbwd, 11, ctypes.sizeof(c_void_p), byref(c_void_p(self.dp_out_buf)))
            cl.clSetKernelArg(kbwd, 12, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(kbwd, 13, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(kbwd, 14, 4, byref(c_uint32(dp_lo)))
            cl.clSetKernelArg(kbwd, 15, 4, byref(c_uint32(dp_hi)))
            cl.clSetKernelArg(kbwd, 16, 4, byref(c_uint32(use_kronecker)))
        elif use_drift_3s:
            kfwd = self.p4_kang3s_fwd_drift_kernel
            ks2 = self.p4_s2_kernel
            kbwd = self.p4_kang3s_bwd_drift_kernel
            cl.clSetKernelArg(kfwd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(kfwd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(kfwd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(kfwd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(kfwd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(kfwd, 5, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(kfwd, 6, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(kfwd, 7, 4, byref(c_uint32(use_kronecker)))
            cl.clSetKernelArg(ks2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(ks2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tmp_buf)))
            cl.clSetKernelArg(ks2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
            cl.clSetKernelArg(ks2, 3, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(ks2, 4, 4, byref(c_uint32(k3s_ch)))
            cl.clSetKernelArg(kbwd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(kbwd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
            cl.clSetKernelArg(kbwd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
            cl.clSetKernelArg(kbwd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(kbwd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(kbwd, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJY_buf)))
            cl.clSetKernelArg(kbwd, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self._k3s_jdist4_buf)))
            cl.clSetKernelArg(kbwd, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(kbwd, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
            cl.clSetKernelArg(kbwd, 9, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(kbwd, 10, ctypes.sizeof(c_void_p), byref(c_void_p(self.dp_out_buf)))
            cl.clSetKernelArg(kbwd, 11, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(kbwd, 12, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(kbwd, 13, 4, byref(c_uint32(dp_lo)))
            cl.clSetKernelArg(kbwd, 14, 4, byref(c_uint32(dp_hi)))
        elif use_k3s:
            kfwd = self.p4_kang3s_fwd_kernel
            ks2 = self.p4_s2_kernel
            kbwd = self.p4_kang3s_bwd_kernel
            cl.clSetKernelArg(kfwd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(kfwd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(kfwd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(kfwd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(kfwd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(kfwd, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(kfwd, 6, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(kfwd, 7, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(kfwd, 8, 4, byref(c_uint32(use_sota_neg)))
            cl.clSetKernelArg(kfwd, 9, 4, byref(c_uint32(use_kronecker)))
            cl.clSetKernelArg(ks2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(ks2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tmp_buf)))
            cl.clSetKernelArg(ks2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
            cl.clSetKernelArg(ks2, 3, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(ks2, 4, 4, byref(c_uint32(k3s_ch)))
            cl.clSetKernelArg(kbwd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(kbwd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
            cl.clSetKernelArg(kbwd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
            cl.clSetKernelArg(kbwd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(kbwd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(kbwd, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJY_buf)))
            cl.clSetKernelArg(kbwd, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self._k3s_jdist4_buf)))
            cl.clSetKernelArg(kbwd, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(kbwd, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
            cl.clSetKernelArg(kbwd, 9, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(kbwd, 10, ctypes.sizeof(c_void_p), byref(c_void_p(self.dp_out_buf)))
            cl.clSetKernelArg(kbwd, 11, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(kbwd, 12, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(kbwd, 13, 4, byref(c_uint32(dp_lo)))
            cl.clSetKernelArg(kbwd, 14, 4, byref(c_uint32(dp_hi)))
            cl.clSetKernelArg(kbwd, 15, 4, byref(c_uint32(use_sota_neg)))
            cl.clSetKernelArg(kbwd, 16, 4, byref(c_uint32(use_kronecker)))
        elif self.p4_kang_v3_kernel and self._pk_prod_buf:
            k = self.p4_kang_v3_kernel
            cl.clSetKernelArg(k, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(k, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
            cl.clSetKernelArg(k, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
            cl.clSetKernelArg(k, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(k, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(k, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJY_buf)))
            cl.clSetKernelArg(k, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJD_buf)))
            cl.clSetKernelArg(k, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(k, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(k, 9, ctypes.sizeof(c_void_p), byref(c_void_p(self.dp_out_buf)))
            cl.clSetKernelArg(k, 10, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(k, 11, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(k, 12, 4, byref(c_uint32(steps_disp)))
            cl.clSetKernelArg(k, 13, 4, byref(c_uint32(dp_lo)))
            cl.clSetKernelArg(k, 14, 4, byref(c_uint32(dp_hi)))
            cl.clSetKernelArg(k, 15, 4, byref(c_uint32(use_sota_neg)))
            cl.clSetKernelArg(k, 16, 4, byref(c_uint32(use_kronecker)))
        else:
            k = self.kang_kernel
            cl.clSetKernelArg(k, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(k, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
            cl.clSetKernelArg(k, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
            cl.clSetKernelArg(k, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(k, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(k, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJY_buf)))
            cl.clSetKernelArg(k, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJD_buf)))
            cl.clSetKernelArg(k, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self.dp_out_buf)))
            cl.clSetKernelArg(k, 8, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(k, 9, 4, byref(c_uint32(steps_disp)))
            cl.clSetKernelArg(k, 10, 4, byref(c_uint32(dp_lo)))
            cl.clSetKernelArg(k, 11, 4, byref(c_uint32(dp_hi)))
            cl.clSetKernelArg(k, 12, 4, byref(c_uint32(use_sota_neg)))  # useSotaNeg
            cl.clSetKernelArg(k, 13, 4, byref(c_uint32(use_kronecker)))
            cl.clSetKernelArg(k, 14, 4, byref(c_uint32(0)))  # useD6Glv = 0 (bounded interval!)

        g_size = c_size_t(k_threads)
        l_size = c_size_t(64)
        zero_cnt = (c_uint32 * 1)(0)
        dp_buf = (c_uint32 * (1 + MAX_DP_OUT * 17))()
        dp_read_cap = min(MAX_DP_OUT, max(256, int(exp_dp_step * steps_disp * 4) + 64))
        tame_traps = loaded_tame_dps
        wild_traps = loaded_wild_dps
        checked_cands = set()
        kid_d0_override = {}
        clone_respawns = 0
        wall_reflections = 0
        TAME_NBINS = 64
        tame_bins = [0] * TAME_NBINS
        if tame_traps:
            for _td in tame_traps.values():
                if use_sota_neg:
                    _ad = -_td if _td < 0 else _td
                    if _ad < half_span:
                        tame_bins[min(TAME_NBINS - 1, (_ad * TAME_NBINS) // half_span)] += 1
                elif -half_span <= _td < half_span:
                    tame_bins[min(TAME_NBINS - 1, ((_td + half_span) * TAME_NBINS) // max(1, span))] += 1
        pending_dp_bytes = bytearray()
        pending_utame_bytes = bytearray()
        pending_uwild_bytes = bytearray()
        last_dp_flush = time.perf_counter()
        Qx, Qy = q_pt
        with self._lock:
            self._kang_live = (tame_traps, wild_traps, mid, min_k, max_k, Qx, Qy, cfg)
            self._kang_dp_path = utame_path if use_utame else dp_cache_path
            self._utame_dp_path = utame_path if use_utame else None
            self._uwild_dp_path = uwild_path if use_utame else None
            self._ocl_trap_count = len(tame_traps) + len(wild_traps)
            if use_utame:
                self.utame_count = len(tame_traps)
                self.uwild_count = len(wild_traps)
                self.utame_dp_bits = dp_bits
                self.utame_pool_bits = utame_pool_bits
                self.utame_role = "DUAL_W100" if amgm_phase == "TO_DUAL_FROM_WILD" else ("DUAL_T100" if amgm_phase == "TO_DUAL_FROM_TAME" else role)
                self.utame_file = os.path.basename(utame_path) if utame_path else f"utame_b{utame_pool_bits}_sidon115_dp{dp_bits}.dpbin"
                if amgm_phase and not use_multi_kang:
                    self.alloc_summary = f"Evrensel Tame-DP (B={utame_pool_bits}b · {'AM-GM %100 Wild' if amgm_phase == 'TO_DUAL_FROM_WILD' else 'AM-GM %100 Tame'} · DP={dp_bits})"
            self._amgm_phase = amgm_phase or ""
            self._amgm_switches = 0
            self._ocl_clone_respawns = 0
            self._ocl_wall_reflections = 0

        def flush_dps():
            nonlocal last_dp_flush
            flushed = False
            if utame_path and pending_utame_bytes:
                try:
                    with open(utame_path, "ab") as fdp:
                        fdp.write(pending_utame_bytes)
                    pending_utame_bytes.clear()
                    flushed = True
                except Exception:
                    pass
            if uwild_path and pending_uwild_bytes:
                try:
                    with open(uwild_path, "ab") as fdp:
                        fdp.write(pending_uwild_bytes)
                    pending_uwild_bytes.clear()
                    flushed = True
                except Exception:
                    pass
            if dp_cache_path and pending_dp_bytes:
                try:
                    with open(dp_cache_path, "ab") as fdp:
                        fdp.write(pending_dp_bytes)
                    pending_dp_bytes.clear()
                    flushed = True
                except Exception:
                    pass
            if flushed:
                last_dp_flush = time.perf_counter()

        def verify_cands(cands):
            for c in cands:
                if min_k <= c <= max_k and c not in checked_cands:
                    if len(checked_cands) < 4096:
                        checked_cands.add(c)
                    pt = scalar_mul(c)
                    if pt and pt[0] == Qx and pt[1] == Qy:
                        return c
            return None

        # Pre-check if loaded Tame & Wild DPs already collide
        for xv, td_h in list(tame_traps.items()):
            if xv in wild_traps:
                wd = wild_traps[xv]
                sk0 = verify_cands([mid + td_h - wd, mid - td_h + wd, mid + td_h + wd, mid - td_h - wd])
                if sk0:
                    with self._lock:
                        self.win_event = {
                            "keyHex": f"{sk0:064x}",
                            "target": {"id": cfg.get("id"), "addr": cfg.get("addr"), "reward": cfg.get("reward")},
                            "algo": "UNIVERSAL_TAME_DP (Cache)" if use_utame else "KANGAROO_OPENCL_DP_CACHE",
                            "speed": 0,
                        }
                        self.running = False
                        self.speed = 0
                    return

        try:
            cl.clFinish(self.queue)
            while not self._stop_ev.is_set():
                with self._lock:
                    if not self.running or my_sess != self._session_id:
                        return
                t0 = time.perf_counter()
                cl.clEnqueueWriteBuffer(self.queue, self.dp_out_buf, 0, 0, 4, zero_cnt, 0, None, None)
                if use_pp_sota160:
                    if pp_need_prime:
                        cl.clEnqueueNDRangeKernel(self.queue, kfwd, 1, None, byref(g_size), byref(l_size), 0, None, None)
                        pp_step_parity = 0
                        pp_need_prime = False
                    for _ in range(steps_disp):
                        cl.clEnqueueNDRangeKernel(self.queue, ks2, 1, None, byref(g_inv_k), byref(l_size), 0, None, None)
                        cl.clEnqueueNDRangeKernel(self.queue, kpp_desc if pp_step_parity == 0 else kpp_asc, 1, None, byref(g_size), byref(l_size), 0, None, None)
                        pp_step_parity ^= 1
                elif use_k3s:
                    for _ in range(steps_disp):
                        cl.clEnqueueNDRangeKernel(self.queue, kfwd, 1, None, byref(g_size), byref(l_size), 0, None, None)
                        cl.clEnqueueNDRangeKernel(self.queue, ks2, 1, None, byref(g_inv_k), byref(l_size), 0, None, None)
                        cl.clEnqueueNDRangeKernel(self.queue, kbwd, 1, None, byref(g_size), byref(l_size), 0, None, None)
                else:
                    cl.clEnqueueNDRangeKernel(self.queue, k, 1, None, byref(g_size), byref(l_size), 0, None, None)
                cl.clEnqueueReadBuffer(self.queue, self.dp_out_buf, 1, 0, (1 + dp_read_cap * 17) * 4, dp_buf, 0, None, None)
                cnt = min(MAX_DP_OUT, int(dp_buf[0]))
                if cnt > dp_read_cap:
                    dp_read_cap = min(MAX_DP_OUT, cnt + 256)
                    cl.clEnqueueReadBuffer(self.queue, self.dp_out_buf, 1, 0, (1 + cnt * 17) * 4, dp_buf, 0, None, None)
                dt = max(1e-4, time.perf_counter() - t0)
                steps_done = total_kangs * steps_disp
                spd = int(steps_done / dt)
                # v248/v249 Bidirectional Adaptive WDDM TDR Guard: shrink fast if display GPU stalls (dt > 0.65s), recover smoothly when fast (dt < 0.22s)
                if dt > 0.65 and steps_disp > 1:
                    steps_disp = max(1, steps_disp >> 1)
                    time.sleep(0.015)
                elif dt < 0.22 and steps_disp < steps_disp_cap:
                    steps_disp = min(steps_disp_cap, steps_disp + max(1, (steps_disp_cap - steps_disp) >> 1))

                solved_k = None
                kang_sample_k = None
                pending_respawns = {}
                for idx in range(cnt):
                    if (idx & 63) == 0 and self._stop_ev.is_set():
                        return
                    ob = 1 + idx * 17
                    is_wild = (dp_buf[ob] == 1)
                    x_val = 0
                    for w in range(7, -1, -1):
                        x_val = (x_val << 32) | int(dp_buf[ob + 1 + w])
                    kid = -1
                    if use_sota160:
                        delta_d = (
                            int(dp_buf[ob + 9])
                            | (int(dp_buf[ob + 10]) << 32)
                            | (int(dp_buf[ob + 11]) << 64)
                            | (int(dp_buf[ob + 12]) << 96)
                            | (int(dp_buf[ob + 14]) << 128)
                        )
                        if (delta_d >> 159) == 1:
                            delta_d -= (1 << 160)
                        kid = int(dp_buf[ob + 13])
                        if kid in kid_d0_override:
                            d0_k = kid_d0_override[kid]
                        else:
                            d0_k = 0
                            for r_lo, r_hi, r_d0, r_step in herd_d0_ranges:
                                if r_lo <= kid < r_hi:
                                    d0_k = r_d0 + (kid - r_lo) * r_step
                                    break
                        d_val = d0_k + delta_d
                    elif use_k3s:
                        delta_d = (
                            int(dp_buf[ob + 9])
                            | (int(dp_buf[ob + 10]) << 32)
                            | (int(dp_buf[ob + 11]) << 64)
                            | (int(dp_buf[ob + 12]) << 96)
                        )
                        if (not use_drift_3s) and (delta_d >> 127) == 1:
                            delta_d -= (1 << 128)
                        kid = int(dp_buf[ob + 13])
                        if kid in kid_d0_override:
                            d0_k = kid_d0_override[kid]
                        else:
                            d0_k = 0
                            for r_lo, r_hi, r_d0, r_step in herd_d0_ranges:
                                if r_lo <= kid < r_hi:
                                    d0_k = r_d0 + (kid - r_lo) * r_step
                                    break
                        d_val = d0_k + delta_d
                    else:
                        d_val = 0
                        for w in range(7, -1, -1):
                            d_val = (d_val << 32) | int(dp_buf[ob + 9 + w])
                        if (d_val >> 255) == 1:
                            d_val -= (1 << 256)
                    if kang_sample_k is None:
                        sk_cand = (mid + d_val) if not is_wild else (mid - d_val)
                        if min_k <= sk_cand <= max_k:
                            kang_sample_k = sk_cand
                        elif use_utame and not is_wild and utame_pool_bits >= 2:
                            kang_sample_k = (1 << (utame_pool_bits - 1)) + (abs(d_val) % max(1, utame_canon_span))
                    if not is_wild:
                        if x_val in wild_traps:
                            wd = wild_traps[x_val]
                            solved_k = verify_cands([mid + d_val - wd, mid - d_val + wd, mid + d_val + wd, mid - d_val - wd])
                            if solved_k:
                                break
                        ad_t = (-d_val if d_val < 0 else d_val) if use_sota_neg else 0
                        utame_oob = bool(use_utame and use_sota_neg and ad_t >= half_span)
                        if x_val not in tame_traps:
                            if utame_oob:
                                # v250 Out-of-bounds Universal Tame filter: don't pollute utame_b*.dpbin with leaked |d| >= H_B DPs; immediately reflect via Neumann wall!
                                if use_k3s and 0 <= kid < total_kangs and len(pending_respawns) < 64:
                                    pending_respawns[kid] = ("TAME_NEUMANN", ad_t)
                            else:
                                tame_traps[x_val] = d_val
                                if utame_path:
                                    pending_utame_bytes.append(0)
                                    pending_utame_bytes.extend(x_val.to_bytes(32, "big"))
                                    pending_utame_bytes.extend((d_val & MASK256).to_bytes(32, "big"))
                                elif dp_cache_path:
                                    pending_dp_bytes.append(0)
                                    pending_dp_bytes.extend(x_val.to_bytes(32, "big"))
                                    pending_dp_bytes.extend((d_val & MASK256).to_bytes(32, "big"))
                                if use_sota_neg:
                                    if ad_t < half_span:
                                        tame_bins[min(TAME_NBINS - 1, (ad_t * TAME_NBINS) // half_span)] += 1
                                    elif use_k3s and 0 <= kid < total_kangs and len(pending_respawns) < 64:
                                        # v232/v250 Neumann Reflecting PDE Wall (d/dx rho_T(W/2) = 0): reflect leaking Tame back inside [0, W/2]!
                                        pending_respawns[kid] = ("TAME_NEUMANN", ad_t)
                                elif -half_span <= d_val < half_span:
                                    tame_bins[min(TAME_NBINS - 1, ((d_val + half_span) * TAME_NBINS) // max(1, span))] += 1
                        elif use_k3s and 0 <= kid < total_kangs and len(pending_respawns) < 64:
                            # Same-herd merge (dead Tame clone) -> queue 64-bin adaptive hyperuniform respawn!
                            pending_respawns[kid] = ("TAME_ADAPT", 0)
                    else:
                        if x_val in tame_traps:
                            td_h = tame_traps[x_val]
                            solved_k = verify_cands([mid + td_h - d_val, mid - td_h + d_val, mid + td_h + d_val, mid - td_h - d_val])
                            if solved_k:
                                break
                        if x_val in wild_traps:
                            wd2 = wild_traps[x_val]
                            if wd2 != d_val and wd2 != -d_val:
                                cands = []
                                for diff in (wd2 - d_val, d_val - wd2, wd2 + d_val, -(wd2 + d_val)):
                                    if diff != 0 and (diff & 1) == 0:
                                        cands.append(mid + (diff >> 1))
                                solved_k = verify_cands(cands)
                                if solved_k:
                                    break
                            if use_k3s and 0 <= kid < total_kangs and len(pending_respawns) < 64:
                                # Same-herd merge (dead Wild clone) -> queue non-mirror respawn after batch!
                                pending_respawns[kid] = ("WILD_CLONE", 0)
                        else:
                            wild_traps[x_val] = d_val
                            if uwild_path:
                                pending_uwild_bytes.append(1)
                                pending_uwild_bytes.extend(x_val.to_bytes(32, "big"))
                                pending_uwild_bytes.extend((d_val & MASK256).to_bytes(32, "big"))
                            elif dp_cache_path:
                                pending_dp_bytes.append(1)
                                pending_dp_bytes.extend(x_val.to_bytes(32, "big"))
                                pending_dp_bytes.extend((d_val & MASK256).to_bytes(32, "big"))

                # v251 Pontryagin / AM-GM Optimal Bang-Singular Transition (Phase 1 Catch-Up -> Phase 2 50T/50W Singular Arc in ~10ms GPU VRAM!)
                if not solved_k and amgm_phase and use_k3s:
                    if amgm_phase == "TO_DUAL_FROM_WILD" and len(wild_traps) >= len(tame_traps):
                        new_tc = total_kangs // 2
                        new_t_ranges = []
                        sw_ok = True
                        if use_multi_kang and new_tc >= 64 and half_span >= 256:
                            n_st4 = 19 if (use_lee19_kang or use_twin26_kang) else (14 if use_fano7_kang else 16)
                            st_cop = 7 if (use_lee19_kang or use_twin26_kang) else (5 if use_fano7_kang else 11)
                            st_off = 0
                            r4_seed ^= int.from_bytes(os.urandom(8), "big")
                            for m_idx in range(n_st4):
                                st_cnt = (new_tc // n_st4) + (1 if m_idx < (new_tc % n_st4) else 0)
                                if st_cnt <= 0:
                                    continue
                                cell = (m_idx * st_cop) % n_st4
                                st_lo = (cell * half_span) // n_st4
                                st_hi = ((cell + 1) * half_span) // n_st4
                                s_step = max(1, max(1, st_hi - st_lo) // max(1, st_cnt))
                                s_d0 = max(1, st_lo + _multi_off_fn(m_idx + 1, s_step, r4_seed))
                                new_t_ranges.append((st_off, st_off + st_cnt, s_d0, s_step))
                                sw_ok = sw_ok and self._gpu_init_herd(
                                    scalar_mul(s_d0 % SECP_N or 1), scalar_mul(s_step % SECP_N or 1),
                                    s_d0, s_step, st_cnt, st_off, total_kangs, 0, k3s_threads=k_threads
                                )
                                st_off += st_cnt
                        else:
                            new_t_step = max(1, half_span // max(1, new_tc))
                            new_t_d0 = 1 + (int.from_bytes(os.urandom(8), "big") % max(1, new_t_step))
                            new_t_ranges.append((0, new_tc, new_t_d0, new_t_step))
                            sw_ok = self._gpu_init_herd(
                                scalar_mul(new_t_d0 % SECP_N or 1), scalar_mul(new_t_step % SECP_N or 1),
                                new_t_d0, new_t_step, new_tc, 0, total_kangs, 0, k3s_threads=k_threads
                            )
                        # Always restore ks2 (self.p4_s2_kernel) args overwritten by _gpu_init_herd!
                        cl.clSetKernelArg(ks2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
                        cl.clSetKernelArg(ks2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tmp_buf)))
                        cl.clSetKernelArg(ks2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
                        cl.clSetKernelArg(ks2, 3, 4, byref(c_uint32(k_threads)))
                        cl.clSetKernelArg(ks2, 4, 4, byref(c_uint32(k3s_ch)))
                        if sw_ok:
                            if use_sota160 and self._k3s_d4_buf:
                                zero_d4_half = (c_uint32 * new_tc)()
                                cl.clEnqueueWriteBuffer(self.queue, self._k3s_d4_buf, 1, 0, new_tc * 4, zero_d4_half, 0, None, None)
                            for rk_del in [k_o for k_o in kid_d0_override if k_o < new_tc]:
                                del kid_d0_override[rk_del]
                            kept_w = []
                            for r_lo, r_hi, r_d0, r_step in herd_d0_ranges:
                                if r_hi <= new_tc:
                                    continue
                                if r_lo < new_tc:
                                    kept_w.append((new_tc, r_hi, r_d0 + (new_tc - r_lo) * r_step, r_step))
                                else:
                                    kept_w.append((r_lo, r_hi, r_d0, r_step))
                            herd_d0_ranges = new_t_ranges + kept_w
                            tame_cnt = new_tc
                            wild_cnt = total_kangs - new_tc
                            w1_cnt = wild_cnt
                            w2_cnt = 0
                            pending_respawns = {rk: rv for rk, rv in pending_respawns.items() if rk >= new_tc}
                            if use_pp_sota160:
                                pp_need_prime = True
                            amgm_phase = None
                            amgm_switches += 1
                            print(f"[SiriuS AM-GM Bang-Singular] Balanced ({len(wild_traps):,}W >= {len(tame_traps):,}T) -> Seamless 50T/50W Singular Arc", flush=True)
                            with self._lock:
                                self._amgm_phase = ""
                                self._amgm_switches = amgm_switches
                                if use_utame:
                                    self.utame_role = role
                                    if use_multi_kang:
                                        _mlbl = "26B-İkizkod" if use_twin26_kang else ("19B-Lee" if use_lee19_kang else ("7B-Fano" if use_fano7_kang else "4B-R₄"))
                                        _stlbl = "19T+7W" if use_twin26_kang else ("19T+8W" if use_lee19_kang else ("14T+7W" if use_fano7_kang else "16T+8W"))
                                        self.alloc_summary = f"Evrensel Tame-DP (B={utame_pool_bits}b · {role}) · Kanguru {_mlbl} ({total_kangs // 1024:,}K · {_stlbl} · DP={dp_bits})"
                                    else:
                                        self.alloc_summary = f"Evrensel Tame-DP (B={utame_pool_bits}b · {role} · DP={dp_bits})"
                    elif amgm_phase == "TO_DUAL_FROM_TAME" and len(tame_traps) >= len(wild_traps):
                        new_tc = total_kangs // 2
                        new_wc = total_kangs - new_tc
                        new_w_ranges = []
                        sw_ok = True
                        w_dom_sw = max(16, span >> 4)
                        w_lo_sw = -(w_dom_sw >> 1)
                        new_w_step = max(2, w_dom_sw // max(1, new_wc))
                        new_w_d0 = w_lo_sw + new_w_step + (int.from_bytes(os.urandom(8), "big") % max(1, new_w_step))
                        if new_w_d0 == 0:
                            new_w_d0 = 1
                        new_w_pt = pt_add(q_prime, scalar_mul(new_w_d0 % SECP_N or 1))
                        if new_w_pt is None:
                            solved_k = verify_cands([mid - new_w_d0])
                            if not solved_k:
                                new_w_d0 += 2
                                new_w_pt = pt_add(q_prime, scalar_mul(new_w_d0 % SECP_N or 1))
                        if not solved_k and new_w_pt is not None:
                            new_w_ranges.append((new_tc, total_kangs, new_w_d0, new_w_step))
                            sw_ok = self._gpu_init_herd(
                                new_w_pt, scalar_mul(new_w_step % SECP_N or 1),
                                new_w_d0, new_w_step, new_wc, new_tc, total_kangs, 1, k3s_threads=k_threads
                            )
                            cl.clSetKernelArg(ks2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
                            cl.clSetKernelArg(ks2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tmp_buf)))
                            cl.clSetKernelArg(ks2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
                            cl.clSetKernelArg(ks2, 3, 4, byref(c_uint32(k_threads)))
                            cl.clSetKernelArg(ks2, 4, 4, byref(c_uint32(k3s_ch)))
                            if sw_ok:
                                if use_sota160 and self._k3s_d4_buf:
                                    zero_d4_w = (c_uint32 * new_wc)()
                                    cl.clEnqueueWriteBuffer(self.queue, self._k3s_d4_buf, 1, new_tc * 4, new_wc * 4, zero_d4_w, 0, None, None)
                                for rk_del in [k_o for k_o in kid_d0_override if k_o >= new_tc]:
                                    del kid_d0_override[rk_del]
                                kept_t = []
                                for r_lo, r_hi, r_d0, r_step in herd_d0_ranges:
                                    if r_lo >= new_tc:
                                        continue
                                    kept_t.append((r_lo, min(r_hi, new_tc), r_d0, r_step))
                                herd_d0_ranges = kept_t + new_w_ranges
                                tame_cnt = new_tc
                                wild_cnt = new_wc
                                w1_cnt = new_wc
                                w2_cnt = 0
                                pending_respawns = {rk: rv for rk, rv in pending_respawns.items() if rk < new_tc}
                                if use_pp_sota160:
                                    pp_need_prime = True
                                amgm_phase = None
                                amgm_switches += 1
                                print(f"[SiriuS AM-GM Bang-Singular] Balanced ({len(tame_traps):,}T >= {len(wild_traps):,}W) -> Seamless 50T/50W Singular Arc", flush=True)
                                with self._lock:
                                    self._amgm_phase = ""
                                    self._amgm_switches = amgm_switches
                                    if use_utame:
                                        self.utame_role = role
                                        if use_multi_kang:
                                            _mlbl = "26B-İkizkod" if use_twin26_kang else ("19B-Lee" if use_lee19_kang else ("7B-Fano" if use_fano7_kang else "4B-R₄"))
                                            _stlbl = "19T+7W" if use_twin26_kang else ("19T+8W" if use_lee19_kang else ("14T+7W" if use_fano7_kang else "16T+8W"))
                                            self.alloc_summary = f"Evrensel Tame-DP (B={utame_pool_bits}b · {role}) · Kanguru {_mlbl} ({total_kangs // 1024:,}K · {_stlbl} · DP={dp_bits})"
                                        else:
                                            self.alloc_summary = f"Evrensel Tame-DP (B={utame_pool_bits}b · {role} · DP={dp_bits})"

                # v232/v240 Neumann Reflecting PDE Wall + 64-Bin Adaptive Hyperuniform Clone Respawn (4D Roberts-R4 when TENSOR_4D)
                if not solved_k and pending_respawns and use_k3s:
                    w_rband = max(4, half_span >> 4)
                    keep_resp_bufs = []
                    did_resp = 0
                    for r_kid, (r_kind, r_arg) in pending_respawns.items():
                        if r_kind == "TAME_NEUMANN":
                            excess = r_arg - half_span
                            refl = half_span - (excess % max(1, half_span))
                            j_jit = max(2, min(max(2, half_span >> 4), max(2, mean_j >> 2)))
                            if use_multi_kang:
                                r4_resp_idx += 1
                                jit = _multi_off_fn(r4_resp_idx, 2 * j_jit + 1, r4_seed) - j_jit
                            else:
                                jit = (int.from_bytes(os.urandom(8), "big") % (2 * j_jit + 1)) - j_jit
                            new_d0 = max(1, min(max(1, half_span - 1), refl + jit))
                            new_pt = scalar_mul(new_d0 % SECP_N or 1)
                            if self._respawn_k3s_kang(r_kid, k_threads, new_pt, 0, use_160=use_sota160, keep_bufs=keep_resp_bufs):
                                kid_d0_override[r_kid] = new_d0
                                wall_reflections += 1
                                did_resp += 1
                        elif r_kind == "TAME_ADAPT":
                            mn_bin = min(tame_bins)
                            cands_b = [bi for bi, bv in enumerate(tame_bins) if bv == mn_bin]
                            if use_multi_kang:
                                r4_resp_idx += 1
                                b_pick = cands_b[_multi_off_fn(r4_resp_idx, len(cands_b), r4_seed)]
                                r4_resp_idx += 1
                            else:
                                b_pick = cands_b[int.from_bytes(os.urandom(2), "big") % len(cands_b)]
                            if use_sota_neg:
                                b_lo = (b_pick * half_span) // TAME_NBINS
                                b_hi = ((b_pick + 1) * half_span) // TAME_NBINS
                                b_w = max(1, b_hi - b_lo)
                                off_r = _multi_off_fn(r4_resp_idx, b_w, r4_seed) if use_multi_kang else (int.from_bytes(os.urandom(24), "big") % b_w)
                                new_d0 = max(1, b_lo + off_r)
                            else:
                                b_lo = -half_span + (b_pick * span) // TAME_NBINS
                                b_hi = -half_span + ((b_pick + 1) * span) // TAME_NBINS
                                b_w = max(1, b_hi - b_lo)
                                off_r = _multi_off_fn(r4_resp_idx, b_w, r4_seed) if use_multi_kang else (int.from_bytes(os.urandom(24), "big") % b_w)
                                new_d0 = b_lo + off_r
                                if new_d0 == 0:
                                    new_d0 = 1
                            new_pt = scalar_mul(new_d0 % SECP_N or 1)
                            if self._respawn_k3s_kang(r_kid, k_threads, new_pt, 0, use_160=use_sota160, keep_bufs=keep_resp_bufs):
                                kid_d0_override[r_kid] = new_d0
                                tame_bins[b_pick] += 1
                                clone_respawns += 1
                                did_resp += 1
                        else:
                            if use_multi_kang:
                                r4_resp_idx += 1
                                base_r = _multi_off_fn(r4_resp_idx, w_rband, r4_seed) - (w_rband >> 1)
                            else:
                                base_r = (int.from_bytes(os.urandom(24), "big") % w_rband) - (w_rband >> 1)
                            is_w1 = (r_kid < tame_cnt + w1_cnt)
                            # Even offset for Wild1, odd offset for Wild2 -> guarantees 0 negative-mirror clones!
                            new_d0 = (base_r << 1) if is_w1 else ((base_r << 1) | 1)
                            if new_d0 == 0:
                                new_d0 = 2 if is_w1 else 1
                            off_pt = scalar_mul(new_d0 % SECP_N or 1)
                            new_pt = pt_add(q_prime if is_w1 else q_prime_neg, off_pt)
                            if new_pt and self._respawn_k3s_kang(r_kid, k_threads, new_pt, 1, use_160=use_sota160, keep_bufs=keep_resp_bufs):
                                kid_d0_override[r_kid] = new_d0
                                clone_respawns += 1
                                did_resp += 1
                    if did_resp > 0:
                        cl.clFinish(self.queue)
                        keep_resp_bufs.clear()
                        pp_need_prime = True

                _pend_tot = len(pending_dp_bytes) + len(pending_utame_bytes) + len(pending_uwild_bytes)
                if _pend_tot > 0 and (_pend_tot >= 256 * 65 or (time.perf_counter() - last_dp_flush) >= 5.0):
                    flush_dps()

                if solved_k:
                    # Flush any newly discovered Universal Tame DPs (NEVER delete utame_path — it stays for all future targets!)
                    if utame_path and pending_utame_bytes:
                        try:
                            with open(utame_path, "ab") as fdp:
                                fdp.write(pending_utame_bytes)
                        except Exception:
                            pass
                    pending_utame_bytes.clear()
                    pending_uwild_bytes.clear()
                    pending_dp_bytes.clear()
                    if uwild_path and os.path.exists(uwild_path):
                        try:
                            os.remove(uwild_path)
                        except Exception:
                            pass
                    if dp_cache_path and os.path.exists(dp_cache_path):
                        try:
                            os.remove(dp_cache_path)
                        except Exception:
                            pass
                    win_algo_lbl = f"UNIVERSAL_TAME_DP ({role})" if use_utame else "KANGAROO_OPENCL"
                    with self._lock:
                        self.win_event = {
                            "keyHex": f"{solved_k:064x}",
                            "target": {"id": cfg.get("id"), "addr": cfg.get("addr"), "reward": cfg.get("reward")},
                            "algo": win_algo_lbl,
                            "speed": spd,
                        }
                        self.running = False
                        self.speed = 0
                    return

                kang_sess_steps += steps_done
                kang_hit_budget = False
                if kang_budget_steps > 0 and kang_sess_steps >= kang_budget_next:
                    kang_hit_budget = True
                    while kang_budget_next <= kang_sess_steps:
                        kang_budget_next += kang_budget_steps
                kang_prog = 1.0 if kang_hit_budget else min(0.999, max(0.0, (kang_sess_steps - (kang_budget_next - kang_budget_steps)) / float(max(1, kang_budget_steps))))
                with self._lock:
                    self.speed = spd
                    self.eff_speed = spd
                    self.total_scanned += steps_done
                    self.pending_delta += steps_done
                    if kang_sample_k is not None:
                        self.last_key_hex = f"{kang_sample_k:x}"
                    self._ocl_trap_count = len(tame_traps) + len(wild_traps)
                    if use_utame:
                        self.utame_count = len(tame_traps)
                        self.uwild_count = len(wild_traps)
                    self._ocl_clone_respawns = clone_respawns
                    self._ocl_wall_reflections = wall_reflections
                    self.range_progress = kang_prog
                    if kang_hit_budget:
                        self.range_wraps += 1
                        self.range_done_reason = "KANG_BUDGET"
        except Exception as ex:
            print(f"[SiriuS Kangaroo Error] {ex}", flush=True)
            with self._lock:
                if my_sess == self._session_id:
                    self.error = f"Kangaroo çalışma hatası: {ex}"
                    self.running = False
                    self.speed = 0
                    self.eff_speed = 0
        finally:
            flush_dps()

    # ==================== NATIVE OPENCL TWIN-LEVEL PUZZLE CHAIN (k, 2k, 4k, 8k -> #71+#72+#73+#74) ====================
    def start_puzzle_chain(self, cfg):
        if not self.ready or not self.bloom_scan_kernel:
            return {"ok": False, "error": self.error or "OpenCL Puzzle Zincir motoru hazır değil"}
        self.stop()
        self._release_split_bsgs_bufs()
        raw_targets = cfg.get("targets") or []
        targets = []
        for t in raw_targets[:64]:
            h160 = str(t.get("targetHash160") or "").strip().lower().replace("0x", "")
            if len(h160) != 40:
                continue
            s_k = max(1, int(str(t.get("start", "1")).replace("0x", ""), 16))
            e_k = min(SECP_N - 1, int(str(t.get("end", "1")).replace("0x", ""), 16))
            if e_k < s_k:
                e_k = s_k
            targets.append({
                "id": t.get("id"),
                "addr": t.get("addr") or "",
                "reward": t.get("reward") or f"Puzzle #{t.get('id')}",
                "targetHash160": h160,
                "start": s_k,
                "end": e_k,
            })
        if not targets:
            return {"ok": False, "error": "Geçerli Puzzle zincir hedefi bulunamadı"}
        intensity = str(cfg.get("intensity", "HIGH")).upper()
        nt = self._p4_threads_for_intensity(intensity)
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = "PUZZLE_CHAIN"
            self.num_threads = nt
            self.win_event = None
            self.pending_delta = 0
            self.pending_traps = []
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.last_key_hex = ""
            t_ids = [str(t["id"]) for t in targets]
            self.active_target_id = "+".join(t_ids[:4]) + (f"+({len(t_ids)-4})" if len(t_ids) > 4 else "")
            self.active_target_count = len(targets)
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run_puzzle_chain_loop, args=(my_sess, targets, nt, cfg), daemon=True)
        self._thread.start()
        return {"ok": True, "mode": "PUZZLE_CHAIN", "threads": nt, "targets": t_ids, "device": self.device_name, "sessionId": my_sess}

    def _run_puzzle_chain_loop(self, my_sess, targets, num_threads, cfg):
        cl = self.cl
        orig_targets = list(targets)
        min_span = min((t["end"] - t["start"] + 1) for t in orig_targets)
        max_span = max((t["end"] - t["start"] + 1) for t in orig_targets)
        can_p4 = (
            self._p4_ready
            and (self.p4_s4_chain_kernel is not None or self.p4_s4_bloom_lean_kernel is not None or self.p4_s4_bloom_kernel is not None)
            and self._p4_half > 0
        )
        if can_p4:
            if min_span < 16384:
                eff_half = min(self._p4_half, 16)
            elif min_span < 131072:
                eff_half = min(self._p4_half, 32)
            elif min_span < 1048576:
                eff_half = min(self._p4_half, 64)
            elif min_span < 16777216:
                eff_half = min(self._p4_half, 192)
            else:
                eff_half = self._p4_half
        else:
            eff_half = HALF_STEPS
        eff_steps = eff_half * 2 + 1

        # v234 Koopman EV-Weighted Virtual Lanes for Stratified QMC on unequal-span chains (e.g. #71:56%, #72:25%, #73:12.5%, #74:6.25% -> +55% hit-prob/s!)
        want_qmc = (str(cfg.get("chainMode") or "").upper() == "QMC_STRATIFIED")
        lane_specs = []  # (orig_idx, tgt, sub_idx, sub_cnt)
        if want_qmc and not cfg.get("exactStart") and 2 <= len(orig_targets) <= 12 and max_span > min_span * 2 and num_threads >= 1024:
            min_bl = max(1, min_span.bit_length())
            scores_q = []
            for t in orig_targets:
                rew_m = re.search(r"([0-9]+(?:\.[0-9]+)?)", str(t.get("reward") or ""))
                rew_v = float(rew_m.group(1)) if rew_m else max(1.0, float(t.get("id") or 10) / 10.0)
                sp_t = max(1, t["end"] - t["start"] + 1)
                db = max(0, min(60, sp_t.bit_length() - min_bl))
                scores_q.append(rew_v / float(1 << db))
            total_vl = 16 if len(orig_targets) <= 8 else min(32, len(orig_targets) * 2)
            vl_cnts = [1] * len(orig_targets)
            for _ in range(total_vl - len(orig_targets)):
                best_i = max(range(len(orig_targets)), key=lambda i: scores_q[i] / vl_cnts[i])
                vl_cnts[best_i] += 1
            for oi, (t, cnt_i) in enumerate(zip(orig_targets, vl_cnts)):
                for si in range(cnt_i):
                    lane_specs.append((oi, t, si, cnt_i))
            parts_q = [f"#{t['id']}:{100.0 * c / total_vl:.0f}%" for t, c in zip(orig_targets, vl_cnts)]
            with self._lock:
                self.alloc_summary = f"QMC-Koopman ({', '.join(parts_q[:5])})"
        else:
            for oi, t in enumerate(orig_targets):
                lane_specs.append((oi, t, 0, 1))
            with self._lock:
                self.alloc_summary = f"QMC-Tekil ({num_threads:,} bölge)" if (want_qmc and len(orig_targets) == 1) else ""

        n_lanes = len(lane_specs)
        first_vl_for_orig = {}
        for vl_i, (oi, _, _, _) in enumerate(lane_specs):
            if oi not in first_vl_for_orig:
                first_vl_for_orig[oi] = vl_i

        max_groups = min(65536, max(1, num_threads // n_lanes))
        if min_span < max_groups * eff_steps:
            groups = max(1, min(max_groups, (min_span + eff_steps - 1) // eff_steps))
        else:
            groups = max_groups
        active_threads = groups * n_lanes
        eff_threads = min(self.max_threads, max(64, ((active_threads + 63) // 64) * 64))
        use_p4_chain = can_p4 and self._ensure_polaris_buffers(eff_threads)
        if not use_p4_chain:
            eff_half = HALF_STEPS
            eff_steps = eff_half * 2 + 1
            if min_span < max_groups * eff_steps:
                groups = max(1, min(max_groups, (min_span + eff_steps - 1) // eff_steps))
            active_threads = groups * n_lanes
            eff_threads = min(self.max_threads, max(64, ((active_threads + 63) // 64) * 64))
        disp_stride = groups * eff_steps
        p4_chunk_sz = self._p4_chunk_for_threads(eff_threads)

        # Algorithm 3 (v234): Stratified Quasi-Random Jump-Chain (PUZZLE_CHAIN_QMC & STRATIFIED_QMC_SINGLE)
        # Distributes up to 55,296 threads uniformly across 0%-100% with Koopman virtual lanes, 0% block bleed, & Weyl macro-windows!
        qmc_mode = want_qmc and (min_span >= max(eff_steps * 4, groups * eff_steps * 2))
        qmc_stride = max(eff_steps, (min_span // max(1, groups)) | 1) if qmc_mode else eff_steps
        if qmc_mode and qmc_stride * groups > min_span:
            qmc_stride = max(eff_steps, (min_span // max(1, groups)))
        disp_adv_step = eff_steps if qmc_mode else disp_stride
        QMC_EPOCH_DISPS = 48 if (qmc_mode and qmc_stride >= eff_steps * 96) else 8
        qmc_blk_len = eff_steps * QMC_EPOCH_DISPS
        qmc_n_blks = max(1, qmc_stride // max(1, qmc_blk_len)) if qmc_mode else 1
        CHAIN_BLK_DISPS = 48
        chain_blk_sz = disp_stride * CHAIN_BLK_DISPS
        chain_n_blks = max(1, min_span // max(1, chain_blk_sz))
        qmc_seed_hex = str(cfg.get("sessionSeedHex") or "").strip().lower()
        try:
            qmc_seed64 = int(qmc_seed_hex[-16:] or "0", 16) & MASK64
        except Exception:
            qmc_seed64 = 0x9E3779B97F4A7C15
        if qmc_seed64 == 0:
            qmc_seed64 = int.from_bytes(os.urandom(8), "big") & MASK64
        qmc_seed64 ^= (max(0, int(cfg.get("seedEpoch") or 0)) * OCL_PHI64) & MASK64
        chain_strat_s = str(cfg.get("stdBaseStrategy") or "START_0")
        chain_strat_r = float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0)
        chain_has_explicit_strat = not (chain_strat_s in ("START_0", "") and chain_strat_r == 0.0)
        use_chain_feistel = (not qmc_mode and not cfg.get("exactStart") and min_span > 268435456 and chain_n_blks >= 4)

        # Dual-Duty Hybrid Mode for PUZZLE_CHAIN (api_ek ONLY: +P -> exact 1..64 puzzles, -P/±λP/±λ²P -> 23,667 BTC wallets!)
        req_hybrid = str(cfg.get("hybridIlaveMode") or "OFF").upper()
        if req_hybrid not in ("2X", "2X_P2SH", "6X", "6X_P2SH"):
            req_hybrid = "OFF"
        use_chain_hybrid = False
        hybrid_hset = set()
        hybrid_p2sh_set = set()
        hybrid_addr_map = {}
        hybrid_p2sh_addr_map = {}
        extra_custom = cfg.get("customHash160List") or []
        target_map = {t["targetHash160"]: t for t in targets}

        if req_hybrid != "OFF" and use_p4_chain and self.p4_s4_chain_hyb_2x_kernel and self._chain_mask_buf and self._chain_h160_buf:
            emb_h160, emb_p2sh, emb_amap, emb_p2sh_amap = self._load_embedded_ilave_pool()
            hyb_use_p2sh = req_hybrid.endswith("_P2SH")
            if emb_h160 or extra_custom:
                src_h = emb_h160 if emb_h160 else list(extra_custom)
                src_p2sh = emb_p2sh if hyb_use_p2sh else []
                hyb_bloom, hybrid_hset, hybrid_p2sh_set = self._build_hash160_bloom(src_h, "", src_p2sh)
                hybrid_addr_map = emb_amap
                hybrid_p2sh_addr_map = emb_p2sh_amap
                cl.clEnqueueWriteBuffer(self.queue, self.bloom_buf, 1, 0, BLOOM_WORDS * 4, hyb_bloom, 0, None, None)
                use_chain_hybrid = True

        # Build 2 MB Bloom filter with all selected puzzle targets (+ optional custom side-check list) when NOT Dual-Duty Hybrid
        custom_hset = set()
        if not use_chain_hybrid:
            all_h160 = [t["targetHash160"] for t in targets] + list(extra_custom)
            bloom_arr, custom_hset, _ = self._build_hash160_bloom(all_h160, "", None)
            cl.clEnqueueWriteBuffer(self.queue, self.bloom_buf, 1, 0, BLOOM_WORDS * 4, bloom_arr, 0, None, None)

        # Build 8 KB (65,536-bit) L1 Round-76 early-abort bitmask + exact 1.28 KB chainH160 table
        use_chain_fast = (
            use_p4_chain
            and not use_chain_hybrid
            and len(extra_custom) == 0
            and self.p4_s4_chain_kernel is not None
            and self._chain_mask_buf is not None
        )
        if use_chain_fast or use_chain_hybrid:
            cmask = (c_uint32 * 2048)()
            ch160 = (c_uint32 * (64 * 5))()
            for ti_c, t in enumerate(targets):
                hw = hash160_hex_to_u32x5(t["targetHash160"])
                v2 = (bswap32(hw[2]) - 0x10325476) & 0xFFFFFFFF
                cmask[v2 & 2047] |= (1 << ((v2 >> 11) & 31))
                for wi in range(5):
                    ch160[ti_c * 5 + wi] = hw[wi]
            cl.clEnqueueWriteBuffer(self.queue, self._chain_mask_buf, 1, 0, 2048 * 4, cmask, 0, None, None)
            if use_chain_hybrid and self._chain_h160_buf:
                cl.clEnqueueWriteBuffer(self.queue, self._chain_h160_buf, 1, 0, 64 * 5 * 4, ch160, 0, None, None)

        with self._lock:
            self.hybrid_mode = req_hybrid if use_chain_hybrid else "OFF"
            self.hybrid_pool_count = (len(hybrid_hset) + len(hybrid_p2sh_set)) if use_chain_hybrid else 0

        # Upload jump table: 1G..eff_half*G and dispatch advance = disp_adv_step * G
        self._last_j_kpd = -1
        self._gpu_anchor = None
        disp_adv = scalar_mul(disp_adv_step % SECP_N or 1)
        slots = eff_half + 1
        jx = (c_uint32 * (slots * 8))()
        jy = (c_uint32 * (slots * 8))()
        j_pts_src = self._p4_jump_pts if use_p4_chain else self._jump_pts
        for s in range(eff_half):
            px, py = j_pts_src[s]
            x8, y8 = int_to_u32x8(px), int_to_u32x8(py)
            for i in range(8):
                jx[s * 8 + i] = x8[i]
                jy[s * 8 + i] = y8[i]
        dx8, dy8 = int_to_u32x8(disp_adv[0]), int_to_u32x8(disp_adv[1])
        for i in range(8):
            jx[eff_half * 8 + i] = dx8[i]
            jy[eff_half * 8 + i] = dy8[i]
        if use_p4_chain:
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, 0, slots * 32, jx, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, 0, slots * 32, jy, 0, None, None)
            self._p4_last_j_sig = None
        else:
            cl.clEnqueueWriteBuffer(self.queue, self.jX_buf, 1, 0, slots * 32, jx, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.jY_buf, 1, 0, slots * 32, jy, 0, None, None)

        step64_pt = scalar_mul(qmc_stride % SECP_N or 1)
        is_dynamic = (str(cfg.get("stdBaseStrategy") or "") == "DYNAMIC" or float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0) == -7.0)
        dyn_dwell_sec = max(2.0, float(cfg.get("seedDynamicIntervalMs") or 15000) / 1000.0) if (str(cfg.get("seedDynamicIntervalMode") or "AUTO") != "AUTO" and cfg.get("seedDynamicIntervalMs")) else 15.0

        # Configure GPU batched-affine anchor builder (<3ms for 65,536 threads across 4..64 lanes!)
        CHAIN_OFF1 = (1 << 200) + 0x5A3C7E911B2D4F63
        CHAIN_OFF2 = (1 << 201) + 0x3141592653589793
        use_gpu_builder = bool(
            use_p4_chain
            and self.p4_chain_bdx_kernel
            and self.p4_chain_badd_kernel
            and self._chain_tbl_buf
        )
        chain_tbl_sig = (eff_steps, qmc_stride)
        if use_gpu_builder:
            if self._chain_tbl_steps != chain_tbl_sig:
                t_lo = batch_advance_points(scalar_mul(CHAIN_OFF1), step64_pt, 256)
                t_hi = batch_advance_points(scalar_mul(CHAIN_OFF2), scalar_mul((256 * qmc_stride) % SECP_N or 1), 256)
                t_arr = (c_uint32 * (512 * 16))()
                for idx_t, pt_t in enumerate(t_lo):
                    x8, y8 = int_to_u32x8(pt_t[0]), int_to_u32x8(pt_t[1])
                    base_o = idx_t * 16
                    for w in range(8):
                        t_arr[base_o + w] = x8[w]
                        t_arr[base_o + 8 + w] = y8[w]
                for idx_t, pt_t in enumerate(t_hi):
                    x8, y8 = int_to_u32x8(pt_t[0]), int_to_u32x8(pt_t[1])
                    base_o = (256 + idx_t) * 16
                    for w in range(8):
                        t_arr[base_o + w] = x8[w]
                        t_arr[base_o + 8 + w] = y8[w]
                cl.clEnqueueWriteBuffer(self.queue, self._chain_tbl_buf, 1, 64 * 16 * 4, 512 * 16 * 4, t_arr, 0, None, None)
                self._chain_tbl_steps = chain_tbl_sig
            b_chunk = self._p4_chunk_for_threads(eff_threads)
            g_b_all = c_size_t(eff_threads)
            g_b_inv = c_size_t(eff_threads // b_chunk)
            l_b_64 = c_size_t(64)
            kbx, kba = self.p4_chain_bdx_kernel, self.p4_chain_badd_kernel
            cl.clSetKernelArg(kbx, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._chain_tbl_buf)))
            cl.clSetKernelArg(kbx, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(kbx, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
            cl.clSetKernelArg(kbx, 3, 4, byref(c_uint32(eff_threads)))
            cl.clSetKernelArg(kbx, 4, 4, byref(c_uint32(n_lanes)))
            cl.clSetKernelArg(kbx, 5, 4, byref(c_uint32(active_threads)))
            cl.clSetKernelArg(kba, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._chain_tbl_buf)))
            cl.clSetKernelArg(kba, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
            cl.clSetKernelArg(kba, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
            cl.clSetKernelArg(kba, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
            cl.clSetKernelArg(kba, 4, 4, byref(c_uint32(eff_threads)))
            cl.clSetKernelArg(kba, 5, 4, byref(c_uint32(n_lanes)))
            cl.clSetKernelArg(kba, 6, 4, byref(c_uint32(active_threads)))
            cl.clSetKernelArg(self.p4_s2_kernel, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
            cl.clSetKernelArg(self.p4_s2_kernel, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
            cl.clSetKernelArg(self.p4_s2_kernel, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
            cl.clSetKernelArg(self.p4_s2_kernel, 3, 4, byref(c_uint32(eff_threads)))
            cl.clSetKernelArg(self.p4_s2_kernel, 4, 4, byref(c_uint32(b_chunk)))

        def upload_lane_anchors(anchors):
            if use_gpu_builder:
                l_arr = (c_uint32 * (n_lanes * 16))()
                for L in range(n_lanes):
                    k_b = (anchors[L] + eff_half - CHAIN_OFF1 - CHAIN_OFF2) % SECP_N
                    pt_b = scalar_mul(k_b or 1)
                    x8, y8 = int_to_u32x8(pt_b[0]), int_to_u32x8(pt_b[1])
                    base_o = L * 16
                    for w in range(8):
                        l_arr[base_o + w] = x8[w]
                        l_arr[base_o + 8 + w] = y8[w]
                cl.clEnqueueWriteBuffer(self.queue, self._chain_tbl_buf, 1, 0, n_lanes * 16 * 4, l_arr, 0, None, None)
                cl.clSetKernelArg(self.p4_s2_kernel, 4, 4, byref(c_uint32(b_chunk)))
                for stg in (0, 1):
                    cl.clSetKernelArg(kbx, 6, 4, byref(c_uint32(stg)))
                    cl.clSetKernelArg(kba, 7, 4, byref(c_uint32(stg)))
                    cl.clEnqueueNDRangeKernel(self.queue, kbx, 1, None, byref(g_b_all), byref(l_b_64), 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, self.p4_s2_kernel, 1, None, byref(g_b_inv), byref(l_b_64), 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, kba, 1, None, byref(g_b_all), byref(l_b_64), 0, None, None)
                cl.clSetKernelArg(self.p4_s2_kernel, 4, 4, byref(c_uint32(p4_chunk_sz)))
                return
            ptx_arr = (c_uint32 * (eff_threads * 8))()
            pty_arr = (c_uint32 * (eff_threads * 8))()
            first_x8 = first_y8 = None
            for L in range(n_lanes):
                pts_l = batch_advance_points(scalar_mul((anchors[L] + eff_half) % SECP_N or 1), step64_pt, groups)
                for g in range(groups):
                    tid = g * n_lanes + L
                    x8, y8 = int_to_u32x8(pts_l[g][0]), int_to_u32x8(pts_l[g][1])
                    if tid == 0:
                        first_x8, first_y8 = x8, y8
                    for w in range(8):
                        ptx_arr[w * eff_threads + tid] = x8[w]
                        pty_arr[w * eff_threads + tid] = y8[w]
            if active_threads < eff_threads and first_x8 is not None:
                for tid in range(active_threads, eff_threads):
                    for w in range(8):
                        ptx_arr[w * eff_threads + tid] = first_x8[w]
                        pty_arr[w * eff_threads + tid] = first_y8[w]
            cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, eff_threads * 32, ptx_arr, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, eff_threads * 32, pty_arr, 0, None, None)

        chain_is_t4d = (chain_strat_s == "TENSOR_4D" or float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0) == -10.0)
        chain_is_fano7 = (chain_strat_s == "FANO_7D" or float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0) == -12.0)
        chain_is_lee19 = (chain_strat_s == "LEE_19D" or float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0) == -11.0)
        chain_is_twin26 = (chain_strat_s == "TWIN_26D" or float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0) == -13.0)
        chain_perm_mode = "TENSOR_4D" if chain_is_t4d else ("FANO_7D" if chain_is_fano7 else ("LEE_19D" if chain_is_lee19 else ("TWIN_26D" if chain_is_twin26 else "FEISTEL_PRP")))
        qmc_perm_mode = "TENSOR_4D" if chain_is_t4d else ("FANO_7D" if chain_is_fano7 else ("LEE_19D" if chain_is_lee19 else ("TWIN_26D" if chain_is_twin26 else "STEINHAUS_WEYL")))
        chain_strat_shift = 0
        chain_seed_anchor0 = targets[0]["start"]
        if use_chain_feistel and chain_has_explicit_strat and not is_dynamic:
            t0_min_s, t0_max_s = targets[0]["start"], targets[0]["end"]
            chain_seed_anchor0 = ocl_compute_seed_anchor(cfg, t0_min_s, t0_max_s, disp_stride, 0)
            pb0_c = ocl_compute_block_index(chain_perm_mode, 0, chain_n_blks, qmc_seed64 ^ (t0_min_s & MASK64))
            sb0_c = max(0, min(chain_n_blks - 1, (chain_seed_anchor0 - t0_min_s) // chain_blk_sz))
            chain_strat_shift = (sb0_c - pb0_c) % chain_n_blks

        def build_and_upload_lanes(dyn_step):
            if qmc_mode:
                anchors = []
                for L, (oi, tgt, sub_idx, sub_cnt) in enumerate(lane_specs):
                    t_min, t_max = tgt["start"], tgt["end"]
                    t_span = max(1, t_max - t_min + 1)
                    # Disjoint sub-stratum per Koopman virtual lane (0.00% inter-lane overlap!)
                    sub_w = max(qmc_blk_len, qmc_stride // max(1, sub_cnt))
                    sub_off = sub_idx * sub_w
                    sub_n_blks = max(1, sub_w // max(1, qmc_blk_len))
                    # v234/v241 Exact-Bijection Weyl or 4D CRT x R4 macro-window rotation across wider lanes!
                    n_macro = max(1, t_span // max(1, min_span))
                    if cfg.get("exactStart") and dyn_step == 0:
                        qb = 0
                        macro_idx = 0
                    else:
                        sub_step = dyn_step // n_macro
                        qb = ocl_compute_block_index(qmc_perm_mode, (sub_step + 1) % sub_n_blks, sub_n_blks, (qmc_seed64 ^ (L * 0x9E3779B97F4A7C15)) & MASK64)
                        macro_idx = ocl_compute_block_index(qmc_perm_mode, dyn_step % n_macro, n_macro, (qmc_seed64 ^ (oi * 0xBF58476D1CE4E5B9)) & MASK64) if n_macro > 1 else 0
                    cand_l = t_min + macro_idx * min_span + sub_off + qb * qmc_blk_len
                    max_base = max(t_min, t_max - (groups - 1) * qmc_stride)
                    if cand_l > max_base:
                        cand_l = t_min + ((cand_l - t_min) % max(1, max_base - t_min + 1))
                    anchors.append(cand_l)
                upload_lane_anchors(anchors)
                return anchors
            t0_min, t0_max = orig_targets[0]["start"], orig_targets[0]["end"]
            if cfg.get("exactStart"):
                base_k0 = t0_min
            elif is_dynamic:
                base_k0 = ocl_compute_seed_anchor(cfg, t0_min, t0_max, disp_stride, dyn_step)
            elif use_chain_feistel:
                if dyn_step == 0 and chain_has_explicit_strat:
                    base_k0 = chain_seed_anchor0
                else:
                    pb_c = (ocl_compute_block_index(chain_perm_mode, dyn_step, chain_n_blks, qmc_seed64 ^ (t0_min & MASK64)) + chain_strat_shift) % chain_n_blks
                    base_k0 = min(t0_max, t0_min + pb_c * chain_blk_sz)
            else:
                base_k0 = ocl_compute_seed_anchor(cfg, t0_min, t0_max, disp_stride, dyn_step)
            anchors = []
            for L, (oi, tgt, _, _) in enumerate(lane_specs):
                _bit_shift = tgt["start"].bit_length() - t0_min.bit_length()
                if cfg.get("exactStart"):
                    cand_l = tgt["start"]
                elif L > 0 and 0 < _bit_shift <= 16 and tgt["start"] == (t0_min << _bit_shift) and tgt["end"] <= ((t0_max << _bit_shift) | ((1 << _bit_shift) - 1)):
                    cand_l = base_k0 << _bit_shift
                elif L == 0:
                    cand_l = base_k0
                else:
                    cand_l = ocl_compute_seed_anchor(cfg, tgt["start"], tgt["end"], disp_stride, dyn_step + L)
                if cand_l < tgt["start"] or cand_l > tgt["end"]:
                    t_span = max(1, tgt["end"] - tgt["start"] + 1)
                    cand_l = tgt["start"] + ((cand_l - tgt["start"]) % t_span)
                anchors.append(cand_l)
            upload_lane_anchors(anchors)
            return anchors

        # Resume checkpoint for Puzzle Chain (NEVER saved if ANY target in the chain is a solved test puzzle!)
        use_cckpt = (not cfg.get("exactStart") and bool(cfg.get("persistCkpt", True)) and not any(self._is_solved_target(t.get("id"), t) for t in targets))
        cckpt_strat = f"{cfg.get('stdBaseStrategy') or 'START_0'}:{cfg.get('stdAlgorithmStartOffsetRatio') or 0}:{cfg.get('seedEpoch') or 0}"
        cckpt_sig = hashlib.sha1((cckpt_strat + "|" + "|".join(f"{t['id']}:{t['start']:x}:{t['end']:x}" for t in targets)).encode("ascii")).hexdigest()[:16]
        cckpt_key = f"{'QMC_CHAIN' if qmc_mode else ('FCHAIN' if use_chain_feistel else 'CHAIN')}_{cckpt_sig}"
        c_res = self._load_mode_ckpt(cckpt_key) if use_cckpt else None
        dyn_step = int(c_res.get("dynStep", 0)) if isinstance(c_res, dict) else 0
        loaded_a = None
        if not qmc_mode and not use_chain_feistel and isinstance(c_res, dict) and isinstance(c_res.get("anchors"), list) and len(c_res["anchors"]) == n_lanes:
            try:
                cand_a = [int(h, 16) for h in c_res["anchors"]]
                if all(targets[L]["start"] <= cand_a[L] <= targets[L]["end"] for L in range(n_lanes)):
                    loaded_a = cand_a
            except Exception:
                loaded_a = None
        if loaded_a is not None:
            lane_anchors = loaded_a
            upload_lane_anchors(lane_anchors)
        else:
            lane_anchors = build_and_upload_lanes(dyn_step)
        qmc_disps_in_epoch = 0
        qmc_disp_g = int(qmc_seed64 % max(1, groups))
        chain_disps_in_blk = 0
        dyn_slice_start = time.perf_counter()
        c_last_t = time.perf_counter()

        g_size = c_size_t(eff_threads)
        l_size = c_size_t(64)
        zero_hit = (c_uint32 * 4)(0, 0, 0, 0)
        out_hit = (c_uint32 * 4)(0, 0, 0, 0)
        hits_buf = (c_uint32 * (1 + MAX_BSGS_HITS * 3))()
        hyb_mult = (6 if req_hybrid.startswith("6X") else 2) if use_chain_hybrid else 1
        span_bd_cap = max(1, min_span // max(1, disp_stride))
        if use_p4_chain:
            p4_k4, p4_darg, g_inv_c = self._set_polaris_args(
                eff_threads, half_steps=eff_half, use_bloom=(not use_chain_fast and not use_chain_hybrid),
                use_glv6=False, check_p2sh=0, use_chain_mask=use_chain_fast,
                chain_hybrid_mode=req_hybrid if use_chain_hybrid else "OFF",
                chain_n_targets=len(orig_targets)
            )
            base_max_bd = 3 if (use_chain_hybrid and hyb_mult == 6) else 6
            max_bd = min(base_max_bd, span_bd_cap)
            batch_disps = min(max_bd, 1 if (min_span <= disp_stride or (use_chain_hybrid and hyb_mult == 6)) else 2)
        else:
            kern = self.bloom_scan_kernel
            self._set_bloom_scan_args(kern, eff_threads, 0)
            max_bd = min(32, span_bd_cap)
            batch_disps = min(max_bd, 1 if min_span <= disp_stride else 8)

        use_chain_s4_cand = bool(use_p4_chain and not use_chain_hybrid and (use_chain_fast or p4_k4 == self.p4_s4_bloom_lean_kernel))
        chain_cand_host = (c_uint32 * S4_CAND_WORDS)() if use_chain_s4_cand else None
        chain_bset = ({bytes.fromhex(h) for h in target_map if len(h) == 40} | {bytes.fromhex(h) for h in custom_hset if len(h) == 40}) if use_chain_s4_cand else None
        chain_target_span = max(1, (orig_targets[0]["end"] - orig_targets[0]["start"] + 1) if len(orig_targets) == 1 else min_span)
        chain_cov_keys = 0

        with self._lock:
            self._gpu_blocks_issued = 0
            self._cpu_slices_issued = 0
            self._chain_ctx = {
                "targets": orig_targets,
                "gpu_anchors": [lane_anchors[first_vl_for_orig[oi]] for oi in range(len(orig_targets))],
                "gpu_guard": min(max(disp_stride * 4, 4194304), max(disp_stride, min_span)),
                "cpu_hi": [t["end"] for t in orig_targets],
                "next_lane": 0,
            }

        try:
          cl.clFinish(self.queue)
          while not self._stop_ev.is_set():
            with self._lock:
                if not self.running or my_sess != self._session_id:
                    return
            if is_dynamic and min_span > disp_stride * 2 and (time.perf_counter() - dyn_slice_start) >= dyn_dwell_sec:
                dyn_step += 1
                lane_anchors = build_and_upload_lanes(dyn_step)
                with self._lock:
                    if self._chain_ctx:
                        self._chain_ctx["gpu_anchors"] = [lane_anchors[first_vl_for_orig[oi]] for oi in range(len(orig_targets))]
                dyn_slice_start = time.perf_counter()
            # v234 Exact 0.00% block-bleed cap: never overshoot QMC_EPOCH_DISPS or CHAIN_BLK_DISPS!
            cur_bdisp = batch_disps
            if qmc_mode:
                cur_bdisp = max(1, min(cur_bdisp, QMC_EPOCH_DISPS - qmc_disps_in_epoch))
            elif use_chain_feistel:
                cur_bdisp = max(1, min(cur_bdisp, CHAIN_BLK_DISPS - chain_disps_in_blk))
            t0 = time.perf_counter()
            if use_chain_hybrid:
                cl.clEnqueueWriteBuffer(self.queue, self.out_buf, 0, 0, 16, zero_hit, 0, None, None)
            elif use_chain_s4_cand:
                cl.clEnqueueWriteBuffer(self.queue, self._s4_cand_buf, 0, 0, 4, zero_hit, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.bsgs_hit_buf, 0, 0, 4, zero_hit, 0, None, None)
            if use_p4_chain:
                for d in range(cur_bdisp):
                    self._enqueue_p4_ec(g_size, g_inv_c, l_size)
                    cl.clSetKernelArg(p4_k4, p4_darg, 4, byref(c_uint32(d)))
                    cl.clEnqueueNDRangeKernel(self.queue, p4_k4, 1, None, byref(g_size), byref(l_size), 0, None, None)
            else:
                for d in range(cur_bdisp):
                    cl.clSetKernelArg(kern, 7, 4, byref(c_uint32(d)))
                    cl.clEnqueueNDRangeKernel(self.queue, kern, 1, None, byref(g_size), byref(l_size), 0, None, None)
            if use_chain_hybrid:
                cl.clEnqueueReadBuffer(self.queue, self.out_buf, 0, 0, 16, out_hit, 0, None, None)
            elif use_chain_s4_cand:
                cl.clEnqueueReadBuffer(self.queue, self._s4_cand_buf, 0, 0, S4_CAND_WORDS * 4, chain_cand_host, 0, None, None)
            cl.clEnqueueReadBuffer(self.queue, self.bsgs_hit_buf, 1, 0, (1 + MAX_BSGS_HITS * 3) * 4, hits_buf, 0, None, None)
            dt = max(1e-4, time.perf_counter() - t0)

            batch_keys = cur_bdisp * active_threads * eff_steps
            spd = int(batch_keys / dt)
            if cur_bdisp == batch_disps:
                if dt < (0.180 if use_p4_chain else 0.055) and batch_disps < max_bd:
                    batch_disps = min(max_bd, batch_disps + (1 if use_p4_chain else 2))
                elif dt > (0.400 if use_p4_chain else 0.140) and batch_disps > 1:
                    batch_disps = max(1, batch_disps >> 1)

            if use_chain_hybrid:
                # 1) Exact Primary Chain Puzzle Hit (+P)
                if out_hit[0] == 1:
                    h_tid = int(out_hit[1])
                    h_step = int(out_hit[2])
                    h_disp = int(out_hit[3])
                    if h_tid < active_threads:
                        g = h_tid // n_lanes
                        L = h_tid % n_lanes
                        found_k = (lane_anchors[L] + g * qmc_stride + h_disp * eff_steps + h_step) if qmc_mode else (lane_anchors[L] + h_disp * disp_stride + g * eff_steps + h_step)
                        if 0 < found_k < SECP_N:
                            pt_chk = scalar_mul(found_k)
                            if pt_chk:
                                pub_c = bytes([3 if (pt_chk[1] & 1) else 2]) + pt_chk[0].to_bytes(32, "big")
                                hc = hashlib.new("ripemd160", hashlib.sha256(pub_c).digest()).hexdigest()
                                if hc in target_map:
                                    with self._lock:
                                        self.win_event = {
                                            "keyHex": f"{found_k:064x}",
                                            "target": target_map[hc],
                                            "algo": f"{'QMC_CHAIN' if qmc_mode else 'PUZZLE_CHAIN'}_L{L}_HYB_{req_hybrid}",
                                            "speed": spd * hyb_mult,
                                        }
                                        self.running = False
                                        self.speed = 0
                                    return
                # 2) Free Conjugate Side-Hunt Hits (-k, ±λk, ±λ²k -> 23,667 BTC wallets!)
                bh_cnt = min(MAX_BSGS_HITS, int(hits_buf[0]))
                glv_labels = ("+k", "-k", "+λk", "-λk", "+λ²k", "-λ²k")
                for bi in range(bh_cnt):
                    ob = 1 + bi * 3
                    h_tid = int(hits_buf[ob])
                    raw_step = int(hits_buf[ob + 1])
                    h_step = raw_step & 0x7FF
                    h_var = (raw_step >> 12) & 0x07
                    h_disp = int(hits_buf[ob + 2])
                    if h_tid >= active_threads or h_var < 1 or h_var >= 6:
                        continue
                    g = h_tid // n_lanes
                    L = h_tid % n_lanes
                    base_k = (lane_anchors[L] + g * qmc_stride + h_disp * eff_steps + h_step) if qmc_mode else (lane_anchors[L] + h_disp * disp_stride + g * eff_steps + h_step)
                    k0 = base_k % SECP_N
                    if h_var == 1:
                        found_k = (SECP_N - k0) % SECP_N
                    elif h_var == 2:
                        found_k = (k0 * SECP_LAMBDA) % SECP_N
                    elif h_var == 3:
                        found_k = (SECP_N - (k0 * SECP_LAMBDA) % SECP_N) % SECP_N
                    elif h_var == 4:
                        found_k = (k0 * SECP_LAMBDA2) % SECP_N
                    else:
                        found_k = (SECP_N - (k0 * SECP_LAMBDA2) % SECP_N) % SECP_N
                    if 1 <= found_k < SECP_N:
                        pt_chk = scalar_mul(found_k)
                        if pt_chk:
                            pub_c = bytes([3 if (pt_chk[1] & 1) else 2]) + pt_chk[0].to_bytes(32, "big")
                            hc_bytes = hashlib.new("ripemd160", hashlib.sha256(pub_c).digest()).digest()
                            hc = hc_bytes.hex()
                            hp2sh = hashlib.new("ripemd160", hashlib.sha256(b"\x00\x14" + hc_bytes).digest()).hexdigest() if hybrid_p2sh_set else ""
                            matched_h = hc if hc in hybrid_hset else (hp2sh if (hp2sh and hp2sh in hybrid_p2sh_set) else None)
                            if matched_h:
                                is_p2sh_hit = (matched_h == hp2sh and matched_h != hc)
                                real_addr = (hybrid_p2sh_addr_map.get(matched_h) if is_p2sh_hit else hybrid_addr_map.get(matched_h)) or matched_h
                                p_tag = " · 3... P2SH" if is_p2sh_hit else ""
                                with self._lock:
                                    self.win_event = {
                                        "keyHex": f"{found_k:064x}",
                                        "target": {"id": "ilave", "addr": real_addr, "reward": f"♻️ Hibrit Zincir Yan-Av ({glv_labels[h_var]}{p_tag} · {len(hybrid_hset)+len(hybrid_p2sh_set)} Cüzdan)"},
                                        "algo": f"CHAIN_HYBRID_{req_hybrid}",
                                        "speed": spd * hyb_mult,
                                    }
                                    self.running = False
                                    self.speed = 0
                                return
            else:
                h_cnt = min(MAX_BSGS_HITS, int(hits_buf[0]))
                step_mask_c = 0x7FF if use_p4_chain else 0xFF
                for bi in range(h_cnt):
                    ob = 1 + bi * 3
                    h_tid = int(hits_buf[ob])
                    h_step = int(hits_buf[ob + 1]) & step_mask_c
                    h_disp = int(hits_buf[ob + 2])
                    if h_tid >= active_threads:
                        continue
                    g = h_tid // n_lanes
                    L = h_tid % n_lanes
                    found_k = (lane_anchors[L] + g * qmc_stride + h_disp * eff_steps + h_step) if qmc_mode else (lane_anchors[L] + h_disp * disp_stride + g * eff_steps + h_step)
                    if found_k <= 0 or found_k >= SECP_N:
                        continue
                    pt_chk = scalar_mul(found_k)
                    if not pt_chk:
                        continue
                    pub_c = bytes([3 if (pt_chk[1] & 1) else 2]) + pt_chk[0].to_bytes(32, "big")
                    hc = hashlib.new("ripemd160", hashlib.sha256(pub_c).digest()).hexdigest()
                    if hc in target_map:
                        hit_tgt = target_map[hc]
                        with self._lock:
                            self.win_event = {
                                "keyHex": f"{found_k:064x}",
                                "target": hit_tgt,
                                "algo": f"{'QMC_CHAIN' if qmc_mode else 'PUZZLE_CHAIN'}_L{L}",
                                "speed": spd,
                            }
                            self.running = False
                            self.speed = 0
                        return
                    if hc in custom_hset:
                        with self._lock:
                            self.win_event = {
                                "keyHex": f"{found_k:064x}",
                                "target": {"id": "ilave", "addr": hc, "reward": "🎯 İlave Havuz (Zincir Yan Kontrol)"},
                                "algo": "PUZZLE_CHAIN_ILAVE",
                                "speed": spd,
                            }
                            self.running = False
                            self.speed = 0
                        return
                if use_chain_s4_cand and chain_cand_host is not None:
                    def _dec_chain(d, t, s):
                        if t >= active_threads:
                            return 0
                        g_i = t // n_lanes
                        l_i = t % n_lanes
                        return (lane_anchors[l_i] + g_i * qmc_stride + d * eff_steps + s) if qmc_mode else (lane_anchors[l_i] + d * disp_stride + g_i * eff_steps + s)
                    s4_chit = self._verify_s4_cands(chain_cand_host, chain_bset, _dec_chain)
                    if s4_chit is not None:
                        found_k, hc = s4_chit
                        if hc in target_map:
                            with self._lock:
                                self.win_event = {
                                    "keyHex": f"{found_k:064x}",
                                    "target": target_map[hc],
                                    "algo": f"{'QMC_CHAIN' if qmc_mode else 'PUZZLE_CHAIN'}",
                                    "speed": spd,
                                }
                                self.running = False
                                self.speed = 0
                            return
                        if hc in custom_hset:
                            with self._lock:
                                self.win_event = {
                                    "keyHex": f"{found_k:064x}",
                                    "target": {"id": "ilave", "addr": hc, "reward": "🎯 İlave Havuz (Zincir Yan Kontrol)"},
                                    "algo": "PUZZLE_CHAIN_ILAVE",
                                    "speed": spd,
                                }
                                self.running = False
                                self.speed = 0
                            return

            adv_lane = cur_bdisp * disp_adv_step
            if qmc_mode:
                qmc_disps_in_epoch += cur_bdisp
                for L in range(n_lanes):
                    lane_anchors[L] += adv_lane
                if qmc_disps_in_epoch >= QMC_EPOCH_DISPS:
                    qmc_disps_in_epoch = 0
                    dyn_step += 1
                    lane_anchors = build_and_upload_lanes(dyn_step)
                qmc_step_g = max(1, (groups * 618033) // 1000000) | 1
                qmc_disp_g = (qmc_disp_g + qmc_step_g) % max(1, groups)
                disp_chain_k = min(orig_targets[0]["end"], lane_anchors[0] + qmc_disp_g * qmc_stride)
            elif use_chain_feistel:
                chain_disps_in_blk += cur_bdisp
                for L in range(n_lanes):
                    lane_anchors[L] += adv_lane
                disp_chain_k = min(orig_targets[0]["end"], lane_anchors[0])
                if chain_disps_in_blk >= CHAIN_BLK_DISPS or any(lane_anchors[L] > lane_specs[L][1]["end"] for L in range(n_lanes)):
                    chain_disps_in_blk = 0
                    dyn_step += 1
                    lane_anchors = build_and_upload_lanes(dyn_step)
            else:
                wrapped = False
                for L in range(n_lanes):
                    lane_anchors[L] += adv_lane
                    if lane_anchors[L] > lane_specs[L][1]["end"]:
                        lane_anchors[L] = lane_specs[L][1]["start"]
                        wrapped = True
                if wrapped:
                    upload_lane_anchors(lane_anchors)
                disp_chain_k = min(orig_targets[0]["end"], lane_anchors[0])
            if use_cckpt and (time.perf_counter() - c_last_t) >= 5.0:
                self._save_mode_ckpt(cckpt_key, {"dynStep": dyn_step, "anchors": [f"{a:x}" for a in lane_anchors]})
                c_last_t = time.perf_counter()
            eff_batch = batch_keys * hyb_mult
            chain_cov_keys += cur_bdisp * groups * eff_steps
            chain_wrapped_now = (chain_cov_keys >= chain_target_span)
            if chain_wrapped_now:
                chain_cov_keys %= chain_target_span
            chain_prog_now = 1.0 if chain_wrapped_now else min(0.999, chain_cov_keys / float(chain_target_span))
            with self._lock:
                self._gpu_blocks_issued += 1
                if self._chain_ctx:
                    self._chain_ctx["gpu_anchors"] = [lane_anchors[first_vl_for_orig[oi]] for oi in range(len(orig_targets))]
                    self._chain_ctx["gpu_guard"] = min(max(adv_lane * 2, 4194304), max(adv_lane, min_span))
                self.primary_speed = spd
                self.speed = spd * hyb_mult
                self.eff_speed = spd * hyb_mult
                self.total_scanned += eff_batch
                self.pending_delta += eff_batch
                self.last_key_hex = f"{disp_chain_k:x}"
                self.range_progress = chain_prog_now
                if chain_wrapped_now:
                    self.range_wraps += 1
                    self.range_done_reason = "EXACT_100"
        finally:
            with self._lock:
                self._chain_ctx = None
            if use_cckpt and lane_anchors:
                self._save_mode_ckpt(cckpt_key, {"dynStep": dyn_step, "anchors": [f"{a:x}" for a in lane_anchors]})

    # ==================== NATIVE OPENCL GPU HEX-MASK / FIXED-PATTERN SCANNER (#71+ MASK-SCAN) ====================
    def start_mask_scan(self, cfg):
        if not self.ready or not self.kernel:
            return {"ok": False, "error": self.error or "OpenCL Mask-Scan motoru hazır değil"}
        self.stop()
        self._release_split_bsgs_bufs()
        raw_mask = str(cfg.get("maskHex") or "").strip().lower()
        if raw_mask.startswith("0x"):
            raw_mask = raw_mask[2:]
        if not raw_mask or len(raw_mask) > 64:
            return {"ok": False, "error": "Geçerli bir hex maskesi girin (örn: 4a?????????????? veya 4???f??????????3)"}
        h160 = str(cfg.get("targetHash160") or "").strip().lower().replace("0x", "")
        if len(h160) != 40:
            return {"ok": False, "error": "Geçerli hedef targetHash160 gerekli"}
        if len(_mask_excl_digits(cfg)) >= 16:
            return {"ok": False, "error": "Hariç tutulan hane sayısı 16 olamaz (en az 1 hane serbest kalmalı)"}
        fixed_val = 0
        free_nibs = []
        n_len = len(raw_mask)
        for pos, ch in enumerate(raw_mask):
            nib_idx = n_len - 1 - pos  # 0 = LSB nibble
            if ch in ("?", "*", "x"):
                free_nibs.append(nib_idx)
            elif ch in "0123456789abcdef":
                fixed_val |= int(ch, 16) << (nib_idx * 4)
            else:
                return {"ok": False, "error": f"Maskede geçersiz karakter: '{ch}' (sadece 0-9, a-f ve ? kullanın)"}
        free_nibs.sort()
        intensity = str(cfg.get("intensity", "HIGH")).upper()
        nt = self._p4_threads_for_intensity(intensity)
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = "MASK_SCAN"
            self.num_threads = nt
            self.win_event = None
            self.pending_delta = 0
            self.pending_traps = []
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.active_target_id = cfg.get("id") or "mask"
            self.active_target_count = 1
        self._stop_ev.clear()
        self._thread = threading.Thread(
            target=self._run_mask_scan_loop,
            args=(my_sess, raw_mask, fixed_val, free_nibs, h160, nt, cfg),
            daemon=True,
        )
        self._thread.start()
        return {"ok": True, "mode": "MASK_SCAN", "mask": raw_mask, "excluded": "".join("%x" % d for d in sorted(_mask_excl_digits(cfg))), "freeBits": len(free_nibs) * 4, "threads": nt, "device": self.device_name, "sessionId": my_sess}

    def _run_mask_scan_loop(self, my_sess, raw_mask, fixed_val, free_nibs, h160, num_threads, cfg):
        cl = self.cl
        tgt_obj = {
            "id": cfg.get("id") or "mask",
            "addr": cfg.get("addr") or "",
            "reward": cfg.get("reward") or f"🎯 Mask-Scan ({raw_mask})",
        }
        # Edge case: 0 wildcards (single exact key check)
        if not free_nibs:
            if 0 < fixed_val < SECP_N:
                pt = scalar_mul(fixed_val)
                if pt:
                    pub_c = bytes([3 if (pt[1] & 1) else 2]) + pt[0].to_bytes(32, "big")
                    if hashlib.new("ripemd160", hashlib.sha256(pub_c).digest()).hexdigest() == h160:
                        with self._lock:
                            self.win_event = {"keyHex": f"{fixed_val:064x}", "target": tgt_obj, "algo": "MASK_SCAN_GPU", "speed": 1}
                            self.running = False
                        return
            with self._lock:
                self.running = False
                self.speed = 0
            return

        # Decompose free nibbles into lowest contiguous block (GPU stride) + upper scattered nibbles
        low_nib = free_nibs[0]
        free_set = set(free_nibs)
        contig = 1
        while (low_nib + contig) in free_set:
            contig += 1
        # 🚫 Hariç tutulan haneler: jokerler yalnızca izinli hanelerle (karışık tabanlı sayaç) gezilir
        excl_set = _mask_excl_digits(cfg)
        allowed = [d for d in range(16) if d not in excl_set]
        radix = len(allowed)
        if excl_set:
            contig = min(contig, MASK_EXCL_LOW_CAP_NIBS)
        hi_nibs = free_nibs[contig:]
        stride = 1 << (low_nib * 4)
        low_span = 1 << (contig * 4)
        hi_total = radix ** len(hi_nibs)

        def scatter_hi(hi_idx):
            v = fixed_val
            for nib_idx in hi_nibs:
                hi_idx, r = divmod(hi_idx, radix)
                v |= allowed[r] << (nib_idx * 4)
            return v

        case_a = (low_span >= STEPS_PER_THREAD) and (low_span >= num_threads * STEPS_PER_THREAD or hi_total <= 256)
        use_p4_mask = (
            case_a
            and self._p4_ready
            and self._p4_half > 0
            and low_span >= 4096
        )
        eff_half = min(self._p4_half, 192) if use_p4_mask else HALF_STEPS
        eff_steps = eff_half * 2 + 1
        eff_nt = min(num_threads, max(64, (((low_span + eff_steps - 1) // eff_steps + 63) // 64) * 64)) if case_a else num_threads
        if use_p4_mask and not self._ensure_polaris_buffers(eff_nt):
            use_p4_mask = False
            eff_half = HALF_STEPS
            eff_steps = STEPS_PER_THREAD
            eff_nt = min(num_threads, max(64, (((low_span + eff_steps - 1) // eff_steps + 63) // 64) * 64))
        kpd = eff_nt * eff_steps
        disp_step_units = kpd if case_a else eff_steps

        # Upload strided jump table: 1*(stride*G)..eff_half*(stride*G) and disp_adv = (disp_step_units * stride) * G
        self._last_j_kpd = -1
        self._gpu_anchor = None
        s_pt = scalar_mul(stride)
        s_pts = batch_advance_points(s_pt, s_pt, eff_half)
        disp_adv = scalar_mul((disp_step_units * stride) % SECP_N or 1)
        slots = eff_half + 1
        jx = (c_uint32 * (slots * 8))()
        jy = (c_uint32 * (slots * 8))()
        for s in range(eff_half):
            x8, y8 = int_to_u32x8(s_pts[s][0]), int_to_u32x8(s_pts[s][1])
            for i in range(8):
                jx[s * 8 + i] = x8[i]
                jy[s * 8 + i] = y8[i]
        dx8, dy8 = int_to_u32x8(disp_adv[0]), int_to_u32x8(disp_adv[1])
        for i in range(8):
            jx[eff_half * 8 + i] = dx8[i]
            jy[eff_half * 8 + i] = dy8[i]
        if use_p4_mask:
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, 0, slots * 32, jx, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, 0, slots * 32, jy, 0, None, None)
            self._p4_last_j_sig = None
        else:
            cl.clEnqueueWriteBuffer(self.queue, self.jX_buf, 1, 0, slots * 32, jx, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.jY_buf, 1, 0, slots * 32, jy, 0, None, None)

        h_words = hash160_hex_to_u32x5(h160)
        target2_adj = (bswap32(h_words[2]) - 0x10325476) & 0xFFFFFFFF
        if use_p4_mask:
            p4_mk4, p4_mdarg, g_inv_m = self._set_polaris_args(eff_nt, half_steps=eff_half, use_bloom=False, h_words=h_words, target2_adj=target2_adj)
        else:
            self._set_common_args(eff_nt, h_words, target2_adj)
        g_size = c_size_t(eff_nt)
        l_size = c_size_t(64)
        zero_hit = (c_uint32 * 4)(0, 0, 0, 0)
        out_hit = (c_uint32 * 4)(0, 0, 0, 0)
        mask_cand_host = (c_uint32 * S4_CAND_WORDS)() if use_p4_mask else None
        mask_bset = {bytes.fromhex(h160)} if len(h160) == 40 else set()
        step64_stride_pt = scalar_mul((eff_steps * stride) % SECP_N or 1)

        # Precompute fast nibble point table for Case B (zero per-thread scalar_mul!)
        base_fixed_pt = scalar_mul((fixed_val + HALF_STEPS * stride) % SECP_N or 1) if not case_a else None
        hi_nib_pts = []
        if not case_a and hi_nibs:
            for nib_idx in hi_nibs:
                p1 = scalar_mul((1 << (nib_idx * 4)) % SECP_N or 1)
                row = [None] + batch_advance_points(p1, p1, 15)
                hi_nib_pts.append(row)

        # Seed-based starting offset inside Mask-Scan space (respects Başlatma Tohumu!)
        total_mask_space = hi_total * low_span
        start_linear = 0
        if not cfg.get("exactStart") and total_mask_space > 1:
            strat = str(cfg.get("stdBaseStrategy") or "START_0")
            ratio = float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0)
            if strat != "START_0" or ratio != 0.0:
                start_linear = ocl_compute_seed_anchor(cfg, 0, total_mask_space - 1, min(kpd, total_mask_space), 0)
        # Resume checkpoint for GPU Mask-Scan (ONLY unsolved puzzles!)
        use_mckpt = (not cfg.get("exactStart") and bool(cfg.get("persistCkpt", True)) and not self._is_solved_target(cfg.get("id"), cfg))
        mckpt_key = f"MASK_{cfg.get('id') or 'x'}_{raw_mask}_{h160[:12]}" + (("_x" + "".join("%x" % d for d in sorted(excl_set))) if excl_set else "")
        m_res = self._load_mode_ckpt(mckpt_key) if use_mckpt else None
        if isinstance(m_res, dict) and 0 <= int(m_res.get("hiIdx", -1)) < hi_total:
            hi_idx = int(m_res["hiIdx"])
            init_lo = max(0, min(low_span - 1, int(m_res.get("loCur", 0))))
        else:
            hi_idx = (start_linear // low_span) % hi_total
            init_lo = start_linear % low_span
        m_last_t = time.perf_counter()
        lo_cur = init_lo
        batch_disps = 2 if use_p4_mask else 8
        try:
          while hi_idx < hi_total and not self._stop_ev.is_set():
            with self._lock:
                if not self.running or my_sess != self._session_id:
                    return
            if case_a:
                hi_val = scatter_hi(hi_idx)
                lo_cur = init_lo
                init_lo = 0
                pts = batch_advance_points(scalar_mul((hi_val + (lo_cur + eff_half) * stride) % SECP_N or 1), step64_stride_pt, eff_nt)
                ptx_arr = (c_uint32 * (eff_nt * 8))()
                pty_arr = (c_uint32 * (eff_nt * 8))()
                for tid in range(eff_nt):
                    x8, y8 = int_to_u32x8(pts[tid][0]), int_to_u32x8(pts[tid][1])
                    for w in range(8):
                        ptx_arr[w * eff_nt + tid] = x8[w]
                        pty_arr[w * eff_nt + tid] = y8[w]
                cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, eff_nt * 32, ptx_arr, 0, None, None)
                cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, eff_nt * 32, pty_arr, 0, None, None)

                while lo_cur < low_span and not self._stop_ev.is_set():
                    with self._lock:
                        if not self.running or my_sess != self._session_id:
                            return
                    rem_lo = low_span - lo_cur
                    b_disp = min(batch_disps, max(1, (rem_lo + kpd - 1) // kpd))
                    t0 = time.perf_counter()
                    if use_p4_mask:
                        cl.clEnqueueWriteBuffer(self.queue, self._s4_cand_buf, 0, 0, 4, zero_hit, 0, None, None)
                        for d in range(b_disp):
                            self._enqueue_p4_ec(g_size, g_inv_m, l_size)
                            cl.clSetKernelArg(p4_mk4, p4_mdarg, 4, byref(c_uint32(d)))
                            cl.clEnqueueNDRangeKernel(self.queue, p4_mk4, 1, None, byref(g_size), byref(l_size), 0, None, None)
                        cl.clEnqueueReadBuffer(self.queue, self._s4_cand_buf, 1, 0, S4_CAND_WORDS * 4, mask_cand_host, 0, None, None)
                    else:
                        cl.clEnqueueWriteBuffer(self.queue, self.out_buf, 0, 0, 16, zero_hit, 0, None, None)
                        for d in range(b_disp):
                            cl.clSetKernelArg(self.kernel, 6, 4, byref(c_uint32(d)))
                            cl.clEnqueueNDRangeKernel(self.queue, self.kernel, 1, None, byref(g_size), byref(l_size), 0, None, None)
                        cl.clEnqueueReadBuffer(self.queue, self.out_buf, 1, 0, 16, out_hit, 0, None, None)
                    dt = max(1e-4, time.perf_counter() - t0)
                    batch_keys = b_disp * kpd
                    spd = int(batch_keys / dt)
                    max_bd = 4 if use_p4_mask else 32
                    if dt < (0.160 if use_p4_mask else 0.055) and batch_disps < max_bd:
                        batch_disps = min(max_bd, batch_disps + (1 if use_p4_mask else 2))
                    elif dt > (0.380 if use_p4_mask else 0.140) and batch_disps > 1:
                        batch_disps = max(1, batch_disps >> 1)

                    if use_p4_mask:
                        def _dec_mask(d, t, s):
                            lo_off = lo_cur + d * kpd + t * eff_steps + s
                            return (hi_val + lo_off * stride) if lo_off < low_span else 0
                        s4_mhit = self._verify_s4_cands(mask_cand_host, mask_bset, _dec_mask)
                        if s4_mhit is not None:
                            found_k, _ = s4_mhit
                            if use_mckpt:
                                self._del_mode_ckpt(mckpt_key)
                                use_mckpt = False
                            with self._lock:
                                self.win_event = {"keyHex": f"{found_k:064x}", "target": tgt_obj, "algo": "MASK_SCAN_GPU", "speed": spd}
                                self.running = False
                                self.speed = 0
                            return
                    elif out_hit[0] == 1:
                        h_tid = int(out_hit[1])
                        h_step = int(out_hit[2])
                        h_disp = int(out_hit[3])
                        lo_off = lo_cur + h_disp * kpd + h_tid * eff_steps + h_step
                        found_k = hi_val + lo_off * stride
                        if lo_off < low_span and 0 < found_k < SECP_N:
                            pt_chk = scalar_mul(found_k)
                            if pt_chk:
                                pub_c = bytes([3 if (pt_chk[1] & 1) else 2]) + pt_chk[0].to_bytes(32, "big")
                                if hashlib.new("ripemd160", hashlib.sha256(pub_c).digest()).hexdigest() == h160:
                                    if use_mckpt:
                                        self._del_mode_ckpt(mckpt_key)
                                        use_mckpt = False
                                    with self._lock:
                                        self.win_event = {"keyHex": f"{found_k:064x}", "target": tgt_obj, "algo": "MASK_SCAN_GPU", "speed": spd}
                                        self.running = False
                                        self.speed = 0
                                    return
                    lo_cur += batch_keys
                    if use_mckpt and (time.perf_counter() - m_last_t) >= 5.0:
                        self._save_mode_ckpt(mckpt_key, {"hiIdx": hi_idx, "loCur": lo_cur})
                        m_last_t = time.perf_counter()
                    with self._lock:
                        self.speed = spd
                        self.eff_speed = spd
                        self.total_scanned += min(batch_keys, rem_lo)
                        self.pending_delta += min(batch_keys, rem_lo)
                        self.last_key_hex = f"{(hi_val + min(lo_cur, low_span - 1) * stride):x}"
                        self.range_progress = min(0.999, (hi_idx + min(1.0, lo_cur / float(max(1, low_span)))) / float(max(1, hi_total)))
                if not self._stop_ev.is_set():
                    hi_idx += 1
            else:
                # Case B: small low contiguous block; each thread scans one hi_idx across low_span
                cnt_hi = min(eff_nt, hi_total - hi_idx)
                ptx_arr = (c_uint32 * (eff_nt * 8))()
                pty_arr = (c_uint32 * (eff_nt * 8))()
                hi_vals = [0] * cnt_hi
                first_x8 = first_y8 = None
                for tid in range(cnt_hi):
                    h_i = hi_idx + tid
                    hv = scatter_hi(h_i)
                    hi_vals[tid] = hv
                    pt = base_fixed_pt
                    rem_i = h_i
                    for bp, row in enumerate(hi_nib_pts):
                        rem_i, r_i = divmod(rem_i, radix)
                        dig = allowed[r_i]
                        if dig:
                            pt = pt_add(pt, row[dig])
                    x8, y8 = int_to_u32x8(pt[0]), int_to_u32x8(pt[1])
                    if tid == 0:
                        first_x8, first_y8 = x8, y8
                    for w in range(8):
                        ptx_arr[w * eff_nt + tid] = x8[w]
                        pty_arr[w * eff_nt + tid] = y8[w]
                if cnt_hi < eff_nt and first_x8 is not None:
                    for tid in range(cnt_hi, eff_nt):
                        for w in range(8):
                            ptx_arr[w * eff_nt + tid] = first_x8[w]
                            pty_arr[w * eff_nt + tid] = first_y8[w]
                cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, eff_nt * 32, ptx_arr, 0, None, None)
                cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, eff_nt * 32, pty_arr, 0, None, None)

                b_disp = max(1, (low_span + STEPS_PER_THREAD - 1) // STEPS_PER_THREAD)
                t0 = time.perf_counter()
                cl.clEnqueueWriteBuffer(self.queue, self.out_buf, 0, 0, 16, zero_hit, 0, None, None)
                for d in range(b_disp):
                    cl.clSetKernelArg(self.kernel, 6, 4, byref(c_uint32(d)))
                    cl.clEnqueueNDRangeKernel(self.queue, self.kernel, 1, None, byref(g_size), byref(l_size), 0, None, None)
                cl.clEnqueueReadBuffer(self.queue, self.out_buf, 1, 0, 16, out_hit, 0, None, None)
                dt = max(1e-4, time.perf_counter() - t0)
                batch_keys = cnt_hi * low_span
                spd = int(batch_keys / dt)

                if out_hit[0] == 1:
                    h_tid = int(out_hit[1])
                    h_step = int(out_hit[2])
                    h_disp = int(out_hit[3])
                    lo_off = h_disp * STEPS_PER_THREAD + h_step
                    if h_tid < cnt_hi and lo_off < low_span:
                        found_k = hi_vals[h_tid] + lo_off * stride
                        if 0 < found_k < SECP_N:
                            pt_chk = scalar_mul(found_k)
                            if pt_chk:
                                pub_c = bytes([3 if (pt_chk[1] & 1) else 2]) + pt_chk[0].to_bytes(32, "big")
                                if hashlib.new("ripemd160", hashlib.sha256(pub_c).digest()).hexdigest() == h160:
                                    if use_mckpt:
                                        self._del_mode_ckpt(mckpt_key)
                                        use_mckpt = False
                                    with self._lock:
                                        self.win_event = {"keyHex": f"{found_k:064x}", "target": tgt_obj, "algo": "MASK_SCAN_GPU", "speed": spd}
                                        self.running = False
                                        self.speed = 0
                                    return
                hi_idx += cnt_hi
                if use_mckpt and (time.perf_counter() - m_last_t) >= 5.0:
                    self._save_mode_ckpt(mckpt_key, {"hiIdx": hi_idx, "loCur": 0})
                    m_last_t = time.perf_counter()
                with self._lock:
                    self.speed = spd
                    self.eff_speed = spd
                    self.total_scanned += batch_keys
                    self.pending_delta += batch_keys
                    self.last_key_hex = f"{hi_vals[cnt_hi - 1]:x}"
                    self.range_progress = min(0.999, hi_idx / float(max(1, hi_total)))
        finally:
            if use_mckpt and hi_idx < hi_total:
                self._save_mode_ckpt(mckpt_key, {"hiIdx": hi_idx, "loCur": lo_cur if case_a else 0})
        if not self._stop_ev.is_set() and hi_idx >= hi_total:
            with self._lock:
                if my_sess == self._session_id:
                    self.range_wraps += 1
                    self.range_done = True
                    self.range_done_reason = "EXACT_100"
                    self.range_progress = 1.0
        with self._lock:
            self.running = False
            self.speed = 0

    # ==================== NATIVE OPENCL 4D HYPERCUBE TENSOR-CRT ENGINE (v239) ====================
    def start_tensor4d(self, cfg):
        if not self.ready or not self._p4_ready:
            return {"ok": False, "error": self.error or "OpenCL Polaris-4S 4B Tensör motoru hazır değil"}
        self.stop()
        self._release_split_bsgs_bufs()
        raw_targets = cfg.get("targets") or []
        targets = []
        for t in raw_targets[:64]:
            h160 = str(t.get("targetHash160") or "").strip().lower().replace("0x", "")
            if len(h160) != 40:
                continue
            s_k = max(1, int(str(t.get("start", "1")).replace("0x", ""), 16))
            e_k = min(SECP_N - 1, int(str(t.get("end", "1")).replace("0x", ""), 16))
            if e_k < s_k:
                e_k = s_k
            targets.append({
                "id": t.get("id"),
                "addr": t.get("addr") or "",
                "reward": t.get("reward") or f"Puzzle #{t.get('id')}",
                "targetHash160": h160,
                "start": s_k,
                "end": e_k,
            })
        if not targets:
            return {"ok": False, "error": "Geçerli 4B Tensör hedefi bulunamadı"}
        intensity = str(cfg.get("intensity", "HIGH")).upper()
        nt = self._p4_threads_for_intensity(intensity)
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = "TENSOR_4D"
            self.num_threads = nt
            self.win_event = None
            self.pending_delta = 0
            self.pending_traps = []
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.primary_speed = 0
            self.last_key_hex = ""
            self.active_target_id = targets[0]["id"]
            self.active_target_count = len(targets)
            self.alloc_summary = ""
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run_tensor4d_loop, args=(my_sess, targets, nt, cfg), daemon=True)
        self._thread.start()
        return {"ok": True, "mode": "TENSOR_4D", "threads": nt, "targets": [str(t["id"]) for t in targets], "device": self.device_name, "sessionId": my_sess}

    def _run_tensor4d_loop(self, my_sess, targets, req_threads, cfg):
        cl = self.cl
        l_size = c_size_t(64)
        zero_hit = (c_uint32 * 4)(0, 0, 0, 0)
        use_ckpt = not bool(cfg.get("disableCheckpoints"))
        exact_start = bool(cfg.get("exactStart"))
        seed_hex = str(cfg.get("sessionSeedHex") or "").strip().lower()
        try:
            seed64 = 0 if exact_start else (int(seed_hex[-16:] or "0", 16) & MASK64)
        except Exception:
            seed64 = 0 if exact_start else 0x51A1053333

        # Build per-target 4D Tensor-CRT plans & resume state
        t_states = []
        for tgt in targets:
            min_k, max_k = tgt["start"], tgt["end"]
            plan = _select_4d_tensor_geometry(min_k, max_k, req_threads, self._p4_half)
            h_words = hash160_hex_to_u32x5(tgt["targetHash160"])
            t2_adj = (bswap32(h_words[2]) - 0x10325476) & 0xFFFFFFFF
            sig_s = f"{tgt['id']}|{min_k:x}|{max_k:x}|{plan.H if plan else 0}|{plan.num_threads if plan else 0}"
            ck_key = "TENSOR4D_" + hashlib.sha1(sig_s.encode("ascii")).hexdigest()[:16]
            persist_t = use_ckpt and not self._is_solved_target(tgt.get("id"), tgt)
            step0 = 0
            step_done = 0
            tail_cur = min_k + (plan.covered_keys if plan else 0)
            if plan:
                if not exact_start:
                    strat_s = str(cfg.get("stdBaseStrategy") or "START_0")
                    strat_r = float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0)
                    if not (strat_s in ("START_0", "TENSOR_4D", "") and strat_r in (0.0, -10.0)):
                        sa0 = ocl_compute_seed_anchor(cfg, min_k, max_k, plan.kpd, 0)
                        if min_k <= sa0 < min_k + plan.covered_keys:
                            step0 = plan.locate_step(sa0, seed64)
                if persist_t:
                    sv = self._load_mode_ckpt(ck_key)
                    if isinstance(sv, dict):
                        step_done = max(0, int(sv.get("stepDone", 0))) % max(1, plan.macro_cells)
                        if "step0" in sv:
                            step0 = int(sv["step0"]) % max(1, plan.macro_cells)
                        if "tailCur" in sv:
                            try:
                                tail_cur = max(min_k + plan.covered_keys, int(str(sv["tailCur"]), 16))
                            except Exception:
                                pass
            t_states.append({
                "tgt": tgt, "plan": plan, "h_words": h_words, "t2_adj": t2_adj,
                "ck_key": ck_key, "persist": persist_t, "step0": step0, "step_done": step_done,
                "disp_in_slab": 0, "tail_cur": tail_cur, "last_save": time.perf_counter(),
                "cached_jxy": None, "cached_pxy": None, "cached_anc": None,
            })

        use_t4d_cache = (1 < len(t_states) <= 8)

        def _upload_4d_jumps(plan, st_ref=None):
            slots = plan.H + 1
            if st_ref is not None and st_ref.get("cached_jxy") is not None:
                jx, jy = st_ref["cached_jxy"]
            else:
                jx = (c_uint32 * (slots * 8))()
                jy = (c_uint32 * (slots * 8))()
                for s in range(plan.H):
                    pt = scalar_mul(plan.jump_deltas[s] % SECP_N or 1)
                    ux, uy = int_to_u32x8(pt[0]), int_to_u32x8(pt[1])
                    for w in range(8):
                        jx[s * 8 + w] = ux[w]
                        jy[s * 8 + w] = uy[w]
                adv_pt = scalar_mul(plan.disp_adv_delta % SECP_N or 1)
                ux, uy = int_to_u32x8(adv_pt[0]), int_to_u32x8(adv_pt[1])
                for w in range(8):
                    jx[plan.H * 8 + w] = ux[w]
                    jy[plan.H * 8 + w] = uy[w]
                if use_t4d_cache and st_ref is not None:
                    st_ref["cached_jxy"] = (jx, jy)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, 0, slots * 32, jx, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, 0, slots * 32, jy, 0, None, None)
            self._p4_last_j_sig = None  # Invalidate 1D jump-table cache so switching back to 1D always re-syncs!

        def _upload_4d_anchors(base_anchor, plan, st_ref=None):
            nt_p = plan.num_threads
            if st_ref is not None and st_ref.get("cached_pxy") is not None:
                px, py = st_ref["cached_pxy"]
                cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, nt_p * 32, px, 0, None, None)
                cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, nt_p * 32, py, 0, None, None)
                self._gpu_anchor = None
                return st_ref["cached_anc"]
            base_pt = scalar_mul(base_anchor % SECP_N or 1)
            pts = build_4d_tensor_points(base_pt, plan)
            px = (c_uint32 * (nt_p * 8))()
            py = (c_uint32 * (nt_p * 8))()
            for tid in range(nt_p):
                ux, uy = int_to_u32x8(pts[tid][0]), int_to_u32x8(pts[tid][1])
                for w in range(8):
                    px[w * nt_p + tid] = ux[w]
                    py[w * nt_p + tid] = uy[w]
            if use_t4d_cache and st_ref is not None:
                st_ref["cached_pxy"] = (px, py)
                st_ref["cached_anc"] = base_anchor
            cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, nt_p * 32, px, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, nt_p * 32, py, 0, None, None)
            self._gpu_anchor = None  # Keep 1D anchor tracker invalidated!
            return base_anchor

        def _shift_4d_anchors(cur_anc, new_anc, plan):
            delta = (new_anc - cur_anc) % SECP_N
            if delta == 0:
                return
            # Singularity guard: for every puzzle #b (max_k < 2*min_k), min(delta, N-delta) < min_k <= all thread keys!
            if (delta < plan.min_k or (SECP_N - delta) < plan.min_k) and self.p4_shift_dx_kernel and self.p4_shift_add_kernel and self._p4_tot_buf:
                nt_p = plan.num_threads
                ch_p = self._p4_chunk_for_threads(nt_p)
                g_p = c_size_t(nt_p)
                gi_p = c_size_t(nt_p // ch_p)
                d_pt = scalar_mul(delta)
                dxy = (c_uint32 * 16)()
                ux, uy = int_to_u32x8(d_pt[0]), int_to_u32x8(d_pt[1])
                for w in range(8):
                    dxy[w] = ux[w]
                    dxy[8 + w] = uy[w]
                cl.clEnqueueWriteBuffer(self.queue, self.shift_buf, 1, 0, 64, dxy, 0, None, None)
                kd, k2, ka = self.p4_shift_dx_kernel, self.p4_s2_kernel, self.p4_shift_add_kernel
                cl.clSetKernelArg(kd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                cl.clSetKernelArg(kd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                cl.clSetKernelArg(kd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                cl.clSetKernelArg(kd, 3, 4, byref(c_uint32(nt_p)))
                cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
                cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(nt_p)))
                cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(ch_p)))
                cl.clSetKernelArg(ka, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                cl.clSetKernelArg(ka, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
                cl.clSetKernelArg(ka, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                cl.clSetKernelArg(ka, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                cl.clSetKernelArg(ka, 4, 4, byref(c_uint32(nt_p)))
                cl.clEnqueueNDRangeKernel(self.queue, kd, 1, None, byref(g_p), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(gi_p), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, ka, 1, None, byref(g_p), byref(l_size), 0, None, None)
            else:
                _upload_4d_anchors(new_anc, plan)

        t_idx = 0
        slice_sec = max(0.5, float(cfg.get("multiPuzzleSwitchMs") or 1000) / 1000.0) if len(t_states) > 1 else 1e9
        out_bufs = (self._s4_cand_buf, self._s4_cand_buf2 or self._s4_cand_buf)
        host_hits = ((c_uint32 * S4_CAND_WORDS)(), (c_uint32 * S4_CAND_WORDS)())
        batch_disps = 2

        def _drain_ev(inf_obj):
            if inf_obj is not None:
                cl.clWaitForEvents(1, byref(inf_obj[1]))
                cl.clReleaseEvent(inf_obj[1])

        active_st = None
        try:
            cl.clFinish(self.queue)
            while not self._stop_ev.is_set():
                with self._lock:
                    if not self.running or my_sess != self._session_id:
                        return
                st_obj = t_states[t_idx % len(t_states)]
                active_st = st_obj
                tgt = st_obj["tgt"]
                plan = st_obj["plan"]
                h160 = tgt["targetHash160"]
                min_k, max_k = tgt["start"], tgt["end"]

                if plan is None:
                    # Tiny span (< 256 * 81): direct exact CPU verification sweep
                    for k_c in range(min_k, max_k + 1):
                        if self._stop_ev.is_set():
                            return
                        pt = scalar_mul(k_c)
                        if pt:
                            pc = bytes([3 if (pt[1] & 1) else 2]) + pt[0].to_bytes(32, "big")
                            if hashlib.new("ripemd160", hashlib.sha256(pc).digest()).hexdigest() == h160:
                                with self._lock:
                                    self.win_event = {"keyHex": f"{k_c:064x}", "target": tgt, "algo": "HYPERCUBE_4D_TENSOR", "speed": 1000}
                                    self.running = False
                                    self.speed = 0
                                return
                    t_idx += 1
                    continue

                if not self._ensure_polaris_buffers(plan.num_threads):
                    with self._lock:
                        self.error = "4B Tensör OpenCL VRAM ayrılamadı"
                        self.running = False
                    return

                with self._lock:
                    self.num_threads = plan.num_threads
                    self.active_target_id = tgt["id"]
                    self.alloc_summary = (
                        f"4D-CRT {plan.blk_dims[0]}×{plan.blk_dims[1]}×{plan.blk_dims[2]}×{plan.blk_dims[3]} "
                        f"· G={plan.G} · H={plan.H}"
                    )

                _upload_4d_jumps(plan, st_obj)
                step_cur = (st_obj["step0"] + st_obj["step_done"]) % plan.macro_cells
                target_anc = plan.macro_anchor(step_cur, seed64) + st_obj["disp_in_slab"] * plan.disp_adv_delta
                cur_gpu_anc = _upload_4d_anchors(target_anc, plan, st_obj)
                if cur_gpu_anc != target_anc:
                    _shift_4d_anchors(cur_gpu_anc, target_anc, plan)
                    cur_gpu_anc = target_anc
                p4_s4_k, darg, g_inv = self._set_polaris_args(
                    plan.num_threads,
                    half_steps=plan.H,
                    use_bloom=False,
                    use_glv6=False,
                    check_p2sh=0,
                    h_words=st_obj["h_words"],
                    target2_adj=st_obj["t2_adj"],
                    hybrid_mode="OFF",
                )
                g_size = c_size_t(plan.num_threads)
                slice_t0 = time.perf_counter()
                last_wall_t = slice_t0

                while not self._stop_ev.is_set():
                    with self._lock:
                        if not self.running or my_sess != self._session_id:
                            return
                    if st_obj["step_done"] >= plan.macro_cells:
                        # Sweep remaining <0.2% tail [min_k + covered_keys, max_k] with 1D Polaris-5S for 100.000% completeness!
                        tail_lo = min_k + plan.covered_keys
                        if tail_lo <= max_k:
                            t_half = min(self._p4_half, 192)
                            t_steps = t_half * 2 + 1
                            t_nt = min(plan.num_threads, max(64, (((max_k - tail_lo + 1 + t_steps - 1) // t_steps + 63) // 64) * 64))
                            if self._ensure_polaris_buffers(t_nt):
                                self._sync_polaris_jump_table(t_nt, half_steps=t_half)
                                t_anc = st_obj["tail_cur"]
                                self._upload_anchors(t_anc, t_nt, half_steps=t_half, stride_pt=self._p4_stride_pts[t_half])
                                tk4, tdarg, tginv = self._set_polaris_args(t_nt, half_steps=t_half, use_bloom=False, use_glv6=False, check_p2sh=0, h_words=st_obj["h_words"], target2_adj=st_obj["t2_adj"], hybrid_mode="OFF")
                                tg1 = c_size_t(t_nt)
                                tkpd = t_nt * t_steps
                                t_bset = {bytes.fromhex(h160)} if len(h160) == 40 else set()
                                while t_anc <= max_k and not self._stop_ev.is_set():
                                    t0_tl = time.perf_counter()
                                    cl.clEnqueueWriteBuffer(self.queue, self._s4_cand_buf, 0, 0, 4, zero_hit, 0, None, None)
                                    self._enqueue_p4_ec(tg1, tginv, l_size)
                                    cl.clSetKernelArg(tk4, tdarg, 4, byref(c_uint32(0)))
                                    cl.clEnqueueNDRangeKernel(self.queue, tk4, 1, None, byref(tg1), byref(l_size), 0, None, None)
                                    cl.clEnqueueReadBuffer(self.queue, self._s4_cand_buf, 1, 0, S4_CAND_WORDS * 4, host_hits[0], 0, None, None)
                                    dt_tl = max(1e-4, time.perf_counter() - t0_tl)
                                    s4_tl = self._verify_s4_cands(host_hits[0], t_bset, lambda d, t, s: t_anc + t * t_steps + s, min_k, max_k)
                                    if s4_tl is not None:
                                        fk, _ = s4_tl
                                        if st_obj["persist"]:
                                            self._del_mode_ckpt(st_obj["ck_key"])
                                        with self._lock:
                                            self.win_event = {"keyHex": f"{fk:064x}", "target": tgt, "algo": "HYPERCUBE_4D_TENSOR", "speed": int(tkpd / dt_tl)}
                                            self.running = False
                                            self.speed = 0
                                        return
                                    t_anc += tkpd
                                    st_obj["tail_cur"] = t_anc
                                    with self._lock:
                                        self.total_scanned += tkpd
                                        self.pending_delta += tkpd
                                        self.last_key_hex = f"{min(max_k, t_anc):x}"
                        # Full 100.000% wrap complete -> restart from step_done=0
                        self._mark_range_wrap("EXACT_100")
                        st_obj["step_done"] = 0
                        st_obj["tail_cur"] = min_k + plan.covered_keys
                        if len(t_states) > 1:
                            t_idx += 1
                            break
                        _upload_4d_jumps(plan)
                        cur_gpu_anc = plan.macro_anchor(st_obj["step0"], seed64)
                        _upload_4d_anchors(cur_gpu_anc, plan)
                        p4_s4_k, darg, g_inv = self._set_polaris_args(plan.num_threads, half_steps=plan.H, use_bloom=False, use_glv6=False, check_p2sh=0, h_words=st_obj["h_words"], target2_adj=st_obj["t2_adj"], hybrid_mode="OFF")
                        continue

                    step_cur = (st_obj["step0"] + st_obj["step_done"]) % plan.macro_cells
                    slab_anc = plan.macro_anchor(step_cur, seed64)
                    want_anc = slab_anc + st_obj["disp_in_slab"] * plan.disp_adv_delta
                    if want_anc != cur_gpu_anc:
                        _shift_4d_anchors(cur_gpu_anc, want_anc, plan)
                        cur_gpu_anc = want_anc
                        # Restore S2 args after shift
                        p4_s4_k, darg, g_inv = self._set_polaris_args(
                            plan.num_threads, half_steps=plan.H, use_bloom=False, use_glv6=False,
                            check_p2sh=0, h_words=st_obj["h_words"], target2_adj=st_obj["t2_adj"], hybrid_mode="OFF",
                        )

                    # Zero-Bubble Double-Buffered Async Pipeline across the slab's dispatches!
                    slot = 0
                    inflight = None  # (sl, ev, b_base_anc, b_disp, b_keys)
                    disp_cur = st_obj["disp_in_slab"]
                    rem_disps = max(0, plan.slab_disps - disp_cur)
                    use_dbl = bool(self._s4_cand_buf2)
                    t4_bset = {bytes.fromhex(h160)} if len(h160) == 40 else set()
                    hit_slice_mid = False
                    while True:
                        with self._lock:
                            still_ok = self.running and (my_sess == self._session_id)
                        if self._stop_ev.is_set() or not still_ok:
                            _drain_ev(inflight)
                            return

                        next_inf = None
                        if rem_disps > 0 and not hit_slice_mid:
                            b_disp = 1 if len(t_states) > 1 else min(batch_disps if use_dbl else 1, rem_disps)
                            ob = out_bufs[slot]
                            cl.clEnqueueWriteBuffer(self.queue, ob, 0, 0, 4, zero_hit, 0, None, None)
                            cl.clSetKernelArg(p4_s4_k, 2, ctypes.sizeof(c_void_p), byref(c_void_p(ob)))
                            for d in range(b_disp):
                                self._enqueue_p4_ec(g_size, g_inv, l_size)
                                cl.clSetKernelArg(p4_s4_k, darg, 4, byref(c_uint32(d)))
                                cl.clEnqueueNDRangeKernel(self.queue, p4_s4_k, 1, None, byref(g_size), byref(l_size), 0, None, None)
                            ev = c_void_p()
                            cl.clEnqueueReadBuffer(self.queue, ob, 0, 0, S4_CAND_WORDS * 4, host_hits[slot], 0, None, byref(ev))
                            cl.clFlush(self.queue)
                            b_base_anc = slab_anc + disp_cur * plan.disp_adv_delta
                            b_keys = b_disp * plan.kpd
                            next_inf = (slot, ev, b_base_anc, b_disp, b_keys)
                            slot ^= 1 if use_dbl else 0
                            disp_cur += b_disp
                            rem_disps -= b_disp
                            cur_gpu_anc += b_disp * plan.disp_adv_delta
                            if len(t_states) > 1 and (time.perf_counter() - slice_t0) >= slice_sec:
                                hit_slice_mid = True

                        if inflight is None:
                            inflight = next_inf
                            if rem_disps > 0 and not hit_slice_mid and use_dbl:
                                continue
                            next_inf = None

                        sl, ev_w, inf_anc, inf_bdisp, inf_keys = inflight
                        cl.clWaitForEvents(1, byref(ev_w))
                        cl.clReleaseEvent(ev_w)
                        now_after = time.perf_counter()
                        wall_dt = max(1e-4, now_after - last_wall_t)
                        last_wall_t = now_after
                        spd = int(inf_keys / wall_dt)
                        if wall_dt < 0.190 and batch_disps < 3:
                            batch_disps += 1
                        elif wall_dt > 0.480 and batch_disps > 1:
                            batch_disps = max(1, batch_disps >> 1)

                        s4_4d = self._verify_s4_cands(
                            host_hits[sl], t4_bset,
                            lambda d, t, s: plan.decode_key(inf_anc, d, t, s),
                            min_k, max_k,
                        )
                        if s4_4d is not None:
                            found_k, _ = s4_4d
                            _drain_ev(next_inf)
                            if st_obj["persist"]:
                                self._del_mode_ckpt(st_obj["ck_key"])
                            with self._lock:
                                self.win_event = {
                                    "keyHex": f"{found_k:064x}",
                                    "target": tgt,
                                    "algo": "HYPERCUBE_4D_TENSOR",
                                    "speed": spd,
                                }
                                self.running = False
                                self.speed = 0
                            return

                        sample_tid = ((st_obj["step_done"] * 9973 + disp_cur * 104729) % plan.num_threads)
                        sample_step = ((st_obj["step_done"] * 37 + disp_cur * 71) % plan.steps_per_thread)
                        disp_k = plan.decode_key(inf_anc, 0, sample_tid, sample_step)
                        with self._lock:
                            self.speed = spd
                            self.eff_speed = spd
                            self.primary_speed = spd
                            self.total_scanned += inf_keys
                            self.pending_delta += inf_keys
                            self.last_key_hex = f"{disp_k:x}"
                            self.range_progress = min(0.999, (st_obj["step_done"] + (disp_cur / float(max(1, plan.slab_disps)))) / float(max(1, plan.macro_cells)))

                        inflight = next_inf
                        if (rem_disps <= 0 or hit_slice_mid) and inflight is None:
                            break

                    if rem_disps <= 0:
                        st_obj["disp_in_slab"] = 0
                        st_obj["step_done"] += 1
                        with self._lock:
                            self._gpu_blocks_issued += 1
                    else:
                        st_obj["disp_in_slab"] = disp_cur
                    now_s = time.perf_counter()
                    if st_obj["persist"] and (now_s - st_obj["last_save"]) >= 5.0:
                        self._save_mode_ckpt(st_obj["ck_key"], {
                            "step0": st_obj["step0"],
                            "stepDone": st_obj["step_done"],
                            "tailCur": f"{st_obj['tail_cur']:x}",
                        })
                        st_obj["last_save"] = now_s
                    if len(t_states) > 1 and (hit_slice_mid or (now_s - slice_t0) >= slice_sec):
                        t_idx += 1
                        break
        finally:
            self._p4_last_j_sig = None
            self._gpu_anchor = None
            if active_st and active_st.get("persist"):
                self._save_mode_ckpt(active_st["ck_key"], {
                    "step0": active_st["step0"],
                    "stepDone": active_st["step_done"],
                    "tailCur": f"{active_st['tail_cur']:x}",
                })

    # ==================== NATIVE OPENCL 19D LEE CROSS-POLYTOPE LATTICE ENGINE (v242) ====================
    def start_lee19d(self, cfg):
        if not self.ready or not self._p4_ready or not self.p4_s4_single_kernel:
            return {"ok": False, "error": self.error or "OpenCL 19B Lee-Kafes motoru Polaris-4S gerektirir"}
        self.stop()
        self._release_split_bsgs_bufs()
        if self._max_kangs > getattr(self, "_kang_base_kangs", 589824):
            self._ensure_kang_buffers(self._kang_base_kangs, 65536, shrink=True)
        raw_targets = cfg.get("targets") or []
        targets = []
        for t in raw_targets[:64]:
            h160 = str(t.get("targetHash160") or "").strip().lower().replace("0x", "")
            if len(h160) != 40:
                continue
            s_k = max(1, int(str(t.get("start", "1")).replace("0x", ""), 16))
            e_k = min(SECP_N - 1, int(str(t.get("end", "1")).replace("0x", ""), 16))
            if e_k >= s_k:
                targets.append({
                    "id": t.get("id"), "addr": t.get("addr") or "", "reward": t.get("reward") or "",
                    "targetHash160": h160, "start": s_k, "end": e_k,
                })
        if not targets:
            return {"ok": False, "error": "Geçerli Hash160 hedefi yok"}
        intensity = str(cfg.get("intensity", "MAX")).upper()
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = "LEE_19D"
            self.win_event = None
            self.pending_delta = 0
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.primary_speed = 0
            self.active_target_id = targets[0]["id"]
            self.active_target_count = len(targets)
            self.alloc_summary = ""
            self.last_key_hex = ""
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run_lee19d_loop, args=(my_sess, targets, intensity, cfg), daemon=True)
        self._thread.start()
        return {"ok": True, "mode": "LEE_19D", "targets": [str(t["id"]) for t in targets], "device": self.device_name, "sessionId": my_sess}

    def _run_lee19d_loop(self, my_sess, targets, intensity, cfg):
        """19-Dimensional Lee Cross-Polytope Lattice Engine (Lambda_39 + S_{19,1}, 25x39=975, H=487, 0% overlap)."""
        cl = self.cl
        req_threads = min(self.max_threads, max(64, self._p4_threads_for_intensity(intensity)))
        seed_hex = str(cfg.get("sessionSeedHex") or "").strip().lower()
        try:
            seed64 = int(seed_hex[-16:] or "0", 16) & MASK64
        except Exception:
            seed64 = int.from_bytes(os.urandom(8), "big")
        epoch = max(0, int(cfg.get("seedEpoch") or 0))
        seed64 ^= (epoch * OCL_PHI64) & MASK64
        exact_start = bool(cfg.get("exactStart"))
        use_ckpt = (not exact_start) and (not cfg.get("disableCheckpoints")) and bool(cfg.get("persistCkpt", True))
        zero_hit = (c_uint32 * 4)(0, 0, 0, 0)
        l_size = c_size_t(64)

        l_states = []
        for oi, tgt in enumerate(targets):
            min_k, max_k = tgt["start"], tgt["end"]
            plan = _select_19d_lee_geometry(min_k, max_k, req_threads, self._p4_half, allow_neg_centers=False)
            h_words = hash160_hex_to_u32x5(tgt["targetHash160"])
            t2_adj = (bswap32(h_words[2]) - 0x10325476) & 0xFFFFFFFF
            t_seed = (seed64 ^ (oi * 0x4C45453139443339)) & MASK64
            sig_s = f"{tgt['id']}|{min_k:x}|{max_k:x}|{plan.H if plan else 0}|{plan.num_threads if plan else 0}"
            ck_key = "LEE19D_" + hashlib.sha1(sig_s.encode("ascii")).hexdigest()[:16]
            persist_t = use_ckpt and not self._is_solved_target(tgt.get("id"), tgt)
            blk_shift = 0
            step_done = 0
            if plan:
                if not exact_start:
                    strat_s = str(cfg.get("stdBaseStrategy") or "START_0")
                    strat_r = float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0)
                    if not (strat_s in ("START_0", "LEE_19D", "") and strat_r in (0.0, -11.0)):
                        sa0 = ocl_compute_seed_anchor(cfg, min_k, max_k, plan.kpd, 0)
                        tb = plan.locate_block(sa0)
                        pb0 = ocl_lee19_block_permute(0, plan.num_blks, t_seed)
                        blk_shift = (tb - pb0) % plan.num_blks
                if persist_t:
                    sv = self._load_mode_ckpt(ck_key)
                    if isinstance(sv, dict):
                        step_done = max(0, int(sv.get("stepDone", 0))) % max(1, plan.num_blks)
                        if "blkShift" in sv:
                            blk_shift = int(sv["blkShift"]) % max(1, plan.num_blks)
                        if isinstance(sv.get("seed64"), int):
                            t_seed = int(sv["seed64"]) & MASK64
            l_states.append({
                "tgt": tgt, "plan": plan, "h_words": h_words, "t2_adj": t2_adj, "seed64": t_seed,
                "ck_key": ck_key, "persist": persist_t, "blk_shift": blk_shift, "step_done": step_done,
                "disp_in_slab": 0, "last_save": time.perf_counter(),
                "cached_jxy": None, "cached_pxy": None, "cached_anc": None,
            })

        use_cache = (1 < len(l_states) <= 8)

        def _upload_l19_jumps(plan, st_ref=None):
            slots = plan.H + 1
            if st_ref is not None and st_ref.get("cached_jxy") is not None:
                jx, jy = st_ref["cached_jxy"]
            else:
                sc_list = [(d % SECP_N) or 1 for d in plan.jump_deltas]
                sc_list.append((plan.disp_adv_delta % SECP_N) or 1)
                pts_j = batch_scalar_mul(sc_list)
                jx = (c_uint32 * (slots * 8))()
                jy = (c_uint32 * (slots * 8))()
                for s_i, pt_s in enumerate(pts_j):
                    ux, uy = int_to_u32x8(pt_s[0]), int_to_u32x8(pt_s[1])
                    bo = s_i * 8
                    for w in range(8):
                        jx[bo + w] = ux[w]
                        jy[bo + w] = uy[w]
                if use_cache and st_ref is not None:
                    st_ref["cached_jxy"] = (jx, jy)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, 0, slots * 32, jx, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, 0, slots * 32, jy, 0, None, None)
            self._p4_last_j_sig = None

        def _upload_l19_anchors(base_anc, plan, st_ref=None, force_rebuild=False):
            nt_p = plan.num_threads
            if not force_rebuild and st_ref is not None and st_ref.get("cached_pxy") is not None:
                px, py = st_ref["cached_pxy"]
                cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, nt_p * 32, px, 0, None, None)
                cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, nt_p * 32, py, 0, None, None)
                self._gpu_anchor = None
                return st_ref["cached_anc"]
            base_pt = scalar_mul((base_anc % SECP_N) or 1)
            sp = scalar_mul((plan.thread_stride % SECP_N) or 1)
            pts = batch_advance_points(base_pt, sp, nt_p)
            px = (c_uint32 * (nt_p * 8))()
            py = (c_uint32 * (nt_p * 8))()
            for tid in range(nt_p):
                ux, uy = int_to_u32x8(pts[tid][0]), int_to_u32x8(pts[tid][1])
                for w in range(8):
                    px[w * nt_p + tid] = ux[w]
                    py[w * nt_p + tid] = uy[w]
            if use_cache and st_ref is not None:
                st_ref["cached_pxy"] = (px, py)
                st_ref["cached_anc"] = base_anc
            cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, nt_p * 32, px, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, nt_p * 32, py, 0, None, None)
            self._gpu_anchor = None
            return base_anc

        def _shift_l19_anchors(cur_anc, new_anc, plan, st_ref=None):
            delta = (new_anc - cur_anc) % SECP_N
            if delta == 0:
                return new_anc
            if (delta < plan.min_k or (SECP_N - delta) < plan.min_k) and self.p4_shift_dx_kernel and self.p4_shift_add_kernel and self.shift_buf and self._p4_tot_buf:
                nt_p = plan.num_threads
                ch_p = self._p4_chunk_for_threads(nt_p)
                g_p = c_size_t(nt_p)
                gi_p = c_size_t(nt_p // ch_p)
                d_pt = scalar_mul(delta)
                ux, uy = int_to_u32x8(d_pt[0]), int_to_u32x8(d_pt[1])
                dxy = (c_uint32 * 16)(*(list(ux) + list(uy)))
                cl.clEnqueueWriteBuffer(self.queue, self.shift_buf, 1, 0, 64, dxy, 0, None, None)
                kd, k2, ka = self.p4_shift_dx_kernel, self.p4_s2_kernel, self.p4_shift_add_kernel
                cl.clSetKernelArg(kd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                cl.clSetKernelArg(kd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                cl.clSetKernelArg(kd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                cl.clSetKernelArg(kd, 3, 4, byref(c_uint32(nt_p)))
                cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
                cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(nt_p)))
                cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(ch_p)))
                cl.clSetKernelArg(ka, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                cl.clSetKernelArg(ka, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
                cl.clSetKernelArg(ka, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                cl.clSetKernelArg(ka, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                cl.clSetKernelArg(ka, 4, 4, byref(c_uint32(nt_p)))
                cl.clEnqueueNDRangeKernel(self.queue, kd, 1, None, byref(g_p), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(gi_p), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, ka, 1, None, byref(g_p), byref(l_size), 0, None, None)
                return new_anc
            return _upload_l19_anchors(new_anc, plan, st_ref, force_rebuild=True)

        t_idx = 0
        slice_sec = max(0.5, float(cfg.get("multiPuzzleSwitchMs") or 1000) / 1000.0) if len(l_states) > 1 else 1e9
        out_bufs = (self._s4_cand_buf, self._s4_cand_buf2 or self._s4_cand_buf)
        host_hits = ((c_uint32 * S4_CAND_WORDS)(), (c_uint32 * S4_CAND_WORDS)())
        batch_disps = 2

        def _drain_ev(inf_obj):
            if inf_obj is not None:
                cl.clWaitForEvents(1, byref(inf_obj[1]))
                cl.clReleaseEvent(inf_obj[1])

        active_st = None
        try:
            cl.clFinish(self.queue)
            while not self._stop_ev.is_set():
                with self._lock:
                    if not self.running or my_sess != self._session_id:
                        return
                st_obj = l_states[t_idx % len(l_states)]
                active_st = st_obj
                tgt = st_obj["tgt"]
                plan = st_obj["plan"]
                h160 = tgt["targetHash160"]
                min_k, max_k = tgt["start"], tgt["end"]
                t_seed = st_obj["seed64"]

                if plan is None:
                    for k_c in range(min_k, max_k + 1):
                        if self._stop_ev.is_set():
                            return
                        pt = scalar_mul(k_c)
                        if pt:
                            pc = bytes([3 if (pt[1] & 1) else 2]) + pt[0].to_bytes(32, "big")
                            if hashlib.new("ripemd160", hashlib.sha256(pc).digest()).hexdigest() == h160:
                                with self._lock:
                                    self.win_event = {"keyHex": f"{k_c:064x}", "target": tgt, "algo": "LEE_19D_LATTICE", "speed": 1000}
                                    self.running = False
                                    self.speed = 0
                                return
                    t_idx += 1
                    continue

                if not self._ensure_polaris_buffers(plan.num_threads):
                    with self._lock:
                        self.error = "19B Lee-Kafes OpenCL VRAM ayrılamadı"
                        self.running = False
                    return

                with self._lock:
                    self.num_threads = plan.num_threads
                    self.active_target_id = tgt["id"]
                    self.alloc_summary = f"19B-Lee {plan.stack_len}×39 · H={plan.H} · B₁₉≈2^{plan.max_B.bit_length()-1}"

                _upload_l19_jumps(plan, st_obj)
                blk_cur = (ocl_lee19_block_permute(st_obj["step_done"], plan.num_blks, t_seed) + st_obj["blk_shift"]) % plan.num_blks
                target_anc = plan.block_anchor(blk_cur) + st_obj["disp_in_slab"] * plan.disp_adv_delta
                cur_gpu_anc = _upload_l19_anchors(target_anc, plan, st_obj)
                if cur_gpu_anc != target_anc:
                    cur_gpu_anc = _shift_l19_anchors(cur_gpu_anc, target_anc, plan, st_obj)
                p4_s4_k, darg, g_inv = self._set_polaris_args(
                    plan.num_threads, half_steps=plan.H, use_bloom=False, use_glv6=False,
                    check_p2sh=0, h_words=st_obj["h_words"], target2_adj=st_obj["t2_adj"], hybrid_mode="OFF",
                )
                g_size = c_size_t(plan.num_threads)
                slice_t0 = time.perf_counter()
                last_wall_t = slice_t0

                while not self._stop_ev.is_set():
                    with self._lock:
                        if not self.running or my_sess != self._session_id:
                            return
                    if st_obj["step_done"] >= plan.num_blks:
                        self._mark_range_wrap("EXACT_100")
                        st_obj["step_done"] = 0
                        st_obj["disp_in_slab"] = 0
                        if len(l_states) > 1:
                            t_idx += 1
                            break
                        continue

                    blk_cur = (ocl_lee19_block_permute(st_obj["step_done"], plan.num_blks, t_seed) + st_obj["blk_shift"]) % plan.num_blks
                    slab_anc = plan.block_anchor(blk_cur)
                    want_anc = slab_anc + st_obj["disp_in_slab"] * plan.disp_adv_delta
                    if want_anc != cur_gpu_anc:
                        cur_gpu_anc = _shift_l19_anchors(cur_gpu_anc, want_anc, plan, st_obj)
                        p4_s4_k, darg, g_inv = self._set_polaris_args(
                            plan.num_threads, half_steps=plan.H, use_bloom=False, use_glv6=False,
                            check_p2sh=0, h_words=st_obj["h_words"], target2_adj=st_obj["t2_adj"], hybrid_mode="OFF",
                        )

                    slot = 0
                    inflight = None
                    disp_cur = st_obj["disp_in_slab"]
                    rem_disps = max(0, plan.slab_disps - disp_cur)
                    use_dbl = bool(self._s4_cand_buf2)
                    l19_bset = {bytes.fromhex(h160)} if len(h160) == 40 else set()
                    hit_slice_mid = False
                    while True:
                        with self._lock:
                            still_ok = self.running and (my_sess == self._session_id)
                        if self._stop_ev.is_set() or not still_ok:
                            _drain_ev(inflight)
                            return

                        next_inf = None
                        if rem_disps > 0 and not hit_slice_mid:
                            b_disp = 1 if len(l_states) > 1 else min(batch_disps if use_dbl else 1, rem_disps)
                            ob = out_bufs[slot]
                            cl.clEnqueueWriteBuffer(self.queue, ob, 0, 0, 4, zero_hit, 0, None, None)
                            cl.clSetKernelArg(p4_s4_k, 2, ctypes.sizeof(c_void_p), byref(c_void_p(ob)))
                            for d in range(b_disp):
                                self._enqueue_p4_ec(g_size, g_inv, l_size)
                                cl.clSetKernelArg(p4_s4_k, darg, 4, byref(c_uint32(d)))
                                cl.clEnqueueNDRangeKernel(self.queue, p4_s4_k, 1, None, byref(g_size), byref(l_size), 0, None, None)
                            ev = c_void_p()
                            cl.clEnqueueReadBuffer(self.queue, ob, 0, 0, S4_CAND_WORDS * 4, host_hits[slot], 0, None, byref(ev))
                            cl.clFlush(self.queue)
                            b_base_anc = slab_anc + disp_cur * plan.disp_adv_delta
                            b_keys = b_disp * plan.kpd
                            next_inf = (slot, ev, b_base_anc, b_disp, b_keys)
                            slot ^= 1 if use_dbl else 0
                            disp_cur += b_disp
                            rem_disps -= b_disp
                            cur_gpu_anc += b_disp * plan.disp_adv_delta
                            if len(l_states) > 1 and (time.perf_counter() - slice_t0) >= slice_sec:
                                hit_slice_mid = True

                        if inflight is None:
                            inflight = next_inf
                            if rem_disps > 0 and not hit_slice_mid and use_dbl:
                                continue
                            next_inf = None

                        sl, ev_w, inf_anc, inf_bdisp, inf_keys = inflight
                        cl.clWaitForEvents(1, byref(ev_w))
                        cl.clReleaseEvent(ev_w)
                        now_after = time.perf_counter()
                        wall_dt = max(1e-4, now_after - last_wall_t)
                        last_wall_t = now_after
                        spd = int(inf_keys / wall_dt)
                        if wall_dt < 0.190 and batch_disps < 3:
                            batch_disps += 1
                        elif wall_dt > 0.480 and batch_disps > 1:
                            batch_disps = max(1, batch_disps >> 1)

                        s4_19 = self._verify_s4_cands(
                            host_hits[sl], l19_bset,
                            lambda d, t, s: plan.decode_key(inf_anc, d, t, s),
                            min_k, max_k,
                        )
                        if s4_19 is not None:
                            found_k, _ = s4_19
                            _drain_ev(next_inf)
                            if st_obj["persist"]:
                                self._del_mode_ckpt(st_obj["ck_key"])
                            with self._lock:
                                self.win_event = {
                                    "keyHex": f"{found_k:064x}",
                                    "target": tgt,
                                    "algo": "LEE_19D_LATTICE",
                                    "speed": spd,
                                }
                                self.running = False
                                self.speed = 0
                            return

                        sample_tid = ((st_obj["step_done"] * 9973 + disp_cur * 104729) % plan.num_threads)
                        sample_step = ((st_obj["step_done"] * 37 + disp_cur * 71) % plan.steps_per_thread)
                        disp_k = max(min_k, min(max_k, plan.decode_key(inf_anc, 0, sample_tid, sample_step)))
                        with self._lock:
                            self.speed = spd
                            self.eff_speed = spd
                            self.primary_speed = spd
                            self.total_scanned += inf_keys
                            self.pending_delta += inf_keys
                            self.last_key_hex = f"{disp_k:x}"
                            self.range_progress = min(0.999, (st_obj["step_done"] + (disp_cur / float(max(1, plan.slab_disps)))) / float(max(1, plan.num_blks)))

                        inflight = next_inf
                        if (rem_disps <= 0 or hit_slice_mid) and inflight is None:
                            break

                    if rem_disps <= 0:
                        st_obj["disp_in_slab"] = 0
                        st_obj["step_done"] += 1
                        with self._lock:
                            self._gpu_blocks_issued += 1
                    else:
                        st_obj["disp_in_slab"] = disp_cur
                    now_s = time.perf_counter()
                    if st_obj["persist"] and (now_s - st_obj["last_save"]) >= 5.0:
                        self._save_mode_ckpt(st_obj["ck_key"], {
                            "blkShift": st_obj["blk_shift"],
                            "stepDone": st_obj["step_done"],
                            "seed64": st_obj["seed64"],
                        })
                        st_obj["last_save"] = now_s
                    if len(l_states) > 1 and (hit_slice_mid or (now_s - slice_t0) >= slice_sec):
                        t_idx += 1
                        break
        finally:
            self._p4_last_j_sig = None
            self._gpu_anchor = None
            if active_st and active_st.get("persist"):
                self._save_mode_ckpt(active_st["ck_key"], {
                    "blkShift": active_st["blk_shift"],
                    "stepDone": active_st["step_done"],
                    "seed64": active_st["seed64"],
                })

    # ==================== NATIVE OPENCL 7D FANO-OCTONION CROSS-POLYTOPE STAR ENGINE (v253 Option A) ====================
    def start_fano7d_star(self, cfg):
        if not self.ready or not self._p4_ready or not self.p4_s4_single_kernel:
            return {"ok": False, "error": self.error or "OpenCL 7B Fano-Yıldız motoru Polaris-5S gerektirir"}
        self.stop()
        self._release_split_bsgs_bufs()
        if self._max_kangs > getattr(self, "_kang_base_kangs", 589824):
            self._ensure_kang_buffers(self._kang_base_kangs, 65536, shrink=True)
        raw_targets = cfg.get("targets") or []
        targets = []
        for t in raw_targets[:64]:
            h160 = str(t.get("targetHash160") or "").strip().lower().replace("0x", "")
            if len(h160) != 40:
                continue
            s_k = max(1, int(str(t.get("start", "1")).replace("0x", ""), 16))
            e_k = min(SECP_N - 1, int(str(t.get("end", "1")).replace("0x", ""), 16))
            if e_k >= s_k:
                targets.append({
                    "id": t.get("id"), "addr": t.get("addr") or "", "reward": t.get("reward") or "",
                    "targetHash160": h160, "start": s_k, "end": e_k,
                })
        if not targets:
            return {"ok": False, "error": "Geçerli Hash160 hedefi yok"}
        intensity = str(cfg.get("intensity", "MAX")).upper()
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = "FANO_7D_STAR"
            self.win_event = None
            self.pending_delta = 0
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.primary_speed = 0
            self.active_target_id = targets[0]["id"]
            self.active_target_count = len(targets)
            self.alloc_summary = ""
            self.last_key_hex = ""
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run_fano7d_star_loop, args=(my_sess, targets, intensity, cfg), daemon=True)
        self._thread.start()
        return {"ok": True, "mode": "FANO_7D_STAR", "targets": [str(t["id"]) for t in targets], "device": self.device_name, "sessionId": my_sess}

    def _run_fano7d_star_loop(self, my_sess, targets, intensity, cfg):
        """7-Dimensional Fano Cross-Polytope Star Engine (Lambda_15 + S_{7,1}, 67x15=1,005, H=502, 98.1% K-Cache, 0% overlap)."""
        cl = self.cl
        req_threads = min(self.max_threads, max(64, self._p4_threads_for_intensity(intensity)))
        seed_hex = str(cfg.get("sessionSeedHex") or "").strip().lower()
        try:
            seed64 = int(seed_hex[-16:] or "0", 16) & MASK64
        except Exception:
            seed64 = int.from_bytes(os.urandom(8), "big")
        epoch = max(0, int(cfg.get("seedEpoch") or 0))
        seed64 ^= (epoch * OCL_PHI64) & MASK64
        exact_start = bool(cfg.get("exactStart"))
        use_ckpt = (not exact_start) and (not cfg.get("disableCheckpoints")) and bool(cfg.get("persistCkpt", True))
        zero_hit = (c_uint32 * 4)(0, 0, 0, 0)
        l_size = c_size_t(64)

        f_states = []
        for oi, tgt in enumerate(targets):
            min_k, max_k = tgt["start"], tgt["end"]
            plan = _select_7d_fano_star_geometry(min_k, max_k, req_threads, self._p4_half, allow_neg_centers=False)
            h_words = hash160_hex_to_u32x5(tgt["targetHash160"])
            t2_adj = (bswap32(h_words[2]) - 0x10325476) & 0xFFFFFFFF
            t_seed = (seed64 ^ (oi * 0x46414E4F37443135)) & MASK64
            sig_s = f"{tgt['id']}|{min_k:x}|{max_k:x}|{plan.H if plan else 0}|{plan.num_threads if plan else 0}"
            ck_key = "FANO7S_" + hashlib.sha1(sig_s.encode("ascii")).hexdigest()[:16]
            persist_t = use_ckpt and not self._is_solved_target(tgt.get("id"), tgt)
            blk_shift = 0
            step_done = 0
            if plan:
                if not exact_start:
                    strat_s = str(cfg.get("stdBaseStrategy") or "START_0")
                    strat_r = float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0)
                    if not (strat_s in ("START_0", "FANO_7D", "") and strat_r in (0.0, -12.0)):
                        sa0 = ocl_compute_seed_anchor(cfg, min_k, max_k, plan.kpd, 0)
                        tb = plan.locate_block(sa0)
                        pb0 = ocl_fano7_block_permute(0, plan.num_blks, t_seed)
                        blk_shift = (tb - pb0) % plan.num_blks
                if persist_t:
                    sv = self._load_mode_ckpt(ck_key)
                    if isinstance(sv, dict):
                        step_done = max(0, int(sv.get("stepDone", 0))) % max(1, plan.num_blks)
                        if "blkShift" in sv:
                            blk_shift = int(sv["blkShift"]) % max(1, plan.num_blks)
                        if isinstance(sv.get("seed64"), int):
                            t_seed = int(sv["seed64"]) & MASK64
            f_states.append({
                "tgt": tgt, "plan": plan, "h_words": h_words, "t2_adj": t2_adj, "seed64": t_seed,
                "ck_key": ck_key, "persist": persist_t, "blk_shift": blk_shift, "step_done": step_done,
                "disp_in_slab": 0, "last_save": time.perf_counter(),
                "cached_jxy": None, "cached_pxy": None, "cached_anc": None,
            })

        use_cache = (1 < len(f_states) <= 8)

        def _upload_f7s_jumps(plan, st_ref=None):
            slots = plan.H + 1
            if st_ref is not None and st_ref.get("cached_jxy") is not None:
                jx, jy = st_ref["cached_jxy"]
            else:
                sc_list = [(d % SECP_N) or 1 for d in plan.jump_deltas]
                sc_list.append((plan.disp_adv_delta % SECP_N) or 1)
                pts_j = batch_scalar_mul(sc_list)
                jx = (c_uint32 * (slots * 8))()
                jy = (c_uint32 * (slots * 8))()
                for s_i, pt_s in enumerate(pts_j):
                    ux, uy = int_to_u32x8(pt_s[0]), int_to_u32x8(pt_s[1])
                    bo = s_i * 8
                    for w in range(8):
                        jx[bo + w] = ux[w]
                        jy[bo + w] = uy[w]
                if use_cache and st_ref is not None:
                    st_ref["cached_jxy"] = (jx, jy)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, 0, slots * 32, jx, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, 0, slots * 32, jy, 0, None, None)
            self._p4_last_j_sig = None

        def _upload_f7s_anchors(base_anc, plan, st_ref=None, force_rebuild=False):
            nt_p = plan.num_threads
            if not force_rebuild and st_ref is not None and st_ref.get("cached_pxy") is not None:
                px, py = st_ref["cached_pxy"]
                cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, nt_p * 32, px, 0, None, None)
                cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, nt_p * 32, py, 0, None, None)
                self._gpu_anchor = None
                return st_ref["cached_anc"]
            base_pt = scalar_mul((base_anc % SECP_N) or 1)
            sp = scalar_mul((plan.thread_stride % SECP_N) or 1)
            pts = batch_advance_points(base_pt, sp, nt_p)
            px = (c_uint32 * (nt_p * 8))()
            py = (c_uint32 * (nt_p * 8))()
            for tid in range(nt_p):
                ux, uy = int_to_u32x8(pts[tid][0]), int_to_u32x8(pts[tid][1])
                for w in range(8):
                    px[w * nt_p + tid] = ux[w]
                    py[w * nt_p + tid] = uy[w]
            if use_cache and st_ref is not None:
                st_ref["cached_pxy"] = (px, py)
                st_ref["cached_anc"] = base_anc
            cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, nt_p * 32, px, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, nt_p * 32, py, 0, None, None)
            self._gpu_anchor = None
            return base_anc

        def _shift_f7s_anchors(cur_anc, new_anc, plan, st_ref=None):
            delta = (new_anc - cur_anc) % SECP_N
            if delta == 0:
                return new_anc
            safe_lo = max(1, plan.m_min * plan.M_mod)
            if (delta < safe_lo or (SECP_N - delta) < safe_lo) and self.p4_shift_dx_kernel and self.p4_shift_add_kernel and self.shift_buf and self._p4_tot_buf:
                nt_p = plan.num_threads
                ch_p = self._p4_chunk_for_threads(nt_p)
                g_p = c_size_t(nt_p)
                gi_p = c_size_t(nt_p // ch_p)
                d_pt = scalar_mul(delta)
                ux, uy = int_to_u32x8(d_pt[0]), int_to_u32x8(d_pt[1])
                dxy = (c_uint32 * 16)(*(list(ux) + list(uy)))
                cl.clEnqueueWriteBuffer(self.queue, self.shift_buf, 1, 0, 64, dxy, 0, None, None)
                kd, k2, ka = self.p4_shift_dx_kernel, self.p4_s2_kernel, self.p4_shift_add_kernel
                cl.clSetKernelArg(kd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                cl.clSetKernelArg(kd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                cl.clSetKernelArg(kd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                cl.clSetKernelArg(kd, 3, 4, byref(c_uint32(nt_p)))
                cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
                cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(nt_p)))
                cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(ch_p)))
                cl.clSetKernelArg(ka, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                cl.clSetKernelArg(ka, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
                cl.clSetKernelArg(ka, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                cl.clSetKernelArg(ka, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                cl.clSetKernelArg(ka, 4, 4, byref(c_uint32(nt_p)))
                cl.clEnqueueNDRangeKernel(self.queue, kd, 1, None, byref(g_p), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(gi_p), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, ka, 1, None, byref(g_p), byref(l_size), 0, None, None)
                return new_anc
            return _upload_f7s_anchors(new_anc, plan, st_ref, force_rebuild=True)

        t_idx = 0
        slice_sec = max(0.5, float(cfg.get("multiPuzzleSwitchMs") or 1000) / 1000.0) if len(f_states) > 1 else 1e9
        out_bufs = (self._s4_cand_buf, self._s4_cand_buf2 or self._s4_cand_buf)
        host_hits = ((c_uint32 * S4_CAND_WORDS)(), (c_uint32 * S4_CAND_WORDS)())
        batch_disps = 2

        def _drain_ev(inf_obj):
            if inf_obj is not None:
                cl.clWaitForEvents(1, byref(inf_obj[1]))
                cl.clReleaseEvent(inf_obj[1])

        active_st = None
        try:
            cl.clFinish(self.queue)
            while not self._stop_ev.is_set():
                with self._lock:
                    if not self.running or my_sess != self._session_id:
                        return
                st_obj = f_states[t_idx % len(f_states)]
                active_st = st_obj
                tgt = st_obj["tgt"]
                plan = st_obj["plan"]
                h160 = tgt["targetHash160"]
                min_k, max_k = tgt["start"], tgt["end"]
                t_seed = st_obj["seed64"]

                if plan is None:
                    for k_c in range(min_k, max_k + 1):
                        if self._stop_ev.is_set():
                            return
                        pt = scalar_mul(k_c)
                        if pt:
                            pc = bytes([3 if (pt[1] & 1) else 2]) + pt[0].to_bytes(32, "big")
                            if hashlib.new("ripemd160", hashlib.sha256(pc).digest()).hexdigest() == h160:
                                with self._lock:
                                    self.win_event = {"keyHex": f"{k_c:064x}", "target": tgt, "algo": "FANO_7D_STAR", "speed": 1000}
                                    self.running = False
                                    self.speed = 0
                                return
                    t_idx += 1
                    continue

                if not self._ensure_polaris_buffers(plan.num_threads):
                    with self._lock:
                        self.error = "7B Fano-Yıldız OpenCL VRAM ayrılamadı"
                        self.running = False
                    return

                with self._lock:
                    self.num_threads = plan.num_threads
                    self.active_target_id = tgt["id"]
                    self.alloc_summary = f"7B-FanoYıldız {plan.stack_len}×15 · H={plan.H} · B₇≈2^{plan.max_B.bit_length()-1}"

                _upload_f7s_jumps(plan, st_obj)
                blk_cur = (ocl_fano7_block_permute(st_obj["step_done"], plan.num_blks, t_seed) + st_obj["blk_shift"]) % plan.num_blks
                target_anc = plan.block_anchor(blk_cur) + st_obj["disp_in_slab"] * plan.disp_adv_delta
                cur_gpu_anc = _upload_f7s_anchors(target_anc, plan, st_obj)
                if cur_gpu_anc != target_anc:
                    cur_gpu_anc = _shift_f7s_anchors(cur_gpu_anc, target_anc, plan, st_obj)
                p4_s4_k, darg, g_inv = self._set_polaris_args(
                    plan.num_threads, half_steps=plan.H, use_bloom=False, use_glv6=False,
                    check_p2sh=0, h_words=st_obj["h_words"], target2_adj=st_obj["t2_adj"], hybrid_mode="OFF",
                )
                g_size = c_size_t(plan.num_threads)
                slice_t0 = time.perf_counter()
                last_wall_t = slice_t0

                while not self._stop_ev.is_set():
                    with self._lock:
                        if not self.running or my_sess != self._session_id:
                            return
                    if st_obj["step_done"] >= plan.num_blks:
                        self._mark_range_wrap("EXACT_100")
                        st_obj["step_done"] = 0
                        st_obj["disp_in_slab"] = 0
                        if len(f_states) > 1:
                            t_idx += 1
                            break
                        continue

                    blk_cur = (ocl_fano7_block_permute(st_obj["step_done"], plan.num_blks, t_seed) + st_obj["blk_shift"]) % plan.num_blks
                    slab_anc = plan.block_anchor(blk_cur)
                    want_anc = slab_anc + st_obj["disp_in_slab"] * plan.disp_adv_delta
                    if want_anc != cur_gpu_anc:
                        cur_gpu_anc = _shift_f7s_anchors(cur_gpu_anc, want_anc, plan, st_obj)
                        p4_s4_k, darg, g_inv = self._set_polaris_args(
                            plan.num_threads, half_steps=plan.H, use_bloom=False, use_glv6=False,
                            check_p2sh=0, h_words=st_obj["h_words"], target2_adj=st_obj["t2_adj"], hybrid_mode="OFF",
                        )

                    slot = 0
                    inflight = None
                    disp_cur = st_obj["disp_in_slab"]
                    rem_disps = max(0, plan.slab_disps - disp_cur)
                    use_dbl = bool(self._s4_cand_buf2)
                    f7_bset = {bytes.fromhex(h160)} if len(h160) == 40 else set()
                    hit_slice_mid = False
                    while True:
                        with self._lock:
                            still_ok = self.running and (my_sess == self._session_id)
                        if self._stop_ev.is_set() or not still_ok:
                            _drain_ev(inflight)
                            return

                        next_inf = None
                        if rem_disps > 0 and not hit_slice_mid:
                            b_disp = 1 if len(f_states) > 1 else min(batch_disps if use_dbl else 1, rem_disps)
                            ob = out_bufs[slot]
                            cl.clEnqueueWriteBuffer(self.queue, ob, 0, 0, 4, zero_hit, 0, None, None)
                            cl.clSetKernelArg(p4_s4_k, 2, ctypes.sizeof(c_void_p), byref(c_void_p(ob)))
                            for d in range(b_disp):
                                self._enqueue_p4_ec(g_size, g_inv, l_size)
                                cl.clSetKernelArg(p4_s4_k, darg, 4, byref(c_uint32(d)))
                                cl.clEnqueueNDRangeKernel(self.queue, p4_s4_k, 1, None, byref(g_size), byref(l_size), 0, None, None)
                            ev = c_void_p()
                            cl.clEnqueueReadBuffer(self.queue, ob, 0, 0, S4_CAND_WORDS * 4, host_hits[slot], 0, None, byref(ev))
                            cl.clFlush(self.queue)
                            b_base_anc = slab_anc + disp_cur * plan.disp_adv_delta
                            b_keys = b_disp * plan.kpd
                            next_inf = (slot, ev, b_base_anc, b_disp, b_keys)
                            slot ^= 1 if use_dbl else 0
                            disp_cur += b_disp
                            rem_disps -= b_disp
                            cur_gpu_anc += b_disp * plan.disp_adv_delta
                            if len(f_states) > 1 and (time.perf_counter() - slice_t0) >= slice_sec:
                                hit_slice_mid = True

                        if inflight is None:
                            inflight = next_inf
                            if rem_disps > 0 and not hit_slice_mid and use_dbl:
                                continue
                            next_inf = None

                        sl, ev_w, inf_anc, inf_bdisp, inf_keys = inflight
                        cl.clWaitForEvents(1, byref(ev_w))
                        cl.clReleaseEvent(ev_w)
                        now_after = time.perf_counter()
                        wall_dt = max(1e-4, now_after - last_wall_t)
                        last_wall_t = now_after
                        spd = int(inf_keys / wall_dt)
                        if wall_dt < 0.190 and batch_disps < 3:
                            batch_disps += 1
                        elif wall_dt > 0.480 and batch_disps > 1:
                            batch_disps = max(1, batch_disps >> 1)

                        s4_7s = self._verify_s4_cands(
                            host_hits[sl], f7_bset,
                            lambda d, t, s: plan.decode_key(inf_anc, d, t, s),
                            min_k, max_k,
                        )
                        if s4_7s is not None:
                            found_k, _ = s4_7s
                            _drain_ev(next_inf)
                            if st_obj["persist"]:
                                self._del_mode_ckpt(st_obj["ck_key"])
                            with self._lock:
                                self.win_event = {
                                    "keyHex": f"{found_k:064x}",
                                    "target": tgt,
                                    "algo": "FANO_7D_STAR",
                                    "speed": spd,
                                }
                                self.running = False
                                self.speed = 0
                            return

                        sample_tid = ((st_obj["step_done"] * 9973 + disp_cur * 104729) % plan.num_threads)
                        sample_step = ((st_obj["step_done"] * 37 + disp_cur * 71) % plan.steps_per_thread)
                        disp_k = max(min_k, min(max_k, plan.decode_key(inf_anc, 0, sample_tid, sample_step)))
                        with self._lock:
                            self.speed = spd
                            self.eff_speed = spd
                            self.primary_speed = spd
                            self.total_scanned += inf_keys
                            self.pending_delta += inf_keys
                            self.last_key_hex = f"{disp_k:x}"
                            self.range_progress = min(0.999, (st_obj["step_done"] + (disp_cur / float(max(1, plan.slab_disps)))) / float(max(1, plan.num_blks)))

                        inflight = next_inf
                        if (rem_disps <= 0 or hit_slice_mid) and inflight is None:
                            break

                    if rem_disps <= 0:
                        st_obj["disp_in_slab"] = 0
                        st_obj["step_done"] += 1
                        with self._lock:
                            self._gpu_blocks_issued += 1
                    else:
                        st_obj["disp_in_slab"] = disp_cur
                    now_s = time.perf_counter()
                    if st_obj["persist"] and (now_s - st_obj["last_save"]) >= 5.0:
                        self._save_mode_ckpt(st_obj["ck_key"], {
                            "blkShift": st_obj["blk_shift"],
                            "stepDone": st_obj["step_done"],
                            "seed64": st_obj["seed64"],
                        })
                        st_obj["last_save"] = now_s
                    if len(f_states) > 1 and (hit_slice_mid or (now_s - slice_t0) >= slice_sec):
                        t_idx += 1
                        break
        finally:
            self._p4_last_j_sig = None
            self._gpu_anchor = None
            if active_st and active_st.get("persist"):
                self._save_mode_ckpt(active_st["ck_key"], {
                    "blkShift": active_st["blk_shift"],
                    "stepDone": active_st["step_done"],
                    "seed64": active_st["seed64"],
                })

    # ==================== NATIVE OPENCL 7D FANO-TENSOR HYBRID ENGINE (v253 Option C) ====================
    def start_fano7d_tensor(self, cfg):
        if not self.ready or not self._p4_ready or not self.p4_s4_single_kernel:
            return {"ok": False, "error": self.error or "OpenCL 7B Fano-Tensör motoru Polaris-5S gerektirir"}
        self.stop()
        self._release_split_bsgs_bufs()
        if self._max_kangs > getattr(self, "_kang_base_kangs", 589824):
            self._ensure_kang_buffers(self._kang_base_kangs, 65536, shrink=True)
        raw_targets = cfg.get("targets") or []
        targets = []
        for t in raw_targets[:64]:
            h160 = str(t.get("targetHash160") or "").strip().lower().replace("0x", "")
            if len(h160) != 40:
                continue
            s_k = max(1, int(str(t.get("start", "1")).replace("0x", ""), 16))
            e_k = min(SECP_N - 1, int(str(t.get("end", "1")).replace("0x", ""), 16))
            if e_k >= s_k:
                targets.append({
                    "id": t.get("id"), "addr": t.get("addr") or "", "reward": t.get("reward") or "",
                    "targetHash160": h160, "start": s_k, "end": e_k,
                })
        if not targets:
            return {"ok": False, "error": "Geçerli Hash160 hedefi yok"}
        intensity = str(cfg.get("intensity", "MAX")).upper()
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = "FANO_7D_TENSOR"
            self.win_event = None
            self.pending_delta = 0
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.primary_speed = 0
            self.active_target_id = targets[0]["id"]
            self.active_target_count = len(targets)
            self.alloc_summary = ""
            self.last_key_hex = ""
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run_fano7d_tensor_loop, args=(my_sess, targets, intensity, cfg), daemon=True)
        self._thread.start()
        return {"ok": True, "mode": "FANO_7D_TENSOR", "targets": [str(t["id"]) for t in targets], "device": self.device_name, "sessionId": my_sess}

    def _run_fano7d_tensor_loop(self, my_sess, targets, intensity, cfg):
        """7D Fano-Tensor Hybrid Engine (Lambda_15+S_{7,1} x 4^4*6^3 7D Hyper-Grid x PG(2,2) Fano-R7 Torus + 100% tail sweep)."""
        cl = self.cl
        req_threads = min(self.max_threads, max(64, self._p4_threads_for_intensity(intensity)))
        seed_hex = str(cfg.get("sessionSeedHex") or "").strip().lower()
        try:
            seed64 = int(seed_hex[-16:] or "0", 16) & MASK64
        except Exception:
            seed64 = int.from_bytes(os.urandom(8), "big")
        epoch = max(0, int(cfg.get("seedEpoch") or 0))
        seed64 ^= (epoch * OCL_PHI64) & MASK64
        exact_start = bool(cfg.get("exactStart"))
        if exact_start:
            seed64 = 0
        use_ckpt = (not exact_start) and (not cfg.get("disableCheckpoints")) and bool(cfg.get("persistCkpt", True))
        zero_hit = (c_uint32 * 4)(0, 0, 0, 0)
        l_size = c_size_t(64)

        ft_states = []
        for oi, tgt in enumerate(targets):
            min_k, max_k = tgt["start"], tgt["end"]
            plan = _select_7d_fano_tensor_geometry(min_k, max_k, req_threads, self._p4_half)
            h_words = hash160_hex_to_u32x5(tgt["targetHash160"])
            t2_adj = (bswap32(h_words[2]) - 0x10325476) & 0xFFFFFFFF
            t_seed = 0 if exact_start else ((seed64 ^ (oi * 0x46414E4F3744544E)) & MASK64)
            sig_s = f"{tgt['id']}|{min_k:x}|{max_k:x}|{plan.H if plan else 0}|{plan.num_threads if plan else 0}"
            ck_key = "FANO7T_" + hashlib.sha1(sig_s.encode("ascii")).hexdigest()[:16]
            persist_t = use_ckpt and not self._is_solved_target(tgt.get("id"), tgt)
            step0 = 0
            step_done = 0
            tail_m_cur = plan.tail_m_start if plan else 0
            if plan:
                if not exact_start:
                    strat_s = str(cfg.get("stdBaseStrategy") or "START_0")
                    strat_r = float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0)
                    if not (strat_s in ("START_0", "FANO_7D", "") and strat_r in (0.0, -12.0)):
                        sa0 = ocl_compute_seed_anchor(cfg, min_k, max_k, plan.kpd, 0)
                        step0 = plan.locate_step(sa0, t_seed)
                if persist_t:
                    sv = self._load_mode_ckpt(ck_key)
                    if isinstance(sv, dict):
                        step_done = max(0, int(sv.get("stepDone", 0))) % max(1, plan.macro_cells)
                        if "step0" in sv:
                            step0 = int(sv["step0"]) % max(1, plan.macro_cells)
                        if isinstance(sv.get("seed64"), int):
                            t_seed = int(sv["seed64"]) & MASK64
                        if "tailM" in sv:
                            try:
                                tail_m_cur = max(plan.tail_m_start, int(str(sv["tailM"]), 16))
                            except Exception:
                                pass
            ft_states.append({
                "tgt": tgt, "plan": plan, "h_words": h_words, "t2_adj": t2_adj, "seed64": t_seed,
                "ck_key": ck_key, "persist": persist_t, "step0": step0, "step_done": step_done,
                "disp_in_slab": 0, "tail_m_cur": tail_m_cur, "last_save": time.perf_counter(),
                "cached_jxy": None, "cached_pxy": None, "cached_anc": None,
            })

        use_cache = (1 < len(ft_states) <= 8)

        def _upload_f7t_jumps(plan, st_ref=None):
            slots = plan.H + 1
            if st_ref is not None and st_ref.get("cached_jxy") is not None:
                jx, jy = st_ref["cached_jxy"]
            else:
                sc_list = [(d % SECP_N) or 1 for d in plan.jump_deltas]
                sc_list.append((plan.disp_adv_delta % SECP_N) or 1)
                pts_j = batch_scalar_mul(sc_list)
                jx = (c_uint32 * (slots * 8))()
                jy = (c_uint32 * (slots * 8))()
                for s_i, pt_s in enumerate(pts_j):
                    ux, uy = int_to_u32x8(pt_s[0]), int_to_u32x8(pt_s[1])
                    bo = s_i * 8
                    for w in range(8):
                        jx[bo + w] = ux[w]
                        jy[bo + w] = uy[w]
                if use_cache and st_ref is not None:
                    st_ref["cached_jxy"] = (jx, jy)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, 0, slots * 32, jx, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, 0, slots * 32, jy, 0, None, None)
            self._p4_last_j_sig = None

        def _upload_f7t_anchors(base_anc, plan, st_ref=None, force_rebuild=False):
            nt_p = plan.num_threads
            if not force_rebuild and st_ref is not None and st_ref.get("cached_pxy") is not None:
                px, py = st_ref["cached_pxy"]
                cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, nt_p * 32, px, 0, None, None)
                cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, nt_p * 32, py, 0, None, None)
                self._gpu_anchor = None
                return st_ref["cached_anc"]
            base_pt = scalar_mul((base_anc % SECP_N) or 1)
            pts = build_7d_tensor_points(base_pt, plan)
            px = (c_uint32 * (nt_p * 8))()
            py = (c_uint32 * (nt_p * 8))()
            for tid in range(nt_p):
                ux, uy = int_to_u32x8(pts[tid][0]), int_to_u32x8(pts[tid][1])
                for w in range(8):
                    px[w * nt_p + tid] = ux[w]
                    py[w * nt_p + tid] = uy[w]
            if use_cache and st_ref is not None:
                st_ref["cached_pxy"] = (px, py)
                st_ref["cached_anc"] = base_anc
            cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, nt_p * 32, px, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, nt_p * 32, py, 0, None, None)
            self._gpu_anchor = None
            return base_anc

        def _shift_f7t_anchors(cur_anc, new_anc, plan, st_ref=None):
            delta = (new_anc - cur_anc) % SECP_N
            if delta == 0:
                return new_anc
            safe_lo = max(1, plan.m_min * plan.M_mod)
            if (delta < safe_lo or (SECP_N - delta) < safe_lo) and self.p4_shift_dx_kernel and self.p4_shift_add_kernel and self.shift_buf and self._p4_tot_buf:
                nt_p = plan.num_threads
                ch_p = self._p4_chunk_for_threads(nt_p)
                g_p = c_size_t(nt_p)
                gi_p = c_size_t(nt_p // ch_p)
                d_pt = scalar_mul(delta)
                ux, uy = int_to_u32x8(d_pt[0]), int_to_u32x8(d_pt[1])
                dxy = (c_uint32 * 16)(*(list(ux) + list(uy)))
                cl.clEnqueueWriteBuffer(self.queue, self.shift_buf, 1, 0, 64, dxy, 0, None, None)
                kd, k2, ka = self.p4_shift_dx_kernel, self.p4_s2_kernel, self.p4_shift_add_kernel
                cl.clSetKernelArg(kd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                cl.clSetKernelArg(kd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                cl.clSetKernelArg(kd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                cl.clSetKernelArg(kd, 3, 4, byref(c_uint32(nt_p)))
                cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
                cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(nt_p)))
                cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(ch_p)))
                cl.clSetKernelArg(ka, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                cl.clSetKernelArg(ka, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
                cl.clSetKernelArg(ka, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                cl.clSetKernelArg(ka, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                cl.clSetKernelArg(ka, 4, 4, byref(c_uint32(nt_p)))
                cl.clEnqueueNDRangeKernel(self.queue, kd, 1, None, byref(g_p), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(gi_p), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, ka, 1, None, byref(g_p), byref(l_size), 0, None, None)
                return new_anc
            return _upload_f7t_anchors(new_anc, plan, st_ref, force_rebuild=True)

        t_idx = 0
        slice_sec = max(0.5, float(cfg.get("multiPuzzleSwitchMs") or 1000) / 1000.0) if len(ft_states) > 1 else 1e9
        out_bufs = (self._s4_cand_buf, self._s4_cand_buf2 or self._s4_cand_buf)
        host_hits = ((c_uint32 * S4_CAND_WORDS)(), (c_uint32 * S4_CAND_WORDS)())
        batch_disps = 2

        def _drain_ev(inf_obj):
            if inf_obj is not None:
                cl.clWaitForEvents(1, byref(inf_obj[1]))
                cl.clReleaseEvent(inf_obj[1])

        active_st = None
        try:
            cl.clFinish(self.queue)
            while not self._stop_ev.is_set():
                with self._lock:
                    if not self.running or my_sess != self._session_id:
                        return
                st_obj = ft_states[t_idx % len(ft_states)]
                active_st = st_obj
                tgt = st_obj["tgt"]
                plan = st_obj["plan"]
                h160 = tgt["targetHash160"]
                min_k, max_k = tgt["start"], tgt["end"]
                t_seed = st_obj["seed64"]

                if plan is None:
                    for k_c in range(min_k, max_k + 1):
                        if self._stop_ev.is_set():
                            return
                        pt = scalar_mul(k_c)
                        if pt:
                            pc = bytes([3 if (pt[1] & 1) else 2]) + pt[0].to_bytes(32, "big")
                            if hashlib.new("ripemd160", hashlib.sha256(pc).digest()).hexdigest() == h160:
                                with self._lock:
                                    self.win_event = {"keyHex": f"{k_c:064x}", "target": tgt, "algo": "FANO_7D_TENSOR", "speed": 1000}
                                    self.running = False
                                    self.speed = 0
                                return
                    t_idx += 1
                    continue

                if not self._ensure_polaris_buffers(plan.num_threads):
                    with self._lock:
                        self.error = "7B Fano-Tensör OpenCL VRAM ayrılamadı"
                        self.running = False
                    return

                with self._lock:
                    self.num_threads = plan.num_threads
                    self.active_target_id = tgt["id"]
                    td = plan.t_dims
                    self.alloc_summary = (
                        f"7B-FanoTensör {td[0]}×{td[1]}×{td[2]}×{td[3]}×{td[4]}×{td[5]}×{td[6]} "
                        f"· {plan.stack_len}×15 · H={plan.H}"
                    )

                _upload_f7t_jumps(plan, st_obj)
                step_cur = (st_obj["step0"] + st_obj["step_done"]) % plan.macro_cells
                target_anc = plan.macro_anchor(step_cur, t_seed) + st_obj["disp_in_slab"] * plan.disp_adv_delta
                cur_gpu_anc = _upload_f7t_anchors(target_anc, plan, st_obj)
                if cur_gpu_anc != target_anc:
                    cur_gpu_anc = _shift_f7t_anchors(cur_gpu_anc, target_anc, plan, st_obj)
                p4_s4_k, darg, g_inv = self._set_polaris_args(
                    plan.num_threads, half_steps=plan.H, use_bloom=False, use_glv6=False,
                    check_p2sh=0, h_words=st_obj["h_words"], target2_adj=st_obj["t2_adj"], hybrid_mode="OFF",
                )
                g_size = c_size_t(plan.num_threads)
                slice_t0 = time.perf_counter()
                last_wall_t = slice_t0

                while not self._stop_ev.is_set():
                    with self._lock:
                        if not self.running or my_sess != self._session_id:
                            return
                    if st_obj["step_done"] >= plan.macro_cells:
                        # Sweep remaining Lambda_15 tail centers [tail_m_start, m_max] with the SAME 7D Fano Star jump table -> 100.000% complete!
                        if st_obj["tail_m_cur"] <= plan.m_max:
                            rem_centers = plan.m_max - st_obj["tail_m_cur"] + 1
                            need_t = max(64, (((rem_centers + plan.stack_len - 1) // plan.stack_len + 63) // 64) * 64)
                            t_nt = min(plan.num_threads, need_t)
                            if self._ensure_polaris_buffers(t_nt):
                                # Reuse already-loaded 7D jump_deltas[0..H-1] and update ONLY slot H to 1D tail dispatch stride!
                                tail_disp_delta = (t_nt * plan.steps_per_thread) % SECP_N or 1
                                adv_pt_tl = scalar_mul(tail_disp_delta)
                                ax8, ay8 = int_to_u32x8(adv_pt_tl[0]), int_to_u32x8(adv_pt_tl[1])
                                cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, plan.H * 32, 32, (c_uint32 * 8)(*ax8), 0, None, None)
                                cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, plan.H * 32, 32, (c_uint32 * 8)(*ay8), 0, None, None)
                                t_anc = (st_obj["tail_m_cur"] + plan.stack_radius) * plan.M_mod
                                base_pt_tl = scalar_mul((t_anc % SECP_N) or 1)
                                sp_tl = scalar_mul((plan.steps_per_thread % SECP_N) or 1)
                                pts_tl = batch_advance_points(base_pt_tl, sp_tl, t_nt)
                                px_tl = (c_uint32 * (t_nt * 8))()
                                py_tl = (c_uint32 * (t_nt * 8))()
                                for tid_tl in range(t_nt):
                                    ux_tl, uy_tl = int_to_u32x8(pts_tl[tid_tl][0]), int_to_u32x8(pts_tl[tid_tl][1])
                                    for w in range(8):
                                        px_tl[w * t_nt + tid_tl] = ux_tl[w]
                                        py_tl[w * t_nt + tid_tl] = uy_tl[w]
                                cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, t_nt * 32, px_tl, 0, None, None)
                                cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, t_nt * 32, py_tl, 0, None, None)
                                tk4, tdarg, tginv = self._set_polaris_args(
                                    t_nt, half_steps=plan.H, use_bloom=False, use_glv6=False,
                                    check_p2sh=0, h_words=st_obj["h_words"], target2_adj=st_obj["t2_adj"], hybrid_mode="OFF",
                                )
                                tg1 = c_size_t(t_nt)
                                tkpd = t_nt * plan.steps_per_thread
                                t_c_per_disp = t_nt * plan.stack_len
                                t_bset = {bytes.fromhex(h160)} if len(h160) == 40 else set()

                                def _dec_f7t_tail(d, t, s):
                                    if s == plan.H:
                                        mc = 0
                                    elif s > plan.H:
                                        mc = plan.jump_deltas[s - plan.H - 1]
                                    else:
                                        mc = -plan.jump_deltas[plan.H - 1 - s]
                                    return t_anc + d * tkpd + t * plan.steps_per_thread + mc

                                while st_obj["tail_m_cur"] <= plan.m_max and not self._stop_ev.is_set():
                                    t0_tl = time.perf_counter()
                                    cl.clEnqueueWriteBuffer(self.queue, self._s4_cand_buf, 0, 0, 4, zero_hit, 0, None, None)
                                    self._enqueue_p4_ec(tg1, tginv, l_size)
                                    cl.clSetKernelArg(tk4, tdarg, 4, byref(c_uint32(0)))
                                    cl.clEnqueueNDRangeKernel(self.queue, tk4, 1, None, byref(tg1), byref(l_size), 0, None, None)
                                    cl.clEnqueueReadBuffer(self.queue, self._s4_cand_buf, 1, 0, S4_CAND_WORDS * 4, host_hits[0], 0, None, None)
                                    dt_tl = max(1e-4, time.perf_counter() - t0_tl)
                                    s4_tl = self._verify_s4_cands(host_hits[0], t_bset, _dec_f7t_tail, min_k, max_k)
                                    if s4_tl is not None:
                                        fk, _ = s4_tl
                                        if st_obj["persist"]:
                                            self._del_mode_ckpt(st_obj["ck_key"])
                                        with self._lock:
                                            self.win_event = {
                                                "keyHex": f"{fk:064x}",
                                                "target": tgt,
                                                "algo": "FANO_7D_TENSOR",
                                                "speed": int(tkpd / dt_tl),
                                            }
                                            self.running = False
                                            self.speed = 0
                                        return
                                    t_anc += tkpd
                                    st_obj["tail_m_cur"] += t_c_per_disp
                                    with self._lock:
                                        self.total_scanned += tkpd
                                        self.pending_delta += tkpd
                                        self.last_key_hex = f"{max(min_k, min(max_k, t_anc)):x}"
                        # Full 100.000% wrap complete -> restart cleanly from step_done=0
                        self._mark_range_wrap("EXACT_100")
                        st_obj["step_done"] = 0
                        st_obj["disp_in_slab"] = 0
                        st_obj["tail_m_cur"] = plan.tail_m_start
                        if len(ft_states) > 1:
                            t_idx += 1
                            break
                        _upload_f7t_jumps(plan, st_obj)
                        cur_gpu_anc = _upload_f7t_anchors(plan.macro_anchor(st_obj["step0"], t_seed), plan, st_obj, force_rebuild=True)
                        p4_s4_k, darg, g_inv = self._set_polaris_args(
                            plan.num_threads, half_steps=plan.H, use_bloom=False, use_glv6=False,
                            check_p2sh=0, h_words=st_obj["h_words"], target2_adj=st_obj["t2_adj"], hybrid_mode="OFF",
                        )
                        continue

                    step_cur = (st_obj["step0"] + st_obj["step_done"]) % plan.macro_cells
                    slab_anc = plan.macro_anchor(step_cur, t_seed)
                    with self._lock:
                        self.range_progress = min(0.999, (st_obj["step_done"] + (st_obj["disp_in_slab"] / float(max(1, plan.slab_disps)))) / float(max(1, plan.macro_cells)))
                    want_anc = slab_anc + st_obj["disp_in_slab"] * plan.disp_adv_delta
                    if want_anc != cur_gpu_anc:
                        cur_gpu_anc = _shift_f7t_anchors(cur_gpu_anc, want_anc, plan, st_obj)
                        p4_s4_k, darg, g_inv = self._set_polaris_args(
                            plan.num_threads, half_steps=plan.H, use_bloom=False, use_glv6=False,
                            check_p2sh=0, h_words=st_obj["h_words"], target2_adj=st_obj["t2_adj"], hybrid_mode="OFF",
                        )

                    slot = 0
                    inflight = None
                    disp_cur = st_obj["disp_in_slab"]
                    rem_disps = max(0, plan.slab_disps - disp_cur)
                    use_dbl = bool(self._s4_cand_buf2)
                    f7t_bset = {bytes.fromhex(h160)} if len(h160) == 40 else set()
                    hit_slice_mid = False
                    while True:
                        with self._lock:
                            still_ok = self.running and (my_sess == self._session_id)
                        if self._stop_ev.is_set() or not still_ok:
                            _drain_ev(inflight)
                            return

                        next_inf = None
                        if rem_disps > 0 and not hit_slice_mid:
                            b_disp = 1 if len(ft_states) > 1 else min(batch_disps if use_dbl else 1, rem_disps)
                            ob = out_bufs[slot]
                            cl.clEnqueueWriteBuffer(self.queue, ob, 0, 0, 4, zero_hit, 0, None, None)
                            cl.clSetKernelArg(p4_s4_k, 2, ctypes.sizeof(c_void_p), byref(c_void_p(ob)))
                            for d in range(b_disp):
                                self._enqueue_p4_ec(g_size, g_inv, l_size)
                                cl.clSetKernelArg(p4_s4_k, darg, 4, byref(c_uint32(d)))
                                cl.clEnqueueNDRangeKernel(self.queue, p4_s4_k, 1, None, byref(g_size), byref(l_size), 0, None, None)
                            ev = c_void_p()
                            cl.clEnqueueReadBuffer(self.queue, ob, 0, 0, S4_CAND_WORDS * 4, host_hits[slot], 0, None, byref(ev))
                            cl.clFlush(self.queue)
                            b_base_anc = slab_anc + disp_cur * plan.disp_adv_delta
                            b_keys = b_disp * plan.kpd
                            next_inf = (slot, ev, b_base_anc, b_disp, b_keys)
                            slot ^= 1 if use_dbl else 0
                            disp_cur += b_disp
                            rem_disps -= b_disp
                            cur_gpu_anc += b_disp * plan.disp_adv_delta
                            if len(ft_states) > 1 and (time.perf_counter() - slice_t0) >= slice_sec:
                                hit_slice_mid = True

                        if inflight is None:
                            inflight = next_inf
                            if rem_disps > 0 and not hit_slice_mid and use_dbl:
                                continue
                            next_inf = None

                        sl, ev_w, inf_anc, inf_bdisp, inf_keys = inflight
                        cl.clWaitForEvents(1, byref(ev_w))
                        cl.clReleaseEvent(ev_w)
                        now_after = time.perf_counter()
                        wall_dt = max(1e-4, now_after - last_wall_t)
                        last_wall_t = now_after
                        spd = int(inf_keys / wall_dt)
                        if wall_dt < 0.190 and batch_disps < 3:
                            batch_disps += 1
                        elif wall_dt > 0.480 and batch_disps > 1:
                            batch_disps = max(1, batch_disps >> 1)

                        s4_7t = self._verify_s4_cands(
                            host_hits[sl], f7t_bset,
                            lambda d, t, s: plan.decode_key(inf_anc, d, t, s),
                            min_k, max_k,
                        )
                        if s4_7t is not None:
                            found_k, _ = s4_7t
                            _drain_ev(next_inf)
                            if st_obj["persist"]:
                                self._del_mode_ckpt(st_obj["ck_key"])
                            with self._lock:
                                self.win_event = {
                                    "keyHex": f"{found_k:064x}",
                                    "target": tgt,
                                    "algo": "FANO_7D_TENSOR",
                                    "speed": spd,
                                }
                                self.running = False
                                self.speed = 0
                            return

                        sample_tid = ((st_obj["step_done"] * 9973 + disp_cur * 104729) % plan.num_threads)
                        sample_step = ((st_obj["step_done"] * 37 + disp_cur * 71) % plan.steps_per_thread)
                        disp_k = max(min_k, min(max_k, plan.decode_key(inf_anc, 0, sample_tid, sample_step)))
                        with self._lock:
                            self.speed = spd
                            self.eff_speed = spd
                            self.primary_speed = spd
                            self.total_scanned += inf_keys
                            self.pending_delta += inf_keys
                            self.last_key_hex = f"{disp_k:x}"

                        inflight = next_inf
                        if (rem_disps <= 0 or hit_slice_mid) and inflight is None:
                            break

                    if rem_disps <= 0:
                        st_obj["disp_in_slab"] = 0
                        st_obj["step_done"] += 1
                        with self._lock:
                            self._gpu_blocks_issued += 1
                    else:
                        st_obj["disp_in_slab"] = disp_cur
                    now_s = time.perf_counter()
                    if st_obj["persist"] and (now_s - st_obj["last_save"]) >= 5.0:
                        self._save_mode_ckpt(st_obj["ck_key"], {
                            "step0": st_obj["step0"],
                            "stepDone": st_obj["step_done"],
                            "seed64": st_obj["seed64"],
                            "tailM": f"{st_obj['tail_m_cur']:x}",
                        })
                        st_obj["last_save"] = now_s
                    if len(ft_states) > 1 and (hit_slice_mid or (now_s - slice_t0) >= slice_sec):
                        t_idx += 1
                        break
        finally:
            self._p4_last_j_sig = None
            self._gpu_anchor = None
            if active_st and active_st.get("persist"):
                self._save_mode_ckpt(active_st["ck_key"], {
                    "step0": active_st["step0"],
                    "stepDone": active_st["step_done"],
                    "seed64": active_st["seed64"],
                    "tailM": f"{active_st['tail_m_cur']:x}",
                })

    # ==================== NATIVE OPENCL 26D TWIN-CODE (7+19) CROSS-POLYTOPE & CRT-133 ENGINE (v254) ====================
    def start_twin26d(self, cfg):
        if not self.ready or not self._p4_ready or not self.p4_s4_single_kernel:
            return {"ok": False, "error": self.error or "OpenCL 26B İkizkod motoru Polaris-5S gerektirir"}
        self.stop()
        self._release_split_bsgs_bufs()
        if self._max_kangs > getattr(self, "_kang_base_kangs", 589824):
            self._ensure_kang_buffers(self._kang_base_kangs, 65536, shrink=True)
        raw_targets = cfg.get("targets") or []
        targets = []
        for t in raw_targets[:64]:
            h160 = str(t.get("targetHash160") or "").strip().lower().replace("0x", "")
            if len(h160) != 40:
                continue
            s_k = max(1, int(str(t.get("start", "1")).replace("0x", ""), 16))
            e_k = min(SECP_N - 1, int(str(t.get("end", "1")).replace("0x", ""), 16))
            if e_k >= s_k:
                targets.append({
                    "id": t.get("id"), "addr": t.get("addr") or "", "reward": t.get("reward") or "",
                    "targetHash160": h160, "start": s_k, "end": e_k,
                })
        if not targets:
            return {"ok": False, "error": "Geçerli Hash160 hedefi yok"}
        intensity = str(cfg.get("intensity", "MAX")).upper()
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = "TWIN_26D"
            self.win_event = None
            self.pending_delta = 0
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.primary_speed = 0
            self.active_target_id = targets[0]["id"]
            self.active_target_count = len(targets)
            self.alloc_summary = ""
            self.last_key_hex = ""
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run_twin26d_loop, args=(my_sess, targets, intensity, cfg), daemon=True)
        self._thread.start()
        return {"ok": True, "mode": "TWIN_26D", "targets": [str(t["id"]) for t in targets], "device": self.device_name, "sessionId": my_sess}

    def _run_twin26d_loop(self, my_sess, targets, intensity, cfg):
        """26D Twin-Code (7+19) Engine (Lambda_53 + S_{26,1}, 19x53=1,007, H=503, 98.24% K-Cache, CRT-133 0% overlap)."""
        cl = self.cl
        req_threads = min(self.max_threads, max(64, self._p4_threads_for_intensity(intensity)))
        seed_hex = str(cfg.get("sessionSeedHex") or "").strip().lower()
        try:
            seed64 = int(seed_hex[-16:] or "0", 16) & MASK64
        except Exception:
            seed64 = int.from_bytes(os.urandom(8), "big")
        epoch = max(0, int(cfg.get("seedEpoch") or 0))
        seed64 ^= (epoch * OCL_PHI64) & MASK64
        exact_start = bool(cfg.get("exactStart"))
        use_ckpt = (not exact_start) and (not cfg.get("disableCheckpoints")) and bool(cfg.get("persistCkpt", True))
        zero_hit = (c_uint32 * 4)(0, 0, 0, 0)
        l_size = c_size_t(64)

        tw_states = []
        for oi, tgt in enumerate(targets):
            min_k, max_k = tgt["start"], tgt["end"]
            plan = _select_26d_twin_geometry(min_k, max_k, req_threads, self._p4_half, allow_neg_centers=False)
            h_words = hash160_hex_to_u32x5(tgt["targetHash160"])
            t2_adj = (bswap32(h_words[2]) - 0x10325476) & 0xFFFFFFFF
            t_seed = (seed64 ^ (oi * 0x5457494E32364437)) & MASK64
            sig_s = f"{tgt['id']}|{min_k:x}|{max_k:x}|{plan.H if plan else 0}|{plan.num_threads if plan else 0}"
            ck_key = "TWIN26D_" + hashlib.sha1(sig_s.encode("ascii")).hexdigest()[:16]
            persist_t = use_ckpt and not self._is_solved_target(tgt.get("id"), tgt)
            blk_shift = 0
            step_done = 0
            if plan:
                if not exact_start:
                    strat_s = str(cfg.get("stdBaseStrategy") or "START_0")
                    strat_r = float(cfg.get("stdAlgorithmStartOffsetRatio") or 0.0)
                    if not (strat_s in ("START_0", "TWIN_26D", "") and strat_r in (0.0, -13.0)):
                        sa0 = ocl_compute_seed_anchor(cfg, min_k, max_k, plan.kpd, 0)
                        tb = plan.locate_block(sa0)
                        pb0 = ocl_twin26_block_permute(0, plan.num_blks, t_seed)
                        blk_shift = (tb - pb0) % plan.num_blks
                if persist_t:
                    sv = self._load_mode_ckpt(ck_key)
                    if isinstance(sv, dict):
                        step_done = max(0, int(sv.get("stepDone", 0))) % max(1, plan.num_blks)
                        if "blkShift" in sv:
                            blk_shift = int(sv["blkShift"]) % max(1, plan.num_blks)
                        if isinstance(sv.get("seed64"), int):
                            t_seed = int(sv["seed64"]) & MASK64
            tw_states.append({
                "tgt": tgt, "plan": plan, "h_words": h_words, "t2_adj": t2_adj, "seed64": t_seed,
                "ck_key": ck_key, "persist": persist_t, "blk_shift": blk_shift, "step_done": step_done,
                "disp_in_slab": 0, "last_save": time.perf_counter(),
                "cached_jxy": None, "cached_pxy": None, "cached_anc": None,
            })

        use_cache = (1 < len(tw_states) <= 8)

        def _upload_t26_jumps(plan, st_ref=None):
            slots = plan.H + 1
            if st_ref is not None and st_ref.get("cached_jxy") is not None:
                jx, jy = st_ref["cached_jxy"]
            else:
                sc_list = [(d % SECP_N) or 1 for d in plan.jump_deltas]
                sc_list.append((plan.disp_adv_delta % SECP_N) or 1)
                pts_j = batch_scalar_mul(sc_list)
                jx = (c_uint32 * (slots * 8))()
                jy = (c_uint32 * (slots * 8))()
                for s_i, pt_s in enumerate(pts_j):
                    ux, uy = int_to_u32x8(pt_s[0]), int_to_u32x8(pt_s[1])
                    bo = s_i * 8
                    for w in range(8):
                        jx[bo + w] = ux[w]
                        jy[bo + w] = uy[w]
                if use_cache and st_ref is not None:
                    st_ref["cached_jxy"] = (jx, jy)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jX_buf, 1, 0, slots * 32, jx, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self._p4_jY_buf, 1, 0, slots * 32, jy, 0, None, None)
            self._p4_last_j_sig = None

        def _upload_t26_anchors(base_anc, plan, st_ref=None, force_rebuild=False):
            nt_p = plan.num_threads
            if not force_rebuild and st_ref is not None and st_ref.get("cached_pxy") is not None:
                px, py = st_ref["cached_pxy"]
                cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, nt_p * 32, px, 0, None, None)
                cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, nt_p * 32, py, 0, None, None)
                self._gpu_anchor = None
                return st_ref["cached_anc"]
            base_pt = scalar_mul((base_anc % SECP_N) or 1)
            sp = scalar_mul((plan.thread_stride % SECP_N) or 1)
            pts = batch_advance_points(base_pt, sp, nt_p)
            px = (c_uint32 * (nt_p * 8))()
            py = (c_uint32 * (nt_p * 8))()
            for tid in range(nt_p):
                ux, uy = int_to_u32x8(pts[tid][0]), int_to_u32x8(pts[tid][1])
                for w in range(8):
                    px[w * nt_p + tid] = ux[w]
                    py[w * nt_p + tid] = uy[w]
            if use_cache and st_ref is not None:
                st_ref["cached_pxy"] = (px, py)
                st_ref["cached_anc"] = base_anc
            cl.clEnqueueWriteBuffer(self.queue, self.ptX_buf, 1, 0, nt_p * 32, px, 0, None, None)
            cl.clEnqueueWriteBuffer(self.queue, self.ptY_buf, 1, 0, nt_p * 32, py, 0, None, None)
            self._gpu_anchor = None
            return base_anc

        def _shift_t26_anchors(cur_anc, new_anc, plan, st_ref=None):
            delta = (new_anc - cur_anc) % SECP_N
            if delta == 0:
                return new_anc
            safe_lo = max(1, plan.m_min * plan.M_mod)
            if (delta < safe_lo or (SECP_N - delta) < safe_lo) and self.p4_shift_dx_kernel and self.p4_shift_add_kernel and self.shift_buf and self._p4_tot_buf:
                nt_p = plan.num_threads
                ch_p = self._p4_chunk_for_threads(nt_p)
                g_p = c_size_t(nt_p)
                gi_p = c_size_t(nt_p // ch_p)
                d_pt = scalar_mul(delta)
                ux, uy = int_to_u32x8(d_pt[0]), int_to_u32x8(d_pt[1])
                dxy = (c_uint32 * 16)(*(list(ux) + list(uy)))
                cl.clEnqueueWriteBuffer(self.queue, self.shift_buf, 1, 0, 64, dxy, 0, None, None)
                kd, k2, ka = self.p4_shift_dx_kernel, self.p4_s2_kernel, self.p4_shift_add_kernel
                cl.clSetKernelArg(kd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                cl.clSetKernelArg(kd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                cl.clSetKernelArg(kd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                cl.clSetKernelArg(kd, 3, 4, byref(c_uint32(nt_p)))
                cl.clSetKernelArg(k2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tot_buf)))
                cl.clSetKernelArg(k2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_tmp_buf)))
                cl.clSetKernelArg(k2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                cl.clSetKernelArg(k2, 3, 4, byref(c_uint32(nt_p)))
                cl.clSetKernelArg(k2, 4, 4, byref(c_uint32(ch_p)))
                cl.clSetKernelArg(ka, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptX_buf)))
                cl.clSetKernelArg(ka, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.ptY_buf)))
                cl.clSetKernelArg(ka, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.shift_buf)))
                cl.clSetKernelArg(ka, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._p4_inv_buf)))
                cl.clSetKernelArg(ka, 4, 4, byref(c_uint32(nt_p)))
                cl.clEnqueueNDRangeKernel(self.queue, kd, 1, None, byref(g_p), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, k2, 1, None, byref(gi_p), byref(l_size), 0, None, None)
                cl.clEnqueueNDRangeKernel(self.queue, ka, 1, None, byref(g_p), byref(l_size), 0, None, None)
                return new_anc
            return _upload_t26_anchors(new_anc, plan, st_ref, force_rebuild=True)

        t_idx = 0
        slice_sec = max(0.5, float(cfg.get("multiPuzzleSwitchMs") or 1000) / 1000.0) if len(tw_states) > 1 else 1e9
        out_bufs = (self._s4_cand_buf, self._s4_cand_buf2 or self._s4_cand_buf)
        host_hits = ((c_uint32 * S4_CAND_WORDS)(), (c_uint32 * S4_CAND_WORDS)())
        batch_disps = 2

        def _drain_ev(inf_obj):
            if inf_obj is not None:
                cl.clWaitForEvents(1, byref(inf_obj[1]))
                cl.clReleaseEvent(inf_obj[1])

        active_st = None
        try:
            cl.clFinish(self.queue)
            while not self._stop_ev.is_set():
                with self._lock:
                    if not self.running or my_sess != self._session_id:
                        return
                st_obj = tw_states[t_idx % len(tw_states)]
                active_st = st_obj
                tgt = st_obj["tgt"]
                plan = st_obj["plan"]
                h160 = tgt["targetHash160"]
                min_k, max_k = tgt["start"], tgt["end"]
                t_seed = st_obj["seed64"]

                if plan is None:
                    for k_c in range(min_k, max_k + 1):
                        if self._stop_ev.is_set():
                            return
                        pt = scalar_mul(k_c)
                        if pt:
                            pc = bytes([3 if (pt[1] & 1) else 2]) + pt[0].to_bytes(32, "big")
                            if hashlib.new("ripemd160", hashlib.sha256(pc).digest()).hexdigest() == h160:
                                with self._lock:
                                    self.win_event = {"keyHex": f"{k_c:064x}", "target": tgt, "algo": "TWIN_26D_CODE", "speed": 1000}
                                    self.running = False
                                    self.speed = 0
                                return
                    t_idx += 1
                    continue

                if not self._ensure_polaris_buffers(plan.num_threads):
                    with self._lock:
                        self.error = "26B İkizkod OpenCL VRAM ayrılamadı"
                        self.running = False
                    return

                with self._lock:
                    self.num_threads = plan.num_threads
                    self.active_target_id = tgt["id"]
                    self.alloc_summary = f"26B-İkizkod {plan.stack_len}×53 · H={plan.H} · B₂₆≈2^{plan.max_B.bit_length()-1}"

                _upload_t26_jumps(plan, st_obj)
                blk_cur = (ocl_twin26_block_permute(st_obj["step_done"], plan.num_blks, t_seed) + st_obj["blk_shift"]) % plan.num_blks
                target_anc = plan.block_anchor(blk_cur) + st_obj["disp_in_slab"] * plan.disp_adv_delta
                cur_gpu_anc = _upload_t26_anchors(target_anc, plan, st_obj)
                if cur_gpu_anc != target_anc:
                    cur_gpu_anc = _shift_t26_anchors(cur_gpu_anc, target_anc, plan, st_obj)
                p4_s4_k, darg, g_inv = self._set_polaris_args(
                    plan.num_threads, half_steps=plan.H, use_bloom=False, use_glv6=False,
                    check_p2sh=0, h_words=st_obj["h_words"], target2_adj=st_obj["t2_adj"], hybrid_mode="OFF",
                )
                g_size = c_size_t(plan.num_threads)
                slice_t0 = time.perf_counter()
                last_wall_t = slice_t0

                while not self._stop_ev.is_set():
                    with self._lock:
                        if not self.running or my_sess != self._session_id:
                            return
                    if st_obj["step_done"] >= plan.num_blks:
                        self._mark_range_wrap("EXACT_100")
                        st_obj["step_done"] = 0
                        st_obj["disp_in_slab"] = 0
                        if len(tw_states) > 1:
                            t_idx += 1
                            break
                        continue

                    blk_cur = (ocl_twin26_block_permute(st_obj["step_done"], plan.num_blks, t_seed) + st_obj["blk_shift"]) % plan.num_blks
                    slab_anc = plan.block_anchor(blk_cur)
                    want_anc = slab_anc + st_obj["disp_in_slab"] * plan.disp_adv_delta
                    if want_anc != cur_gpu_anc:
                        cur_gpu_anc = _shift_t26_anchors(cur_gpu_anc, want_anc, plan, st_obj)
                        p4_s4_k, darg, g_inv = self._set_polaris_args(
                            plan.num_threads, half_steps=plan.H, use_bloom=False, use_glv6=False,
                            check_p2sh=0, h_words=st_obj["h_words"], target2_adj=st_obj["t2_adj"], hybrid_mode="OFF",
                        )

                    slot = 0
                    inflight = None
                    disp_cur = st_obj["disp_in_slab"]
                    rem_disps = max(0, plan.slab_disps - disp_cur)
                    use_dbl = bool(self._s4_cand_buf2)
                    t26_bset = {bytes.fromhex(h160)} if len(h160) == 40 else set()
                    hit_slice_mid = False
                    while True:
                        with self._lock:
                            still_ok = self.running and (my_sess == self._session_id)
                        if self._stop_ev.is_set() or not still_ok:
                            _drain_ev(inflight)
                            return

                        next_inf = None
                        if rem_disps > 0 and not hit_slice_mid:
                            b_disp = 1 if len(tw_states) > 1 else min(batch_disps if use_dbl else 1, rem_disps)
                            ob = out_bufs[slot]
                            cl.clEnqueueWriteBuffer(self.queue, ob, 0, 0, 4, zero_hit, 0, None, None)
                            cl.clSetKernelArg(p4_s4_k, 2, ctypes.sizeof(c_void_p), byref(c_void_p(ob)))
                            for d in range(b_disp):
                                self._enqueue_p4_ec(g_size, g_inv, l_size)
                                cl.clSetKernelArg(p4_s4_k, darg, 4, byref(c_uint32(d)))
                                cl.clEnqueueNDRangeKernel(self.queue, p4_s4_k, 1, None, byref(g_size), byref(l_size), 0, None, None)
                            ev = c_void_p()
                            cl.clEnqueueReadBuffer(self.queue, ob, 0, 0, S4_CAND_WORDS * 4, host_hits[slot], 0, None, byref(ev))
                            cl.clFlush(self.queue)
                            b_base_anc = slab_anc + disp_cur * plan.disp_adv_delta
                            b_keys = b_disp * plan.kpd
                            next_inf = (slot, ev, b_base_anc, b_disp, b_keys)
                            slot ^= 1 if use_dbl else 0
                            disp_cur += b_disp
                            rem_disps -= b_disp
                            cur_gpu_anc += b_disp * plan.disp_adv_delta
                            if len(tw_states) > 1 and (time.perf_counter() - slice_t0) >= slice_sec:
                                hit_slice_mid = True

                        if inflight is None:
                            inflight = next_inf
                            if rem_disps > 0 and not hit_slice_mid and use_dbl:
                                continue
                            next_inf = None

                        sl, ev_w, inf_anc, inf_bdisp, inf_keys = inflight
                        cl.clWaitForEvents(1, byref(ev_w))
                        cl.clReleaseEvent(ev_w)
                        now_after = time.perf_counter()
                        wall_dt = max(1e-4, now_after - last_wall_t)
                        last_wall_t = now_after
                        spd = int(inf_keys / wall_dt)
                        if wall_dt < 0.190 and batch_disps < 3:
                            batch_disps += 1
                        elif wall_dt > 0.480 and batch_disps > 1:
                            batch_disps = max(1, batch_disps >> 1)

                        s4_26 = self._verify_s4_cands(
                            host_hits[sl], t26_bset,
                            lambda d, t, s: plan.decode_key(inf_anc, d, t, s),
                            min_k, max_k,
                        )
                        if s4_26 is not None:
                            found_k, _ = s4_26
                            _drain_ev(next_inf)
                            if st_obj["persist"]:
                                self._del_mode_ckpt(st_obj["ck_key"])
                            with self._lock:
                                self.win_event = {
                                    "keyHex": f"{found_k:064x}",
                                    "target": tgt,
                                    "algo": "TWIN_26D_CODE",
                                    "speed": spd,
                                }
                                self.running = False
                                self.speed = 0
                            return

                        sample_tid = ((st_obj["step_done"] * 9973 + disp_cur * 104729) % plan.num_threads)
                        sample_step = ((st_obj["step_done"] * 37 + disp_cur * 71) % plan.steps_per_thread)
                        disp_k = max(min_k, min(max_k, plan.decode_key(inf_anc, 0, sample_tid, sample_step)))
                        with self._lock:
                            self.speed = spd
                            self.eff_speed = spd
                            self.primary_speed = spd
                            self.total_scanned += inf_keys
                            self.pending_delta += inf_keys
                            self.last_key_hex = f"{disp_k:x}"
                            self.range_progress = min(0.999, (st_obj["step_done"] + (disp_cur / float(max(1, plan.slab_disps)))) / float(max(1, plan.num_blks)))

                        inflight = next_inf
                        if (rem_disps <= 0 or hit_slice_mid) and inflight is None:
                            break

                    if rem_disps <= 0:
                        st_obj["disp_in_slab"] = 0
                        st_obj["step_done"] += 1
                        with self._lock:
                            self._gpu_blocks_issued += 1
                    else:
                        st_obj["disp_in_slab"] = disp_cur
                    now_s = time.perf_counter()
                    if st_obj["persist"] and (now_s - st_obj["last_save"]) >= 5.0:
                        self._save_mode_ckpt(st_obj["ck_key"], {
                            "blkShift": st_obj["blk_shift"],
                            "stepDone": st_obj["step_done"],
                            "seed64": st_obj["seed64"],
                        })
                        st_obj["last_save"] = now_s
                    if len(tw_states) > 1 and (hit_slice_mid or (now_s - slice_t0) >= slice_sec):
                        t_idx += 1
                        break
        finally:
            self._p4_last_j_sig = None
            self._gpu_anchor = None
            if active_st and active_st.get("persist"):
                self._save_mode_ckpt(active_st["ck_key"], {
                    "blkShift": active_st["blk_shift"],
                    "stepDone": active_st["step_done"],
                    "seed64": active_st["seed64"],
                })

    # ==================== NATIVE OPENCL MULTI-TARGET RHO (D6 GLV 6-FOLD) ====================
    def start_rho(self, cfg):
        if not self.ready or not self.kang_kernel:
            return {"ok": False, "error": self.error or "OpenCL Rho hazır değil"}
        self.stop()
        self._release_split_bsgs_bufs()
        raw_targets = cfg.get("targets") or []
        targets = []
        for t in raw_targets[:16]:
            pt = parse_pubkey_hex(t.get("pubHex") or "")
            if not pt:
                continue
            mn = max(1, int(str(t.get("start", "1")).replace("0x", ""), 16))
            mx = min(SECP_N - 1, int(str(t.get("end", "1")).replace("0x", ""), 16))
            if mx >= mn:
                targets.append({"id": t.get("id"), "addr": t.get("addr"), "reward": t.get("reward"), "pt": pt, "min": mn, "max": mx})
        if not targets:
            return {"ok": False, "error": "Geçerli PubKey hedefi yok"}
        intensity = str(cfg.get("intensity", "HIGH")).upper()
        min_span_r = min(t["max"] - t["min"] + 1 for t in targets)
        max_span_r = max(t["max"] - t["min"] + 1 for t in targets)
        span_bits_r = max(2, min_span_r.bit_length())
        can_k3s = bool(
            self.p4_kang3s_fwd_kernel
            and self.p4_kang3s_bwd_kernel
            and self.p4_s2_kernel
            and self.p4_kinit_add_3s_kernel
            and self._k3s_jdist4_buf
            and self._pk_prod_buf
            and self._kinit_tot_buf
            and max_span_r.bit_length() <= 230
        )
        if can_k3s:
            k_threads, k_per = self._k3s_geom_for_intensity(intensity, span_bits_r)
            alloc_k, alloc_t = self._ensure_kang_buffers(k_threads * k_per, k_threads)
            max_kt = max(1024, ((alloc_k // k_per) // 256) * 256)
            k_threads = min(k_threads, max_kt, (alloc_t // 256) * 256)
        else:
            kmap = {"LOW": 1024, "MEDIUM": 2048, "HIGH": 4096, "ULTRA": 6144, "MAX": 8192}
            k_threads = kmap.get(intensity, 4096)
            k_per = 64 if (self.p4_kang_v3_kernel and self._pk_prod_buf and self._max_kangs >= 524288 and span_bits_r >= 56) else KANG_PER_THREAD
            if span_bits_r <= 46 and k_threads > 1024:
                k_threads = 1024
            elif span_bits_r <= 50 and k_threads > 2048:
                k_threads = 2048
            elif span_bits_r <= 55 and k_threads > 4096:
                k_threads = 4096
            elif span_bits_r <= 59 and k_threads > 8192:
                k_threads = 8192
        with self._lock:
            self._session_id += 1
            my_sess = self._session_id
            self.running = True
            self.mode = "RHO"
            self.win_event = None
            self.pending_delta = 0
            self.pending_traps = []
            self.total_scanned = 0
            self.speed = 0
            self.eff_speed = 0
            self.active_target_id = "+".join(str(t["id"]) for t in targets[:5]) + (f"+({len(targets) - 5})" if len(targets) > 5 else "")
            self.active_target_count = len(targets)
            self.alloc_summary = ""
            self._amgm_phase = ""
            self._amgm_switches = 0
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run_rho_loop, args=(my_sess, targets, k_threads, k_per, cfg), daemon=True)
        self._thread.start()
        return {"ok": True, "mode": "RHO", "targets": len(targets), "walkers": k_threads * k_per, "kPerThread": k_per, "device": self.device_name, "sessionId": my_sess}

    def _run_rho_loop(self, my_sess, targets, k_threads, k_per, cfg):
        cl = self.cl
        total_walkers = k_threads * k_per
        rho_mode = str(cfg.get("rhoMode") or "CLASSIC").upper()
        use_sota_shared = (rho_mode in ("SOTA_SHARED", "GLV6_SOTA", "SOTA_PLUS"))
        if use_sota_shared:
            targets = targets[:32]
        min_span = min(t["max"] - t["min"] + 1 for t in targets)
        span_bits = max(2, min_span.bit_length())
        rho_budget_factor = max(0.5, min(5.0, float(cfg.get("autoBudgetFactor") or 2.0)))
        rho_budget_steps = max(total_walkers, (math.isqrt(max(1, min_span)) * int(round(rho_budget_factor * 1000))) // 1000)
        rho_sess_steps = 0
        rho_budget_next = rho_budget_steps
        can_rho_sota160 = bool(
            use_sota_shared
            and span_bits <= 175
            and self.p4_kang3s_fwd_sota160_kernel
            and self.p4_kang3s_bwd_sota160_kernel
            and self.p4_s2_kernel
            and self.p4_kinit_add_3s_kernel
            and self._k3s_jdist4_buf
            and self._k3s_d4_buf
            and self._pk_prod_buf
            and self._kinit_tot_buf
            and k_per in (16, 32, 64)
            and k_threads >= 1024
            and k_threads % 256 == 0
        )
        n_jumps_r = 256 if can_rho_sota160 else 64
        use_utame_r = bool(cfg.get("useUtame") and can_rho_sota160)
        utame_r_role = str(cfg.get("role") or "DUAL").upper() if use_utame_r else "DUAL"
        utame_r_pool_bits = 0
        utame_r_canon_half = 0
        utame_r_dp_canon = None
        if use_utame_r:
            utame_r_pool_bits, _, utame_r_canon_half, _, mean_j, utame_r_dp_canon = self._utame_canonical_params(
                int(cfg.get("poolBits") or span_bits), cfg.get("dpBits")
            )
            jumps = self._build_sidon_b2_jumps(mean_j, n_jumps_r)
        else:
            if can_rho_sota160:
                # POLARIS-SOTA-160 (v230): J256 Golden-Sidon + diffusion-matched ±J equivalence class (K ~ 1.47, 160-bit signed Δd!)
                exp_jr = 0.75 * math.log2(float(max(4, min_span))) - 0.5 * math.log2(float(max(1, total_walkers)))
                mean_j = max(16, int((2.0 ** min(116.0, exp_jr)) * 2.8))
                mean_j = min(mean_j, max(64, min_span >> 3), (1 << 118))
                phi = 0.6180339887498949
                raw_w = [max(1, int(round((0.15 + 1.70 * (((i + 1) * phi) % 1.0)) * 100000.0))) for i in range(n_jumps_r)]
            elif use_sota_shared:
                # True O(sqrt(W)) Drifting 3-Herd Shared-Center Rho (span > 175 fallback)
                mean_j = max(16, int((min_span ** 0.5) * 0.50)) if span_bits < 100 else max(16, int((1 << (span_bits // 2)) * 0.50))
                mean_j = min(mean_j, max(64, min_span >> 3))
                raw_w = [max(1, int(round((0.12 + 1.76 * ((i + 0.5) / 64.0) + 0.017 * (((i * 29 + 11) & 15) / 15.0 - 0.5)) * 10000.0))) for i in range(64)]
            else:
                mean_j = max(16, int((min_span ** 0.5) * 0.50)) if span_bits < 100 else (1 << ((span_bits // 2) - 1))
                raw_w = [max(1, int(round((2.0 ** (i * 15.0 / 63.0)) * 16.0))) for i in range(64)]
            sum_w = sum(raw_w)
            _rsf_st = (0x51D04256A11E9E37 ^ (mean_j & MASK64) ^ ((mean_j >> 64) & MASK64) ^ 0x52484F5346323435) & MASK64
            def _rsf_u64():
                nonlocal _rsf_st
                _rsf_st = (_rsf_st + 0x9E3779B97F4A7C15) & MASK64
                z = _rsf_st
                z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
                z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
                return z ^ (z >> 31)
            jumps = []
            seen_j = set()
            for i in range(n_jumps_r):
                base_j = max(1, (raw_w[i] * mean_j * n_jumps_r) // sum_w)
                if can_rho_sota160 and base_j >= 32:
                    # v245 Sidon 128-bit micro-jitter (±3.1%): eliminates 406,078 SOTA_UNIFORM lattice cycles in RHO_SOTA_SHARED!
                    jit_half = max(1, base_j >> 5)
                    r128 = (_rsf_u64() << 64) | _rsf_u64()
                    jv = max(1, base_j - jit_half + (r128 % (2 * jit_half + 1)))
                    while jv in seen_j:
                        jv += 1
                else:
                    jv = base_j
                    if jv > 1 and (jv & 1) == 0:
                        jv |= 1
                    while jv in seen_j:
                        jv += 2
                seen_j.add(jv)
                jumps.append(jv)

        kjx = (c_uint32 * (n_jumps_r * 8))()
        kjy = (c_uint32 * (n_jumps_r * 8))()
        kjd = (c_uint32 * (n_jumps_r * 8))()
        kjd4 = (c_uint32 * (n_jumps_r * 4))()
        for i in range(n_jumps_r):
            jp = scalar_mul(jumps[i])
            x8, y8, d8 = int_to_u32x8(jp[0]), int_to_u32x8(jp[1]), int_to_u32x8(jumps[i])
            for w in range(8):
                kjx[i * 8 + w] = x8[w]
                kjy[i * 8 + w] = y8[w]
                kjd[i * 8 + w] = d8[w]
            for w in range(4):
                kjd4[i * 4 + w] = d8[w]
        cl.clEnqueueWriteBuffer(self.queue, self.kJX_buf, 1, 0, n_jumps_r * 32, kjx, 0, None, None)
        cl.clEnqueueWriteBuffer(self.queue, self.kJY_buf, 1, 0, n_jumps_r * 32, kjy, 0, None, None)
        cl.clEnqueueWriteBuffer(self.queue, self.kJD_buf, 1, 0, n_jumps_r * 32, kjd, 0, None, None)
        use_k3s = bool(
            self.p4_kang3s_fwd_kernel
            and self.p4_kang3s_bwd_kernel
            and self.p4_s2_kernel
            and self.p4_kinit_add_3s_kernel
            and self._k3s_jdist4_buf
            and self._pk_prod_buf
            and self._kinit_tot_buf
            and k_per in (16, 32, 64)
            and k_threads >= 1024
            and k_threads % 256 == 0
            and max(jumps) < (1 << 120)
        )
        if use_k3s:
            cl.clEnqueueWriteBuffer(self.queue, self._k3s_jdist4_buf, 1, 0, n_jumps_r * 16, kjd4, 0, None, None)

        n_t = len(targets)
        # Thesis 5: Variational Euler-Lagrange / Cauchy-Schwarz Optimal Walker Allocation!
        alloc_mode = str(cfg.get("allocMode") or "AUTO").upper().strip()
        spans_t = [max(1, t["max"] - t["min"] + 1) for t in targets]
        unequal_spans = (max(spans_t) > min(spans_t) * 2) if n_t > 1 else False
        if alloc_mode == "AUTO":
            alloc_mode = "VARIATIONAL_CS" if unequal_spans else "UNIFORM"
        if alloc_mode in ("VARIATIONAL_CS", "VARIATIONAL_EV") and n_t > 1:
            raw_scores = []
            for t, sp_i in zip(targets, spans_t):
                # Extract numeric BTC reward (or estimate id/10.0 for #140..#160)
                rew_s = str(t.get("reward") or "")
                m_r = re.search(r"([0-9]+(?:\.[0-9]+)?)", rew_s)
                rew_v = float(m_r.group(1)) if m_r else max(1.0, float(t.get("id") or 10) / 10.0)
                # Use log2(span) so 140-160 bit widths never overflow float
                sqrt_w = 2.0 ** (math.log2(float(sp_i)) * 0.5)
                ev_s = rew_v / max(1.0, sqrt_w)
                raw_scores.append(math.sqrt(ev_s) if alloc_mode == "VARIATIONAL_CS" else ev_s)
            sum_sc = sum(raw_scores) or 1.0
            min_w = min(64, total_walkers // n_t)
            rem_w = total_walkers - min_w * n_t
            counts_t = [min_w + int(rem_w * (sc / sum_sc)) for sc in raw_scores]
            counts_t[0] += total_walkers - sum(counts_t)
            parts = [f"#{t['id']}:{100.0 * c / total_walkers:.1f}%" for t, c in zip(targets, counts_t)]
            with self._lock:
                self.alloc_summary = f"{alloc_mode} ({', '.join(parts[:5])})"
        else:
            per_t = total_walkers // n_t
            counts_t = [per_t] * n_t
            counts_t[-1] = total_walkers - per_t * (n_t - 1)
            with self._lock:
                self.alloc_summary = f"UNIFORM ({n_t}x {100.0 / n_t:.1f}%)"

        # v231/v251 Compute dp_bits & pre-load persistent Rho / Universal Tame DPs BEFORE herd init so AM-GM Bang-Singular balances multi-target pools!
        if use_utame_r and utame_r_dp_canon is not None:
            dp_bits = utame_r_dp_canon
        else:
            min_dp_cpu_r = max(6, total_walkers.bit_length() - 9)
            opt_dp_r = int(math.floor(0.5 * span_bits - math.log2(max(1, total_walkers)) - 3.5))
            dp_bits = max(min_dp_cpu_r, min(24, opt_dp_r))
            if cfg.get("dpBits"):
                dp_bits = max(4, min(40, int(cfg["dpBits"])))
        traps = {}
        sota_tame_traps = {}
        sota_wild_traps = {}
        rho_cache_path = None
        rho_utame_path = None
        rho_pending = bytearray()
        rho_utame_pending = bytearray()
        rho_last_flush = time.perf_counter()
        use_rho_sota160_est = bool(use_k3s and can_rho_sota160)
        if use_utame_r:
            try:
                custom_ut_r = cfg.get("utamePath")
                if custom_ut_r:
                    rho_utame_path = str(custom_ut_r)
                    os.makedirs(os.path.dirname(os.path.abspath(rho_utame_path)), exist_ok=True)
                elif bool(cfg.get("persistDp", True)) and not any(self._is_solved_target(t.get("id"), t) for t in targets):
                    dp_dir = self._dp_cache_dir()
                    os.makedirs(dp_dir, exist_ok=True)
                    rho_utame_path = os.path.join(dp_dir, f"utame_b{utame_r_pool_bits}_sidon115_dp{dp_bits}.dpbin")
                    self._utame_seed_from_legacy(dp_dir, utame_r_pool_bits, dp_bits, rho_utame_path)
                if rho_utame_path and os.path.isfile(rho_utame_path):
                    with open(rho_utame_path, "rb") as fut:
                        raw_ut = fut.read()
                    mv_ut = memoryview(raw_ut)
                    _fb = int.from_bytes
                    n_ut_r = 0
                    for ri in range(len(mv_ut) // 65):
                        off = ri * 65
                        if mv_ut[off] != 0:
                            continue
                        xv = _fb(mv_ut[off + 1:off + 33], "big")
                        av = _fb(mv_ut[off + 33:off + 65], "big")
                        dpk = xv & ((1 << 128) - 1)
                        if dpk not in sota_tame_traps and len(sota_tame_traps) < 4000000:
                            sota_tame_traps[dpk] = (av, 0, 0, 0)
                            n_ut_r += 1
                    if n_ut_r:
                        print(f"[SiriuS Evrensel Tame-DP Rho] Loaded {n_ut_r:,} Universal Tame DPs from {os.path.basename(rho_utame_path)}", flush=True)
            except Exception as ex:
                print(f"[SiriuS Evrensel Tame-DP Rho] Load warning: {ex}", flush=True)
        if bool(cfg.get("persistDp", True)) and not any(self._is_solved_target(t.get("id"), t) for t in targets):
            try:
                sig_src = "|".join(f"{t['pt'][0]:x}:{t['pt'][1]:x}:{t['min']:x}:{t['max']:x}" for t in targets)
                sig = hashlib.sha1(sig_src.encode("ascii")).hexdigest()[:20]
                dp_dir = self._dp_cache_dir()
                os.makedirs(dp_dir, exist_ok=True)
                rho_pfx = "rho_utame_" if use_utame_r else ("rho_sota_sf_" if use_rho_sota160_est else ("rho_sota_" if use_sota_shared else "rho_"))
                rho_cache_path = os.path.join(dp_dir, f"{rho_pfx}{len(targets)}t_{sig}_dp{dp_bits}.dpbin")
                if os.path.exists(rho_cache_path):
                    with open(rho_cache_path, "rb") as fdp:
                        raw = fdp.read()
                    mv = memoryview(raw)
                    _fb = int.from_bytes
                    for ri in range(len(mv) // 52):
                        off = ri * 52
                        key = _fb(mv[off:off + 16], "big")
                        a_v = _fb(mv[off + 16:off + 48], "big")
                        b_v = mv[off + 48]
                        t_i = _fb(mv[off + 49:off + 51], "big")
                        br_v = mv[off + 51]
                        if t_i < len(targets) and br_v < 3 and len(traps) < 4000000:
                            traps[key] = (a_v, b_v, t_i, br_v)
                            if use_sota_shared:
                                if b_v == 0:
                                    if key not in sota_tame_traps:
                                        sota_tame_traps[key] = (a_v, 0, t_i, 0)
                                else:
                                    sota_wild_traps[key] = (a_v, 1, t_i, 0)
                    if traps:
                        print(f"[SiriuS Rho DP] Loaded {len(traps)} multi-target DPs from {os.path.basename(rho_cache_path)}")
            except Exception as ex:
                print(f"[SiriuS Rho DP] Load warning: {ex}")
                rho_cache_path = None

        w_cur = 0
        MASK256 = (1 << 256) - 1
        rho_gpu_init_ok = bool(self.p4_kinit_dx_kernel and self.p4_kinit_add_kernel and self._kinit_tbl_buf)
        k3s_init_t = k_threads if use_k3s else 0
        rho_d0_ranges = []
        herd_specs = []
        sota_mids = []
        sota_wild_meta = {}
        max_half_rho = 1
        amgm_r_phase = None
        amgm_r_switches = 0
        eff_utame_r_role = utame_r_role
        if (
            use_utame_r
            and utame_r_role == "DUAL"
            and can_rho_sota160
            and use_k3s
            and rho_gpu_init_ok
            and bool(cfg.get("amgmAutoBalance", True))
        ):
            n_rt = len(sota_tame_traps)
            n_rw = len(sota_wild_traps)
            if n_rt >= 32 and n_rt > int(n_rw * 1.25) and (n_rt - n_rw) >= 32:
                eff_utame_r_role = "WILD"
                amgm_r_phase = "TO_DUAL_FROM_WILD"
                print(f"[SiriuS AM-GM Rho] Tame surplus ({n_rt:,}T vs {n_rw:,}W) -> Phase 1: 0T/100W Multi-Target Wild Catch-Up until W >= T", flush=True)
            elif n_rw >= 32 and n_rw > int(n_rt * 1.25) and (n_rw - n_rt) >= 32:
                eff_utame_r_role = "TAME"
                amgm_r_phase = "TO_DUAL_FROM_TAME"
                print(f"[SiriuS AM-GM Rho] Wild surplus ({n_rw:,}W vs {n_rt:,}T) -> Phase 1: 100T/0W Shared Tame Catch-Up until T >= W", flush=True)

        def _init_sota_shared_herds(eff_role_arg):
            nonlocal rho_gpu_init_ok, rho_d0_ranges, herd_specs, sota_mids, sota_wild_meta, max_half_rho
            w_cur_l = 0
            rho_d0_ranges = []
            herd_specs = []
            sota_mids = []
            sota_wild_meta = {}
            max_half_rho = 1
            if use_utame_r and eff_role_arg == "WILD":
                tame_total = 0
                wild_total = total_walkers
            elif use_utame_r and eff_role_arg == "TAME":
                tame_total = total_walkers
                wild_total = 0
            else:
                tame_total = (total_walkers // 2) if can_rho_sota160 else (total_walkers // 3)
                wild_total = total_walkers - tame_total
            if wild_total > 0:
                w_counts = [max(2, int(round(wild_total * (c / max(1, total_walkers))))) for c in counts_t]
                w_diff = wild_total - sum(w_counts)
                w_counts[0] = max(2, w_counts[0] + w_diff)
            else:
                w_counts = [0] * n_t
            if tame_total > 0:
                t_counts = [max(1, int(round(tame_total * (c / max(1, total_walkers))))) for c in counts_t]
                t_diff = tame_total - sum(t_counts)
                t_counts[0] = max(1, t_counts[0] + t_diff)
            else:
                t_counts = [0] * n_t
            if use_utame_r and utame_r_canon_half > max_half_rho:
                max_half_rho = utame_r_canon_half
            for ti, t in enumerate(targets):
                mid_i = (t["min"] + t["max"]) >> 1
                sota_mids.append(mid_i)
                mid_pt = scalar_mul(mid_i % SECP_N or 1)
                qp = pt_add(t["pt"], (mid_pt[0], SECP_P - mid_pt[1]))
                if qp is None:
                    return {"keyHex": f"{mid_i:064x}", "target": {"id": t["id"], "addr": t["addr"], "reward": t["reward"]}, "algo": "UNIVERSAL_TAME_RHO" if use_utame_r else "RHO_SOTA_SHARED", "speed": 0}
                qp_neg = (qp[0], SECP_P - qp[1])
                sp = max(2, t["max"] - t["min"])
                half_i = utame_r_canon_half if (use_utame_r and utame_r_canon_half > 0) else max(1, sp >> 1)
                if half_i > max_half_rho:
                    max_half_rho = half_i
                tc = t_counts[ti]
                wc = w_counts[ti]
                if use_utame_r:
                    w1c = wc
                    w2c = 0
                else:
                    w1c = wc >> 1
                    w2c = wc - w1c
                if can_rho_sota160:
                    # SOTA-160 (±J eq-class): Tames across [0, +half_i], non-mirror Wilds in W/16 band around ±Q'!
                    t_step = max(1, half_i // max(1, tc)) if tc > 0 else 1
                    t_d = t_step + (int.from_bytes(os.urandom(8), "big") % max(1, t_step))
                    w_band_r = max(16, sp >> 4)
                    w_step = max(2, w_band_r // max(1, max(1, w1c)))
                    w_d = -(w_band_r >> 1) + w_step + (int.from_bytes(os.urandom(8), "big") % max(1, w_step))
                    w2_d = w_d + max(1, w_step // 3)
                    if w_step >= 2 and ((w_d + w2_d) % w_step) == 0:
                        w2_d += 1
                else:
                    t_step = max(1, sp // max(1, tc)) if tc > 0 else 1
                    t_d = (-half_i + t_step + (int.from_bytes(os.urandom(8), "big") % max(1, t_step)))
                    w_band_r = max(1, sp >> 4)
                    w_step = max(1, w_band_r // max(1, max(1, w1c)))
                    w_d = -(w_band_r >> 1) + w_step + (int.from_bytes(os.urandom(8), "big") % max(1, w_step))
                    w2_d = w_d + max(1, w_step // 3)
                    if w_step >= 2 and ((w_d + w2_d) % w_step) == 0:
                        w2_d += 1
                t_base_pt = scalar_mul(t_d % SECP_N or 1)
                t_step_pt = scalar_mul(t_step % SECP_N or 1)
                w_step_pt = scalar_mul(w_step % SECP_N or 1)
                w_off_pt = scalar_mul(w_d % SECP_N or 1)
                w2_off_pt = scalar_mul(w2_d % SECP_N or 1)
                w1_base_pt = pt_add(qp, w_off_pt)
                w2_base_pt = pt_add(qp_neg, w2_off_pt)
                w_meta = ((ti & 0x1F) << 1) | 1
                if rho_gpu_init_ok:
                    if tc > 0:
                        rho_d0_ranges.append((w_cur_l, w_cur_l + tc, t_d, t_step))
                        rho_gpu_init_ok = rho_gpu_init_ok and self._gpu_init_herd(t_base_pt, t_step_pt, t_d, t_step, tc, w_cur_l, total_walkers, 0, k3s_threads=k3s_init_t)
                    w_cur_l += tc
                    if w1c > 0 and rho_gpu_init_ok:
                        rho_d0_ranges.append((w_cur_l, w_cur_l + w1c, w_d, w_step))
                        rho_gpu_init_ok = rho_gpu_init_ok and self._gpu_init_herd(w1_base_pt, w_step_pt, w_d, w_step, w1c, w_cur_l, total_walkers, w_meta, k3s_threads=k3s_init_t)
                    w1_end_r = w_cur_l + w1c
                    w_cur_l += w1c
                    if w2c > 0 and rho_gpu_init_ok:
                        rho_d0_ranges.append((w_cur_l, w_cur_l + w2c, w2_d, w_step))
                        rho_gpu_init_ok = rho_gpu_init_ok and self._gpu_init_herd(w2_base_pt, w_step_pt, w2_d, w_step, w2c, w_cur_l, total_walkers, w_meta, k3s_threads=k3s_init_t)
                    w_cur_l += w2c
                    sota_wild_meta[ti] = (qp, qp_neg, w_meta, w1_end_r, max(4, half_i >> 4))
                herd_specs.append((ti, tc, w1c, w2c, t_base_pt, t_step_pt, t_d, t_step, w1_base_pt, w2_base_pt, w_step_pt, w_d, w2_d, w_step, w_meta))
            return None

        if use_sota_shared:
            win_imm = _init_sota_shared_herds(eff_utame_r_role)
            if win_imm is not None:
                with self._lock:
                    self.win_event = win_imm
                    self.running = False
                    self.speed = 0
                return
            if not rho_gpu_init_ok:
                use_k3s = False
                amgm_r_phase = None
                kx_arr = (c_uint32 * (total_walkers * 8))()
                ky_arr = (c_uint32 * (total_walkers * 8))()
                kd_arr = (c_uint32 * (total_walkers * 8))()
                kh_arr = (c_uint32 * total_walkers)()
                w_cur = 0
                for ti, tc, w1c, w2c, t_base_pt, t_step_pt, t_d, t_step, w1_base_pt, w2_base_pt, w_step_pt, w_d, w2_d, w_step, w_meta in herd_specs:
                    for pts, d_val, d_stp, hv in (
                        (batch_advance_points(t_base_pt, t_step_pt, tc), t_d, t_step, 0),
                        (batch_advance_points(w1_base_pt, w_step_pt, w1c), w_d, w_step, w_meta),
                        (batch_advance_points(w2_base_pt, w_step_pt, w2c), w2_d, w_step, w_meta),
                    ):
                        cur_d = d_val
                        for pt in pts:
                            x8, y8, d8 = int_to_u32x8(pt[0]), int_to_u32x8(pt[1]), int_to_u32x8(cur_d & MASK256)
                            for w in range(8):
                                kx_arr[w * total_walkers + w_cur] = x8[w]
                                ky_arr[w * total_walkers + w_cur] = y8[w]
                                kd_arr[w * total_walkers + w_cur] = d8[w]
                            kh_arr[w_cur] = hv
                            cur_d += d_stp
                            w_cur += 1
                cl.clEnqueueWriteBuffer(self.queue, self.kangX_buf, 1, 0, total_walkers * 32, kx_arr, 0, None, None)
                cl.clEnqueueWriteBuffer(self.queue, self.kangY_buf, 1, 0, total_walkers * 32, ky_arr, 0, None, None)
                cl.clEnqueueWriteBuffer(self.queue, self.kangD_buf, 1, 0, total_walkers * 32, kd_arr, 0, None, None)
                cl.clEnqueueWriteBuffer(self.queue, self.kangH_buf, 1, 0, total_walkers * 4, kh_arr, 0, None, None)
        else:
            for ti, t in enumerate(targets):
                cnt_t = counts_t[ti]
                tame_c = cnt_t >> 1
                wild_c = cnt_t - tame_c
                sp = max(1, t["max"] - t["min"])
                t_step = max(1, sp // max(1, tame_c))
                w_band = max(wild_c * 4, sp >> 4)
                w_half = w_band >> 1
                w_step = max(1, w_band // max(1, wild_c))
                t_d = (t["min"] + (int.from_bytes(os.urandom(8), "big") % max(1, t_step))) % SECP_N or 1
                w_d_signed = -w_half + (int.from_bytes(os.urandom(8), "big") % max(1, w_step))
                if w_d_signed == 0:
                    w_d_signed = 1
                t_base_pt = scalar_mul(t_d)
                t_step_pt = scalar_mul(t_step % SECP_N or 1)
                w_start_pt = pt_add(t["pt"], scalar_mul(w_d_signed % SECP_N))
                w_step_pt = scalar_mul(w_step % SECP_N or 1)
                herd_specs.append((ti, tame_c, wild_c, t_base_pt, t_step_pt, t_d, t_step, w_start_pt, w_step_pt, w_d_signed, w_step))
                if rho_gpu_init_ok:
                    if tame_c > 0:
                        rho_d0_ranges.append((w_cur, w_cur + tame_c, t_d, t_step))
                        rho_gpu_init_ok = rho_gpu_init_ok and self._gpu_init_herd(t_base_pt, t_step_pt, t_d, t_step, tame_c, w_cur, total_walkers, ti & 0xFFFF, k3s_threads=k3s_init_t)
                    w_cur += tame_c
                    if wild_c > 0 and rho_gpu_init_ok:
                        rho_d0_ranges.append((w_cur, w_cur + wild_c, w_d_signed, w_step))
                        rho_gpu_init_ok = rho_gpu_init_ok and self._gpu_init_herd(w_start_pt, w_step_pt, w_d_signed, w_step, wild_c, w_cur, total_walkers, (1 << 16) | (ti & 0xFFFF), k3s_threads=k3s_init_t)
                    w_cur += wild_c

            if not rho_gpu_init_ok:
                use_k3s = False
                kx_arr = (c_uint32 * (total_walkers * 8))()
                ky_arr = (c_uint32 * (total_walkers * 8))()
                kd_arr = (c_uint32 * (total_walkers * 8))()
                kh_arr = (c_uint32 * total_walkers)()
                w_cur = 0
                for ti, tame_c, wild_c, t_base_pt, t_step_pt, t_d, t_step, w_start_pt, w_step_pt, w_d_signed, w_step in herd_specs:
                    t_pts = batch_advance_points(t_base_pt, t_step_pt, tame_c)
                    w_pts = batch_advance_points(w_start_pt, w_step_pt, wild_c)
                    for k_i in range(tame_c):
                        pt = t_pts[k_i]
                        x8, y8, d8 = int_to_u32x8(pt[0]), int_to_u32x8(pt[1]), int_to_u32x8(t_d & MASK256)
                        for w in range(8):
                            kx_arr[w * total_walkers + w_cur] = x8[w]
                            ky_arr[w * total_walkers + w_cur] = y8[w]
                            kd_arr[w * total_walkers + w_cur] = d8[w]
                        kh_arr[w_cur] = ti & 0xFFFF
                        t_d += t_step
                        w_cur += 1
                    for k_i in range(wild_c):
                        pt = w_pts[k_i]
                        x8, y8, d8 = int_to_u32x8(pt[0]), int_to_u32x8(pt[1]), int_to_u32x8(w_d_signed & MASK256)
                        for w in range(8):
                            kx_arr[w * total_walkers + w_cur] = x8[w]
                            ky_arr[w * total_walkers + w_cur] = y8[w]
                            kd_arr[w * total_walkers + w_cur] = d8[w]
                        kh_arr[w_cur] = (1 << 16) | (ti & 0xFFFF)
                        w_d_signed += w_step
                        w_cur += 1
                cl.clEnqueueWriteBuffer(self.queue, self.kangX_buf, 1, 0, total_walkers * 32, kx_arr, 0, None, None)
                cl.clEnqueueWriteBuffer(self.queue, self.kangY_buf, 1, 0, total_walkers * 32, ky_arr, 0, None, None)
                cl.clEnqueueWriteBuffer(self.queue, self.kangD_buf, 1, 0, total_walkers * 32, kd_arr, 0, None, None)
                cl.clEnqueueWriteBuffer(self.queue, self.kangH_buf, 1, 0, total_walkers * 4, kh_arr, 0, None, None)

        # dp_bits already computed above (v251 pre-load)
        dp_mask = (1 << dp_bits) - 1
        exp_dp = total_walkers / (1 << dp_bits)
        max_stp_r = 16 if (use_k3s and total_walkers >= 3000000) else (24 if (use_k3s and total_walkers >= 1500000) else (32 if use_k3s else 64))
        steps_disp = max(1, min(max_stp_r, int((MAX_DP_OUT * 0.5) / max(1.0, exp_dp))))
        steps_disp_cap = steps_disp
        k3s_ch = self._k3s_chunk_for_threads(k_threads)
        g_inv_r = c_size_t(k_threads // k3s_ch)

        use_rho_sota160 = bool(use_k3s and can_rho_sota160)
        use_pp_rho160 = bool(use_rho_sota160 and self.p4_kang2s_pp_desc_sota160_kernel and self.p4_kang2s_pp_asc_sota160_kernel)
        pp_need_prime_r = True
        pp_step_parity_r = 0
        kpp_desc_r = None
        kpp_asc_r = None
        use_drift_3s_r = bool(use_k3s and not use_rho_sota160 and self.p4_kang3s_fwd_drift_kernel and self.p4_kang3s_bwd_drift_kernel)
        if use_rho_sota160:
            zero_d4_r = (c_uint32 * total_walkers)()
            cl.clEnqueueWriteBuffer(self.queue, self._k3s_d4_buf, 1, 0, total_walkers * 4, zero_d4_r, 0, None, None)
            kfwd = self.p4_kang3s_fwd_sota160_kernel
            ks2 = self.p4_s2_kernel
            kbwd = self.p4_kang3s_bwd_sota160_kernel
            cl.clSetKernelArg(kfwd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(kfwd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(kfwd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(kfwd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(kfwd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(kfwd, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(kfwd, 6, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(kfwd, 7, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(kfwd, 8, 4, byref(c_uint32(0)))
            cl.clSetKernelArg(ks2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(ks2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tmp_buf)))
            cl.clSetKernelArg(ks2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
            cl.clSetKernelArg(ks2, 3, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(ks2, 4, 4, byref(c_uint32(k3s_ch)))
            if use_pp_rho160:
                kpp_desc_r = self.p4_kang2s_pp_desc_sota160_kernel
                kpp_asc_r = self.p4_kang2s_pp_asc_sota160_kernel
                for _kpp_r in (kpp_desc_r, kpp_asc_r):
                    cl.clSetKernelArg(_kpp_r, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
                    cl.clSetKernelArg(_kpp_r, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
                    cl.clSetKernelArg(_kpp_r, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
                    cl.clSetKernelArg(_kpp_r, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._k3s_d4_buf)))
                    cl.clSetKernelArg(_kpp_r, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
                    cl.clSetKernelArg(_kpp_r, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
                    cl.clSetKernelArg(_kpp_r, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJY_buf)))
                    cl.clSetKernelArg(_kpp_r, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._k3s_jdist4_buf)))
                    cl.clSetKernelArg(_kpp_r, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
                    cl.clSetKernelArg(_kpp_r, 9, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
                    cl.clSetKernelArg(_kpp_r, 10, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
                    cl.clSetKernelArg(_kpp_r, 11, ctypes.sizeof(c_void_p), byref(c_void_p(self.dp_out_buf)))
                    cl.clSetKernelArg(_kpp_r, 12, 4, byref(c_uint32(k_threads)))
                    cl.clSetKernelArg(_kpp_r, 13, 4, byref(c_uint32(k_per)))
                    cl.clSetKernelArg(_kpp_r, 14, 4, byref(c_uint32(dp_mask & 0xFFFFFFFF)))
                    cl.clSetKernelArg(_kpp_r, 15, 4, byref(c_uint32((dp_mask >> 32) & 0xFFFFFFFF)))
                    cl.clSetKernelArg(_kpp_r, 16, 4, byref(c_uint32(0)))
            cl.clSetKernelArg(kbwd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(kbwd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
            cl.clSetKernelArg(kbwd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
            cl.clSetKernelArg(kbwd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._k3s_d4_buf)))
            cl.clSetKernelArg(kbwd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(kbwd, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(kbwd, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJY_buf)))
            cl.clSetKernelArg(kbwd, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._k3s_jdist4_buf)))
            cl.clSetKernelArg(kbwd, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(kbwd, 9, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
            cl.clSetKernelArg(kbwd, 10, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(kbwd, 11, ctypes.sizeof(c_void_p), byref(c_void_p(self.dp_out_buf)))
            cl.clSetKernelArg(kbwd, 12, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(kbwd, 13, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(kbwd, 14, 4, byref(c_uint32(dp_mask & 0xFFFFFFFF)))
            cl.clSetKernelArg(kbwd, 15, 4, byref(c_uint32((dp_mask >> 32) & 0xFFFFFFFF)))
            cl.clSetKernelArg(kbwd, 16, 4, byref(c_uint32(0)))
        elif use_drift_3s_r:
            kfwd = self.p4_kang3s_fwd_drift_kernel
            ks2 = self.p4_s2_kernel
            kbwd = self.p4_kang3s_bwd_drift_kernel
            cl.clSetKernelArg(kfwd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(kfwd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(kfwd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(kfwd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(kfwd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(kfwd, 5, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(kfwd, 6, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(kfwd, 7, 4, byref(c_uint32(0)))
            cl.clSetKernelArg(ks2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(ks2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tmp_buf)))
            cl.clSetKernelArg(ks2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
            cl.clSetKernelArg(ks2, 3, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(ks2, 4, 4, byref(c_uint32(k3s_ch)))
            cl.clSetKernelArg(kbwd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(kbwd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
            cl.clSetKernelArg(kbwd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
            cl.clSetKernelArg(kbwd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(kbwd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(kbwd, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJY_buf)))
            cl.clSetKernelArg(kbwd, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self._k3s_jdist4_buf)))
            cl.clSetKernelArg(kbwd, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(kbwd, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
            cl.clSetKernelArg(kbwd, 9, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(kbwd, 10, ctypes.sizeof(c_void_p), byref(c_void_p(self.dp_out_buf)))
            cl.clSetKernelArg(kbwd, 11, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(kbwd, 12, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(kbwd, 13, 4, byref(c_uint32(dp_mask & 0xFFFFFFFF)))
            cl.clSetKernelArg(kbwd, 14, 4, byref(c_uint32((dp_mask >> 32) & 0xFFFFFFFF)))
        elif use_k3s:
            kfwd = self.p4_kang3s_fwd_kernel
            ks2 = self.p4_s2_kernel
            kbwd = self.p4_kang3s_bwd_kernel
            cl.clSetKernelArg(kfwd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(kfwd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(kfwd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(kfwd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(kfwd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(kfwd, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(kfwd, 6, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(kfwd, 7, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(kfwd, 8, 4, byref(c_uint32(1 if use_sota_shared else 0)))
            cl.clSetKernelArg(kfwd, 9, 4, byref(c_uint32(0)))
            cl.clSetKernelArg(ks2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
            cl.clSetKernelArg(ks2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tmp_buf)))
            cl.clSetKernelArg(ks2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
            cl.clSetKernelArg(ks2, 3, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(ks2, 4, 4, byref(c_uint32(k3s_ch)))
            cl.clSetKernelArg(kbwd, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(kbwd, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
            cl.clSetKernelArg(kbwd, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
            cl.clSetKernelArg(kbwd, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(kbwd, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(kbwd, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJY_buf)))
            cl.clSetKernelArg(kbwd, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self._k3s_jdist4_buf)))
            cl.clSetKernelArg(kbwd, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(kbwd, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
            cl.clSetKernelArg(kbwd, 9, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(kbwd, 10, ctypes.sizeof(c_void_p), byref(c_void_p(self.dp_out_buf)))
            cl.clSetKernelArg(kbwd, 11, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(kbwd, 12, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(kbwd, 13, 4, byref(c_uint32(dp_mask & 0xFFFFFFFF)))
            cl.clSetKernelArg(kbwd, 14, 4, byref(c_uint32((dp_mask >> 32) & 0xFFFFFFFF)))
            cl.clSetKernelArg(kbwd, 15, 4, byref(c_uint32(1 if use_sota_shared else 0)))
            cl.clSetKernelArg(kbwd, 16, 4, byref(c_uint32(0)))
        elif self.p4_kang_v3_kernel and self._pk_prod_buf:
            k = self.p4_kang_v3_kernel
            cl.clSetKernelArg(k, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(k, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
            cl.clSetKernelArg(k, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
            cl.clSetKernelArg(k, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(k, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(k, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJY_buf)))
            cl.clSetKernelArg(k, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJD_buf)))
            cl.clSetKernelArg(k, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_prod_buf)))
            cl.clSetKernelArg(k, 8, ctypes.sizeof(c_void_p), byref(c_void_p(self._pk_jidx_buf)))
            cl.clSetKernelArg(k, 9, ctypes.sizeof(c_void_p), byref(c_void_p(self.dp_out_buf)))
            cl.clSetKernelArg(k, 10, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(k, 11, 4, byref(c_uint32(k_per)))
            cl.clSetKernelArg(k, 12, 4, byref(c_uint32(steps_disp)))
            cl.clSetKernelArg(k, 13, 4, byref(c_uint32(dp_mask & 0xFFFFFFFF)))
            cl.clSetKernelArg(k, 14, 4, byref(c_uint32((dp_mask >> 32) & 0xFFFFFFFF)))
            cl.clSetKernelArg(k, 15, 4, byref(c_uint32(0)))  # useSotaNeg = 0 (true O(sqrt(W)) +J drift!)
            cl.clSetKernelArg(k, 16, 4, byref(c_uint32(0)))  # useKronecker = 0
        else:
            k = self.kang_kernel
            cl.clSetKernelArg(k, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangX_buf)))
            cl.clSetKernelArg(k, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangY_buf)))
            cl.clSetKernelArg(k, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangD_buf)))
            cl.clSetKernelArg(k, 3, ctypes.sizeof(c_void_p), byref(c_void_p(self.kangH_buf)))
            cl.clSetKernelArg(k, 4, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJX_buf)))
            cl.clSetKernelArg(k, 5, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJY_buf)))
            cl.clSetKernelArg(k, 6, ctypes.sizeof(c_void_p), byref(c_void_p(self.kJD_buf)))
            cl.clSetKernelArg(k, 7, ctypes.sizeof(c_void_p), byref(c_void_p(self.dp_out_buf)))
            cl.clSetKernelArg(k, 8, 4, byref(c_uint32(k_threads)))
            cl.clSetKernelArg(k, 9, 4, byref(c_uint32(steps_disp)))
            cl.clSetKernelArg(k, 10, 4, byref(c_uint32(dp_mask & 0xFFFFFFFF)))
            cl.clSetKernelArg(k, 11, 4, byref(c_uint32((dp_mask >> 32) & 0xFFFFFFFF)))
            cl.clSetKernelArg(k, 12, 4, byref(c_uint32(0)))  # useSotaNeg = 0 (true O(sqrt(W)) +J drift!)
            cl.clSetKernelArg(k, 13, 4, byref(c_uint32(0)))  # useKronecker = 0
            cl.clSetKernelArg(k, 14, 4, byref(c_uint32(0)))

        g_size = c_size_t(k_threads)
        l_size = c_size_t(64)
        zero_cnt = (c_uint32 * 1)(0)
        dp_buf = (c_uint32 * (1 + MAX_DP_OUT * 17))()
        dp_read_cap = min(MAX_DP_OUT, max(256, int(exp_dp * steps_disp * 4) + 64))
        checked_cands_rho = set()
        lambdas = (1, SECP_LAMBDA, SECP_LAMBDA2)

        def flush_rho():
            nonlocal rho_last_flush
            did_f = False
            if rho_utame_path and rho_utame_pending:
                try:
                    with open(rho_utame_path, "ab") as fdp:
                        fdp.write(rho_utame_pending)
                    rho_utame_pending.clear()
                    did_f = True
                except Exception:
                    pass
            if rho_cache_path and rho_pending:
                try:
                    with open(rho_cache_path, "ab") as fdp:
                        fdp.write(rho_pending)
                    rho_pending.clear()
                    did_f = True
                except Exception:
                    pass
            if did_f:
                rho_last_flush = time.perf_counter()

        def try_solve_rho(t1, t2):
            if t1[1] == 0 and t2[1] == 0:
                return None, None
            if t1[1] != 0 and t2[1] != 0 and t1[2] != t2[2]:
                return None, None
            ti = t1[2] if t1[1] != 0 else t2[2]
            tgt = targets[ti]
            if use_sota_shared:
                mid_i = sota_mids[ti]
                d1 = t1[0] - (1 << 256) if (t1[0] >> 255) == 1 else t1[0]
                d2 = t2[0] - (1 << 256) if (t2[0] >> 255) == 1 else t2[0]
                if t1[1] != t2[1]:
                    # Tame vs Wild collision: P = d_t*G == ±(±Q' + d_w*G)
                    dt_v, dw_v = (d1, d2) if t1[1] == 0 else (d2, d1)
                    cands = (mid_i + dt_v - dw_v, mid_i - dt_v + dw_v, mid_i + dt_v + dw_v, mid_i - dt_v - dw_v)
                else:
                    # Wild vs Wild collision on same target ti: ±Q' + d1*G == ±(±Q' + d2*G) -> 2*delta = ±(d1 ± d2)
                    if d1 == d2 or d1 == -d2:
                        return None, None
                    cands = []
                    for s_diff in (d1 - d2, d2 - d1, d1 + d2, -(d1 + d2)):
                        if s_diff != 0 and (s_diff & 1) == 0:
                            cands.append(mid_i + (s_diff >> 1))
                for cand in cands:
                    if tgt["min"] <= cand <= tgt["max"]:
                        ck_k = (ti, cand)
                        if ck_k in checked_cands_rho:
                            continue
                        if len(checked_cands_rho) < 65536:
                            checked_cands_rho.add(ck_k)
                        pt = scalar_mul(cand)
                        if pt and pt[0] == tgt["pt"][0] and pt[1] == tgt["pt"][1]:
                            return cand, tgt
                return None, None
            l1, l2 = lambdas[t1[3]], lambdas[t2[3]]
            for sgn in (1, -1):
                num = (sgn * l2 * t2[0] - l1 * t1[0]) % SECP_N
                den = (l1 * t1[1] - sgn * l2 * t2[1]) % SECP_N
                if den == 0:
                    continue
                cand = (num * pow(den, SECP_N - 2, SECP_N)) % SECP_N
                if tgt["min"] <= cand <= tgt["max"]:
                    pt = scalar_mul(cand)
                    if pt and pt[0] == tgt["pt"][0] and pt[1] == tgt["pt"][1]:
                        return cand, tgt
            return None, None

        with self._lock:
            self._rho_live = (traps, targets, try_solve_rho)
            self._ocl_trap_count = (len(sota_tame_traps) + len(sota_wild_traps)) if use_sota_shared else len(traps)
            if use_utame_r:
                self.utame_count = len(sota_tame_traps)
                self.uwild_count = len(sota_wild_traps)
                self.utame_dp_bits = dp_bits
                self.utame_pool_bits = utame_r_pool_bits
                self.utame_role = "DUAL_W100" if amgm_r_phase == "TO_DUAL_FROM_WILD" else ("DUAL_T100" if amgm_r_phase == "TO_DUAL_FROM_TAME" else utame_r_role)
                if rho_utame_path:
                    self.utame_file = os.path.basename(rho_utame_path)
            self._amgm_phase = amgm_r_phase or ""
            self._amgm_switches = 0
            self._ocl_clone_respawns = 0
            self._ocl_wall_reflections = 0

        # Pre-check loaded Universal Tame vs Wild collisions at t=0
        if use_sota_shared and sota_tame_traps and sota_wild_traps:
            for dpk_w, wt_rec in list(sota_wild_traps.items()):
                tm_rec = sota_tame_traps.get(dpk_w)
                if tm_rec is not None:
                    sol_k0, sol_tgt0 = try_solve_rho(tm_rec, wt_rec)
                    if sol_k0:
                        with self._lock:
                            self.win_event = {
                                "keyHex": f"{sol_k0:064x}",
                                "target": {"id": sol_tgt0["id"], "addr": sol_tgt0["addr"], "reward": sol_tgt0["reward"]},
                                "algo": "UNIVERSAL_TAME_RHO (Cache)" if use_utame_r else "RHO_SOTA_SHARED (Cache)",
                                "speed": 0,
                            }
                            self.running = False
                            self.speed = 0
                        return

        rho_d0_override = {}
        rho_clone_respawns = 0
        rho_wall_reflections = 0
        RHO_NBINS = 64
        rho_tame_bins = [0] * RHO_NBINS
        if use_rho_sota160 and sota_tame_traps:
            for _rt in sota_tame_traps.values():
                _ra = _rt[0] - (1 << 256) if (_rt[0] >> 255) == 1 else _rt[0]
                _rad = -_ra if _ra < 0 else _ra
                if _rad < max_half_rho:
                    rho_tame_bins[min(RHO_NBINS - 1, (_rad * RHO_NBINS) // max_half_rho)] += 1

        try:
          cl.clFinish(self.queue)
          while not self._stop_ev.is_set():
            with self._lock:
                if not self.running or my_sess != self._session_id:
                    return
            t0 = time.perf_counter()
            cl.clEnqueueWriteBuffer(self.queue, self.dp_out_buf, 0, 0, 4, zero_cnt, 0, None, None)
            if use_pp_rho160:
                if pp_need_prime_r:
                    cl.clEnqueueNDRangeKernel(self.queue, kfwd, 1, None, byref(g_size), byref(l_size), 0, None, None)
                    pp_step_parity_r = 0
                    pp_need_prime_r = False
                for _ in range(steps_disp):
                    cl.clEnqueueNDRangeKernel(self.queue, ks2, 1, None, byref(g_inv_r), byref(l_size), 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, kpp_desc_r if pp_step_parity_r == 0 else kpp_asc_r, 1, None, byref(g_size), byref(l_size), 0, None, None)
                    pp_step_parity_r ^= 1
            elif use_k3s:
                for _ in range(steps_disp):
                    cl.clEnqueueNDRangeKernel(self.queue, kfwd, 1, None, byref(g_size), byref(l_size), 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, ks2, 1, None, byref(g_inv_r), byref(l_size), 0, None, None)
                    cl.clEnqueueNDRangeKernel(self.queue, kbwd, 1, None, byref(g_size), byref(l_size), 0, None, None)
            else:
                cl.clEnqueueNDRangeKernel(self.queue, k, 1, None, byref(g_size), byref(l_size), 0, None, None)
            cl.clEnqueueReadBuffer(self.queue, self.dp_out_buf, 1, 0, (1 + dp_read_cap * 17) * 4, dp_buf, 0, None, None)
            cnt = min(MAX_DP_OUT, int(dp_buf[0]))
            if cnt > dp_read_cap:
                dp_read_cap = min(MAX_DP_OUT, cnt + 256)
                cl.clEnqueueReadBuffer(self.queue, self.dp_out_buf, 1, 0, (1 + cnt * 17) * 4, dp_buf, 0, None, None)
            dt = max(1e-4, time.perf_counter() - t0)
            steps_done = total_walkers * steps_disp
            spd = int(steps_done / dt)
            if dt > 0.65 and steps_disp > 1:
                steps_disp = max(1, steps_disp >> 1)
                time.sleep(0.015)
            elif dt < 0.22 and steps_disp < steps_disp_cap:
                steps_disp = min(steps_disp_cap, steps_disp + max(1, (steps_disp_cap - steps_disp) >> 1))
            rho_sample_k = None
            rho_pending_respawns = {}
            for idx in range(cnt):
                if (idx & 63) == 0 and self._stop_ev.is_set():
                    return
                ob = 1 + idx * 17
                packed = int(dp_buf[ob])
                if use_sota_shared:
                    b_val = packed & 1
                    ti = (packed >> 1) & 0x1F
                else:
                    b_val = (packed >> 16) & 1
                    ti = packed & 0xFFFF
                x_val = 0
                for w in range(7, -1, -1):
                    x_val = (x_val << 32) | int(dp_buf[ob + 1 + w])
                kid = -1
                full_d = 0
                if use_rho_sota160:
                    delta_d = (
                        int(dp_buf[ob + 9])
                        | (int(dp_buf[ob + 10]) << 32)
                        | (int(dp_buf[ob + 11]) << 64)
                        | (int(dp_buf[ob + 12]) << 96)
                        | (int(dp_buf[ob + 14]) << 128)
                    )
                    if (delta_d >> 159) == 1:
                        delta_d -= (1 << 160)
                    kid = int(dp_buf[ob + 13])
                    if kid in rho_d0_override:
                        d0_k = rho_d0_override[kid]
                    else:
                        d0_k = 0
                        for r_lo, r_hi, r_d0, r_step in rho_d0_ranges:
                            if r_lo <= kid < r_hi:
                                d0_k = r_d0 + (kid - r_lo) * r_step
                                break
                    full_d = d0_k + delta_d
                    a_val = (full_d & MASK256) if use_sota_shared else (full_d % SECP_N)
                elif use_k3s:
                    delta_d = (
                        int(dp_buf[ob + 9])
                        | (int(dp_buf[ob + 10]) << 32)
                        | (int(dp_buf[ob + 11]) << 64)
                        | (int(dp_buf[ob + 12]) << 96)
                    )
                    if (not use_drift_3s_r) and (delta_d >> 127) == 1:
                        delta_d -= (1 << 128)
                    kid = int(dp_buf[ob + 13])
                    d0_k = 0
                    for r_lo, r_hi, r_d0, r_step in rho_d0_ranges:
                        if r_lo <= kid < r_hi:
                            d0_k = r_d0 + (kid - r_lo) * r_step
                            break
                    full_d = d0_k + delta_d
                    a_val = (full_d & MASK256) if use_sota_shared else (full_d % SECP_N)
                else:
                    a_val = 0
                    for w in range(7, -1, -1):
                        a_val = (a_val << 32) | int(dp_buf[ob + 9 + w])
                if rho_sample_k is None and targets and (b_val == 0 or use_sota_shared):
                    t_s = targets[ti % len(targets)]
                    if use_sota_shared:
                        d_s = a_val - (1 << 256) if (a_val >> 255) == 1 else a_val
                        sk_r = (((t_s["min"] + t_s["max"]) >> 1) + d_s) if b_val == 0 else (((t_s["min"] + t_s["max"]) >> 1) - d_s)
                        if t_s["min"] <= sk_r <= t_s["max"]:
                            rho_sample_k = sk_r
                    elif a_val > 0:
                        rho_sample_k = a_val
                if use_sota_shared:
                    dp_key = x_val & ((1 << 128) - 1)
                    br = 0
                else:
                    if not use_k3s:
                        if (a_val >> 255) == 1:
                            a_val -= (1 << 256)
                        a_val %= SECP_N
                    cx, br = canon_glv_py(x_val)
                    dp_key = cx & ((1 << 128) - 1)
                cur_t = (a_val, b_val, ti, br)
                if use_sota_shared:
                    prevs = []
                    if b_val == 0:
                        pw = sota_wild_traps.get(dp_key)
                        if pw is not None:
                            prevs.append(pw)
                    else:
                        pt_m = sota_tame_traps.get(dp_key)
                        if pt_m is not None:
                            prevs.append(pt_m)
                        pw_m = sota_wild_traps.get(dp_key)
                        if pw_m is not None and pw_m[2] == ti:
                            prevs.append(pw_m)
                    for prev in prevs:
                        sol_k, sol_tgt = try_solve_rho(prev, cur_t)
                        if sol_k:
                            flush_rho()
                            with self._lock:
                                self.win_event = {
                                    "keyHex": f"{sol_k:064x}",
                                    "target": {"id": sol_tgt["id"], "addr": sol_tgt["addr"], "reward": sol_tgt["reward"]},
                                    "algo": "UNIVERSAL_TAME_RHO" if use_utame_r else "RHO_SOTA_SHARED",
                                    "speed": spd,
                                }
                                self.running = False
                                self.speed = 0
                            return
                    dst_map = sota_tame_traps if b_val == 0 else sota_wild_traps
                    ad_r = (-full_d if full_d < 0 else full_d) if (use_rho_sota160 and b_val == 0) else 0
                    utame_r_oob = bool(use_utame_r and use_rho_sota160 and b_val == 0 and ad_r >= max_half_rho)
                    if dp_key not in dst_map:
                        if utame_r_oob:
                            # v250 Out-of-bounds Universal Tame filter: don't pollute utame_b*.dpbin with leaked |d| >= H_B DPs; immediately reflect!
                            if 0 <= kid < total_walkers and len(rho_pending_respawns) < 64:
                                rho_pending_respawns[kid] = ("TAME_NEUMANN", ad_r, 0)
                        else:
                            if (len(sota_tame_traps) + len(sota_wild_traps)) < 4000000:
                                dst_map[dp_key] = cur_t
                                if b_val == 0 and rho_utame_path:
                                    rho_utame_pending.append(0)
                                    rho_utame_pending.extend(x_val.to_bytes(32, "big"))
                                    rho_utame_pending.extend((a_val & MASK256).to_bytes(32, "big"))
                                elif rho_cache_path:
                                    rho_pending.extend(dp_key.to_bytes(16, "big"))
                                    rho_pending.extend(a_val.to_bytes(32, "big"))
                                    rho_pending.append(b_val & 0xFF)
                                    rho_pending.extend((ti & 0xFFFF).to_bytes(2, "big"))
                                    rho_pending.append(br & 0xFF)
                            if use_rho_sota160 and b_val == 0:
                                if ad_r < max_half_rho:
                                    rho_tame_bins[min(RHO_NBINS - 1, (ad_r * RHO_NBINS) // max_half_rho)] += 1
                                elif 0 <= kid < total_walkers and len(rho_pending_respawns) < 64:
                                    rho_pending_respawns[kid] = ("TAME_NEUMANN", ad_r, 0)
                    elif use_rho_sota160 and 0 <= kid < total_walkers and len(rho_pending_respawns) < 64:
                        if b_val == 0:
                            rho_pending_respawns[kid] = ("TAME_ADAPT", 0, 0)
                        elif dst_map[dp_key][2] == ti:
                            rho_pending_respawns[kid] = ("WILD_CLONE", 0, ti)
                    continue
                prev = traps.get(dp_key)
                if prev is not None:
                    sol_k, sol_tgt = try_solve_rho(prev, cur_t)
                    if sol_k:
                        flush_rho()
                        with self._lock:
                            self.win_event = {
                                "keyHex": f"{sol_k:064x}",
                                "target": {"id": sol_tgt["id"], "addr": sol_tgt["addr"], "reward": sol_tgt["reward"]},
                                "algo": "RHO_SOTA_SHARED" if use_sota_shared else "MULTI_TARGET_RHO",
                                "speed": spd,
                            }
                            self.running = False
                            self.speed = 0
                        return
                else:
                    if len(traps) < 4000000:
                        traps[dp_key] = cur_t
                        if rho_cache_path:
                            rho_pending.extend(dp_key.to_bytes(16, "big"))
                            rho_pending.extend(a_val.to_bytes(32, "big"))
                            rho_pending.append(b_val & 0xFF)
                            rho_pending.extend((ti & 0xFFFF).to_bytes(2, "big"))
                            rho_pending.append(br & 0xFF)

            # v251 AM-GM Bang-Singular Transition for Multi-Target UTAME_RHO (Phase 1 Catch-Up -> Phase 2 50T/50W Singular Arc!)
            if use_rho_sota160 and amgm_r_phase and (
                (amgm_r_phase == "TO_DUAL_FROM_WILD" and len(sota_wild_traps) >= len(sota_tame_traps))
                or (amgm_r_phase == "TO_DUAL_FROM_TAME" and len(sota_tame_traps) >= len(sota_wild_traps))
            ):
                win_sw_r = _init_sota_shared_herds("DUAL")
                cl.clSetKernelArg(ks2, 0, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tot_buf)))
                cl.clSetKernelArg(ks2, 1, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_tmp_buf)))
                cl.clSetKernelArg(ks2, 2, ctypes.sizeof(c_void_p), byref(c_void_p(self._kinit_inv_buf)))
                cl.clSetKernelArg(ks2, 3, 4, byref(c_uint32(k_threads)))
                cl.clSetKernelArg(ks2, 4, 4, byref(c_uint32(k3s_ch)))
                if win_sw_r is not None:
                    flush_rho()
                    with self._lock:
                        self.win_event = win_sw_r
                        self.running = False
                        self.speed = 0
                    return
                zero_d4_all = (c_uint32 * total_walkers)()
                cl.clEnqueueWriteBuffer(self.queue, self._k3s_d4_buf, 1, 0, total_walkers * 4, zero_d4_all, 0, None, None)
                rho_d0_override.clear()
                rho_pending_respawns.clear()
                if use_pp_rho160:
                    pp_need_prime_r = True
                amgm_r_phase = None
                amgm_r_switches += 1
                print(f"[SiriuS AM-GM Rho] Balanced ({len(sota_tame_traps):,}T / {len(sota_wild_traps):,}W) -> Seamless 50T/50W Singular Arc", flush=True)
                with self._lock:
                    self._amgm_phase = ""
                    self._amgm_switches = amgm_r_switches
                    if use_utame_r:
                        self.utame_role = utame_r_role

            # v232 Multi-Target RHO_SOTA_SHARED Neumann Wall + 64-Bin Adaptive Clone Respawn
            if use_rho_sota160 and rho_pending_respawns:
                keep_r_bufs = []
                did_r = 0
                for r_kid, (r_kind, r_arg, r_ti) in rho_pending_respawns.items():
                    if r_kind == "TAME_NEUMANN":
                        excess = r_arg - max_half_rho
                        refl = max_half_rho - (excess % max(1, max_half_rho))
                        j_jit = max(2, min(max(2, max_half_rho >> 4), max(2, mean_j >> 2)))
                        jit = (int.from_bytes(os.urandom(8), "big") % (2 * j_jit + 1)) - j_jit
                        new_d0 = max(1, min(max(1, max_half_rho - 1), refl + jit))
                        new_pt = scalar_mul(new_d0 % SECP_N or 1)
                        if self._respawn_k3s_kang(r_kid, k_threads, new_pt, 0, use_160=True, keep_bufs=keep_r_bufs):
                            rho_d0_override[r_kid] = new_d0
                            rho_wall_reflections += 1
                            did_r += 1
                    elif r_kind == "TAME_ADAPT":
                        mn_b = min(rho_tame_bins)
                        cb = [bi for bi, bv in enumerate(rho_tame_bins) if bv == mn_b]
                        bp = cb[int.from_bytes(os.urandom(2), "big") % len(cb)]
                        b_lo = (bp * max_half_rho) // RHO_NBINS
                        b_hi = ((bp + 1) * max_half_rho) // RHO_NBINS
                        new_d0 = max(1, b_lo + (int.from_bytes(os.urandom(24), "big") % max(1, b_hi - b_lo)))
                        new_pt = scalar_mul(new_d0 % SECP_N or 1)
                        if self._respawn_k3s_kang(r_kid, k_threads, new_pt, 0, use_160=True, keep_bufs=keep_r_bufs):
                            rho_d0_override[r_kid] = new_d0
                            rho_tame_bins[bp] += 1
                            rho_clone_respawns += 1
                            did_r += 1
                    elif r_ti in sota_wild_meta:
                        qp_i, qp_neg_i, w_meta_i, w1_end_i, w_rb_i = sota_wild_meta[r_ti]
                        base_r = (int.from_bytes(os.urandom(24), "big") % w_rb_i) - (w_rb_i >> 1)
                        is_w1_r = (r_kid < w1_end_i)
                        new_d0 = (base_r << 1) if is_w1_r else ((base_r << 1) | 1)
                        if new_d0 == 0:
                            new_d0 = 2 if is_w1_r else 1
                        new_pt = pt_add(qp_i if is_w1_r else qp_neg_i, scalar_mul(new_d0 % SECP_N or 1))
                        if new_pt and self._respawn_k3s_kang(r_kid, k_threads, new_pt, w_meta_i, use_160=True, keep_bufs=keep_r_bufs):
                            rho_d0_override[r_kid] = new_d0
                            rho_clone_respawns += 1
                            did_r += 1
                if did_r > 0:
                    cl.clFinish(self.queue)
                    keep_r_bufs.clear()
                    pp_need_prime_r = True

            if (rho_pending or rho_utame_pending) and ((len(rho_pending) + len(rho_utame_pending)) >= 256 * 52 or (time.perf_counter() - rho_last_flush) >= 5.0):
                flush_rho()

            rho_sess_steps += steps_done
            rho_hit_budget = False
            if rho_budget_steps > 0 and rho_sess_steps >= rho_budget_next:
                rho_hit_budget = True
                while rho_budget_next <= rho_sess_steps:
                    rho_budget_next += rho_budget_steps
            rho_prog = 1.0 if rho_hit_budget else min(0.999, max(0.0, (rho_sess_steps - (rho_budget_next - rho_budget_steps)) / float(max(1, rho_budget_steps))))
            with self._lock:
                self.speed = spd
                self.eff_speed = spd
                self.total_scanned += steps_done
                self.pending_delta += steps_done
                if rho_sample_k is not None:
                    self.last_key_hex = f"{rho_sample_k:x}"
                self._ocl_trap_count = (len(sota_tame_traps) + len(sota_wild_traps)) if use_sota_shared else len(traps)
                if use_utame_r:
                    self.utame_count = len(sota_tame_traps)
                    self.uwild_count = len(sota_wild_traps)
                self._ocl_clone_respawns = rho_clone_respawns
                self._ocl_wall_reflections = rho_wall_reflections
                self.range_progress = rho_prog
                if rho_hit_budget:
                    self.range_wraps += 1
                    self.range_done_reason = "RHO_BUDGET"
        except Exception as ex:
            print(f"[SiriuS Rho Error] {ex}", flush=True)
            with self._lock:
                if my_sess == self._session_id:
                    self.error = f"Rho çalışma hatası: {ex}"
                    self.running = False
                    self.speed = 0
                    self.eff_speed = 0
        finally:
            flush_rho()

    def poll(self):
        with self._lock:
            delta = self.pending_delta
            self.pending_delta = 0
            win = self.win_event
            if win is not None:
                self.win_event = None
            return {
                "ready": self.ready,
                "compiling": self.compiling,
                "running": self.running,
                "mode": self.mode,
                "device": self.device_name,
                "computeUnits": self.compute_units,
                "vramMb": self.vram_mb,
                "speed": self.speed,
                "effSpeed": self.eff_speed or self.speed,
                "primarySpeed": self.primary_speed or self.speed,
                "hybridMode": self.hybrid_mode,
                "hybridPoolCount": self.hybrid_pool_count,
                "deltaKeys": delta,
                "totalScanned": self.total_scanned,
                "lastKeyHex": self.last_key_hex,
                "lvStage": self.lv_stage,
                "activeTargetId": self.active_target_id,
                "activeTargetCount": self.active_target_count,
                "bsgsTableSize": self.bsgs_table_size,
                "bsgsStride": self.bsgs_stride,
                "bsgsVramMb": self.bsgs_vram_mb,
                "gpuBlocks": self._gpu_blocks_issued,
                "cpuSlices": self._cpu_slices_issued,
                "trapCount": self._ocl_trap_count,
                "utameCount": self.utame_count,
                "uwildCount": self.uwild_count,
                "utameDpBits": self.utame_dp_bits,
                "utamePoolBits": self.utame_pool_bits,
                "utameRole": self.utame_role,
                "utameFile": self.utame_file,
                "cloneRespawns": self._ocl_clone_respawns,
                "wallReflections": self._ocl_wall_reflections,
                "amgmPhase": self._amgm_phase,
                "amgmSwitches": self._amgm_switches,
                "allocSummary": self.alloc_summary,
                "sessionId": self._session_id,
                "rangeWraps": self.range_wraps,
                "rangeDone": self.range_done,
                "rangeDoneReason": self.range_done_reason,
                "rangeProgress": round(float(self.range_progress or 0.0), 4),
                "win": win,
                "error": self.error,
            }


ENGINE = None
BRIDGE_PORT = 8000
MAX_POST_BYTES = 64 * 1024 * 1024  # 64 MB POST body cap (supports external .dpbin pool merges & 500k+ hash160 pool)
ALLOWED_STATIC_EXTS = (".html", ".js", ".json", ".png", ".ico", ".css", ".wasm", ".svg", ".webp", ".jpg", ".jpeg", ".woff2")

class SiriusBridgeHandler(http.server.SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 15

    def log_message(self, format, *args):
        # Suppress noisy static-file logs; keep startup/error logs clean
        pass

    def _is_local_request(self, require_same_origin=False):
        host = (self.headers.get("Host") or "").strip().lower()
        allowed_hosts = {f"localhost:{BRIDGE_PORT}", f"127.0.0.1:{BRIDGE_PORT}", "localhost", "127.0.0.1"}
        if host not in allowed_hosts:
            return False
        origin = (self.headers.get("Origin") or "").strip().lower()
        if origin:
            allowed_origins = {f"http://localhost:{BRIDGE_PORT}", f"http://127.0.0.1:{BRIDGE_PORT}"}
            if origin not in allowed_origins:
                return False
        if require_same_origin:
            sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
            if sfs and sfs not in ("same-origin", "same-site", "none"):
                return False
        return True

    def _is_allowed_static_path(self, raw_path):
        clean = urllib.parse.unquote(raw_path or "/")
        if clean == "/":
            return True
        parts = [p for p in clean.split("/") if p]
        if any(p.startswith(".") or p == "__pycache__" or p == ".." for p in parts):
            return False
        low = clean.lower()
        return low.endswith(ALLOWED_STATIC_EXTS)

    def _send_json(self, obj, code=200):
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
            pass

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/ocl/status" or parsed.path == "/api/ocl/poll":
            if not self._is_local_request(require_same_origin=True):
                self._send_json({"ok": False, "error": "Forbidden origin/host"}, 403)
                return
            self._send_json(ENGINE.poll())
            return
        if parsed.path == "/api/ocl/dp_files":
            if not self._is_local_request(require_same_origin=True):
                self._send_json({"ok": False, "error": "Forbidden origin/host"}, 403)
                return
            self._send_json(ENGINE.list_dp_files())
            return
        if parsed.path == "/api/ocl/utame_info":
            if not self._is_local_request(require_same_origin=True):
                self._send_json({"ok": False, "error": "Forbidden origin/host"}, 403)
                return
            self._send_json(ENGINE.list_utame_pools())
            return
        if parsed.path == "/api/ocl/dp_export":
            if not self._is_local_request(require_same_origin=False):
                self._send_json({"ok": False, "error": "Forbidden host"}, 403)
                return
            qs = urllib.parse.parse_qs(parsed.query)
            req_file = (qs.get("file") or [None])[0]
            fname, raw_dp, err_msg = ENGINE.export_dp_bytes(req_file)
            if err_msg or raw_dp is None:
                self._send_json({"ok": False, "error": err_msg or "Export failed"}, 404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
            self.send_header("Content-Length", str(len(raw_dp)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(raw_dp)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                pass
            return
        if not self._is_local_request(require_same_origin=False) or not self._is_allowed_static_path(parsed.path):
            self.send_error(403, "Forbidden")
            return
        super().do_GET()

    def do_POST(self):
        if not self._is_local_request(require_same_origin=True):
            self._send_json({"ok": False, "error": "Forbidden origin/host"}, 403)
            return
        parsed = urllib.parse.urlparse(self.path)
        try:
            length = int(self.headers.get("Content-Length", "0") or "0")
        except ValueError:
            self._send_json({"ok": False, "error": "Invalid Content-Length"}, 400)
            return
        if length < 0 or length > MAX_POST_BYTES:
            self._send_json({"ok": False, "error": "Payload Too Large"}, 413)
            return
        body = self.rfile.read(length) if length > 0 else b"{}"
        try:
            data = json.loads(body.decode("utf-8")) if body else {}
        except Exception:
            data = {}
        if parsed.path == "/api/ocl/start":
            self._send_json(ENGINE.start(data))
            return
        if parsed.path == "/api/ocl/bsgs_start":
            self._send_json(ENGINE.start_bsgs(data))
            return
        if parsed.path == "/api/ocl/lv_start":
            lv_cfg = dict(data)
            lv_cfg["lvMode"] = True
            lv_cfg.setdefault("baseStrategy", "FEISTEL_PRP")
            self._send_json(ENGINE.start_bsgs(lv_cfg))
            return
        if parsed.path == "/api/ocl/utame_start":
            self._send_json(ENGINE.start_universal_tame_pool(data))
            return
        if parsed.path == "/api/ocl/kang_start":
            self._send_json(ENGINE.start_kangaroo(data))
            return
        if parsed.path == "/api/ocl/rho_start":
            self._send_json(ENGINE.start_rho(data))
            return
        if parsed.path == "/api/ocl/weak2015_start":
            self._send_json(ENGINE.start_weak2015(data))
            return
        if parsed.path == "/api/ocl/braindict_start":
            self._send_json(ENGINE.start_braindict(data))
            return
        if parsed.path == "/api/ocl/chain_start":
            self._send_json(ENGINE.start_puzzle_chain(data))
            return
        if parsed.path == "/api/ocl/mask_start":
            self._send_json(ENGINE.start_mask_scan(data))
            return
        if parsed.path == "/api/ocl/tensor4d_start":
            self._send_json(ENGINE.start_tensor4d(data))
            return
        if parsed.path == "/api/ocl/fano7d_star_start":
            self._send_json(ENGINE.start_fano7d_star(data))
            return
        if parsed.path == "/api/ocl/fano7d_tensor_start":
            self._send_json(ENGINE.start_fano7d_tensor(data))
            return
        if parsed.path == "/api/ocl/lee19d_start":
            self._send_json(ENGINE.start_lee19d(data))
            return
        if parsed.path == "/api/ocl/twin26d_start":
            self._send_json(ENGINE.start_twin26d(data))
            return
        if parsed.path == "/api/ocl/claim_cpu_slice":
            self._send_json(ENGINE.claim_cpu_slice(data.get("size", 4194304)))
            return
        if parsed.path == "/api/ocl/inject_traps":
            self._send_json(ENGINE.inject_traps(data))
            return
        if parsed.path == "/api/ocl/dp_import":
            self._send_json(ENGINE.import_dp_payload(data))
            return
        if parsed.path == "/api/ocl/stop":
            ENGINE.stop()
            self._send_json({"ok": True})
            return
        if parsed.path == "/api/ocl/reset_checkpoints":
            ENGINE.reset_checkpoints()
            self._send_json({"ok": True})
            return
        self._send_json({"ok": False, "error": "Unknown endpoint"}, 404)


def run_self_test():
    eng = OpenCLNativeEngine()
    if not eng.ready:
        print("SELF-TEST FAILED: OpenCL not ready:", eng.error)
        sys.exit(1)
    # Puzzle #30: key = 0x3d94cd64, hash160 = d39c4704664e1deb76c9331e637564c257d68a08
    p30_key = 0x3d94cd64
    px, py = scalar_mul(p30_key)
    pub = bytes([3 if (py & 1) else 2]) + px.to_bytes(32, "big")
    sha = hashlib.sha256(pub).digest()
    h160 = hashlib.new("ripemd160", sha).hexdigest()
    # Place target 12M keys after start to measure real sustained RX 580 speed + exact match!
    s_min = p30_key - 12_345_678
    s_max = p30_key + 20_000_000
    t0 = time.perf_counter()
    res = eng.start({
        "intensity": "HIGH",
        "exactStart": True,
        "targets": [{"id": 30, "start": f"{s_min:x}", "end": f"{s_max:x}", "targetHash160": h160}]
    })
    assert res["ok"], res
    win = None
    best_spd = 0
    last_st = None
    for _ in range(200):
        time.sleep(0.05)
        st = eng.poll()
        last_st = st
        if st["speed"] > best_spd:
            best_spd = st["speed"]
        if st["win"]:
            win = st["win"]
            break
    elapsed = time.perf_counter() - t0
    eng.stop()
    print("Self-test final status:", last_st)
    assert win is not None, "Did not find Puzzle #30!"
    found = int(win["keyHex"], 16)
    assert found == p30_key, f"Wrong key: {found:x} != {p30_key:x}"
    print(f"[PASS] RX 580 Native OpenCL 64-bit solved Puzzle #30 (0x{found:x}) in {elapsed:.3f}s | Speed: {max(best_spd, win['speed'])/1e6:.2f} Mkey/s!")


if __name__ == "__main__":
    if "--self-test" in sys.argv:
        run_self_test()
        sys.exit(0)
    port = 8000
    for arg in sys.argv[1:]:
        if arg.isdigit():
            port = int(arg)
    BRIDGE_PORT = port
    ENGINE = OpenCLNativeEngine(async_init=True)
    socketserver.ThreadingTCPServer.allow_reuse_address = True
    socketserver.ThreadingTCPServer.daemon_threads = True
    with socketserver.ThreadingTCPServer(("127.0.0.1", port), SiriusBridgeHandler) as httpd:
        print(f"[SiriuS Bridge] http://localhost:{port}/ | OpenCL GPU arka planda hazırlanıyor...", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            ENGINE.stop()
