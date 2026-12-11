/* ============================================================================
 * SiriuS 2-Adik / Feistel (%0 Cakismali) Blok Dagiticisi & Bayezyen Takipci
 * ============================================================================
 * - Sifir dis bagimlilik, tarayici (window.SiriusFeistelBayesian) ve Node.js UMD.
 * - Dengeli Feistel agi + 2-Adik Van der Corput bijeksiyonu: tam %0 cakisma.
 * - Bayezyen taranmis-bolge haritasi + Anti-Herding + localStorage kaliciligi.
 * ========================================================================== */
(function (root, factory) {
    const api = factory(root);
    if (typeof module === 'object' && module.exports) {
        module.exports = api;
    }
    if (root) {
        root.SiriusFeistelBayesian = api;
        if (typeof document !== 'undefined') {
            root.openBayesianTrackerModal = api.openModal;
            root.openKangarooDpPlannerModal = api.openDpPlannerModal;
            root.closeBayesianTrackerModal = api.closeModal;
            root.refreshBayesianTrackerModal = api.refreshModal;
        }
    }
})(typeof globalThis !== 'undefined' ? globalThis : (typeof window !== 'undefined' ? window : this), function (root) {
    'use strict';

    const VALID_BITS = [8, 10, 12, 14];
    const VALID_MODES = ['HYBRID_2ADIC_FEISTEL', 'PRIME_WEYL', 'HILBERT_2ADIC', 'FEISTEL', 'VDC2'];
    const GOLDEN_PRIMES = { 8: 157, 10: 631, 12: 2531, 14: 10133 };
    const SOLVED_PUZZLE_POSITIONS = [[30,92.4414],[31,95.8002],[32,44.0511],[33,66.1814],[34,64.5306],[35,17.0723],[36,23.3646],[37,45.8852],[38,6.9359],[39,17.7705],[40,82.5631],[41,32.6273],[42,31.6664],[43,68.4796],[44,75.1319],[45,13.6667],[46,46.1122],[47,70.0566],[48,35.8607],[49,45.3482],[50,8.5604],[51,82.8555],[52,87.25],[53,50.184],[54,10.7387],[55,66.7854],[56,22.7317],[57,91.8545],[58,38.7617],[59,82.1704],[60,96.8983],[61,23.6674],[62,69.4986],[63,95.0096],[64,92.9844],[65,65.7115],[66,25.6217],[67,79.7837],[68,49.0089],[69,0.7205],[70,64.3984],[75,19.3169],[80,82.8929],[85,9.0344],[90,40.2349],[95,28.8725],[100,36.9812],[105,43.3914],[110,67.979],[115,51.4942],[120,38.3274],[125,77.032],[130,62.1997],[135,71.2132]];
    const DEFAULT_BITS = 10; // 1024 blok
    const DEFAULT_MODE = 'HYBRID_2ADIC_FEISTEL';
    const DEFAULT_SEED = 0x51A105; // Deterministik SiriuS varsayilan tohum
    const STORAGE_PREFIX = 'SIRIUS_BAYESIAN_MAP_V1_';

    // Bellek ici yedek depo (Node.js veya gizli sekme/localStorage kisitli ortamlar icin)
    const memoryStorage = new Map();

    function storageGet(key) {
        if (memoryStorage.has(key)) return memoryStorage.get(key);
        try {
            if (root && root.localStorage) {
                return root.localStorage.getItem(key);
            }
        } catch (_) {}
        return null;
    }

    function storageSet(key, val) {
        const strVal = String(val);
        try {
            if (root && root.localStorage) {
                root.localStorage.setItem(key, strVal);
                memoryStorage.delete(key);
                return;
            }
        } catch (_) {}
        memoryStorage.set(key, strVal);
    }

    function storageRemove(key) {
        memoryStorage.delete(key);
        try {
            if (root && root.localStorage) {
                root.localStorage.removeItem(key);
            }
        } catch (_) {}
    }

    function normalizeBits(bits) {
        const b = Number(bits);
        return VALID_BITS.includes(b) ? b : DEFAULT_BITS;
    }

    function normalizeMode(mode) {
        const m = String(mode || '').toUpperCase();
        return VALID_MODES.includes(m) ? m : DEFAULT_MODE;
    }

    function normalizeSeed(seed) {
        if (seed === null || seed === undefined || String(seed).trim() === '') return DEFAULT_SEED;
        const n = Number(seed);
        return Number.isFinite(n) ? (n >>> 0) : DEFAULT_SEED;
    }

    function sanitizeStatusArray(u8) {
        for (let i = 0; i < u8.length; i++) {
            if (u8[i] > 3) u8[i] = 0;
        }
        return u8;
    }

    function sanitizeActiveBlockId(val, totalBlocks) {
        if (val === null || val === undefined || val === '') return null;
        const n = Number(val);
        if (!Number.isFinite(n)) return null;
        return Math.max(0, Math.min(totalBlocks - 1, Math.trunc(n)));
    }

    function encodeUint8Base64(u8) {
        if (typeof Buffer !== 'undefined') {
            return Buffer.from(u8.buffer, u8.byteOffset, u8.byteLength).toString('base64');
        }
        let bin = '';
        const chunk = 0x8000;
        for (let i = 0; i < u8.length; i += chunk) {
            bin += String.fromCharCode.apply(null, u8.subarray(i, i + chunk));
        }
        return btoa(bin);
    }

    function decodeUint8Base64(b64, expectedLen) {
        if (typeof Buffer !== 'undefined') {
            const buf = Buffer.from(b64, 'base64');
            const out = new Uint8Array(expectedLen);
            out.set(buf.subarray(0, expectedLen));
            return out;
        }
        const bin = atob(b64);
        const out = new Uint8Array(expectedLen);
        const len = Math.min(bin.length, expectedLen);
        for (let i = 0; i < len; i++) {
            out[i] = bin.charCodeAt(i) & 0xFF;
        }
        return out;
    }

    // ========================================================================
    // 1. ZERO COLLISION DISTRIBUTOR (2-Adik + Dengeli Feistel Bijeksiyonu)
    // ========================================================================
    const ZeroCollisionDistributor = {
        VALID_BITS,
        VALID_MODES,

        roundFn(val, round, seed, halfMask) {
            let x = ((val | 0) ^ ((seed + Math.imul(round + 1, 0x9E3779B9)) | 0)) >>> 0;
            x = Math.imul(x ^ (x >>> 16), 0x85EBCA6B) >>> 0;
            x = Math.imul(x ^ (x >>> 13), 0xC2B2AE35) >>> 0;
            x = (x ^ (x >>> 16)) >>> 0;
            return x & halfMask;
        },

        feistelPermute(idx, bits = DEFAULT_BITS, seed = DEFAULT_SEED) {
            const b = normalizeBits(bits);
            const totalMask = (1 << b) - 1;
            const half = b >>> 1;
            const halfMask = (1 << half) - 1;
            const s = normalizeSeed(seed);

            let L = (idx & totalMask) >>> half;
            let R = idx & halfMask;

            for (let r = 0; r < 4; r++) {
                const nextL = R;
                const nextR = (L ^ this.roundFn(R, r, s, halfMask)) & halfMask;
                L = nextL;
                R = nextR;
            }
            return ((L << half) | R) & totalMask;
        },

        feistelInverse(val, bits = DEFAULT_BITS, seed = DEFAULT_SEED) {
            const b = normalizeBits(bits);
            const totalMask = (1 << b) - 1;
            const half = b >>> 1;
            const halfMask = (1 << half) - 1;
            const s = normalizeSeed(seed);

            let L = (val & totalMask) >>> half;
            let R = val & halfMask;

            for (let r = 3; r >= 0; r--) {
                const prevR = L;
                const prevL = (R ^ this.roundFn(prevR, r, s, halfMask)) & halfMask;
                L = prevL;
                R = prevR;
            }
            return ((L << half) | R) & totalMask;
        },

        reverseBits(idx, bits = DEFAULT_BITS) {
            const b = normalizeBits(bits);
            let x = idx >>> 0;
            let rev = 0;
            for (let i = 0; i < b; i++) {
                rev = (rev << 1) | (x & 1);
                x >>>= 1;
            }
            return rev >>> 0;
        },

        hilbertXY2D(n, x, y) {
            let d = 0;
            let px = x;
            let py = y;
            for (let s = n >>> 1; s > 0; s >>>= 1) {
                const rx = (px & s) > 0 ? 1 : 0;
                const ry = (py & s) > 0 ? 1 : 0;
                d += s * s * ((3 * rx) ^ ry);
                if (ry === 0) {
                    if (rx === 1) {
                        px = s - 1 - px;
                        py = s - 1 - py;
                    }
                    const tmp = px;
                    px = py;
                    py = tmp;
                }
            }
            return d >>> 0;
        },

        mapStepToBlock(stepIndex, bits = DEFAULT_BITS, mode = DEFAULT_MODE, seed = DEFAULT_SEED) {
            const b = normalizeBits(bits);
            const mask = (1 << b) - 1;
            const idx = (Number(stepIndex) >>> 0) & mask;
            const m = normalizeMode(mode);
            const s = normalizeSeed(seed);

            if (m === 'FEISTEL') {
                return this.feistelPermute(idx, b, s);
            }
            if (m === 'VDC2') {
                return (this.reverseBits(idx, b) ^ (s & mask)) & mask;
            }
            if (m === 'PRIME_WEYL') {
                // Steinhaus Uc-Mesafe Teoremi: 2^b / phi'ye en yakin tek asal adim -> en kucuk maksimum bosluk (%0 cakisma)
                const gp = GOLDEN_PRIMES[b] || 631;
                return ((Math.imul(idx, gp) + s) >>> 0) & mask;
            }
            if (m === 'HILBERT_2ADIC') {
                // 2-Adik bit-tersleme + 2D Hilbert uzay-doldurma egrisi bijeksiyonu (%0 cakisma)
                const half = b >>> 1;
                const rev = this.reverseBits(idx, b);
                let hx = 0;
                let hy = 0;
                for (let i = 0; i < half; i++) {
                    hx |= ((rev >>> (2 * i)) & 1) << i;
                    hy |= ((rev >>> (2 * i + 1)) & 1) << i;
                }
                return (this.hilbertXY2D(1 << half, hx, hy) ^ (s & mask)) & mask;
            }
            // HYBRID_2ADIC_FEISTEL: 2-Adik Van der Corput + 4-tur Feistel bilesimi
            const vdc = this.reverseBits(idx, b);
            return this.feistelPermute(vdc, b, s);
        }
    };

    // ========================================================================
    // 2. BAYESIAN SPACE TRACKER (Bayezyen Taranmis-Bolge & Anti-Herding)
    // ========================================================================
    class BayesianSpaceTracker {
        constructor() {
            this.cache = new Map();
            this.activeBitsByPuzzle = new Map();
        }

        _bitsPrefKey(puzzleId) {
            return `${STORAGE_PREFIX}BITS_${String(puzzleId)}`;
        }

        _stateKey(puzzleId, bits) {
            return `${STORAGE_PREFIX}${String(puzzleId)}_b${bits}`;
        }

        _getPreferredBits(puzzleId) {
            const pid = String(puzzleId);
            if (this.activeBitsByPuzzle.has(pid)) {
                return this.activeBitsByPuzzle.get(pid);
            }
            const raw = storageGet(this._bitsPrefKey(pid));
            const b = normalizeBits(raw || DEFAULT_BITS);
            this.activeBitsByPuzzle.set(pid, b);
            return b;
        }

        _syncFromStorage(state) {
            const key = this._stateKey(state.puzzleId, state.bits);
            const existingRaw = storageGet(key);
            if (!existingRaw) return;
            try {
                const existing = JSON.parse(existingRaw);
                if (!existing || typeof existing !== 'object' || !existing.statusB64) return;
                const remoteEpoch = Math.max(1, Number(existing.epoch) || 1);
                const remoteStatus = sanitizeStatusArray(decodeUint8Base64(existing.statusB64, state.totalBlocks));
                if (remoteEpoch > state.epoch) {
                    state.epoch = remoteEpoch;
                    state.status.set(remoteStatus);
                    state.cursor = Math.max(0, Number(existing.cursor) || 0) % state.totalBlocks;
                    if (existing.tabCursors && typeof existing.tabCursors === 'object') {
                        state.tabCursors = { ...existing.tabCursors };
                    }
                } else if (remoteEpoch === state.epoch) {
                    for (let i = 0; i < state.totalBlocks; i++) {
                        if (state.status[i] === 0 && (remoteStatus[i] === 1 || remoteStatus[i] === 2 || remoteStatus[i] === 3)) {
                            state.status[i] = remoteStatus[i];
                        } else if (state.status[i] === 3 && remoteStatus[i] === 2) {
                            state.status[i] = 2;
                        }
                    }
                    if (existing.tabCursors && typeof existing.tabCursors === 'object') {
                        state.tabCursors = { ...existing.tabCursors, ...state.tabCursors };
                    }
                }
            } catch (_) {}
        }

        _saveState(state, skipMerge = false) {
            const key = this._stateKey(state.puzzleId, state.bits);
            // Coklu sekme cakisma korumasi: ayni/yeni epoch icinde baska sekmenin isaretledigi bloklari (1, 2 veya 3) koru
            if (!skipMerge) {
                this._syncFromStorage(state);
            }
            const serialized = JSON.stringify({
                puzzleId: state.puzzleId,
                bits: state.bits,
                mode: state.mode,
                seed: state.seed,
                antiHerding: state.antiHerding,
                preferMsb9Zero: state.preferMsb9Zero,
                epoch: state.epoch,
                cursor: state.cursor,
                tabCursors: state.tabCursors,
                activeBlockId: state.activeBlockId,
                updatedAt: Date.now(),
                statusB64: encodeUint8Base64(state.status)
            });
            storageSet(key, serialized);
            storageSet(this._bitsPrefKey(state.puzzleId), String(state.bits));
        }

        getPuzzleState(puzzleId, forcedBits = null) {
            const pid = String(puzzleId);
            const bits = forcedBits !== null ? normalizeBits(forcedBits) : this._getPreferredBits(pid);
            const totalBlocks = 1 << bits;
            const cacheKey = `${pid}_b${bits}`;

            if (this.cache.has(cacheKey)) {
                return this.cache.get(cacheKey);
            }

            const key = this._stateKey(pid, bits);
            const raw = storageGet(key);
            let state = null;
            if (raw) {
                try {
                    const parsed = JSON.parse(raw);
                    if (parsed && typeof parsed === 'object') {
                        state = {
                            puzzleId: pid,
                            bits,
                            totalBlocks,
                            mode: normalizeMode(parsed.mode),
                            seed: normalizeSeed(parsed.seed),
                            antiHerding: parsed.antiHerding !== false,
                            preferMsb9Zero: parsed.preferMsb9Zero !== false,
                            epoch: Math.max(1, Math.trunc(Number(parsed.epoch) || 1)),
                            cursor: Math.max(0, Math.trunc(Number(parsed.cursor) || 0)) % totalBlocks,
                            tabCursors: (parsed.tabCursors && typeof parsed.tabCursors === 'object') ? parsed.tabCursors : {},
                            activeBlockId: sanitizeActiveBlockId(parsed.activeBlockId, totalBlocks),
                            updatedAt: Number(parsed.updatedAt) || Date.now(),
                            status: parsed.statusB64
                                ? sanitizeStatusArray(decodeUint8Base64(parsed.statusB64, totalBlocks))
                                : new Uint8Array(totalBlocks)
                        };
                    }
                } catch (_) {
                    state = null;
                }
            }

            if (!state) {
                state = {
                    puzzleId: pid,
                    bits,
                    totalBlocks,
                    mode: DEFAULT_MODE,
                    seed: DEFAULT_SEED,
                    antiHerding: true,
                    preferMsb9Zero: true,
                    epoch: 1,
                    cursor: 0,
                    tabCursors: {},
                    activeBlockId: null,
                    updatedAt: Date.now(),
                    status: new Uint8Array(totalBlocks)
                };
                this._saveState(state);
            }

            this.cache.set(cacheKey, state);
            this.activeBitsByPuzzle.set(pid, bits);
            return state;
        }

        getStats(puzzleId) {
            const state = this.getPuzzleState(puzzleId);
            const N = state.totalBlocks;
            let localScanned = 0;
            let externalExcluded = 0;
            let activeCount = 0;
            let remainingBlocks = 0;

            for (let i = 0; i < N; i++) {
                const s = state.status[i];
                if (s === 1) localScanned++;
                else if (s === 2) externalExcluded++;
                else if (s === 3) activeCount++;
                else remainingBlocks++;
            }

            const eliminated = localScanned + externalExcluded;
            const coverageRatio = eliminated / N;
            const coveragePct = coverageRatio * 100;
            const remainingRatio = (N - eliminated) / N;
            const densityMultiplier = remainingRatio > 0 ? (1 / remainingRatio) : N;

            // Ayni sayida (E = localScanned) rastgele blok secilseydi dogum gunu cakismasi nedeniyle
            // beklenen benzersiz blok sayisi: N * (1 - exp(-E / N))
            const randomEquivalentUnique = localScanned > 0
                ? N * (1 - Math.exp(-localScanned / N))
                : 0;
            const collisionsSaved = Math.max(0, localScanned - randomEquivalentUnique);

            return {
                puzzleId: state.puzzleId,
                bits: state.bits,
                totalBlocks: N,
                mode: state.mode,
                seed: state.seed,
                antiHerding: state.antiHerding,
                preferMsb9Zero: state.preferMsb9Zero,
                epoch: state.epoch,
                cursor: state.cursor,
                activeBlockId: state.activeBlockId,
                localScanned,
                externalExcluded,
                activeCount,
                remainingBlocks,
                eliminated,
                coverageRatio,
                coveragePct,
                densityMultiplier,
                randomEquivalentUnique,
                collisionsSaved
            };
        }

        markBlockScanned(puzzleId, blockId) {
            const state = this.getPuzzleState(puzzleId);
            const id = Number(blockId);
            if (!Number.isInteger(id) || id < 0 || id >= state.totalBlocks) return false;
            if (state.status[id] !== 2) {
                state.status[id] = 1;
            }
            if (state.activeBlockId === id) {
                state.activeBlockId = null;
            }
            this._saveState(state);
            return true;
        }

        _isEdgeBlock(blockId, totalBlocks) {
            const ratio = blockId / totalBlocks;
            return ratio < 0.05 || ratio >= 0.95;
        }

        _isMsb9One(blockId, bits) {
            return bits >= 9 && (((blockId >>> (bits - 9)) & 1) === 1);
        }

        _findCandidate(state, tabIndex, totalTabs, allowEdge, allowMsb9One = true) {
            const N = state.totalBlocks;
            const tTotal = Math.max(1, Number(totalTabs) || 1);
            const tIdx = ((Number(tabIndex) || 0) % tTotal + tTotal) % tTotal;
            const cursorKey = `${tTotal}:${tIdx}`;
            const startCursor = tTotal === 1
                ? state.cursor
                : (Number(state.tabCursors[cursorKey] ?? tIdx) % N);

            for (let attempt = 0; attempt < N; attempt++) {
                const step = (startCursor + attempt) % N;
                if (tTotal > 1 && (step % tTotal) !== tIdx) continue;
                const blockId = ZeroCollisionDistributor.mapStepToBlock(step, state.bits, state.mode, state.seed);
                if (state.status[blockId] !== 0) continue;
                if (!allowMsb9One && state.preferMsb9Zero && this._isMsb9One(blockId, state.bits)) continue;
                if (!allowEdge && state.antiHerding && this._isEdgeBlock(blockId, N)) continue;
                return { blockId, nextCursor: (step + 1) % N, cursorKey };
            }
            return null;
        }

        _pickWithPriority(state, tabIndex, totalTabs) {
            let pick = null;
            const useMsb9 = Boolean(state.preferMsb9Zero && state.bits >= 9);
            if (useMsb9) {
                pick = this._findCandidate(state, tabIndex, totalTabs, !state.antiHerding, false);
                if (!pick && state.antiHerding) {
                    pick = this._findCandidate(state, tabIndex, totalTabs, true, false);
                }
            }
            if (!pick) {
                pick = this._findCandidate(state, tabIndex, totalTabs, !state.antiHerding, true);
                if (!pick && state.antiHerding) {
                    pick = this._findCandidate(state, tabIndex, totalTabs, true, true);
                }
            }
            return pick;
        }

        claimNextBlock(puzzleId, opts = {}) {
            const state = this.getPuzzleState(puzzleId);
            const N = state.totalBlocks;
            const tabIndex = Math.max(0, Number(opts.tabIndex) || 0);
            const totalTabs = Math.max(1, Number(opts.totalTabs) || 1);
            const markPreviousScanned = opts.markPreviousScanned !== false;

            const partMinStep = typeof opts.partMinStep === 'bigint'
                ? opts.partMinStep
                : BigInt(opts.partMinStep ?? 0);
            const partMaxStep = typeof opts.partMaxStep === 'bigint'
                ? opts.partMaxStep
                : BigInt(opts.partMaxStep ?? 1000000000000n);

            if (markPreviousScanned && state.activeBlockId !== null) {
                const prev = state.activeBlockId;
                if (prev >= 0 && prev < N && state.status[prev] !== 2) {
                    state.status[prev] = 1;
                }
                state.activeBlockId = null;
            }

            // Coklu sekme senkronizasyonu: secimden once diger sekmelerin son durumunu al
            this._syncFromStorage(state);

            let wrappedEpoch = false;
            // 1. Once MSB-9=0 (bit n-10=0) ve Anti-Herding onceligi ile ara, sonra kalanlara gec
            let pick = this._pickWithPriority(state, tabIndex, totalTabs);

            // 3. Bu sekmenin/uzayin acik blogu kalmadiysa yeni epoch baslat (yalnizca sifirlanabilir blok varsa)
            if (!pick) {
                let anyOpen = false;
                let anyResettable = false;
                for (let i = 0; i < N; i++) {
                    if (state.status[i] === 0) anyOpen = true;
                    else if (state.status[i] === 1 || state.status[i] === 3) anyResettable = true;
                }
                if ((!anyOpen || totalTabs === 1) && anyResettable) {
                    for (let i = 0; i < N; i++) {
                        if (state.status[i] === 1 || state.status[i] === 3) {
                            state.status[i] = 0;
                        }
                    }
                    state.epoch += 1;
                    state.cursor = 0;
                    state.tabCursors = {};
                    wrappedEpoch = true;
                    pick = this._pickWithPriority(state, tabIndex, totalTabs);
                } else if (anyOpen && totalTabs > 1) {
                    // Coklu sekmede bu sekmenin kendi dilimi bitti ama baska dilimde acik blok var:
                    pick = this._pickWithPriority(state, 0, 1);
                    if (!pick && anyResettable) {
                        for (let i = 0; i < N; i++) {
                            if (state.status[i] === 1 || state.status[i] === 3) {
                                state.status[i] = 0;
                            }
                        }
                        state.epoch += 1;
                        state.cursor = 0;
                        state.tabCursors = {};
                        wrappedEpoch = true;
                        pick = this._pickWithPriority(state, tabIndex, totalTabs);
                    }
                }
            }

            // Tum bloklar harici olarak (2) elenmisse guvenli fallback: blok 0
            const chosenId = pick ? pick.blockId : 0;
            if (pick) {
                if (totalTabs === 1) {
                    state.cursor = pick.nextCursor;
                } else {
                    state.tabCursors[pick.cursorKey] = pick.nextCursor;
                    state.cursor = pick.nextCursor;
                }
            }

            if (state.status[chosenId] !== 2) {
                state.status[chosenId] = 3;
            }
            state.activeBlockId = chosenId;
            this._saveState(state);

            const bounds = this.blockToSteps(chosenId, N, partMinStep, partMaxStep);
            return {
                blockId: chosenId,
                totalBlocks: N,
                minStep: bounds.minStep,
                maxStep: bounds.maxStep,
                pctMin: (chosenId / N) * 100,
                pctMax: ((chosenId + 1) / N) * 100,
                wrappedEpoch,
                stats: this.getStats(puzzleId)
            };
        }

        blockToSteps(blockId, totalBlocks, partMinStep, partMaxStep) {
            const toSafeBig = (v, def) => {
                if (typeof v === 'bigint') return v;
                const n = Number(v);
                return Number.isFinite(n) ? BigInt(Math.trunc(n)) : def;
            };
            const pMin = toSafeBig(partMinStep, 0n);
            const pMax = toSafeBig(partMaxStep, 1000000000000n);
            const partSpan = pMax > pMin ? (pMax - pMin) : 1n;
            const N = BigInt(Math.max(1, Math.trunc(Number(totalBlocks) || 1)));
            const b = BigInt(Math.max(0, Math.trunc(Number(blockId) || 0)));

            const minStep = pMin + (partSpan * b) / N;
            let maxStep = pMin + (partSpan * (b + 1n)) / N;
            if (maxStep <= minStep) maxStep = minStep + 1n;
            if (maxStep > pMax) maxStep = pMax;
            return { minStep, maxStep };
        }

        claimSpecificBlock(puzzleId, blockId, opts = {}) {
            const state = this.getPuzzleState(puzzleId);
            const N = state.totalBlocks;
            const id = Math.max(0, Math.min(N - 1, Math.trunc(Number(blockId) || 0)));
            if (state.activeBlockId !== null && state.activeBlockId !== id) {
                const prev = state.activeBlockId;
                if (state.status[prev] === 3) state.status[prev] = 1;
            }
            if (state.status[id] !== 2) {
                state.status[id] = 3;
            }
            state.activeBlockId = id;
            this._saveState(state);
            const bounds = this.blockToSteps(id, N, opts.partMinStep ?? 0n, opts.partMaxStep ?? 1000000000000n);
            return {
                blockId: id,
                totalBlocks: N,
                minStep: bounds.minStep,
                maxStep: bounds.maxStep,
                pctMin: (id / N) * 100,
                pctMax: ((id + 1) / N) * 100,
                wrappedEpoch: false,
                stats: this.getStats(puzzleId)
            };
        }

        markExternalRange(puzzleId, pctMin, pctMax, targetState = 2) {
            const state = this.getPuzzleState(puzzleId);
            const N = state.totalBlocks;
            const loPct = Math.max(0, Math.min(100, Number(pctMin)));
            const hiPct = Math.max(0, Math.min(100, Number(pctMax)));
            if (!Number.isFinite(loPct) || !Number.isFinite(hiPct) || hiPct <= loPct) return 0;

            const sVal = Number(targetState) === 0 ? 0 : 2;
            let changed = 0;
            for (let i = 0; i < N; i++) {
                const bStart = (i / N) * 100;
                const bEnd = ((i + 1) / N) * 100;
                // Blok araligi [loPct, hiPct] ile kesisiyorsa
                if (bEnd > loPct && bStart < hiPct) {
                    if (state.status[i] !== sVal) {
                        state.status[i] = sVal;
                        changed++;
                    }
                    if (sVal === 2 && state.activeBlockId === i) {
                        state.activeBlockId = null;
                    }
                }
            }
            this._saveState(state, sVal === 0);
            return changed;
        }

        toggleBlock(puzzleId, blockId) {
            const state = this.getPuzzleState(puzzleId);
            const id = Number(blockId);
            if (!Number.isInteger(id) || id < 0 || id >= state.totalBlocks) return null;
            const cur = state.status[id];
            const next = (cur === 2) ? 0 : 2;
            state.status[id] = next;
            if (next === 2 && state.activeBlockId === id) {
                state.activeBlockId = null;
            }
            this._saveState(state, true);
            return next;
        }

        configure(puzzleId, cfg = {}) {
            const pid = String(puzzleId);
            const targetBits = cfg.bits !== undefined ? normalizeBits(cfg.bits) : this._getPreferredBits(pid);
            this.activeBitsByPuzzle.set(pid, targetBits);
            storageSet(this._bitsPrefKey(pid), String(targetBits));

            const state = this.getPuzzleState(pid, targetBits);
            if (cfg.mode !== undefined) state.mode = normalizeMode(cfg.mode);
            if (cfg.seed !== undefined) state.seed = normalizeSeed(cfg.seed);
            if (cfg.antiHerding !== undefined) state.antiHerding = Boolean(cfg.antiHerding);
            if (cfg.preferMsb9Zero !== undefined) state.preferMsb9Zero = Boolean(cfg.preferMsb9Zero);
            this._saveState(state);
            return this.getStats(pid);
        }

        resetPuzzle(puzzleId, keepExternal = false) {
            const state = this.getPuzzleState(puzzleId);
            const N = state.totalBlocks;
            for (let i = 0; i < N; i++) {
                if (keepExternal && state.status[i] === 2) continue;
                state.status[i] = 0;
            }
            state.epoch = 1;
            state.cursor = 0;
            state.tabCursors = {};
            state.activeBlockId = null;
            this._saveState(state, true);
            return this.getStats(puzzleId);
        }

        exportJSON(puzzleId) {
            const state = this.getPuzzleState(puzzleId);
            return JSON.stringify({
                version: 1,
                puzzleId: state.puzzleId,
                bits: state.bits,
                mode: state.mode,
                seed: state.seed,
                antiHerding: state.antiHerding,
                preferMsb9Zero: state.preferMsb9Zero,
                epoch: state.epoch,
                cursor: state.cursor,
                tabCursors: state.tabCursors,
                activeBlockId: state.activeBlockId,
                statusB64: encodeUint8Base64(state.status)
            }, null, 2);
        }

        importJSON(puzzleId, jsonStr) {
            const parsed = JSON.parse(jsonStr);
            if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) {
                throw new Error('JSON nesnesi bekleniyor');
            }
            const pid = String(puzzleId);
            const bits = normalizeBits(parsed.bits ?? this._getPreferredBits(pid));
            const totalBlocks = 1 << bits;
            const state = {
                puzzleId: pid,
                bits,
                totalBlocks,
                mode: normalizeMode(parsed.mode),
                seed: normalizeSeed(parsed.seed),
                antiHerding: parsed.antiHerding !== false,
                preferMsb9Zero: parsed.preferMsb9Zero !== false,
                epoch: Math.max(1, Math.trunc(Number(parsed.epoch) || 1)),
                cursor: Math.max(0, Math.trunc(Number(parsed.cursor) || 0)) % totalBlocks,
                tabCursors: (parsed.tabCursors && typeof parsed.tabCursors === 'object') ? parsed.tabCursors : {},
                activeBlockId: sanitizeActiveBlockId(parsed.activeBlockId, totalBlocks),
                updatedAt: Date.now(),
                status: sanitizeStatusArray(decodeUint8Base64(String(parsed.statusB64 || ''), totalBlocks))
            };
            this.cache.set(`${pid}_b${bits}`, state);
            this.activeBitsByPuzzle.set(pid, bits);
            this._saveState(state, true);
            return this.getStats(pid);
        }
    }

    const tracker = new BayesianSpaceTracker();
    if (root && typeof root.addEventListener === 'function') {
        root.addEventListener('storage', function (ev) {
            if (!ev || !ev.key || !ev.key.startsWith(STORAGE_PREFIX)) return;
            tracker.cache.clear();
        });
    }

    // ========================================================================
    // 3. ETKILESIMLI BAYEZYEN ISI HARITASI & KONTROL MODALI (DOM Lazy Init)
    // ========================================================================
    function getCurrentTargetInfo() {
        if (root && typeof root.getActiveTarget === 'function') {
            const t = root.getActiveTarget();
            if (t && t.id !== undefined) return t;
        }
        return { id: 71, reward: '7.1 BTC' };
    }

    function applyBlockToSliderUI(claim) {
        if (!root || !claim) return;
        const minEl = document.getElementById('rangeSliderMin');
        const maxEl = document.getElementById('rangeSliderMax');
        if (!minEl || !maxEl) return;
        const prevMax = Number(maxEl.value || 1000000000000);
        minEl.value = Number(claim.minStep);
        maxEl.value = Number(claim.maxStep);
        try {
            if (typeof root.onHexSliderChange === 'function') {
                if (Number(claim.minStep) >= prevMax) {
                    root.onHexSliderChange('MAX');
                    root.onHexSliderChange('MIN');
                } else {
                    root.onHexSliderChange('MIN');
                    root.onHexSliderChange('MAX');
                }
            }
            if (typeof root.updateAutoSliderUI === 'function') root.updateAutoSliderUI();
            if (typeof root.broadcastWorkerConfig === 'function' && root.isRunning) root.broadcastWorkerConfig();
        } catch (_) {}
    }

    let activeModalTab = 'BAYESIAN';

    function formatEta(sec) {
        if (!Number.isFinite(sec) || sec <= 0) return '—';
        if (sec < 60) return `${sec.toFixed(1)} sn`;
        if (sec < 3600) return `${(sec / 60).toFixed(1)} dk`;
        if (sec < 86400) return `${(sec / 3600).toFixed(2)} sa`;
        const days = sec / 86400;
        if (days < 365.25) return `${days.toFixed(1)} gün`;
        const years = days / 365.25;
        if (years < 1000) return `${years.toFixed(2)} yıl`;
        return `${years.toExponential(2)} yıl`;
    }

    function formatBigCount(val) {
        if (!Number.isFinite(val)) return '—';
        if (val < 1e6) return Math.round(val).toLocaleString('tr-TR');
        return val.toExponential(2);
    }

    function computeDpPlanSafe(opts) {
        if (root && root.RealPollardKangaroo && typeof root.RealPollardKangaroo.computeOptimalDpPlan === 'function') {
            return root.RealPollardKangaroo.computeOptimalDpPlan(opts);
        }
        const effSpanBits = (typeof opts.span === 'bigint' && opts.span > 1n)
            ? (opts.span - 1n).toString(2).length
            : Math.max(2, Number(opts.spanBits) || 139);
        const ramGB = Math.max(0.01, Number(opts.ramGB ?? 16));
        const bytesPerRecord = Math.max(8, Number(opts.bytesPerRecord ?? 32));
        const herdCount = Math.max(1, Number(opts.herdCount ?? 262144));
        const speedGKeysPerSec = Math.max(1e-6, Number(opts.speedGKeysPerSec ?? 50));
        const useSymmetry = opts.useSymmetry !== false;
        const maxOverheadRatio = Math.max(1e-6, Number(opts.maxOverheadRatio ?? 0.01));
        const coeff = useSymmetry ? 1.36 : 2.0;
        const workBits = (effSpanBits / 2) + Math.log2(coeff);
        const expectedOps = Math.pow(2, workBits);
        const ramBytes = Math.max(1024, ramGB * 1024 * 1024 * 1024);
        const maxRecords = Math.max(2, ramBytes / bytesPerRecord);
        const rawDMin = Math.ceil(workBits - Math.log2(maxRecords));
        const rawDMax = Math.floor(workBits + Math.log2(maxOverheadRatio) - Math.log2(herdCount));
        const dMin = Math.max(2, rawDMin);
        const dMax = Math.max(2, rawDMax);
        const feasible = rawDMin <= rawDMax && rawDMin <= 58 && rawDMax >= 2;
        const recommendedDp = Math.max(2, Math.min(58, feasible ? dMin : Math.min(58, Math.max(2, rawDMax))));
        const dpCount = Math.pow(2, workBits - recommendedDp);
        const memoryBytes = dpCount * bytesPerRecord;
        const memoryGB = memoryBytes / (1024 * 1024 * 1024);
        const tailOps = herdCount * Math.pow(2, recommendedDp);
        const overheadPct = (tailOps / expectedOps) * 100;
        const totalOps = expectedOps + tailOps;
        const etaSeconds = totalOps / (speedGKeysPerSec * 1e9);
        const warning = !feasible
            ? `Uyarı: ${ramGB} GB RAM (${bytesPerRecord} B/kayıt) ile K=${herdCount.toLocaleString()} için %${(maxOverheadRatio * 100).toFixed(1)} kuyruk sınırı aynı anda sağlanamıyor (d_min=${dMin} > d_max=${dMax}). Kuyruk patlamasını önlemek için d=${recommendedDp} seçildi (~${memoryGB.toFixed(1)} GB gerekir).`
            : null;
        return { effSpanBits, useSymmetry, coeff, workBits, expectedOps, dMin, dMax, feasible, recommendedDp, dpCount, memoryBytes, memoryGB, tailOps, overheadPct, totalOps, etaSeconds, warning };
    }

    function setModalTab(tab) {
        activeModalTab = (tab === 'DP_PLANNER') ? 'DP_PLANNER' : 'BAYESIAN';
        const bayBody = document.getElementById('bayesTabBody');
        const dpBody = document.getElementById('dpPlannerTabBody');
        const btnBay = document.getElementById('btnTabBayesian');
        const btnDp = document.getElementById('btnTabDpPlanner');
        if (bayBody) bayBody.style.display = activeModalTab === 'BAYESIAN' ? 'block' : 'none';
        if (dpBody) dpBody.style.display = activeModalTab === 'DP_PLANNER' ? 'block' : 'none';
        if (btnBay) {
            btnBay.style.background = activeModalTab === 'BAYESIAN' ? '#7c3aed' : '#1e293b';
            btnBay.style.color = activeModalTab === 'BAYESIAN' ? '#fff' : '#94a3b8';
            btnBay.style.borderColor = activeModalTab === 'BAYESIAN' ? '#a78bfa' : '#334155';
        }
        if (btnDp) {
            btnDp.style.background = activeModalTab === 'DP_PLANNER' ? '#0284c7' : '#1e293b';
            btnDp.style.color = activeModalTab === 'DP_PLANNER' ? '#fff' : '#94a3b8';
            btnDp.style.borderColor = activeModalTab === 'DP_PLANNER' ? '#38bdf8' : '#334155';
        }
        refreshModal();
    }

    function renderDpPlanner() {
        const selTargetEl = document.getElementById('dpPlanTarget');
        if (!selTargetEl) return;
        const targetVal = selTargetEl.value;
        const herdCount = Math.max(1, Number(document.getElementById('dpPlanHerd').value) || 262144);
        const ramGB = Math.max(0.05, Number(document.getElementById('dpPlanRam').value) || 16);
        const bytesPerRecord = Math.max(8, Number(document.getElementById('dpPlanBytes').value) || 32);
        const speedGKeysPerSec = Math.max(1e-6, Number(document.getElementById('dpPlanSpeed').value) || 50);
        const useSymmetry = Boolean(document.getElementById('dpPlanSymmetry').checked);

        let span = null;
        let spanBits = Number(targetVal) || 139;
        let targetTitle = `#${spanBits + 1} (${spanBits}-bit aralık)`;

        if (targetVal === 'ACTIVE_SLIDER') {
            let actSpan = 0n;
            try {
                if (root && typeof root.getHexTargetBounds === 'function') {
                    const b = root.getHexTargetBounds();
                    if (b) actSpan = b.total;
                }
                const minInput = document.getElementById('hexSliderMin');
                const maxInput = document.getElementById('hexSliderMax');
                if (minInput && maxInput && minInput.value && maxInput.value) {
                    const sMin = BigInt('0x' + minInput.value.replace(/^0x/i, ''));
                    const sMax = BigInt('0x' + maxInput.value.replace(/^0x/i, ''));
                    if (sMax > sMin) actSpan = sMax - sMin;
                }
            } catch (_) {}
            if (actSpan > 1n) {
                span = actSpan;
                spanBits = (actSpan - 1n).toString(2).length;
                const t = getCurrentTargetInfo();
                targetTitle = `Aktif Kaydıraç (#${t.id}, ${spanBits}-bit)`;
            } else {
                spanBits = 70;
                targetTitle = 'Aktif Kaydıraç (70-bit varsayılan)';
            }
        }

        const plan = computeDpPlanSafe({
            span,
            spanBits,
            ramGB,
            bytesPerRecord,
            herdCount,
            speedGKeysPerSec,
            useSymmetry,
            maxOverheadRatio: 0.01
        });

        const rawOv = root ? root.KANGAROO_DP_OVERRIDE : undefined;
        const ovVal = (rawOv !== undefined && rawOv !== null && String(rawOv).trim() !== '') ? Number(rawOv) : NaN;
        const ovBadge = Number.isFinite(ovVal)
            ? ` • Aktif Override: d=${ovVal}`
            : ' • Override: Otomatik';
        document.getElementById('dpPlanSubInfo').textContent = `${targetTitle} • Çarpan: ${plan.coeff}×√N (2^${plan.workBits.toFixed(2)} işlem)${ovBadge}`;

        const bandTxt = plan.feasible ? `${plan.dMin} – ${plan.dMax} bit` : `Sığmıyor (${plan.dMin} > ${plan.dMax})`;
        const memTxt = plan.memoryGB >= 1 ? `${plan.memoryGB.toFixed(2)} GB` : `${(plan.memoryGB * 1024).toFixed(1)} MB`;
        const kpis = [
            { l: 'Önerilen DP', v: `d = ${plan.recommendedDp} bit`, c: '#38bdf8' },
            { l: 'Altın DP Bandı', v: bandTxt, c: plan.feasible ? '#34d399' : '#f87171' },
            { l: 'Beklenen DP & Bellek', v: `${formatBigCount(plan.dpCount)} (${memTxt})`, c: '#a78bfa' },
            { l: 'Kuyruk Yükü (K·2ᵈ)', v: `%${plan.overheadPct.toFixed(3)}`, c: plan.overheadPct <= 1.05 ? '#34d399' : '#fbbf24' },
            { l: 'Tahmini Süre', v: formatEta(plan.etaSeconds), c: '#fbbf24' }
        ];
        document.getElementById('dpPlanKpiGrid').innerHTML = kpis.map(k =>
            `<div style="background:#131c31;border:1px solid #1e293b;border-radius:8px;padding:8px 10px;">
               <div style="font-size:10.5px;color:#94a3b8;text-transform:uppercase;">${k.l}</div>
               <div style="font-size:14px;font-weight:700;color:${k.c};margin-top:2px;">${k.v}</div>
             </div>`
        ).join('');

        const warnEl = document.getElementById('dpPlanWarning');
        if (plan.warning) {
            warnEl.style.display = 'block';
            warnEl.textContent = plan.warning;
        } else {
            warnEl.style.display = 'none';
        }
        warnEl.dataset.recDp = String(plan.recommendedDp);

        // #140-#160 karsilastirma tablosu
        const targets = [
            { id: 140, bits: 139, reward: '14.0 BTC' },
            { id: 145, bits: 144, reward: '14.5 BTC' },
            { id: 150, bits: 149, reward: '15.0 BTC' },
            { id: 155, bits: 154, reward: '15.5 BTC' },
            { id: 160, bits: 159, reward: '16.0 BTC' }
        ];
        document.getElementById('dpPlanTableBody').innerHTML = targets.map(tg => {
            const p = computeDpPlanSafe({
                spanBits: tg.bits,
                ramGB,
                bytesPerRecord,
                herdCount,
                speedGKeysPerSec,
                useSymmetry,
                maxOverheadRatio: 0.01
            });
            const mStr = p.memoryGB >= 1 ? `${p.memoryGB.toFixed(2)} GB` : `${(p.memoryGB * 1024).toFixed(0)} MB`;
            const band = p.feasible ? `${p.dMin}–${p.dMax}` : `${p.dMax}!`;
            return `<tr style="border-bottom:1px solid #1e293b;">
                <td style="padding:6px 8px;font-weight:700;color:#38bdf8;">#${tg.id} (${tg.bits}b)</td>
                <td style="padding:6px 8px;text-align:right;">${tg.reward}</td>
                <td style="padding:6px 8px;text-align:right;font-family:monospace;">2^${p.workBits.toFixed(2)}</td>
                <td style="padding:6px 8px;text-align:right;font-weight:700;color:#34d399;">d=${p.recommendedDp} (${band})</td>
                <td style="padding:6px 8px;text-align:right;">${formatBigCount(p.dpCount)} / ${mStr}</td>
                <td style="padding:6px 8px;text-align:right;color:${p.overheadPct <= 1.05 ? '#34d399' : '#fbbf24'};">%${p.overheadPct.toFixed(3)}</td>
                <td style="padding:6px 8px;text-align:right;color:#fbbf24;">${formatEta(p.etaSeconds)}</td>
            </tr>`;
        }).join('');
    }

    function ensureModalDOM() {
        if (typeof document === 'undefined') return null;
        let modal = document.getElementById('siriusBayesianModal');
        if (modal) return modal;

        modal = document.createElement('div');
        modal.id = 'siriusBayesianModal';
        modal.style.cssText = [
            'display:none', 'position:fixed', 'inset:0', 'z-index:99999',
            'background:rgba(5,10,24,0.82)', 'backdrop-filter:blur(4px)',
            'align-items:center', 'justify-content:center', 'padding:16px'
        ].join(';');

        modal.innerHTML = `
<div style="background:#0f172a;color:#e2e8f0;border:1px solid #334155;border-radius:14px;max-width:900px;width:100%;max-height:92vh;overflow-y:auto;padding:18px;box-shadow:0 24px 60px rgba(0,0,0,0.65);font-family:system-ui,-apple-system,sans-serif;">
  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;border-bottom:1px solid #1e293b;padding-bottom:10px;margin-bottom:12px;">
    <div>
      <div style="font-size:16px;font-weight:700;color:#a78bfa;">🗺️ SiriuS Matematiksel Uzay &amp; Kangaroo Planlama Merkezi</div>
      <div id="bayesModalTargetLbl" style="font-size:12px;color:#94a3b8;margin-top:2px;">Hedef Bulmaca: #71</div>
    </div>
    <div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;">
      <button type="button" id="btnTabBayesian" style="background:#7c3aed;color:#fff;border:1px solid #a78bfa;border-radius:8px;padding:5px 10px;cursor:pointer;font-size:12px;font-weight:700;">🗺️ Bayezyen &amp; Feistel Harita</button>
      <button type="button" id="btnTabDpPlanner" style="background:#1e293b;color:#94a3b8;border:1px solid #334155;border-radius:8px;padding:5px 10px;cursor:pointer;font-size:12px;font-weight:700;">📐 #140–#160 Kangaroo DP &amp; GPU</button>
      <button type="button" id="btnBayesClose" style="background:#1e293b;color:#cbd5e1;border:1px solid #334155;border-radius:8px;padding:5px 11px;cursor:pointer;font-weight:700;">✕ Kapat</button>
    </div>
  </div>

  <div id="bayesTabBody">
  <div id="bayesKpiGrid" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:8px;margin-bottom:10px;"></div>
  <div id="bayesFormulaBanner" style="background:#0b1326;border:1px solid #1e3a5f;border-radius:8px;padding:8px 11px;margin-bottom:12px;font-size:11.5px;color:#cbd5e1;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;">
    <span id="bayesFormulaText">📐 Gerçek Olasılık Formülü: P = S / (N - E)</span>
    <div style="display:flex;gap:6px;flex-wrap:wrap;">
      <button type="button" id="btnBayesOptimal71" style="background:#059669;color:#fff;border:none;border-radius:6px;padding:4px 9px;cursor:pointer;font-size:11px;font-weight:700;" title="2-Adik+Feistel, b=14, Anti-Herding AÇIK, MSB-9 KAPALI, Feistel Rejimi AÇIK">🏆 #71 Optimal Strateji</button>
      <button type="button" id="btnGpuAutoTune" style="background:#d97706;color:#fff;border:none;border-radius:6px;padding:4px 9px;cursor:pointer;font-size:11px;font-weight:700;" title="WebGPU yoğunluk seviyelerini (LOW/MEDIUM/HIGH/ULTRA) canlı ölçüp en yüksek Key/s ayarını seçer">⚡ GPU Oto-Tuner</button>
    </div>
  </div>
  <div id="gpuAutoTuneStatus" style="display:none;background:#172554;border:1px solid #3b82f6;color:#bfdbfe;border-radius:8px;padding:7px 10px;margin-bottom:12px;font-size:11.5px;font-family:monospace;"></div>

  <div style="background:#090f1f;border:1px solid #1e293b;border-radius:10px;padding:12px;margin-bottom:14px;">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:8px;">
      <span style="font-size:12.5px;font-weight:600;color:#cbd5e1;">Uzay Blok Isı Haritası <span style="color:#64748b;font-weight:400;">(Sol tık: bloğa zıpla • Sağ tık / Shift+tık: harici ele/aç)</span></span>
      <div style="display:flex;gap:10px;font-size:11px;color:#94a3b8;align-items:center;flex-wrap:wrap;">
        <span><span style="display:inline-block;width:10px;height:10px;background:#1e293b;border:1px solid #334155;vertical-align:middle;"></span> Açık</span>
        <span><span style="display:inline-block;width:10px;height:10px;background:#10b981;vertical-align:middle;"></span> Yerel Taranmış</span>
        <span><span style="display:inline-block;width:10px;height:10px;background:#ef4444;vertical-align:middle;"></span> Harici Elenen</span>
        <span><span style="display:inline-block;width:10px;height:10px;background:#fbbf24;vertical-align:middle;"></span> Aktif Blok</span>
        <label style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;color:#f472b6;font-weight:600;">
          <input id="bayesShowSolvedPins" type="checkbox" checked style="margin:0;cursor:pointer;">
          <span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:#ec4899;border:1px solid #fff;"></span> Çözülenler (54)
        </label>
      </div>
    </div>
    <canvas id="bayesHeatmapCanvas" width="640" height="256" style="width:100%;height:auto;border-radius:6px;cursor:crosshair;display:block;border:1px solid #1e293b;"></canvas>
    <div id="bayesCanvasHover" style="font-size:11.5px;color:#38bdf8;margin-top:6px;font-family:monospace;min-height:16px;">Blok üzerine gelin...</div>
  </div>

  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px;margin-bottom:14px;">
    <div style="background:#131c31;border:1px solid #1e293b;border-radius:10px;padding:12px;">
      <div style="font-size:12.5px;font-weight:700;color:#38bdf8;margin-bottom:8px;">🧩 Bijeksiyon &amp; Dağıtıcı Ayarları</div>
      <div style="display:flex;flex-direction:column;gap:8px;font-size:12px;">
        <label style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <span>Algoritma Modu:</span>
          <select id="bayesCfgMode" style="background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:4px 8px;">
            <option value="PRIME_WEYL">Altın Oran Asal (Steinhaus • Min Boşluk)</option>
            <option value="HILBERT_2ADIC">2-Adik Hilbert Fraktal Eğrisi (2D)</option>
            <option value="HYBRID_2ADIC_FEISTEL">2-Adik + Feistel (Hibrit)</option>
            <option value="FEISTEL">Saf 4-Tur Feistel</option>
            <option value="VDC2">2-Adik Van der Corput</option>
          </select>
        </label>
        <label style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <span>Blok Sayısı (2ᵇ):</span>
          <select id="bayesCfgBits" style="background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:4px 8px;">
            <option value="8">256 Blok (b=8)</option>
            <option value="10">1.024 Blok (b=10)</option>
            <option value="12">4.096 Blok (b=12)</option>
            <option value="14">16.384 Blok (b=14)</option>
          </select>
        </label>
        <label style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <span>Tohum (Seed):</span>
          <input id="bayesCfgSeed" type="number" style="width:120px;background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:4px 8px;font-family:monospace;">
        </label>
        <label style="display:flex;align-items:center;gap:8px;cursor:pointer;">
          <input id="bayesCfgAntiHerding" type="checkbox">
          <span>Anti-Herding (%0–5 ve %95–100 uçlarını sona bırak)</span>
        </label>
        <label style="display:flex;align-items:center;gap:8px;cursor:pointer;">
          <input id="bayesCfgMsb9Zero" type="checkbox">
          <span>MSB-9 Öncelik (bit n-10 = 0 dilimleri önce | 51/74)</span>
        </label>
        <div style="display:flex;gap:6px;margin-top:2px;">
          <button type="button" id="btnBayesApplyCfg" style="flex:1;background:#2563eb;color:#fff;border:none;border-radius:6px;padding:6px 10px;cursor:pointer;font-weight:600;">Ayarları Uygula</button>
          <button type="button" id="btnBayesActivateRegime" style="flex:1;background:#7c3aed;color:#fff;border:none;border-radius:6px;padding:6px 10px;cursor:pointer;font-weight:600;">🧩 Feistel Rejimini Aç</button>
        </div>
      </div>
    </div>

    <div style="background:#131c31;border:1px solid #1e293b;border-radius:10px;padding:12px;">
      <div style="font-size:12.5px;font-weight:700;color:#fbbf24;margin-bottom:8px;">🎯 Topluluk / Havuz Bölgesi Eleme</div>
      <div style="font-size:11.5px;color:#94a3b8;margin-bottom:8px;">Başka havuzlar tarafından taranmış bilinen yüzde aralığını işaretleyerek kalan uzaydaki Bayezyen yoğunluğu güncelleyin.</div>
      <div style="display:flex;gap:8px;align-items:center;margin-bottom:8px;font-size:12px;">
        <span>% Min:</span>
        <input id="bayesExtMin" type="number" step="0.1" min="0" max="100" value="0" style="width:74px;background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:4px 6px;">
        <span>% Maks:</span>
        <input id="bayesExtMax" type="number" step="0.1" min="0" max="100" value="5" style="width:74px;background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:4px 6px;">
      </div>
      <div style="display:flex;gap:6px;margin-bottom:8px;">
        <button type="button" id="btnBayesMarkExt" style="flex:1;background:#b91c1c;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;font-weight:600;font-size:11.5px;">Harici Elenen İşaretle</button>
        <button type="button" id="btnBayesClearExt" style="flex:1;background:#334155;color:#e2e8f0;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;font-weight:600;font-size:11.5px;">Aralığı Aç</button>
      </div>
      <div style="display:flex;gap:4px;flex-wrap:wrap;margin-bottom:10px;">
        <button type="button" class="btnBayesPresetExt" data-lo="0" data-hi="5" style="flex:1;background:#1e293b;color:#fca5a5;border:1px solid #475569;border-radius:5px;padding:4px 6px;cursor:pointer;font-size:10.5px;font-weight:600;">%0–5 Alt Uç</button>
        <button type="button" class="btnBayesPresetExt" data-lo="95" data-hi="100" style="flex:1;background:#1e293b;color:#fca5a5;border:1px solid #475569;border-radius:5px;padding:4px 6px;cursor:pointer;font-size:10.5px;font-weight:600;">%95–100 Üst Uç</button>
        <button type="button" class="btnBayesPresetExt" data-lo="0" data-hi="10" style="flex:1;background:#1e293b;color:#fca5a5;border:1px solid #475569;border-radius:5px;padding:4px 6px;cursor:pointer;font-size:10.5px;font-weight:600;">%0–10 İlk Dilim</button>
      </div>
      <div style="display:flex;gap:6px;border-top:1px solid #1e293b;padding-top:8px;">
        <button type="button" id="btnBayesExport" style="flex:1;background:#0f766e;color:#fff;border:none;border-radius:6px;padding:5px 8px;cursor:pointer;font-size:11.5px;font-weight:600;">Dışa Aktar</button>
        <button type="button" id="btnBayesImport" style="flex:1;background:#1e3a8a;color:#fff;border:none;border-radius:6px;padding:5px 8px;cursor:pointer;font-size:11.5px;font-weight:600;">İçe Aktar</button>
        <button type="button" id="btnBayesReset" style="flex:1;background:#7f1d1d;color:#fff;border:none;border-radius:6px;padding:5px 8px;cursor:pointer;font-size:11.5px;font-weight:600;">Sıfırla</button>
      </div>
    </div>
  </div>
  </div>

  <div id="dpPlannerTabBody" style="display:none;">
    <div id="dpPlanSubInfo" style="font-size:12px;color:#38bdf8;margin-bottom:10px;font-family:monospace;"></div>
    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(175px,1fr));gap:10px;background:#131c31;border:1px solid #1e293b;border-radius:10px;padding:12px;margin-bottom:12px;font-size:12px;">
      <label style="display:flex;flex-direction:column;gap:4px;">
        <span style="color:#94a3b8;">Hedef Bulmaca:</span>
        <select id="dpPlanTarget" style="background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:5px 8px;">
          <option value="139" selected>#140 (139-bit • 14.0 BTC)</option>
          <option value="144">#145 (144-bit • 14.5 BTC)</option>
          <option value="149">#150 (149-bit • 15.0 BTC)</option>
          <option value="154">#155 (154-bit • 15.5 BTC)</option>
          <option value="159">#160 (159-bit • 16.0 BTC)</option>
          <option value="ACTIVE_SLIDER">Aktif Kaydıraç Aralığı</option>
        </select>
      </label>
      <label style="display:flex;flex-direction:column;gap:4px;">
        <span style="color:#94a3b8;">Paralel Kanguru (K):</span>
        <div style="display:flex;gap:4px;">
          <select id="dpPlanHerdPreset" style="width:92px;background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:5px 4px;">
            <option value="64">64 (CPU)</option>
            <option value="65536">65k GPU</option>
            <option value="262144" selected>262k GPU</option>
            <option value="1048576">1M Multi</option>
          </select>
          <input id="dpPlanHerd" type="number" min="1" value="262144" style="flex:1;min-width:70px;background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:5px 6px;font-family:monospace;">
        </div>
      </label>
      <label style="display:flex;flex-direction:column;gap:4px;">
        <span style="color:#94a3b8;">RAM Bütçesi (GB):</span>
        <input id="dpPlanRam" type="number" min="0.1" step="0.5" value="16" style="background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:5px 8px;font-family:monospace;">
      </label>
      <label style="display:flex;flex-direction:column;gap:4px;">
        <span style="color:#94a3b8;">DP Kayıt Boyutu:</span>
        <select id="dpPlanBytes" style="background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:5px 8px;">
          <option value="32" selected>32 Byte (Standart)</option>
          <option value="16">16 Byte (Sıkıştırılmış)</option>
        </select>
      </label>
      <label style="display:flex;flex-direction:column;gap:4px;">
        <span style="color:#94a3b8;">Toplam Hız (GKey/s):</span>
        <input id="dpPlanSpeed" type="number" min="0.001" step="1" value="50" style="background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:5px 8px;font-family:monospace;">
      </label>
      <label style="display:flex;align-items:center;gap:8px;cursor:pointer;padding-top:16px;">
        <input id="dpPlanSymmetry" type="checkbox" checked>
        <span>(x, ±y) Simetri (1.36√N)</span>
      </label>
    </div>

    <div id="dpPlanKpiGrid" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:8px;margin-bottom:10px;"></div>
    <div id="dpPlanWarning" style="display:none;background:rgba(248,113,113,0.14);border:1px solid #ef4444;color:#fca5a5;border-radius:8px;padding:8px 11px;font-size:12px;margin-bottom:10px;"></div>

    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px;">
      <button type="button" id="btnDpApplyOverride" style="background:#0284c7;color:#fff;border:none;border-radius:8px;padding:7px 12px;cursor:pointer;font-size:12px;font-weight:700;">⚡ DP Override Uygula (KANGAROO_DP_OVERRIDE)</button>
      <button type="button" id="btnDpClearOverride" style="background:#334155;color:#e2e8f0;border:none;border-radius:8px;padding:7px 12px;cursor:pointer;font-size:12px;font-weight:600;">🔄 Otomatik DP'ye Dön</button>
    </div>

    <div style="background:#090f1f;border:1px solid #1e293b;border-radius:10px;padding:10px;overflow-x:auto;">
      <div style="font-size:12px;font-weight:700;color:#cbd5e1;margin-bottom:6px;">#140–#160 Açık Anahtarlı Bulmacalar İçin Canlı Karşılaştırma Tablosu</div>
      <table style="width:100%;border-collapse:collapse;font-size:11.5px;">
        <thead>
          <tr style="color:#94a3b8;border-bottom:1px solid #334155;">
            <th style="padding:6px 8px;text-align:left;">Bulmaca</th>
            <th style="padding:6px 8px;text-align:right;">Ödül</th>
            <th style="padding:6px 8px;text-align:right;">Beklenen İş</th>
            <th style="padding:6px 8px;text-align:right;">Optimal DP</th>
            <th style="padding:6px 8px;text-align:right;">DP Sayısı / Bellek</th>
            <th style="padding:6px 8px;text-align:right;">Kuyruk</th>
            <th style="padding:6px 8px;text-align:right;">Tahmini Süre</th>
          </tr>
        </thead>
        <tbody id="dpPlanTableBody"></tbody>
      </table>
    </div>
  </div>
</div>`;

        document.body.appendChild(modal);

        modal.addEventListener('click', function (e) {
            if (e.target === modal) closeModal();
        });
        document.getElementById('btnBayesClose').addEventListener('click', closeModal);
        document.getElementById('btnTabBayesian').addEventListener('click', () => setModalTab('BAYESIAN'));
        document.getElementById('btnTabDpPlanner').addEventListener('click', () => setModalTab('DP_PLANNER'));

        ['dpPlanTarget', 'dpPlanHerd', 'dpPlanRam', 'dpPlanBytes', 'dpPlanSpeed', 'dpPlanSymmetry'].forEach(id => {
            document.getElementById(id).addEventListener('input', renderDpPlanner);
            document.getElementById(id).addEventListener('change', renderDpPlanner);
        });
        document.getElementById('dpPlanHerdPreset').addEventListener('change', function () {
            document.getElementById('dpPlanHerd').value = this.value;
            renderDpPlanner();
        });
        document.getElementById('btnDpApplyOverride').addEventListener('click', function () {
            const recDp = Number(document.getElementById('dpPlanWarning').dataset.recDp || 41);
            root.KANGAROO_DP_OVERRIDE = recDp;
            if (root && typeof root.applyKangarooDpOverrideSync === 'function') {
                root.applyKangarooDpOverrideSync();
            } else if (root && typeof root.broadcastWorkerConfig === 'function' && root.isRunning) {
                root.broadcastWorkerConfig();
            }
            renderDpPlanner();
            if (root && typeof root.showToast === 'function') {
                root.showToast(`📐 window.KANGAROO_DP_OVERRIDE = ${recDp} bit olarak uygulandı.`);
            }
        });
        document.getElementById('btnDpClearOverride').addEventListener('click', function () {
            try { delete root.KANGAROO_DP_OVERRIDE; } catch (_) { root.KANGAROO_DP_OVERRIDE = undefined; }
            if (root && typeof root.applyKangarooDpOverrideSync === 'function') {
                root.applyKangarooDpOverrideSync();
            } else if (root && typeof root.broadcastWorkerConfig === 'function' && root.isRunning) {
                root.broadcastWorkerConfig();
            }
            renderDpPlanner();
            if (root && typeof root.showToast === 'function') {
                root.showToast('🔄 KANGAROO_DP_OVERRIDE temizlendi; K-duyarlı otomatik DP aktif.');
            }
        });

        document.getElementById('btnBayesApplyCfg').addEventListener('click', function () {
            const t = getCurrentTargetInfo();
            tracker.configure(t.id, {
                mode: document.getElementById('bayesCfgMode').value,
                bits: Number(document.getElementById('bayesCfgBits').value),
                seed: Number(document.getElementById('bayesCfgSeed').value),
                antiHerding: document.getElementById('bayesCfgAntiHerding').checked,
                preferMsb9Zero: document.getElementById('bayesCfgMsb9Zero').checked
            });
            refreshModal();
            if (root && typeof root.showToast === 'function') {
                root.showToast('🧩 Bayezyen / Feistel ayarları güncellendi.');
            }
        });

        document.getElementById('btnBayesActivateRegime').addEventListener('click', function () {
            if (root && typeof root.setSliderRegime === 'function') {
                root.setSliderRegime('FEISTEL', false, true);
            }
            refreshModal();
        });

        document.getElementById('btnBayesOptimal71').addEventListener('click', function () {
            const t = getCurrentTargetInfo();
            tracker.configure(t.id, {
                mode: 'HYBRID_2ADIC_FEISTEL',
                bits: 14,
                antiHerding: true,
                preferMsb9Zero: false
            });
            if (root && typeof root.setSliderRegime === 'function') {
                root.setSliderRegime('FEISTEL', false, true);
            }
            refreshModal();
            if (root && typeof root.showToast === 'function') {
                root.showToast(`🏆 #${t.id} Optimal Strateji uygulandı: Hibrit Feistel (16.384 blok), Anti-Herding AÇIK, MSB-9 önyargısı KAPALI.`);
            }
        });

        document.querySelectorAll('.btnBayesPresetExt').forEach(btn => {
            btn.addEventListener('click', function () {
                const lo = Number(this.dataset.lo);
                const hi = Number(this.dataset.hi);
                document.getElementById('bayesExtMin').value = String(lo);
                document.getElementById('bayesExtMax').value = String(hi);
                const t = getCurrentTargetInfo();
                const cnt = tracker.markExternalRange(t.id, lo, hi, 2);
                refreshModal();
                if (root && typeof root.showToast === 'function') {
                    root.showToast(`🎯 #${t.id} için %${lo}–%${hi} aralığı (${cnt} blok) harici elenen olarak işaretlendi.`);
                }
            });
        });

        let gpuTuneBusy = false;
        document.getElementById('btnGpuAutoTune').addEventListener('click', async function () {
            const statusEl = document.getElementById('gpuAutoTuneStatus');
            const gpu = root && root.siriusWebGpu;
            const selEl = document.getElementById('gpuIntensitySelect');
            if (!gpu || !gpu.ready) {
                statusEl.style.display = 'block';
                statusEl.textContent = '⚠️ WebGPU motoru henüz hazır değil. Önce ana ekrandan GPU modunu açıp taramayı başlatın.';
                return;
            }
            if (!gpu.running) {
                statusEl.style.display = 'block';
                statusEl.textContent = 'ℹ️ Canlı hız ölçümü için önce taramayı başlatın, ardından ⚡ GPU Oto-Tuner butonuna basın.';
                return;
            }
            if (gpuTuneBusy) return;
            gpuTuneBusy = true;
            const btn = this;
            btn.disabled = true;
            btn.textContent = '⏳ Ölçülüyor...';
            statusEl.style.display = 'block';

            const origLevel = selEl ? selEl.value : 'MEDIUM';
            const levels = ['LOW', 'MEDIUM', 'HIGH', 'ULTRA'];
            const results = [];
            let aborted = false;
            try {
                for (let i = 0; i < levels.length; i++) {
                    if (!gpu.running) { aborted = true; break; }
                    const lvl = levels[i];
                    statusEl.textContent = `⚡ GPU Oto-Tuner: ${lvl} seviyesi test ediliyor (${i + 1}/${levels.length})...`;
                    if (selEl) {
                        selEl.value = lvl;
                        if (typeof root.onGpuIntensityChange === 'function') {
                            root.onGpuIntensityChange();
                        } else {
                            gpu.setIntensity(lvl);
                        }
                    } else {
                        gpu.setIntensity(lvl);
                    }
                    // 700ms ısınma + 1100ms örnekleme
                    await new Promise(r => setTimeout(r, 700));
                    if (!gpu.running) { aborted = true; break; }
                    let sumSpd = 0, samples = 0;
                    for (let s = 0; s < 5; s++) {
                        await new Promise(r => setTimeout(r, 220));
                        if (!gpu.running) { aborted = true; break; }
                        const sp = Number(gpu.gpuSpeed) || 0;
                        if (sp > 0) { sumSpd += sp; samples++; }
                    }
                    if (aborted) break;
                    const avg = samples > 0 ? (sumSpd / samples) : 0;
                    results.push({ lvl, avg });
                }
                if (aborted || results.length === 0) {
                    if (selEl) selEl.value = origLevel;
                    if (typeof root.onGpuIntensityChange === 'function') root.onGpuIntensityChange();
                    else gpu.setIntensity(origLevel);
                    statusEl.textContent = `⏹️ GPU Oto-Tuner durduruldu (önceki ayar ${origLevel} korundu).`;
                    return;
                }
                results.sort((a, b) => b.avg - a.avg);
                const best = results[0] || { lvl: 'MEDIUM', avg: 0 };
                if (selEl) {
                    selEl.value = best.lvl;
                    if (typeof root.onGpuIntensityChange === 'function') {
                        root.onGpuIntensityChange();
                    } else {
                        gpu.setIntensity(best.lvl);
                    }
                } else {
                    gpu.setIntensity(best.lvl);
                }
                const fmt = (v) => v >= 1e6 ? `${(v / 1e6).toFixed(2)} M/s` : `${(v / 1e3).toFixed(1)} K/s`;
                const summary = results.map(r => `${r.lvl}:${fmt(r.avg)}`).join(' | ');
                statusEl.textContent = `✅ En Hızlı Ayar: ${best.lvl} (${fmt(best.avg)}) — [${summary}]`;
                if (root && typeof root.showToast === 'function') {
                    root.showToast(`⚡ GPU Oto-Tuner tamamlandı! En hızlı seviye: ${best.lvl} (${fmt(best.avg)})`);
                }
            } catch (err) {
                statusEl.textContent = '⚠️ Oto-Tuner hatası: ' + (err && err.message ? err.message : String(err));
            } finally {
                gpuTuneBusy = false;
                btn.disabled = false;
                btn.textContent = '⚡ GPU Oto-Tuner';
            }
        });

        document.getElementById('btnBayesMarkExt').addEventListener('click', function () {
            const t = getCurrentTargetInfo();
            const lo = Number(document.getElementById('bayesExtMin').value);
            const hi = Number(document.getElementById('bayesExtMax').value);
            const cnt = tracker.markExternalRange(t.id, lo, hi, 2);
            refreshModal();
            if (root && typeof root.showToast === 'function') {
                root.showToast(`🎯 #${t.id} için ${cnt} blok harici elenmiş (%${lo}–%${hi}) olarak işaretlendi.`);
            }
        });

        document.getElementById('btnBayesClearExt').addEventListener('click', function () {
            const t = getCurrentTargetInfo();
            const lo = Number(document.getElementById('bayesExtMin').value);
            const hi = Number(document.getElementById('bayesExtMax').value);
            const cnt = tracker.markExternalRange(t.id, lo, hi, 0);
            refreshModal();
            if (root && typeof root.showToast === 'function') {
                root.showToast(`🔓 #${t.id} için ${cnt} blok yeniden taramaya açıldı.`);
            }
        });

        document.getElementById('btnBayesExport').addEventListener('click', function () {
            const t = getCurrentTargetInfo();
            const txt = tracker.exportJSON(t.id);
            if (navigator.clipboard && navigator.clipboard.writeText) {
                navigator.clipboard.writeText(txt).catch(() => {});
            }
            const blob = new Blob([txt], { type: 'application/json' });
            const url = URL.createObjectURL(blob);
            const a = document.createElement('a');
            a.href = url;
            a.download = `bayesian_map_puzzle_${t.id}.json`;
            a.click();
            setTimeout(() => URL.revokeObjectURL(url), 1000);
        });

        document.getElementById('btnBayesImport').addEventListener('click', function () {
            const t = getCurrentTargetInfo();
            const fileInput = document.createElement('input');
            fileInput.type = 'file';
            fileInput.accept = '.json,application/json';
            fileInput.onchange = function () {
                const f = fileInput.files && fileInput.files[0];
                if (!f) return;
                const reader = new FileReader();
                reader.onload = function () {
                    try {
                        tracker.importJSON(t.id, String(reader.result || ''));
                        refreshModal();
                        if (root && typeof root.showToast === 'function') {
                            root.showToast(`📥 Bulmaca #${t.id} Bayezyen haritası içe aktarıldı.`);
                        }
                    } catch (err) {
                        if (typeof alert === 'function') alert('Geçersiz JSON: ' + err.message);
                    }
                };
                reader.readAsText(f);
            };
            fileInput.click();
        });

        document.getElementById('btnBayesReset').addEventListener('click', function () {
            const t = getCurrentTargetInfo();
            tracker.resetPuzzle(t.id, false);
            refreshModal();
            if (root && typeof root.showToast === 'function') {
                root.showToast(`🔄 Bulmaca #${t.id} Bayezyen haritası sıfırlandı.`);
            }
        });

        const solvedPinsChk = document.getElementById('bayesShowSolvedPins');
        if (solvedPinsChk) {
            solvedPinsChk.addEventListener('change', refreshModal);
        }

        const canvas = document.getElementById('bayesHeatmapCanvas');
        function hitTestBlock(evt) {
            const t = getCurrentTargetInfo();
            const state = tracker.getPuzzleState(t.id);
            const N = state.totalBlocks;
            const cols = state.bits === 8 ? 32 : (state.bits === 10 ? 64 : (state.bits === 12 ? 128 : 256));
            const rows = N / cols;
            const rect = canvas.getBoundingClientRect();
            const rx = Math.max(0, Math.min(0.999999, (evt.clientX - rect.left) / rect.width));
            const ry = Math.max(0, Math.min(0.999999, (evt.clientY - rect.top) / rect.height));
            const col = Math.floor(rx * cols);
            const row = Math.floor(ry * rows);
            return { t, state, blockId: row * cols + col };
        }

        canvas.addEventListener('mousemove', function (evt) {
            const hit = hitTestBlock(evt);
            const N = hit.state.totalBlocks;
            const st = hit.state.status[hit.blockId];
            const stName = st === 1 ? 'Yerel Taranmış' : (st === 2 ? 'Harici Elenen' : (st === 3 ? 'Aktif Blok' : 'Açık (Taranmamış)'));
            const p0 = ((hit.blockId / N) * 100).toFixed(3);
            const p1 = (((hit.blockId + 1) / N) * 100).toFixed(3);
            const nearSolved = SOLVED_PUZZLE_POSITIONS.filter(([, pct]) => {
                const sb = Math.min(N - 1, Math.floor((pct / 100) * N));
                return Math.abs(sb - hit.blockId) <= (N >= 4096 ? 1 : 0);
            });
            const solvedTag = nearSolved.length > 0
                ? ' | ★ Çözülen: ' + nearSolved.map(([id, pct]) => `#${id} (%${pct.toFixed(2)})`).join(', ')
                : '';
            document.getElementById('bayesCanvasHover').textContent = `Blok #${hit.blockId} / ${N} | %${p0} – %${p1} | Durum: ${stName}${solvedTag}`;
        });

        canvas.addEventListener('click', function (evt) {
            const hit = hitTestBlock(evt);
            if (evt.shiftKey) {
                tracker.toggleBlock(hit.t.id, hit.blockId);
            } else {
                const part = (root && typeof root.getTabPartitionBounds === 'function') ? root.getTabPartitionBounds() : null;
                const claim = tracker.claimSpecificBlock(hit.t.id, hit.blockId, {
                    partMinStep: part ? part.partMinStep : 0n,
                    partMaxStep: part ? part.partMaxStep : 1000000000000n
                });
                applyBlockToSliderUI(claim);
            }
            refreshModal();
        });

        canvas.addEventListener('contextmenu', function (evt) {
            evt.preventDefault();
            const hit = hitTestBlock(evt);
            tracker.toggleBlock(hit.t.id, hit.blockId);
            refreshModal();
        });

        return modal;
    }

    function drawHeatmap(state) {
        const solvedPinsChk = document.getElementById('bayesShowSolvedPins');
        if (solvedPinsChk) {
            solvedPinsChk.addEventListener('change', refreshModal);
        }

        const canvas = document.getElementById('bayesHeatmapCanvas');
        if (!canvas) return;
        const ctx = canvas.getContext('2d');
        const N = state.totalBlocks;
        const cols = state.bits === 8 ? 32 : (state.bits === 10 ? 64 : (state.bits === 12 ? 128 : 256));
        const rows = N / cols;
        const cw = canvas.width / cols;
        const ch = canvas.height / rows;

        ctx.fillStyle = '#090f1f';
        ctx.fillRect(0, 0, canvas.width, canvas.height);

        const palette = {
            0: '#1e293b', // Acik
            1: '#10b981', // Yerel taranmis
            2: '#ef4444', // Harici elenmis
            3: '#fbbf24'  // Aktif
        };

        for (let i = 0; i < N; i++) {
            const c = i % cols;
            const r = Math.floor(i / cols);
            ctx.fillStyle = palette[state.status[i]] || palette[0];
            ctx.fillRect(c * cw + 0.4, r * ch + 0.4, Math.max(1, cw - 0.8), Math.max(1, ch - 0.8));
        }

        const showPinsEl = document.getElementById('bayesShowSolvedPins');
        if (!showPinsEl || showPinsEl.checked) {
            for (let k = 0; k < SOLVED_PUZZLE_POSITIONS.length; k++) {
                const pct = SOLVED_PUZZLE_POSITIONS[k][1];
                const blk = Math.min(N - 1, Math.floor((pct / 100) * N));
                const c = blk % cols;
                const r = Math.floor(blk / cols);
                const cx = c * cw + cw * 0.5;
                const cy = r * ch + ch * 0.5;
                ctx.beginPath();
                ctx.arc(cx, cy, 4.2, 0, Math.PI * 2);
                ctx.fillStyle = 'rgba(236, 72, 153, 0.35)';
                ctx.fill();
                ctx.beginPath();
                ctx.arc(cx, cy, 2.4, 0, Math.PI * 2);
                ctx.fillStyle = '#ec4899';
                ctx.fill();
                ctx.lineWidth = 0.9;
                ctx.strokeStyle = '#ffffff';
                ctx.stroke();
            }
        }
    }

    function refreshModal() {
        const modal = document.getElementById('siriusBayesianModal');
        if (!modal || modal.style.display === 'none') return;
        const t = getCurrentTargetInfo();
        const state = tracker.getPuzzleState(t.id);
        const st = tracker.getStats(t.id);

        document.getElementById('bayesModalTargetLbl').textContent =
            `Hedef Bulmaca: #${t.id}${t.reward ? ' (' + t.reward + ')' : ''} • Tur (Epoch): #${st.epoch} • Kalan: ${st.remainingBlocks}/${st.totalBlocks} blok`;

        const multTxt = st.densityMultiplier >= 1e6 ? '∞' : `${st.densityMultiplier.toFixed(4)}×`;
        const extRatio = st.externalExcluded / st.totalBlocks;
        const trueExtMult = extRatio < 1 ? (1 / (1 - extRatio)) : st.totalBlocks;
        const kpis = [
            { l: 'Yerel Ziyaret', v: `${st.localScanned} / ${st.totalBlocks}`, c: '#34d399' },
            { l: 'Harici Elenen', v: `${st.externalExcluded}`, c: '#f87171' },
            { l: 'Blok Kapsama', v: `%${st.coveragePct.toFixed(2)}`, c: '#38bdf8' },
            { l: 'Ziyaret Çarpanı', v: multTxt, c: '#fbbf24' },
            { l: 'Kurtarılan Çakışma', v: `${st.collisionsSaved.toFixed(1)} blok`, c: '#a78bfa' }
        ];
        document.getElementById('bayesKpiGrid').innerHTML = kpis.map(k =>
            `<div style="background:#131c31;border:1px solid #1e293b;border-radius:8px;padding:8px 10px;">
               <div style="font-size:10.5px;color:#94a3b8;text-transform:uppercase;">${k.l}</div>
               <div style="font-size:15px;font-weight:700;color:${k.c};margin-top:2px;">${k.v}</div>
             </div>`
        ).join('');

        const fTxt = document.getElementById('bayesFormulaText');
        if (fTxt) {
            fTxt.innerHTML = `📐 <b>P = S / (N - E)</b> • Gerçek Harici Eleme Çarpanı: <b style="color:#34d399;">${trueExtMult.toFixed(4)}×</b> (Harici: %${(extRatio * 100).toFixed(2)} • Not: Yerel ziyaretler bloğun alt penceresini tarar)`;
        }
        const actBtn = document.getElementById('btnBayesActivateRegime');
        if (actBtn) {
            const isFeistelOn = Boolean(root && root.autoSliderRegime === 'FEISTEL');
            actBtn.textContent = isFeistelOn ? '✅ Feistel Rejimi Aktif' : '🧩 Feistel Rejimini Aç';
            actBtn.style.background = isFeistelOn ? '#059669' : '#7c3aed';
        }

        document.getElementById('bayesCfgMode').value = state.mode;
        document.getElementById('bayesCfgBits').value = String(state.bits);
        document.getElementById('bayesCfgSeed').value = String(state.seed);
        document.getElementById('bayesCfgAntiHerding').checked = Boolean(state.antiHerding);
        const msb9El = document.getElementById('bayesCfgMsb9Zero');
        if (msb9El) msb9El.checked = Boolean(state.preferMsb9Zero);

        drawHeatmap(state);
        if (activeModalTab === 'DP_PLANNER') renderDpPlanner();
    }

    function openModal() {
        const modal = ensureModalDOM();
        if (!modal) return;
        modal.style.display = 'flex';
        refreshModal();
    }

    function openDpPlannerModal() {
        const modal = ensureModalDOM();
        if (!modal) return;
        modal.style.display = 'flex';
        setModalTab('DP_PLANNER');
    }

    function closeModal() {
        const modal = document.getElementById('siriusBayesianModal');
        if (modal) modal.style.display = 'none';
    }

    return {
        ZeroCollisionDistributor,
        BayesianSpaceTracker,
        tracker,
        getPuzzleState: (id, bits) => tracker.getPuzzleState(id, bits),
        getStats: (id) => tracker.getStats(id),
        markBlockScanned: (id, blockId) => tracker.markBlockScanned(id, blockId),
        claimNextBlock: (id, opts) => tracker.claimNextBlock(id, opts),
        claimSpecificBlock: (id, blockId, opts) => tracker.claimSpecificBlock(id, blockId, opts),
        markExternalRange: (id, lo, hi, st) => tracker.markExternalRange(id, lo, hi, st),
        toggleBlock: (id, blockId) => tracker.toggleBlock(id, blockId),
        configure: (id, cfg) => tracker.configure(id, cfg),
        resetPuzzle: (id, keepExt) => tracker.resetPuzzle(id, keepExt),
        exportJSON: (id) => tracker.exportJSON(id),
        importJSON: (id, s) => tracker.importJSON(id, s),
        openModal,
        openDpPlannerModal,
        closeModal,
        refreshModal
    };
});
