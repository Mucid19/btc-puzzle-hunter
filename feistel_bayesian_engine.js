/* ============================================================================
 * SiriuS Feistel / 2-Adik (%0 Cakismali) Blok Dagiticisi & Harita Modali
 * ============================================================================
 * - Sifir dis bagimlilik, tarayici (window.SiriusFeistelBayesian) ve Node.js UMD.
 * - Dengeli Feistel + 2-Adik Van der Corput / Steinhaus / Hilbert bijeksiyonu.
 * - Yeni daraltilmis pencere (1 dk / Oto Bitince Zipla) sistemiyle tam uyumlu.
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
            root.closeBayesianTrackerModal = api.closeModal;
            root.refreshBayesianTrackerModal = api.refreshModal;
        }
    }
})(typeof globalThis !== 'undefined' ? globalThis : (typeof window !== 'undefined' ? window : this), function (root) {
    'use strict';

    const VALID_BITS = [8, 10, 12, 14];
    const AUTO_ROTATE_MODES = ['PRIME_WEYL', 'HYBRID_2ADIC_FEISTEL', 'HILBERT_2ADIC', 'FEISTEL', 'VDC2'];
    const VALID_MODES = ['AUTO', 'HYBRID_2ADIC_FEISTEL', 'PRIME_WEYL', 'HILBERT_2ADIC', 'FEISTEL', 'VDC2'];
    const MODE_SHORT_LABELS = {
        PRIME_WEYL: 'Altın Asal',
        HYBRID_2ADIC_FEISTEL: '2-Adik+Feistel',
        HILBERT_2ADIC: 'Hilbert 2D',
        FEISTEL: 'Feistel',
        VDC2: 'Van der Corput'
    };
    const GOLDEN_PRIMES = { 8: 157, 10: 631, 12: 2531, 14: 10133 };
    const SOLVED_PUZZLE_POSITIONS = [[30,92.4414],[31,95.8002],[32,44.0511],[33,66.1814],[34,64.5306],[35,17.0723],[36,23.3646],[37,45.8852],[38,6.9359],[39,17.7705],[40,82.5631],[41,32.6273],[42,31.6664],[43,68.4796],[44,75.1319],[45,13.6667],[46,46.1122],[47,70.0566],[48,35.8607],[49,45.3482],[50,8.5604],[51,82.8555],[52,87.25],[53,50.184],[54,10.7387],[55,66.7854],[56,22.7317],[57,91.8545],[58,38.7617],[59,82.1704],[60,96.8983],[61,23.6674],[62,69.4986],[63,95.0096],[64,92.9844],[65,65.7115],[66,25.6217],[67,79.7837],[68,49.0089],[69,0.7205],[70,64.3984],[75,19.3169],[80,82.8929],[85,9.0344],[90,40.2349],[95,28.8725],[100,36.9812],[105,43.3914],[110,67.979],[115,51.4942],[120,38.3274],[125,77.032],[130,62.1997],[135,71.2132]];
    const DEFAULT_BITS = 10; // 1024 blok
    const DEFAULT_MODE = 'AUTO';
    const DEFAULT_SEED = 0x51A105;

    function generateRandomSeed() {
        try {
            if (root && root.crypto && typeof root.crypto.getRandomValues === 'function') {
                const a = new Uint32Array(1);
                root.crypto.getRandomValues(a);
                return (a[0] || DEFAULT_SEED) >>> 0;
            }
        } catch (_) {}
        return ((Math.floor(Math.random() * 0xFFFFFFFE) + 1) >>> 0);
    }

    function resolveEffectiveMode(mode, epoch) {
        if (mode === 'AUTO') {
            return AUTO_ROTATE_MODES[(Math.max(1, Number(epoch) || 1) - 1) % AUTO_ROTATE_MODES.length];
        }
        return mode;
    }
    const STORAGE_PREFIX = 'SIRIUS_BAYESIAN_MAP_V1_';

    const memoryStorage = new Map();

    function isSolvedPuzzleId(puzzleId) {
        try {
            const raw = String(puzzleId || '').trim();
            if (!raw || raw.toLowerCase() === 'ilave') return false;
            const n = parseInt(raw, 10);
            if (!Number.isFinite(n) || n < 1) return false;
            if (root && Array.isArray(root.ALL_PUZZLES)) {
                const pz = root.ALL_PUZZLES.find(p => Number(p.id) === n);
                if (pz && String(pz.status || '').toUpperCase() === 'SOLVED') return true;
            }
            return (n <= 70) || (n <= 135 && n % 5 === 0);
        } catch (_) {
            return false;
        }
    }

    function storageGet(key) {
        try {
            if (root && root.localStorage) return root.localStorage.getItem(key);
        } catch (_) {}
        return memoryStorage.has(key) ? memoryStorage.get(key) : null;
    }

    function storageSet(key, val) {
        try {
            if (root && root.localStorage) {
                root.localStorage.setItem(key, val);
                return;
            }
        } catch (_) {}
        memoryStorage.set(key, String(val));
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
        const n = Number(seed);
        return Number.isFinite(n) ? (n >>> 0) : DEFAULT_SEED;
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

            if (m === 'FEISTEL') return this.feistelPermute(idx, b, s);
            if (m === 'VDC2') return (this.reverseBits(idx, b) ^ (s & mask)) & mask;
            if (m === 'PRIME_WEYL') {
                const gp = GOLDEN_PRIMES[b] || 631;
                return ((Math.imul(idx, gp) + s) >>> 0) & mask;
            }
            if (m === 'HILBERT_2ADIC') {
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
            const vdc = this.reverseBits(idx, b);
            return this.feistelPermute(vdc, b, s);
        }
    };

    // ========================================================================
    // 2. LOCAL BLOCK TRACKER (%0 Cakismali Yerel Blok Takibi)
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
            if (this.activeBitsByPuzzle.has(pid)) return this.activeBitsByPuzzle.get(pid);
            if (isSolvedPuzzleId(pid)) {
                this.activeBitsByPuzzle.set(pid, DEFAULT_BITS);
                return DEFAULT_BITS;
            }
            const raw = storageGet(this._bitsPrefKey(pid));
            const b = normalizeBits(raw || DEFAULT_BITS);
            this.activeBitsByPuzzle.set(pid, b);
            return b;
        }

        _cleanLegacyStatus(statusArr) {
            for (let i = 0; i < statusArr.length; i++) {
                if (statusArr[i] === 2) statusArr[i] = 0;
            }
            return statusArr;
        }

        _saveState(state, skipMerge = false) {
            if (isSolvedPuzzleId(state.puzzleId)) return;
            const key = this._stateKey(state.puzzleId, state.bits);
            if (!skipMerge) {
                const existingRaw = storageGet(key);
                if (existingRaw) {
                    try {
                        const existing = JSON.parse(existingRaw);
                        if (existing && Number(existing.epoch) === state.epoch && existing.statusB64) {
                            const remoteStatus = decodeUint8Base64(existing.statusB64, state.totalBlocks);
                            for (let i = 0; i < state.totalBlocks; i++) {
                                if (state.status[i] === 0 && remoteStatus[i] === 1) {
                                    state.status[i] = 1;
                                }
                            }
                        }
                    } catch (_) {}
                }
            }
            const serialized = JSON.stringify({
                puzzleId: state.puzzleId,
                bits: state.bits,
                mode: state.mode,
                seed: state.seed,
                antiHerding: false,
                preferMsb9Zero: false,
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

            if (this.cache.has(cacheKey)) return this.cache.get(cacheKey);

            const key = this._stateKey(pid, bits);
            const raw = isSolvedPuzzleId(pid) ? null : storageGet(key);
            let state = null;
            if (raw) {
                try {
                    const parsed = JSON.parse(raw);
                    const statusArr = parsed.statusB64
                        ? this._cleanLegacyStatus(decodeUint8Base64(parsed.statusB64, totalBlocks))
                        : new Uint8Array(totalBlocks);
                    state = {
                        puzzleId: pid,
                        bits,
                        totalBlocks,
                        mode: normalizeMode(parsed.mode),
                        seed: normalizeSeed(parsed.seed),
                        antiHerding: false,
                        preferMsb9Zero: false,
                        epoch: Math.max(1, Number(parsed.epoch) || 1),
                        cursor: Math.max(0, Number(parsed.cursor) || 0) % totalBlocks,
                        tabCursors: (parsed.tabCursors && typeof parsed.tabCursors === 'object') ? parsed.tabCursors : {},
                        activeBlockId: (parsed.activeBlockId === null || parsed.activeBlockId === undefined)
                            ? null
                            : Math.max(0, Math.min(totalBlocks - 1, Number(parsed.activeBlockId))),
                        updatedAt: Number(parsed.updatedAt) || Date.now(),
                        status: statusArr
                    };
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
                    seed: generateRandomSeed(),
                    antiHerding: false,
                    preferMsb9Zero: false,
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
            let activeCount = 0;
            let remainingBlocks = 0;

            for (let i = 0; i < N; i++) {
                const s = state.status[i];
                if (s === 1) localScanned++;
                else if (s === 3) activeCount++;
                else remainingBlocks++;
            }

            const coverageRatio = localScanned / N;
            const coveragePct = coverageRatio * 100;
            const remainingRatio = (N - localScanned) / N;
            const densityMultiplier = remainingRatio > 0 ? (1 / remainingRatio) : N;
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
                antiHerding: false,
                preferMsb9Zero: false,
                epoch: state.epoch,
                cursor: state.cursor,
                activeBlockId: state.activeBlockId,
                localScanned,
                externalExcluded: 0,
                activeCount,
                remainingBlocks,
                eliminated: localScanned,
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
            state.status[id] = 1;
            if (state.activeBlockId === id) state.activeBlockId = null;
            this._saveState(state);
            return true;
        }

        _findCandidate(state, tabIndex, totalTabs) {
            const N = state.totalBlocks;
            const tTotal = Math.max(1, Number(totalTabs) || 1);
            const tIdx = ((Number(tabIndex) || 0) % tTotal + tTotal) % tTotal;
            const cursorKey = `${tTotal}:${tIdx}`;
            const startCursor = tTotal === 1
                ? state.cursor
                : (Number(state.tabCursors[cursorKey] ?? tIdx) % N);

            const epochSeed = (state.seed ^ Math.imul(Math.max(1, state.epoch) - 1, 0x9E3779B9)) >>> 0;
            const effMode = resolveEffectiveMode(state.mode, state.epoch);
            for (let attempt = 0; attempt < N; attempt++) {
                const step = (startCursor + attempt) % N;
                if (tTotal > 1 && (step % tTotal) !== tIdx) continue;
                const blockId = ZeroCollisionDistributor.mapStepToBlock(step, state.bits, effMode, epochSeed);
                if (state.status[blockId] !== 0) continue;
                return { blockId, nextCursor: (step + 1) % N, cursorKey };
            }
            return null;
        }

        _pickWithPriority(state, tabIndex, totalTabs) {
            return this._findCandidate(state, tabIndex, totalTabs);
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
                if (prev >= 0 && prev < N) state.status[prev] = 1;
                state.activeBlockId = null;
            }

            let wrappedEpoch = false;
            let pick = this._pickWithPriority(state, tabIndex, totalTabs);

            if (!pick) {
                let anyOpen = false;
                for (let i = 0; i < N; i++) {
                    if (state.status[i] === 0) {
                        anyOpen = true;
                        break;
                    }
                }
                if (!anyOpen || totalTabs === 1) {
                    for (let i = 0; i < N; i++) state.status[i] = 0;
                    state.epoch += 1;
                    state.cursor = 0;
                    state.tabCursors = {};
                    wrappedEpoch = true;
                    pick = this._pickWithPriority(state, tabIndex, totalTabs);
                } else {
                    pick = this._pickWithPriority(state, 0, 1);
                    if (!pick) {
                        for (let i = 0; i < N; i++) state.status[i] = 0;
                        state.epoch += 1;
                        state.cursor = 0;
                        state.tabCursors = {};
                        wrappedEpoch = true;
                        pick = this._pickWithPriority(state, tabIndex, totalTabs);
                    }
                }
            }

            const chosenId = pick ? pick.blockId : 0;
            if (pick) {
                if (totalTabs === 1) {
                    state.cursor = pick.nextCursor;
                } else {
                    state.tabCursors[pick.cursorKey] = pick.nextCursor;
                    state.cursor = pick.nextCursor;
                }
            }

            state.status[chosenId] = 3;
            state.activeBlockId = chosenId;
            this._saveState(state);

            const bounds = this.blockToSteps(chosenId, N, partMinStep, partMaxStep);
            return {
                blockId: chosenId,
                totalBlocks: N,
                epoch: state.epoch,
                seed: state.seed,
                minStep: bounds.minStep,
                maxStep: bounds.maxStep,
                pctMin: (chosenId / N) * 100,
                pctMax: ((chosenId + 1) / N) * 100,
                wrappedEpoch,
                stats: this.getStats(puzzleId)
            };
        }

        blockToSteps(blockId, totalBlocks, partMinStep, partMaxStep) {
            const pMin = typeof partMinStep === 'bigint' ? partMinStep : BigInt(partMinStep ?? 0);
            const pMax = typeof partMaxStep === 'bigint' ? partMaxStep : BigInt(partMaxStep ?? 1000000000000n);
            const partSpan = pMax > pMin ? (pMax - pMin) : 1n;
            const N = BigInt(totalBlocks);
            const b = BigInt(blockId);

            const minStep = pMin + (partSpan * b) / N;
            let maxStep = pMin + (partSpan * (b + 1n)) / N;
            if (maxStep <= minStep) maxStep = minStep + 1n;
            if (maxStep > pMax) maxStep = pMax;
            return { minStep, maxStep };
        }

        claimSpecificBlock(puzzleId, blockId, opts = {}) {
            const state = this.getPuzzleState(puzzleId);
            const N = state.totalBlocks;
            const id = Math.max(0, Math.min(N - 1, Number(blockId) || 0));
            if (state.activeBlockId !== null && state.activeBlockId !== id) {
                const prev = state.activeBlockId;
                if (state.status[prev] === 3) state.status[prev] = 1;
            }
            state.status[id] = 3;
            state.activeBlockId = id;
            this._saveState(state);
            const bounds = this.blockToSteps(id, N, opts.partMinStep ?? 0n, opts.partMaxStep ?? 1000000000000n);
            return {
                blockId: id,
                totalBlocks: N,
                epoch: state.epoch,
                seed: state.seed,
                minStep: bounds.minStep,
                maxStep: bounds.maxStep,
                pctMin: (id / N) * 100,
                pctMax: ((id + 1) / N) * 100,
                wrappedEpoch: false,
                stats: this.getStats(puzzleId)
            };
        }

        toggleBlock(puzzleId, blockId) {
            const state = this.getPuzzleState(puzzleId);
            const id = Number(blockId);
            if (!Number.isInteger(id) || id < 0 || id >= state.totalBlocks) return null;
            const cur = state.status[id];
            const next = (cur === 1 || cur === 2) ? 0 : 1;
            state.status[id] = next;
            if (state.activeBlockId === id) state.activeBlockId = null;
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
            state.antiHerding = false;
            state.preferMsb9Zero = false;
            this._saveState(state);
            return this.getStats(pid);
        }

        resetPuzzle(puzzleId) {
            const state = this.getPuzzleState(puzzleId);
            for (let i = 0; i < state.totalBlocks; i++) state.status[i] = 0;
            state.epoch = 1;
            state.cursor = 0;
            state.seed = generateRandomSeed();
            state.tabCursors = {};
            state.activeBlockId = null;
            this._saveState(state, true);
            return this.getStats(puzzleId);
        }

        exportJSON(puzzleId) {
            const state = this.getPuzzleState(puzzleId);
            return JSON.stringify({
                version: 2,
                puzzleId: state.puzzleId,
                bits: state.bits,
                mode: state.mode,
                seed: state.seed,
                antiHerding: state.antiHerding,
                epoch: state.epoch,
                cursor: state.cursor,
                tabCursors: state.tabCursors,
                activeBlockId: state.activeBlockId,
                statusB64: encodeUint8Base64(state.status)
            }, null, 2);
        }

        importJSON(puzzleId, jsonStr) {
            const parsed = JSON.parse(jsonStr);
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
                preferMsb9Zero: false,
                epoch: Math.max(1, Number(parsed.epoch) || 1),
                cursor: Math.max(0, Number(parsed.cursor) || 0) % totalBlocks,
                tabCursors: (parsed.tabCursors && typeof parsed.tabCursors === 'object') ? parsed.tabCursors : {},
                activeBlockId: (parsed.activeBlockId === null || parsed.activeBlockId === undefined)
                    ? null
                    : Math.max(0, Math.min(totalBlocks - 1, Number(parsed.activeBlockId))),
                updatedAt: Date.now(),
                status: this._cleanLegacyStatus(decodeUint8Base64(String(parsed.statusB64 || ''), totalBlocks))
            };
            this.cache.set(`${pid}_b${bits}`, state);
            this.activeBitsByPuzzle.set(pid, bits);
            this._saveState(state, true);
            return this.getStats(pid);
        }
    }

    const tracker = new BayesianSpaceTracker();

    // ========================================================================
    // 3. YENİ DARALTILMIŞ SİSTEMLE UYUMLU BLOK HARİTASI MODALI
    // ========================================================================
    function getCurrentTargetInfo() {
        if (root && typeof root.getActiveTarget === 'function') {
            const t = root.getActiveTarget();
            if (t && t.id !== undefined) return t;
        }
        return { id: 71, reward: '7.1 BTC' };
    }

    function fmtShortDuration(sec) {
        if (!Number.isFinite(sec) || sec <= 0) return '—';
        if (sec < 60) return `${sec < 10 ? sec.toFixed(1) : Math.round(sec)} sn`;
        if (sec < 3600) return `${(sec / 60).toFixed(1)} dk`;
        if (sec < 86400) return `${(sec / 3600).toFixed(1)} sa`;
        const d = sec / 86400;
        if (d < 365) return `${d.toFixed(0)} gün`;
        const y = d / 365.25;
        return y < 1000 ? `${y.toFixed(1)} yıl` : `${y.toExponential(1)} yıl`;
    }

    function applyBlockToSliderUI(claim) {
        if (!root || !claim) return;
        if (typeof root.siriusJumpToFeistelBlock === 'function' && root.siriusJumpToFeistelBlock(claim)) {
            return;
        }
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
            if (typeof root.resetAutoFinishWindowProgress === 'function') root.resetAutoFinishWindowProgress();
            if (typeof root.updateAutoSliderUI === 'function') root.updateAutoSliderUI();
            if (typeof root.broadcastWorkerConfig === 'function' && root.isRunning) root.broadcastWorkerConfig(true);
        } catch (_) {}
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
<div style="background:#0f172a;color:#e2e8f0;border:1px solid #334155;border-radius:14px;max-width:860px;width:100%;max-height:92vh;overflow-y:auto;padding:16px;box-shadow:0 24px 60px rgba(0,0,0,0.65);font-family:system-ui,-apple-system,sans-serif;">
  <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;border-bottom:1px solid #1e293b;padding-bottom:10px;margin-bottom:12px;">
    <div>
      <div style="font-size:15.5px;font-weight:700;color:#a78bfa;">🗺️ Blok Haritası</div>
      <div id="bayesModalTargetLbl" style="font-size:11.5px;color:#94a3b8;margin-top:2px;">#71 • Tur #1</div>
    </div>
    <button type="button" id="btnBayesClose" style="background:#1e293b;color:#cbd5e1;border:1px solid #334155;border-radius:8px;padding:5px 11px;cursor:pointer;font-size:12px;font-weight:700;">✕ Kapat</button>
  </div>

  <div id="bayesWarnBanner" style="display:none;background:#451a03;border:1px solid #d97706;color:#fde68a;border-radius:8px;padding:6px 10px;margin-bottom:10px;font-size:11px;line-height:1.4;"></div>

  <div id="bayesKpiGrid" style="display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:6px;margin-bottom:12px;"></div>

  <div style="background:#090f1f;border:1px solid #1e293b;border-radius:10px;padding:10px;margin-bottom:12px;">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px;margin-bottom:6px;">
      <span style="font-size:12px;font-weight:600;color:#cbd5e1;">Isı Haritası <span style="color:#64748b;font-weight:400;">(Tık: zıpla · Sağ tık: işaretle)</span></span>
      <div style="display:flex;gap:10px;font-size:11px;color:#94a3b8;align-items:center;flex-wrap:wrap;">
        <span><span style="display:inline-block;width:9px;height:9px;background:#1e293b;border:1px solid #334155;vertical-align:middle;"></span> Açık</span>
        <span><span style="display:inline-block;width:9px;height:9px;background:#10b981;vertical-align:middle;"></span> <span id="bayesLegendScannedLbl">Taranan</span></span>
        <span><span style="display:inline-block;width:9px;height:9px;background:#fbbf24;vertical-align:middle;"></span> Aktif</span>
        <label style="display:inline-flex;align-items:center;gap:4px;cursor:pointer;color:#f472b6;font-weight:600;">
          <input id="bayesShowSolvedPins" type="checkbox" style="margin:0;cursor:pointer;">
          <span style="display:inline-block;width:7px;height:7px;border-radius:50%;background:#ec4899;border:1px solid #fff;"></span> Çözülen (54)
        </label>
      </div>
    </div>
    <canvas id="bayesHeatmapCanvas" width="640" height="256" style="width:100%;height:auto;border-radius:6px;cursor:crosshair;display:block;border:1px solid #1e293b;"></canvas>
    <div id="bayesCanvasHover" style="font-size:11px;color:#38bdf8;margin-top:6px;font-family:monospace;min-height:15px;">Blok üzerine gelin...</div>
  </div>

  <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:10px;">
    <div style="background:#131c31;border:1px solid #1e293b;border-radius:10px;padding:11px;">
      <div style="font-size:12px;font-weight:700;color:#38bdf8;margin-bottom:8px;">🧩 Dağıtıcı</div>
      <div style="display:flex;flex-direction:column;gap:7px;font-size:12px;">
        <label style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <span>Mod</span>
          <select id="bayesCfgMode" style="background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:4px 8px;font-size:11.5px;">
            <option value="AUTO">🎲 Otomatik (Tur Bazlı)</option>
            <option value="PRIME_WEYL">Altın Asal (Steinhaus)</option>
            <option value="HILBERT_2ADIC">Hilbert 2D</option>
            <option value="HYBRID_2ADIC_FEISTEL">2-Adik + Feistel</option>
            <option value="FEISTEL">Feistel (4-Tur)</option>
            <option value="VDC2">Van der Corput</option>
          </select>
        </label>
        <label style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <span>Blok</span>
          <select id="bayesCfgBits" style="background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:4px 8px;font-size:11.5px;">
            <option value="8">256 (b=8)</option>
            <option value="10">1.024 (b=10)</option>
            <option value="12">4.096 (b=12)</option>
            <option value="14">16.384 (b=14)</option>
          </select>
        </label>
        <label style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
          <span>Tohum</span>
          <input id="bayesCfgSeed" type="number" style="width:110px;background:#090f1f;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:4px 8px;font-family:monospace;font-size:11.5px;">
        </label>
        <div style="display:flex;gap:6px;margin-top:2px;">
          <button type="button" id="btnBayesApplyCfg" style="flex:1;background:#2563eb;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;font-size:11.5px;font-weight:600;">Uygula</button>
          <button type="button" id="btnBayesActivateRegime" style="flex:1;background:#7c3aed;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;font-size:11.5px;font-weight:600;">🧩 Feistel Aç</button>
        </div>
      </div>
    </div>

    <div style="background:#131c31;border:1px solid #1e293b;border-radius:10px;padding:11px;display:flex;flex-direction:column;justify-content:space-between;gap:8px;">
      <div>
        <div style="font-size:12px;font-weight:700;color:#34d399;margin-bottom:8px;">📐 Aktif Pencere &amp; Veri</div>
        <div id="bayesWindowMeta" style="display:flex;flex-direction:column;gap:5px;font-size:11.5px;font-family:monospace;color:#cbd5e1;"></div>
      </div>
      <div style="display:flex;gap:6px;border-top:1px solid #1e293b;padding-top:8px;">
        <button type="button" id="btnBayesExport" style="flex:1;background:#0f766e;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;font-size:11.5px;font-weight:600;">Dışa Aktar</button>
        <button type="button" id="btnBayesImport" style="flex:1;background:#1e3a8a;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;font-size:11.5px;font-weight:600;">İçe Aktar</button>
        <button type="button" id="btnBayesReset" style="flex:1;background:#7f1d1d;color:#fff;border:none;border-radius:6px;padding:6px 8px;cursor:pointer;font-size:11.5px;font-weight:600;">Sıfırla</button>
      </div>
    </div>
  </div>
</div>`;

        document.body.appendChild(modal);

        modal.addEventListener('click', function (e) {
            if (e.target === modal) closeModal();
        });
        document.getElementById('btnBayesClose').addEventListener('click', closeModal);

        document.getElementById('btnBayesApplyCfg').addEventListener('click', function () {
            const t = getCurrentTargetInfo();
            tracker.configure(t.id, {
                mode: document.getElementById('bayesCfgMode').value,
                bits: Number(document.getElementById('bayesCfgBits').value),
                seed: Number(document.getElementById('bayesCfgSeed').value)
            });
            refreshModal();
            if (root && typeof root.showToast === 'function') {
                root.showToast('🧩 Dağıtıcı ayarları güncellendi.');
            }
        });

        document.getElementById('btnBayesActivateRegime').addEventListener('click', function () {
            if (root && typeof root.setSliderRegime === 'function') {
                root.setSliderRegime('FEISTEL', false, null);
            }
            refreshModal();
        });

        document.getElementById('btnBayesExport').addEventListener('click', function () {
            const t = getCurrentTargetInfo();
            const txt = tracker.exportJSON(t.id);
            if (navigator.clipboard && navigator.clipboard.writeText) {
                navigator.clipboard.writeText(txt).catch(() => {});
            }
            const blob = new Blob([txt], { type: 'application/json' });
            const a = document.createElement('a');
            a.href = URL.createObjectURL(blob);
            a.download = `blok_haritasi_${t.id}.json`;
            a.click();
            URL.revokeObjectURL(a.href);
        });

        document.getElementById('btnBayesImport').addEventListener('click', function () {
            const t = getCurrentTargetInfo();
            const txt = typeof prompt === 'function' ? prompt(`#${t.id} JSON verisini yapıştırın:`) : null;
            if (!txt) return;
            try {
                tracker.importJSON(t.id, txt);
                refreshModal();
                if (root && typeof root.showToast === 'function') {
                    root.showToast(`📥 #${t.id} haritası içe aktarıldı.`);
                }
            } catch (err) {
                if (typeof alert === 'function') alert('Geçersiz JSON: ' + err.message);
            }
        });

        document.getElementById('btnBayesReset').addEventListener('click', function () {
            const t = getCurrentTargetInfo();
            tracker.resetPuzzle(t.id);
            refreshModal();
            if (root && typeof root.showToast === 'function') {
                root.showToast(`🔄 #${t.id} haritası sıfırlandı.`);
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
            const stName = st === 1 ? 'Taranan' : (st === 3 ? 'Aktif' : 'Açık');
            const p0 = ((hit.blockId / N) * 100).toFixed(3);
            const p1 = (((hit.blockId + 1) / N) * 100).toFixed(3);
            const showPins = Boolean(solvedPinsChk && solvedPinsChk.checked);
            const nearSolved = showPins ? SOLVED_PUZZLE_POSITIONS.filter(([, pct]) => {
                const sb = Math.min(N - 1, Math.floor((pct / 100) * N));
                return Math.abs(sb - hit.blockId) <= (N >= 4096 ? 1 : 0);
            }) : [];
            const solvedTag = nearSolved.length > 0
                ? ' · ★ ' + nearSolved.map(([id, pct]) => `#${id} (%${pct.toFixed(1)})`).join(', ')
                : '';
            document.getElementById('bayesCanvasHover').textContent = `Blok #${hit.blockId}/${N} · %${p0}–%${p1} · ${stName}${solvedTag}`;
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
            1: '#10b981', // Taranan
            3: '#fbbf24'  // Aktif
        };

        for (let i = 0; i < N; i++) {
            const c = i % cols;
            const r = Math.floor(i / cols);
            ctx.fillStyle = palette[state.status[i]] || palette[0];
            ctx.fillRect(c * cw + 0.4, r * ch + 0.4, Math.max(1, cw - 0.8), Math.max(1, ch - 0.8));
        }

        const showPinsEl = document.getElementById('bayesShowSolvedPins');
        if (showPinsEl && showPinsEl.checked) {
            for (let k = 0; k < SOLVED_PUZZLE_POSITIONS.length; k++) {
                const pct = SOLVED_PUZZLE_POSITIONS[k][1];
                const blk = Math.min(N - 1, Math.floor((pct / 100) * N));
                const c = blk % cols;
                const r = Math.floor(blk / cols);
                const cx = c * cw + cw * 0.5;
                const cy = r * ch + ch * 0.5;
                ctx.beginPath();
                ctx.arc(cx, cy, 4.0, 0, Math.PI * 2);
                ctx.fillStyle = 'rgba(236, 72, 153, 0.35)';
                ctx.fill();
                ctx.beginPath();
                ctx.arc(cx, cy, 2.2, 0, Math.PI * 2);
                ctx.fillStyle = '#ec4899';
                ctx.fill();
                ctx.lineWidth = 0.85;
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

        const effModeTag = (state.mode === 'AUTO') ? ` (${MODE_SHORT_LABELS[resolveEffectiveMode(state.mode, st.epoch)] || 'Oto'})` : '';
        document.getElementById('bayesModalTargetLbl').textContent =
            `#${t.id}${t.reward ? ' (' + t.reward + ')' : ''} • Tur #${st.epoch}${effModeTag} • Kalan ${st.remainingBlocks.toLocaleString('tr-TR')}/${st.totalBlocks.toLocaleString('tr-TR')}`;

        // Canli daraltilmis pencere ve Oto modu verilerini oku
        const est = (root && typeof root.estimateCurrentWindowFinishSec === 'function') ? root.estimateCurrentWindowFinishSec() : null;
        const isAutoFin = Boolean(root && typeof root.isAutoSliderOnFinishMode === 'function' && root.isAutoSliderOnFinishMode());
        const customT = (root && typeof root.getCustomAutoSliderMs === 'function') ? root.getCustomAutoSliderMs() : null;
        const bounds = (root && typeof root.getHexTargetBounds === 'function') ? root.getHexTargetBounds() : null;
        const totalBits = (bounds && bounds.total > 0n && typeof root._bigIntLog2Approx === 'function') ? root._bigIntLog2Approx(bounds.total + 1n) : 0;
        const blkBits = totalBits > 0 ? Math.max(0, totalBits - state.bits) : 0;
        const winBitsTxt = est ? `2^${est.log2W.toFixed(1)}` : '—';
        const etaTxt = est ? fmtShortDuration(est.estSec) : '—';
        const jumpTxt = isAutoFin ? `Oto · ~${etaTxt}` : (customT ? `${customT.val} ${customT.unitTxt}` : '—');

        const kpis = [
            { l: isAutoFin ? 'Taranan' : 'Ziyaret', v: `${st.localScanned.toLocaleString('tr-TR')} / ${st.totalBlocks.toLocaleString('tr-TR')}`, c: '#34d399' },
            { l: 'Kapsama', v: `%${st.coveragePct.toFixed(2)}`, c: '#38bdf8' },
            { l: 'Pencere', v: winBitsTxt, c: (est && blkBits > 0 && est.log2W > blkBits + 0.05) ? '#f59e0b' : '#a78bfa' },
            { l: 'Zıplama', v: jumpTxt, c: '#fbbf24' }
        ];
        const legLbl = document.getElementById('bayesLegendScannedLbl');
        if (legLbl) legLbl.textContent = isAutoFin ? 'Taranan' : 'Ziyaret';
        document.getElementById('bayesKpiGrid').innerHTML = kpis.map(k =>
            `<div style="background:#131c31;border:1px solid #1e293b;border-radius:7px;padding:4px 7px;line-height:1.25;min-width:0;overflow:hidden;" title="${k.l}: ${k.v}">
               <div style="font-size:9px;color:#94a3b8;text-transform:uppercase;">${k.l}</div>
               <div style="font-size:12.5px;font-weight:700;color:${k.c};margin-top:1px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">${k.v}</div>
             </div>`
        ).join('');

        const mapState = (root && typeof root.siriusGetSliderMapState === 'function') ? root.siriusGetSliderMapState() : null;
        const isFeistelOn = Boolean(mapState ? (mapState.autoSliderRegime === 'FEISTEL') : (root && root.autoSliderRegime === 'FEISTEL'));
        const actBtn = document.getElementById('btnBayesActivateRegime');
        if (actBtn) {
            actBtn.textContent = isFeistelOn ? '✅ Feistel Aktif' : '🧩 Feistel Aç';
            actBtn.style.background = isFeistelOn ? '#059669' : '#7c3aed';
        }

        const warnEl = document.getElementById('bayesWarnBanner');
        if (warnEl) {
            const warns = [];
            if (!isFeistelOn) warns.push('🧩 Blok takibi için <b>Feistel</b> rejimi aktif olmalı.');
            if (est && blkBits > 0 && est.log2W > blkBits + 0.05) {
                warns.push(`⚠️ Pencere (<b>2^${est.log2W.toFixed(1)}</b>) 1 bloktan (<b>2^${blkBits.toFixed(1)}</b>) büyük — bit daraltma (🎯) önerilir.`);
            }
            if (!isAutoFin) {
                warns.push('⏱️ Sabit zamanlayıcı aktif: blok tamamlanmadan zıplar. Tam tarama için sol panelden birimi <b>Oto</b> yapın.');
            }
            if (warns.length > 0) {
                warnEl.innerHTML = warns.join('<br>');
                warnEl.style.display = 'block';
            } else {
                warnEl.style.display = 'none';
            }
        }

        const metaEl = document.getElementById('bayesWindowMeta');
        if (metaEl) {
            let rangeTxt = 'Tam uzay';
            const sMinH = mapState ? mapState.sliderMinHex : (root && typeof root.sliderMinHex === 'bigint' ? root.sliderMinHex : null);
            const sMaxH = mapState ? mapState.sliderMaxHex : (root && typeof root.sliderMaxHex === 'bigint' ? root.sliderMaxHex : null);
            if (typeof sMinH === 'bigint' && typeof sMaxH === 'bigint') {
                const sH = sMinH.toString(16);
                const eH = sMaxH.toString(16);
                rangeTxt = `0x${sH.slice(0, 6)}.. – 0x${eH.slice(0, 6)}..`;
            }
            metaEl.innerHTML = [
                `<div style="display:flex;justify-content:space-between;"><span style="color:#94a3b8;">Aralık</span><span style="color:#38bdf8;">${rangeTxt}</span></div>`,
                `<div style="display:flex;justify-content:space-between;"><span style="color:#94a3b8;">1 Blok / Pencere</span><span>${blkBits > 0 ? '2^' + blkBits.toFixed(1) : '—'} / <b style="color:#a78bfa;">${winBitsTxt}</b></span></div>`,
                `<div style="display:flex;justify-content:space-between;"><span style="color:#94a3b8;">Önlenen Çakışma</span><span style="color:#34d399;">${st.collisionsSaved.toFixed(1)} blok (%0)</span></div>`,
                `<div style="display:flex;justify-content:space-between;"><span style="color:#94a3b8;">Aktif Blok</span><span style="color:#fbbf24;">${st.activeBlockId !== null ? '#' + st.activeBlockId : '—'}</span></div>`
            ].join('');
        }

        document.getElementById('bayesCfgMode').value = state.mode;
        document.getElementById('bayesCfgBits').value = String(state.bits);
        document.getElementById('bayesCfgSeed').value = String(state.seed);

        drawHeatmap(state);
    }

    function openModal() {
        const modal = ensureModalDOM();
        if (!modal) return;
        modal.style.display = 'flex';
        refreshModal();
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
        toggleBlock: (id, blockId) => tracker.toggleBlock(id, blockId),
        configure: (id, cfg) => tracker.configure(id, cfg),
        resetPuzzle: (id) => tracker.resetPuzzle(id),
        exportJSON: (id) => tracker.exportJSON(id),
        importJSON: (id, s) => tracker.importJSON(id, s),
        openModal,
        closeModal,
        refreshModal
    };
});
