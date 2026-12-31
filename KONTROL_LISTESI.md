# 🛸 X-FILES DOĞRULAMA DOSYASI — VAKA #X-3333M (`SiriuS v254`)

> **KURUM:** Federal Soruşturma Bürosu (FBI) — X-Files Şubesi (Bodrum Katı)  
> **KONU:** `btc-puzzle-hunter-main` GitHub Yayın Paketi Son Kontrol & Adli Bütünlük Raporu  
> **SÜRÜM:** SiriuS Secp256k1 Puzzle Hunter **v254** (`26B İkizkod (7+19 · 19×53=1.007 · H=503 · CRT-133 · 19T+7W)` + `7B Fano-Yıldız + 7B Fano-Tensör (4⁴×6³ + PG(2,2) Kayma) + 7B Fano Tohumu` + `Polaris-5S 14-Bit mad24 + Zero-Call 40-VGPR S4 + 24 w/CU Dalga-Rezonansı` + `Pontryagin / AM-GM Optimal Bang-Singular Sürü Kontrolü + W/16 Wild Bandı` + `Fused 2-Aşamalı Ping-Pong SOTA-160 + 64/batch Klon & OOB Tame Filtresi` + `Evrensel Tame-DP Havuzu S·T² = W` + `Çift-Yönlü WDDM 2.0 sn TDR Kalkanı` + `±J 4-Döngü Sürü Koruması & Kafessiz Sidon Sıçrama + HTTP/1.1` + `19B Lee-Kafes Yıldızı` + `4B Tensör-CRT Ekosistemi` + `Polaris-8W 2.15× Kanguru/Rho` + `Sidon-B2` + `NOVA-V2 WASM SIMD` + `WebGPU`)  
> **DURUM:** `AÇIK VAKA — YAYINA HAZIR (TAM SENKRONİZE & MÜHÜRLÜ)`  
> **RAPORTÖRLER:** Özel Ajan Fox Mulder *(Saha & Kriptanaliz)* · Özel Ajan Dana Scully, M.D. *(İstatistik & Doğrulama)*

---

> [!IMPORTANT]
> **"Gerçek Orada Bir Yerde..." — Ajan Mulder'ın Giriş Notu**  
> **`v254`** ile mevcut **4B**, **7B** ve **19B** motorlarının tamamı `%100` korunarak **`♊ 26B İkizkod (7+19)`** (`TWIN_26D_CODE` + `TWIN_26D` başlatma tohumu, `ratio = -13.0`) eklendi: 7 büyük + 19 orta/ince ölçekte asal modüllü $\mathbb{Z} = \Lambda_{53} \oplus \mathcal{S}_{26,1}$ yıldızı, Standart'ta **`19 × 53 = 1.007` (`H = 503 ≤ 512`, `%98,24` rekor K-önbellek doluluğu)** ve Mega-BSGS'de **`7 × 53 = 371` (`H = 185`, `%96,4`)** + kesin **Çift Modülüs `(7, 19)` CRT (`mod 133`) + 4-tur Feistel** makro-blok bijeksiyonu + Kanguru/Evrensel Tame-DP **`19T + 7W` ($\gcd(19,7)=1$)** çapraz kilit stratejisi. Sıfır OpenCL çekirdek değişikliğiyle (`v252` Polaris-5S `LDS=0 B / PrivSpill=0 B`) canlı RX 580 üzerinde tüm bijeksiyon kanıtları (`18/18` boyut `1..12.345`, `81.408` anahtarda `0` tekrar), `#71 MAX` **`488,79 Mkey/s`**, 12 canlı çözüm (`26B` + tüm motorlarda `26B` tohumu + `4B`/`7B Yıldız`/`7B Tensör`/`19B` regresyon) ve `--self-test` (`0,964 sn`) `%100` doğrulandı.

---

## 1. Adli Doğrulama Matrisi (Canlı Test Sonuçları)

| Kontrol Alanı | Kapsam | Sonuç | Kanıt / Not |
| :--- | :--- | :---: | :--- |
| **Python Sözdizimi (AST)** | `sirius_opencl_bridge.py` (`19.396` satır) | **1 / 1 GEÇTİ** | Sıfır sözdizimi hatası, harici pip bağımlılığı yok (`ctypes` + `OpenCL.dll`) |
| **JavaScript Motorları** | `alt_engines.js`, `feistel_bayesian_engine.js`, `kangaroo_engine.js`, `nova_wasm_engine.js`, `webgpu_engine.js`, `sw.js` | **6 / 6 GEÇTİ** | `vm.Script` tam ayrıştırma doğrulaması |
| **HTML Satır İçi `<script>`** | `index.html` (4 blok), `safe_sweep.html` (1 blok) | **5 / 5 GEÇTİ** | Tüm satır içi betikler hatasız derlendi |
| **JSON Veri Bütünlüğü** | `all_160_puzzles.json` (160: 83 Çözülü / 77 Açık), `solved_puzzles_data.json` (54), `manifest.json` (`v254`) | **3 / 3 GEÇTİ** | Şema ve sayı bütünlüğü tam |
| **HTML DOM `id` Benzersizliği** | `index.html` (112 ID), `safe_sweep.html` (46 ID) | **0 ÇAKIŞMA** | Çift `id` tespit edilmedi |
| **PWA & Varlık Zinciri** | `sw.js` (`btc-puzzle-v254-r8`), `manifest.json`, `index.html` `<script src>`, `BASLAT.bat` | **12 / 12 TAM** | Tüm ikon ve betikler mevcut; `/api/` yolları SW önbelleği dışında |
| **Canlı RX 580 `v254` 26B İkizkod (7+19)** | `ocl_twin26_block_permute` (`18/18` boyut `1..12.345`, `132/133/134/266/1330` sınırları dahil) + `Twin26DCodePlan` (`81.408` anahtar `0` tekrar, `75.001/75.001`) + canlı RX 580 `TWIN_26D_CODE` (`#30`, `#30+#31`, `#71 MAX`) + `TWIN_26D` tohum (`STD`/`QMC`/`BSGS 7×53`/`Kang 19T+7W`/`UTAME`) + `4B`/`7B Yıldız`/`7B Tensör`/`19B` regresyon + `--self-test` | **12/12 CANLI + 4/4 KANIT + SELF-TEST GEÇTİ** | `TWIN_26D_CODE`: `#30` `3,22 sn` (`26B`) / `1,30 sn` (`%50`), `#30+#31` `2,88 sn`, `#71 MAX` **`488,79 Mkey/s` (`19×53=1.007 · H=503`, `%98,24` K-önbellek)** · `TWIN_26D` tohum: `STD #30` `0,83 sn`, `QMC` `0,51 sn`, `BSGS 7×53 #35` `0,17 sn`, `Kang 19T+7W1+7W2 #35` `0,93 sn`, `UTAME #35` `0,72 sn` · `4B` (`1,58 sn`), `7B Yıldız` (`2,65 sn`), `7B Tensör` (`4,67 sn`), `19B` (`1,72 sn`) + `--self-test` (`0,964 sn`) + `dp_cache/` (`27` dosya) `%100` korundu |
| **Canlı RX 580 `v253` 7B Fano Ekosistemi** | 7B matematiksel bijeksiyon & 0% çakışma kanıtları (`ocl_fano7_block_permute` `14/14`, `Fano7DStarPlan` `51.840` `0` tekrar, `Fano7DTensorPlan` `12.288/12.288` $\mathrm{PG}(2,2)$ ters dönüşüm + `123.795` Torus+Kuyruk `0` tekrar + `build_7d_tensor_points` `55K` tam) + canlı RX 580 `FANO_7D_STAR` / `FANO_7D_TENSOR` (zorlamalı kuyruk dahil) / `FANO_7D` tohum (`STD`/`QMC`/`BSGS`/`Kang`/`UTAME`) + 4B/19B regresyon + `--self-test` | **15/15 CANLI + 6/6 KANIT + SELF-TEST GEÇTİ** | `FANO_7D_STAR`: `#30` `2,23 sn`, `#30+#31` `3,23 sn`, `#71 MAX` **`471,44 Mkey/s` (tepe `480,71`, `67×15`, `H=502`)** · `FANO_7D_TENSOR`: `#30` `2,02 sn`, zorlamalı $\Lambda_{15}$ kuyruk **`0,15 sn`**, `#71 MAX` **`471,51 Mkey/s` (tepe `483,69`, `4⁴×6³ = 55.296`)** · `FANO_7D` tohum: `STD #30` `0,94 sn`, `QMC` `1,02 sn`, `BSGS 25×15 #35` `0,15 sn`, `Kang 14T+7W #35` `0,78 sn`, `UTAME #35` `0,62 sn` · 4B (`1,15 sn`) + 19B (`1,26 sn`) + `--self-test` (`0,436 sn`) |
| **Canlı RX 580 `v252` Polaris-5S Standart Arama** | 9/9 çekirdek ISA röntgeni + zorlamalı Sentinel-4 (`0x02`/`0x03`) & Tur-76 `out2` kripto kanıtı (`single`/`chain`/`bloom_lean`) + 6 canlı `#30` çözümü (`Async`/`4B`/`19B`/`QMC`/`Bloom-Lean`/`Mask-Scan`) + temiz `A/B/B/A` donanım zamanlaması + canlı `#71 MAX` / `#71–#74` + `--self-test` | **9/9 ISA + 6/6 + A/B + SELF-TEST GEÇTİ** | 9/9 çekirdek `MaxWG=64, LDS=0 B, PrivSpill=0 B` · `A/B/B/A`: Tekil **`473,45 → 490,40 Mkey/s` (`+3,58%`, `S4 [52,19..52,20 ms]`)**, Zincir **`470,92 → 488,27 Mkey/s` (`+3,68%`)**, Bloom-Lean **`466,17 → 483,14 Mkey/s` (`+3,64%`)**, EC **`+7,03%`**, **`-%25` VRAM (`-906 MB`)** · Canlı `#71 MAX`: `NOVA 484,8` (`tepe 488,9`), `4B 483,9` (`tepe 487,0`), `19B 484,7` (`tepe 488,0`), `QMC 476,8` (`tepe 486,4 Mkey/s`) · `--self-test`: **`0,396 sn`** (`231,00 Mkey/s`) · `dp_cache/` (`27` dosya) `%100` korundu |
| **Canlı RX 580 `v251` AM-GM Bang-Singular** | 50b A/B (`M=65.536`, Soğuk/Sıcak/Doygun `dp=6`) + 5/5 AM-GM paketi (42b Soğuk, 46b Tame→DUAL `START_0`/`TENSOR_4D`/`LEE_19D`, 46b Wild→DUAL, Çoklu `UTAME_RHO`, `dp_cache/` koruması) + 4/4 Ping-Pong regresyon + `--self-test` | **5/5 + 4/4 + SELF-TEST GEÇTİ** | Soğuk: `50T/50W` `1,516` korundu · Sıcak (`0,63·√W`): **`0,729` (`-%26,4` vs `50T/50W`, `-%46,8` vs sabit `WILD`)** · Doygun: `0,358` (`0T/100W` özdeş) · `OOB = 0 / 27.153`, `202/202` kripto · `#140 MAX DUAL`: **`442,00 M/s`**, `WILD`: **`444,23 M/s`**, `UTAME_RHO`: **`441,48 M/s`**, `ULTRA`: **`409,42 M/s`** · `--self-test`: **`0,516 sn`** (`195,83 Mkey/s`) |
| **Canlı RX 580 `v250` Ping-Pong & OOB Filtresi** | `pp_desc` + `pp_asc` ISA röntgen + `1.048.576` adım bit-birebir + 34b `64/batch` respawn & OOB filtre + 40b 2-faz `%100 WILD` / `UTAME_RHO` / `KRONECKER` + `#140 ULTRA/MAX` + `--self-test` | **4/4 + LAB + SELF-TEST GEÇTİ** | `MaxWG=64, LDS=0 B, PrivSpill=0 B` · `1.045/1.045` DP bit-birebir · `OOB = 0 / 13.511` DP, `251` klon + `3` duvar yenilemesi sonrası **`202/202` kripto doğrulama** · `ULTRA`: **`371,95 M/s`** (`A/B +9,37%`), `MAX`: **`403,25 M/s`** (`tepe 437,62 M/s`), `UTAME_RHO`: **`398,50 M/s`** · `--self-test`: `1,246 sn` (`151,65 Mkey/s`) |
| **Canlı RX 580 `v249` Evrensel Tame-DP** | `#140` 256/256 Sidon-$B_2$ denklik + salt-okunur miras (`14.615` Tame) + 40b Çevrimdışı `TAME` (`pubHex` yok) → `%100 WILD` Çapraz-Hedef/Kaydıraç/Yoğunluk (`k1`, `k2` `[%15..%85]` `TENSOR_4D`) + 38b `DUAL+LEE_19D` + Çoklu `UTAME_RHO (%100 WILD)` + `#140 MAX` (`DUAL`/`WILD`/`UTAME_RHO`) + HTTP API & `--self-test` | **6/6 + SELF-TEST GEÇTİ** | `diff = 0` (`256/256`) · Miras `14.615` Tame (`245,2B` örtük tuzak) · `k1`: **`0,12 sn`** (`%100 WILD`, havuz korundu), `k2` kırpılmış: **`0,36 sn`** · 38b `LEE_19D`: `0,89 sn` · `UTAME_RHO %100 WILD`: **`0,24 sn`** · `#140 MAX`: **`386,62–434,64 Mstep/s`** (`DUAL`), **`387,51 Mstep/s`** (`WILD`), **`395,68 Mstep/s`** (`#140+#145 UTAME_RHO`, `0` TDR) · `--self-test`: `1,251 sn` (`149,47 Mkey/s`) |
| **Canlı RX 580 `v245` 4-Döngü & Uzun Yürüyüş** | `4/4` `polaris_kang3s_*` röntgen + `#35`/`#40` tüm 4 sıçrama + `RHO_SOTA_SHARED` (`7/7`) + `#140` `40k` adım/kanguru + `#140 MAX` + `HTTP/1.1` + `--self-test` | **100,0% DP KORUMA · 0 B TAŞMA** | `LDS=0 B, PrivSpill=0 B` · `EXP15 (Kronecker)` **`497,1 → 497,2 DP/ep (%100,0)`**, `SIDON_B2` **`499,1 → 498,3 (%99,8)`**, `200/200` geç-DP kripto doğrulama · `#140 MAX`: `434,54 Mstep/s` · `--self-test`: `0,474 sn` · `HTTP/1.1` tek soket |
| **Canlı RX 580 `v243` Başlatıcı Tohum** | `8` Standart (`#30`) + `7` Mega-BSGS (`#35`) + `7` Kanguru (`#35`) + 8 dosyada sıfır-iz denetimi + JS/HTML tam liste | **22/22 · 0 İZ GEÇTİ** | `TOTAL_LEFTOVERS = 0` · `stdBaseFocusSelect = 8`, `kangarooBaseStrategySelect = 7` · `--self-test` (`1,192 sn`) · `kangaroo_engine.js?v=v46` temiz `0n` varsayılan |
| **Canlı RX 580 `v242` 19B Lee-Kafes** | `LEE_19D_LATTICE` (`#30`, `+B₁₉` 71-bit, `#71 MAX` A/B, `#71+#72`), `STD + LEE_19D` (`#30`, `#71`+CPU, `QMC`, `MASK`), BSGS `LEE_19D` (`#35`, `#40`, `#140 536M`, `#140+#145`), Kanguru `LEE_19D` (`#35`, `#40`, 3-Sürü, `#140 MAX`), 4B `#30` | **21/21 + 6/6 LAB GEÇTİ** | Laboratuvar: `1M/1M` bijeksiyon, yüksüz **`473,1 Mkey/s` (`1,0002×`)** · Canlı: `+B₁₉ (+18,45×10¹⁸)` 71-bit yakalama (`4,90 sn`), BSGS `#35`/`#40` (`0,32 sn`), Kang `#140 MAX` **`252/252` tam kripto DP**, `--self-test` (`0,877 sn`), 4B sıfır regresyon |
| **Canlı RX 580 `v241` Standart `TENSOR_4D`** | `ocl_tensor4d_block_permute` (12 boyut `1..12.345` + 140-bit `G`), `NOVA_V2` `#30` + `#71 MAX` + CPU dilim, `PUZZLE_CHAIN_QMC`, `MASK_SCAN`, `HYPERCUBE_4D` | **12/12 + 5/5 GEÇTİ** | `%0` blok tekrar bijeksiyonu · `#71` `976,4B` 4B blok + birleşik CPU dilimi · WebGPU + CPU WASM `R₄` 128-bit çok-ölçekli çapa |
| **Canlı RX 580 `v240` BSGS 4B + Kanguru $R_4$** | Mega-BSGS `TENSOR_4D` (`#35`, `#40`, kuyruk `%100`, `#140 MAX 536M` A/B, `#140+#145`) + Kanguru `TENSOR_4D` (`#35`, `#40`, 3-Sürü, `#140 MAX 4,72M`) | **887,9 Pkey/s · 433,1 Mstep/s · 9/9 GEÇTİ** | BSGS 4B: `#35` `0,171 sn`, `#40` `0,170 sn`, kuyruk `0,242 sn`, `#140 MAX` `826,95 Mgiant/s` (`0,997×` 1B); Kang 4B-$R_4$: `#35` `0,681 sn`, `#40` `0,934 sn`, `#140 MAX` `430,62 Mstep/s` + **`400/400` tam kripto DP** |
| **Canlı RX 580 `v239` 4B Tensör** | `HYPERCUBE_4D_TENSOR` (`9×7×5×3 × 16×16×16×18`, `H=472`) + `#30`, 71-bit `CUSTOM_HEX`, kuyruk `%100`, 4B→1B geçiş | **470,9 Mkey/s · 5/5 GEÇTİ** | 3 tam 4B CRT sıçraması boyunca `470,91 Mkey/s` (A/B `472,05` vs 1B `471,44`, `1,0013×`) · tek dispatch `3.989/4.096` 4B hücre (`125×`) · `2,95M` anahtarda `0` tekrar |
| **Canlı RX 580 `v238` Standart `#71`** | Yüksüz birebir `v237` vs `v238` canlı `eng.start()` (`MAX NOVA`, `EXACT`, `QMC #71–#74`, `GLV-6x xonly`) | **466,3 Mkey/s (`+13,9%`)** | `#71 MAX`: `409,3 → 466,3` (tepe `474,4 Mkey/s`, `%99,9` verim) · `#71–#74`: `483,4 Mkey/s` · `xonly GLV-6x`: `791,8 eff Mkey/s` |
| **Canlı RX 580 `v238` Kesin Çözümler** | `#30` (`--self-test` + `MAX`), ekilmiş 71-bit (`H=512` asenkron), `GLV-6x` `-k`/`+λk`, Kang `#35` + `#140 MAX`, BSGS `#35` | **7 / 7 GEÇTİ** | `#30`: `0,504 sn` / `1,85 sn` (`472,1 Mkey/s`) · 71-bit: `1,03 sn` · Kang `#35`: `0,18 sn` · `#140 MAX`: `433,9 Mstep/s` · BSGS `#35`: `0,22 sn` |
| **Kesik-Parite Teoremi & Röntgen** | `1.413.310` matematiksel + `21.288.960` canlı GPU anahtar testi + `12/12` Polaris-4S çekirdek (`LDS` & `PrivSpill`) | **0 HATA · 0 B TAŞMA** | `S3`: `26,76 → 21,81 ms` (`+22,7%`) · `S3_xonly`: `19,38 ms` (`+38,1%`) · `12/12` çekirdekte `LDS = 0 B`, `PrivSpill = 0 B` |
| **Sidon-$B_2$ & 83-Anahtar Adli** | `#140` 4-döngü analizi + 4.095 Walsh-Hadamard XOR maskesi + Markov/zlib/GCD | **0 DÖNGÜ · DÜZGÜN ENTROPİ** | `sum4 = 0`, `diff4 = 0`, `Mean K: 1,389 → 1,190`; WHT max `\|z\| = 3,916 < 4,41` (Bonferroni) |
| **Gerçek WGSL Ayrıştırıcı** | 6 çekirdek (`WGSL_KERNEL`, `FAST`, `UNCOMPRESSED`, `ANCHOR_INIT`, `KANGAROO`, `BSGS`) | **6 / 6 GEÇTİ** | `wgsl_reflect` sözdizimi & bağlama doğrulaması |
| **WebGPU & GLV-6x Paketleri** | `verify_webgpu_kernels` + `verify_glv_webgpu_standard` | **5/5 + 4/4 GEÇTİ** | 64-thread Montgomery, `P ± iG`, 6×6 GLV alt-varyantı tam örtüşme |
| **Sıfır-Çakışmalı Bijeksiyonlar** | OpenCL (6 mod × 8 blok boyutu) + `ZeroCollisionDistributor` (5 mod × `8, 10, 12, 14` bit) | **48/48 + 20/20** | Matematiksel olarak tam **%0 çakışma** |
| **Kriptografik Sabitler & Çekim** | `SECP_P/N/G` + `safe_sweep.html` (RFC 6979, BIP-66 DER, `ONAYLA` >%10 ücret kalkanı) | **DOĞRULANDI** | Harici CDN / `sendBeacon` / yerel kullanıcı yolu sızıntısı **0** |
| **GitHub Yayın Hijyeni & OpSec** | `btc-puzzle-hunter-main` + `.gitignore` (`dp_cache/`, `*.dpbin`, checkpoint/ledger koruması) | **TEMİZ** | Harici cüzdan havuzu, gizli anahtar, yerel `.dpbin` veya bozuk kontrol baytı yok |

---

## 2. `v254` Saha Kabiliyetleri (Ne Değişti?)

`v202` kontrol noktasından `v254`'e uzanan çekirdek yükseltmeleri (tam günlük için bkz. [CHANGELOG.md](./CHANGELOG.md)):

- **26-Boyutlu İkizkod (`7+19`) Ekosistemi — `♊ 26B İkizkod` + `CRT-133` + `19T+7W` (`v254`):**
  - Mevcut **4B**, **7B** ve **19B** motorları `%100` korunurken sıfır OpenCL çekirdek değişikliğiyle (`v252` Polaris-5S `LDS=0 B, PrivSpill=0 B`) `TWIN_26D_CODE` (`/api/ocl/twin26d_start`) eklendi: 7 büyük + 19 orta/ince ölçekte asal modüllü $\mathbb{Z} = \Lambda_{53} \oplus \mathcal{S}_{26,1}$ çapraz-politop yıldızı, Standart'ta **`19 × 53 = 1.007` (`H = 503 ≤ 512`, `%98,24` rekor K-önbellek doluluğu, `#71 MAX` `488,79 Mkey/s`)** ve Mega-BSGS'de **`7 × 53 = 371` (`H = 185`, `%96,4`)** sağlar.
  - **`♊ 26B İkizkod` Başlatma Tohumu (`TWIN_26D`, `ratio = -13.0`):** Standart (`10` tohum) & Kanguru (`9` tohum) menülerinde kesin **Çift Modülüs `(7, 19)` CRT (`mod 133`) + 4-tur Feistel** makro-blok bijeksiyonu (`ocl_twin26_block_permute`), 224-bit CRT-133 $R_{26}$ dağıtımı, Mega-BSGS (`7×53`, `H=185`), Kanguru/Evrensel Tame-DP (`19T+7W` / `19T+7W1+7W2`, $\gcd(19,7)=1$, mevcut `.dpbin` & `utame_b*.dpbin` %100 uyumlu), WebGPU (`webgpu_engine.js?v=v254`) ve CPU WASM (`kangaroo_engine.js?v=v48`) boyunca entegre edildi.

- **7-Boyutlu Fano-Oktonyon Ekosistemi — `💠 7B Fano-Yıldız` + `🧬 7B Fano-Tensör` + `💠 7B Fano` Tohumu (`v253`):**
  - Mevcut **4B (`HYPERCUBE_4D_TENSOR`/`TENSOR_4D`)** ve **19B (`LEE_19D_LATTICE`/`LEE_19D`)** yapıları `%100` korunurken sıfır OpenCL çekirdek değişikliğiyle (`v252` Polaris-5S `LDS=0 B, PrivSpill=0 B`) 7B ailesi eklendi: **Seçenek A (`FANO_7D_STAR`, `/api/ocl/fano7d_star_start`)** $\mathbb{Z} = \Lambda_{15} \oplus \mathcal{S}_{7,1}$ (`67×15 = 1.005`, `H = 502`, `%98,1` K-önbellek doluluğu, `#71` üzerinde tam `10` bit/eksen) ve **Seçenek C (`FANO_7D_TENSOR`, `/api/ocl/fano7d_tensor_start`)** `67×15` yıldız × RX 580 `24 w/CU` tam `4×4×4×4×6×6×6 = 55.296` 7B hiper-ızgara × tersinir Fano $\mathrm{PG}(2,2)$ döngüsel `{1,3}` kayma (`det = 1`) + aralarında asal $R_7$ makro-torus + `%100,000` eksiksiz $\Lambda_{15}$ kuyruk süpürmesi (`#71 MAX` `471,5 Mkey/s`, tepe `483,69 Mkey/s`).
  - **`💠 7B Fano` Başlatma Tohumu (`FANO_7D`, `ratio = -12.0`):** Standart (`9` tohum) & Kanguru (`8` tohum) menülerinde 224-bit $\mathrm{PG}(2,2)$ 7-üçlü harmanlı $R_7$ ile Standart/QMC/Mask-Scan (`ocl_fano7_block_permute`), Mega-BSGS (`25×15 = 375`, `H = 187`, `%97,4` doluluk), Kanguru/Evrensel Tame-DP (`14T+7W` / `14T+7W1+7W2`, mevcut `.dpbin` & `utame_b*.dpbin` %100 uyumlu), WebGPU (`webgpu_engine.js?v=v253`) ve CPU WASM (`kangaroo_engine.js?v=v47`) boyunca entegre edildi.

- **5-Aşamalı 14-Bit `mad24` Polaris-5S, Zero-Call `40-VGPR` S4 & `24 w/CU` Dalga-Rezonansı (`v252`):**
  - 1-çevrim `mad24` alan çarpma/kare alma (`fe_mul_m14s` `+28,4%`, `190`-`mad24` `fe_sqr_m14s`, taşmasız `fe_reduce_512_m24_safe`) ve sıfır-ek-VRAM 5-aşamalı EC hattı (`polaris_s1_prefix` → `s2_inv` → `s3a_invdx` → `s3b_ec`/`s3b_xonly` → `s3c_adv`, `gVGPR = 84`, `Occ = 3 w/SIMD`, **`+7,03%` daha hızlı EC**) tüm Standart Arama yollarına (`Single`, `4B`, `19B`, `PUZZLE_CHAIN_QMC`, `Bloom-Lean`, `Mask-Scan`) uygulandı.
  - Zero-Call `40-VGPR` `polaris_s4_single`/`chain`/`bloom_lean` (`97,4 → 18,6 KB`, `92 → 40 VGPR`, `2 → 6 w/SIMD`, `LDS = 0 B`, `PrivSpill = 0 B`) + `22,5 KB` `candOut` CPU C-`hashlib` Sentinel-4/Tur-76 doğrulayıcı ve `24 w/CU` (`55.296` iş parçacığı) tam dalga-rezonanslı geometri ile RX 580 üzerinde `S4` kuyruk dalgası sıfırlandı (`0,01 ms` sapma), VRAM `%25` azaldı (`-906 MB`) ve temiz `A/B/B/A` hızı **`473,45 → 490,40 Mkey/s` (`+3,58%`)** / Çoklu Zincir **`488,27 Mkey/s` (`+3,68%`)** / Bloom-Lean **`483,14 Mkey/s` (`+3,64%`)** seviyesine çıktı.

- **Pontryagin / AM-GM Optimal Bang-Singular Sürü Kontrolü & `W/16` Evrensel Wild Bandı (`v251`):**
  - Kesin dinamik denklem $\frac{d}{dt}[T(t) W(t)] = T(t) + p_T(t)(W(t) - T(t))$ ile soğuk başlangıçta global optimum `50T/50W` korunur; ön yüklü dengesiz havuzlarda (`S_T > 1,25·S_W` veya `S_W > 1,25·S_T`, fark `≥ 32` DP) Faz 1 (`0T/100W` veya `100T/0W`) ile GPU'nun `%100`'ü eksik sürüye odaklanır, eşitlenme anında `~10 ms` kesintisiz GPU geçişiyle (`ks2` restorasyonu + Ping-Pong `pp_need_prime`) Faz 2 (`50T/50W` Tekil Yay) rejimine geçilir (`START_0`, `TENSOR_4D`, `LEE_19D`, `UTAME_RHO` tam uyumlu; mevcut `utame_b*.dpbin` / `.dpbin` ile `%100,000` uyumlu).
  - Evrensel `%100 WILD` / AM-GM Faz-1 başlangıç bandı `W/8 → W/16` sıkılaştırılarak `[-H_B, +H_B]` içi başlangıç oranı `%93,8 → %96,9` seviyesine çıkarıldı.

- **Fused 2-Aşamalı Yerinde Ping-Pong SOTA-160 + `64/batch` Klon Yenileme & OOB Tame Filtresi (`v250`):**
  - `polaris_kang2s_pp_desc_sota160` ve `polaris_kang2s_pp_asc_sota160` (`LDS = 0 B`, `PrivSpill = 0 B`, `0 B` ek VRAM) çekirdekleriyle `SOTA-160` Kanguru, `UTAME_POOL`, `RHO_SOTA_SHARED` ve `UTAME_RHO` adım başına `3 → 2` çekirdeğe indi (`-%33` başlatma, `-38 B/adım` GDDR5, `ULTRA +%9,37`, klon yenileme sonrası otomatik `pp_need_prime` yeniden hizalaması).
  - Aynı-sürü klon / Neumann duvar yenileme tavanı `16 → 64 / batch` çıkarıldı; Evrensel Tame-DP havuzuna `|d| >= H_B` olan sınır-dışı Tame DP'lerinin yazılması engellendi (`OOB = 0`).

- **Evrensel Tame-DP Havuzu (`v249` — `🌐 Evrensel Tame-DP`, `UNIVERSAL_TAME_POOL`, EUROCRYPT 2018 $S \cdot T^2 = W$):**
  - **Hedef/Kaydıraç/Yoğunluk Bağımsız Kanonik Havuz (`utame_b{B}_sidon115_dp{dp}.dpbin`):** `_utame_canonical_params(pool_bits)` + `_build_sidon_b2_jumps(mean_j, 256)` tüm rollerde (`TAME`, `WILD`, `DUAL`) ve hem tekil (`UTAME_POOL`) hem çoklu-hedef (`UTAME_RHO`) motorlarda birebir aynı `256` sıfır-4-döngülü Sidon-$B_2$ sıçramasını paylaşır (`≥%6,25` kaydıraç kırpmaları otomatik olarak bulmaca bitine kenetlenir).
  - **Kalıcı Tame Havuzu & Salt-Okunur Miras:** Çözümde yalnızca hedefe özel `uwild_*.dpbin` silinir, `utame_b*.dpbin` sonsuza kadar korunur; mevcut `#140` `SIDON_B2` dosyasındaki `14.615` Evcil DP (`245,2 Milyar` örtük tuzak) ilk açılışta salt-okunur olarak devralınır; `/api/ocl/utame_start`, `/api/ocl/utame_info` ve `utame_*.dpbin` DP içe-aktarım desteği tamdır.
  - **Çift-Yönlü WDDM 2.0 sn TDR Kalkanı (`v248–v249`):** Mega-BSGS Bebek Tablosu kurulumunda her dispatch sonrası `clFinish` + `5 ms` DWM payı (`< 140 ms`/paket) ile Kanguru/Rho döngülerinde `clFinish` ön-eşitlemesi + `dt > 0,65 sn` hızlı yarılanma / `dt < 0,22 sn` tam hız toparlanma koruması aktiftir.

- **Kanguru/Rho `±J` 4-Döngü Sürü Koruması, Kafessiz Sidon Sıçrama & HTTP/1.1 Keep-Alive (`v245`):**
  - `polaris_kang3s_bwd_sota160` (`L=256`, `LDS=0 B, PrivSpill=0 B`) mevcut `uint32 kangHerd[kid]` içinde son 2 işaretli adımı (`prev1`, `prev2`, `hist`, `esc`) paketleyerek 2-döngü (geri-sekme dahil) ve evrensel değişmeli 4-döngü kapanlarını anında kırar (`_sidon115` `.dpbin` %100 uyumlu).
  - `EXP15`, `LEVY_PARETO`, `SOTA_UNIFORM` ve `RHO_SOTA_SHARED` `±J` sıçrama tablolarındaki `11.150 / 16.344 / 406.078` adet $J_a + J_b = J_c + J_d$ kafes çakışması deterministik 128-bit Sidon mikro-sapmasıyla (`±3,1%`) **`0`**'a indirildi (ayrı `_sf` / `_sota115sf` / `_levysf` / `rho_sota_sf_` DP önbellek etiketleriyle); `L=64` OpenCL çekirdekleri ile WebGPU `WGSL_KANGAROO_KERNEL` (`webgpu_engine.js?v=v245`) `±J` 2+4/6-döngü korumasına, `SiriusBridgeHandler` ise `HTTP/1.1` Keep-Alive ve `_pollInFlight` kilidine kavuşturuldu.

- **Kısa ve Okunaklı Algoritma & Başlatıcı Tohum Etiketleri (`v244`):** `algoSelect`, `kangarooAlgoSelect`, `kangarooRoleSelect`, `stdBaseFocusSelect`, `kangarooBaseStrategySelect` ve `algoNames`/`novaModeLabels` etiketleri `8–21` karakterlik kompakt biçime indirildi.

- **Sadeleştirilmiş 8/7 Başlatıcı Tohum & Sıfır Ölü Kod (`v243`):**
  - `stdBaseFocusSelect` (8 seçenek) ve `kangarooBaseStrategySelect` (7 seçenek) yalnızca **Saf (`START_0`)**, **Merkez (`START_50`/`CENTER`)**, **Feistel (`SEQ_BLOCK_PERM`/`FEISTEL_PRP`)**, **83-Anahtar (`MSB9_EMP83`)**, **Dinamik (`DYNAMIC`, standart)**, **4B (`TENSOR_4D`)**, **19B (`LEE_19D`)** ve **Rastgele (`HEX_FREQ_FULL`)** tohumlarını içerir; diğer tüm yüzdelik ofsetler, `Eşit Kafes (%10)` ve eski ölü dallar (`VAN_DER_CORPUT`, `WEYL_EPOCH`, `CUSTOM_HEX`, `PURE_POS`, `PURE_START`) tüm motorlardan (`~313` satır) tamamen temizlenmiştir (`TOTAL_LEFTOVERS = 0`, canlı RX 580 `22/22` geçti).

- **19-Boyutlu Lee Çapraz-Politoplu Kafes Yıldızı & Başlangıç Stratejisi (`v242` — `LEE_19D_LATTICE` & `LEE_19D`):**
  - **Tekil 19B Yıldız Motoru (`LEE_19D_LATTICE`, `/api/ocl/lee19d_start`):** 19 eksende $\mathbb{Z} = \Lambda_{39} \oplus \mathcal{S}_{19,1}$ direkt-toplam döşemesi ($B_1 = 1 \dots B_{19} \approx 2^{64}$, $B_k \equiv k \pmod{39}$) ile her iş parçacığı `25×39 = 975` benzersiz simetrik ofset (`H = 487 ≤ 512`, `15,6 KB < 16 KB` K-önbellek) tarar (**%0 tekrar, sıfır çekirdek değişikliği, yüksüz RX 580 `473,1 Mkey/s = 1,0002×`**); `1,0 sn` çoklu-hedef geçişi, `LEE19D_*` kalıcı checkpoint ve `CUSTOM_HEX` $O(1)$ konumlandırma içerir.
  - **Standart, Mega-BSGS & Kanguru `LEE_19D` Stratejisi:** `stdBaseFocusSelect` (`ratio = -11.0`, `ocl_lee19_block_permute` %0 tekrar 19-stratum makro-blok bijeksiyonu + CPU WASM + WebGPU `gpuLee19Offset`), Mega-BSGS (`9×39 = 351`, `H = 175`, `<0,5 ms` GPU kaydırma, `1,0 sn` ortak-VRAM çoklu geçiş) ve Kanguru (`19T+8W` / `19T+8W1+8W2`, `SIDON_B2` + `.dpbin` %100 uyumlu, `kangaroo_engine.js?v=v45`) eklendi; mevcut 4B Tensör-CRT yapısı **%100 korundu**.

- **Standart Algoritmalar İçin 4B Tensör-CRT + Roberts-$R_4$ Başlangıç & Makro-Blok Stratejisi (`v241` — `stdBaseStrategy = TENSOR_4D`):**
  - `stdBaseFocusSelect` menüsüne eklenen `TENSOR_4D` (`ratio = -10.0`) tüm OpenCL standart/GLV-6x/zincir/maske motorlarına tam `%0` çakışmalı 4B CRT × $R_4$ blok bijeksiyonu (`ocl_tensor4d_block_permute`, `_isqrt4_int` + `%100` kuyruk kapsama) ve 192-bit $R_4$ başlangıç çapası kazandırır; aynı 4B Roberts-$R_4$ çok-ölçekli çapa CPU WASM (`NOVA-V2`) ve WebGPU (`webgpu_engine.js?v=v241`) motorlarında da çalışır.

- **Mega-BSGS 4B Tensör-CRT & Kanguru 4B Roberts-$R_4$ Stratejisi (`v240` — `TENSOR_4D`):**
  - **Mega-BSGS 4B (`BSGS_BLOOM` + `TENSOR_4D`):** Dev-adım uzayında (`g ∈ [0, total_giants)`) izotropik `5×5×5×3` (`H = 187`, `375` dev-adım/iş parçacığı) 4B hiper-karo + `16×16×12×18` (`55.296` iş parçacığı → `80×80×60×54 = 20,74M` dev-adım/dispatch) + aralarında asal **CRT × Roberts-$R_4$** makro-torusu ile `%0` tekrar, `%100,000` kuyruk taraması, `<0,5 ms` GPU 4B makro-kaydırma ve `1,0 sn` çoklu-hedef geçişi (`4.608 MB` bebek tablosunu yeniden kurmadan) sağlar; canlı RX 580 `#140 MAX` A/B'de **`826,95 Mgiant/s` (`887,93 Pkey/s`, `0,997×`)** ölçüldü.
  - **Kanguru 4B-$R_4$ (`KANGAROO_SIDON_B2` / `KANGAROO_SOTA_PLUS` + `TENSOR_4D`):** 1B `SIDON_B2` yürüyüşünün optimal çarpışma sabiti ($C_1 \approx 1{,}19$) ve `.dpbin` disk önbelleği **%100 korunarak**, 4B plastik sabit $\phi_4$ (`_r4_multiscale_offset`) `16` aralarında asal Tame dilimi + `8` (veya `8W1+8W2` çift/tek parite korumalı) Wild alt-bandı başlangıç yerleşimine ve uyarlanır klon/Neumann duvar yenilemesine uygulandı (`#140 MAX` `430,62 Mstep/s`, `400/400` bit-tam kriptografik DP).

- **4-Boyutlu Hiperküp Tensör-Kafes + CRT × Roberts-$R_4$ Kronecker Torusu (`v239` — `HYPERCUBE_4D_TENSOR`):**
  - Mevcut tüm 1B standart algoritmalardan yapısal olarak farklıdır: her GPU iş parçacığı 1B çizgi yerine **4B merkezli hiper-karo (`9×7×5×3 = 945`, `H = 472`, `15,1 KB` K-önbellek)** ile aynı anda 4 ortogonal bit ölçeğini tarar; `73.728` iş parçacığı **`16×16×16×18` 4B hiper-ızgara** kurar (`144×112×80×54 = 69,67M` anahtar/dispatch → tek dispatch'te `3.989/4.096` 4B hiper-hücre = `125×` geniş çok-ölçekli kapsama); makro katman aralarında asal 4B **CRT × Roberts-$R_4$ ($\phi_4^5 = \phi_4 + 1$)** torusu üzerinde **%0 çakışma** ve `%100,000` kapsama (otomatik kuyruk taraması) ile sıçrar. Canlı RX 580'de sıfır hız kaybıyla **`470,91 Mkey/s`** kararlı duvar saati hızında çalışır (`TENSOR4D_*` kalıcı checkpoint + `CUSTOM_HEX` CRT ters konumlandırma).

- **Standart Arama (`#71–#74`) Kesik-Parite Çarpımı, GCN4-Hash, `H=512` K-Önbellek & Sıfır-Kabarcıklı Asenkron Hat (`v238`):**
  - **Kesin Kesik-Parite Çarpım Teoremi (`fe_mul_addsub_parity_u64` + Sentinel-4):** Sıkıştırılmış açık anahtarın 1 bitlik `ny` paritesi için tam 256×256 çarpım yerine yalnızca 6 diyagonal ($k=6,7,8,12,13,14$) hesaplayarak `ny` maliyetini **`3,04×`** düşürür (`S3`: `26,76 → 21,81 ms`, `+22,7%`); `<4,6e-7` sınır eşiğinde sentinel `4` ile soğuk çift-parite (`0x02`/`0x03`) doğrulaması yapar (**0 hata, 0 B taşma**). Sınırsız GLV-6x Bloom için `polaris_s3_xonly` (`ny` sıfır, `19,38 ms`, `+38,1%`, `791,8 eff Mkey/s`) eklenmiştir.
  - **GCN 4.0 Hash & 16 KB K-Önbellek `H=512` (`73.728` iş parçacığı, `ch=32`) + Çift-Tampon Asenkron Hat:** 3-işlemli `bitselect` `bswap32`, saf 32-bit `sha256_33` (`R0–R3`/`R30–R31` katlamalı), GCN 4.0 `v_bfi_b32` `F3`/`F5` + `L0/L1/R0/R1` katlamalı RIPEMD-160 (`12/12` çekirdek `LDS=0 B, PrivSpill=0 B`), `jumpX = 16,03 KB` 16 KB K-önbellek rezonansı ve non-blocking çift-tamponlu okuma ile yüksüz RX 580 `#71 MAX` canlı hızı **`409,31 → 466,31 Mkey/s`** (**tepe `474,37 Mkey/s`, `+13,93%`**, `#71–#74 PUZZLE_CHAIN_QMC = 483,44 Mkey/s`) seviyesine çıkarılmıştır.
- **`Polaris-8W` 4–8 Wave/SIMD & 2×CU Montgomery Amortizasyonu (`v237`):** `v236 MAX` (`9.216 × 64 = 589k`, `1.0` wave/SIMD, `202,6 Mstep/s`) darboğazını kırarak AMD RX 580'de `HIGH = 36.864 × 32` (`1,18M`, `349,4 Mstep/s`), `ULTRA = 36.864 × 64` (`2,36M`, `398,1 Mstep/s`) ve `MAX = 73.728 × 64` (`4,72M`, `ch = 16`, `72` inv WG, **`437,0 Mstep/s` = `2,15×`**) seviyelerini açar. İsteğe bağlı VRAM yöneticisi (`_ensure_kang_buffers`) açılışta `71 MB` ile başlar, 536M Mega-BSGS açılınca otomatik daralır; parçalı `_gpu_init_herd` `4,72M` kanguruyu GPU'da `< 1 sn`'de kurar; `total_kangs > 589k` için `_m1152k` / `_m2304k` / `_m4608k` DP etiketiyle eski `.dpbin` dosyaları korunur.
- **Sidon-$B_2$ Sıfır 4-Döngülü SOTA Kanguru (`v236` — `KANGAROO_SIDON_B2`):** Steinhaus Weyl tablosundaki **404.516 toplam / 810.960 fark 4-döngü** rezonansını kıran deterministik 128-bit SplitMix64 tabakalı karışık-pariteli $B_2$ Sidon sıçrama kümesi (`#140` ölçeğinde **0 4-döngü**, `max_diff = 1`) + ayna-klonları yok eden **saf `50T/50W1`** sürü dengesi (`c_diff = 2,2`, ayrı `_sidon115` DP önbelleği).
- **Polaris 4-Aşamalı Zero-Spill & CU-Rezonans Geometri (`v233–v235`):** AMD GCN 4.0 (RX 580, 36 CU, Wave64) için sıfır yazmaç taşmalı 36-MUL soyulmuş kare alma ve tüm aşamaların CU tam katlarına (`36 × 64 = 2304`) hizalanması (`v237` yüksüz gerçek 4-aşama `#71 MAX`: `409,3 Mkey/s`, `v238` ile `466,3–474,4 Mkey/s`).
- **Çift-Banka GPU Mega-BSGS (`v228, v234–v235`):** `M = 536M` seviyesine kadar (`4.608 MB` VRAM, `S = 1,074B` anahtar/dev-adım, yanlış pozitif `2,6e-15`) 100% GPU bölünmüş-tampon bebek tablosu + **Las Vegas Yapısal Alt-Uzay** (`SPARSE_NAF`, sabitler, Farey kesirleri, `≤509` asal/smooth lift).
- **`POLARIS-SOTA-160` & Paylaşımlı SOTA Rho (`v229–v232`):** `J256` denklik sınıfı (`±J, P ~ -P`, 160-bit işaretli `Δd`), çift-kısıtlı optimal `dp_bits`, **Neumann Yansıtmalı PDE Duvarı** (`d/dx ρ_T(W/2) = 0`) ve 64-kovalı uyarlanır klon yenileme.
- **Tabakalı QMC Zincir & Koopman EV-Ağırlıklı Sanal Şeritler (`v234`):** Eşit olmayan aralıklı çoklu bulmacalarda (`#71–#74`, `#140–#160`) GPU şeritlerini `ödül / 2^Δbit` beklenen değerine göre bölen %0 blok-taşmalı Weyl makro-pencere dağıtımı.
- **Kalıcı Disk DP Önbelleği & İçe/Dışa Aktarım:** OpenCL Kanguru/Rho tuzakları yerel `dp_cache/*.dpbin` dosyalarında saklanır ve `/api/ocl/dp_export` — `/api/ocl/dp_import` üzerinden harici havuzlarla birleştirilebilir (`MAX_POST_BYTES = 64 MB`).

---

## 3. Ajan Scully'nin Soğukkanlı Sınırlar & Bilimsel Uyarılar Raporu

> [!WARNING]
> **Matematiksel Gerçeklik & Operasyonel Sınırlar**
> 1. **Alt-Doğrusal Kısayol Yoktur:** Standart arama bir `Hash160` ön-görüntü aramasıdır (`O(N)`). `#71` ($2^{70} \approx 1{,}18 \times 10^{21}$) veya `#140` Kanguru ($\approx 2^{69{,}5}$ adım) gibi uzaylar tek bir masaüstü makinede kısa sürede bitmez; büyük ölçekli ilerleme yalnızca dağıtık DP havuz birleştirmesiyle anlamlıdır.
> 2. **İstatistiksel İllüzyonlara Dikkat:** 83 çözülmüş anahtar üzerinde 4.095 Walsh-Hadamard 12-bit XOR maskesi (max `|z| = 3,916 < 4,41`), Markov/runs/zlib (`1,0234`), 3.403 çiftli GCD ve 139 tek-bit testi (`MSB-9` `z = -3,255 < 3,568`) sonucunda kriptografik entropiden sapma bulunmamıştır.
> 3. **Kalıcılık Ayrımı:** Tarayıcı içi saf JS Kanguru tuzakları sayfa kapanınca sıfırlanır; kalıcı `.dpbin` disk önbelleği yalnızca Native OpenCL köprüsü (`sirius_opencl_bridge.py`) üzerinden çalışır. Farklı sıçrama tablolarının karışmaması için `KANGAROO_SIDON_B2` (`_sidon115`) ve `v237` büyük-sürü modları (`_m1152k` / `_m2304k` / `_m4608k`) ayrı `.dpbin` dosyalarına yazılır; standart tarama konumları ise kalıcıdır (CPU: `localStorage`, WebGPU: `SIRIUS_GPU_CURSORS_V1`, OpenCL: `sirius_ocl_checkpoints_v1.json` + `sirius_mode_checkpoints.json`).
> 4. **CPU İş Parçacığı İmzası:** CPU ilerleme kaydı `(aralık, işçi no, işçi sayısı)` imzasına bağlıdır; çekirdek sayısını değiştirirseniz yeni bir kontrol noktası açılır.
> 5. **Güvenli Süpürme (`safe_sweep.html`) & Gerçek Air-Gap:** Kullanmadan önce kaynak/hedef adresleri kontrol edin; imzalanan işlemi asla halka açık mempool'a yayınlamayın (yalnızca **MARA Slipstream** gibi özel madenci havuzları). Ücret bakiyenin `%10`'unu aşarsa elle `ONAYLA` yazılmadan imzalama kilitlenir. Otomatik UTXO/ücret çekimi `mempool.space` / `blockstream.info`'ya bağlandığından, tam *air-gap* için manuel UTXO JSON yapıştırma akışını kullanın.

### Doğrulanmayanlar (Açık Saha Kayıtları)
- Tarayıcı **WebGPU** çekirdeklerinin (`HALF_STEPS=32`, 2 seviyeli checkpoint Montgomery) gerçek fiziksel GPU üzerindeki ham tarayıcı hızı (WGSL ayrıştırıcısı ve JS simülasyonu ile doğrulandı; canlı GPU testleri Native OpenCL üzerinden AMD RX 580'de yapıldı).
- **MARA Slipstream** ana ağına canlı işlem yayını (beta; ilk kullanımda küçük tutar + mempool ön testi önerilir).

### Yerel Ağ & Depo Güvenliği
- **Yerel Sunucu Sertleştirmesi:** `sirius_opencl_bridge.py` yalnızca `127.0.0.1` üzerine bağlanır (`daemon_threads = True`), `Host` / `Origin` / `Sec-Fetch-Site` doğrulaması uygular, `.py` / `__pycache__` erişimlerine `403` döndürür ve `64 MB` POST tavanı koyar.
- **`.gitignore` Koruması (`v254`):** `__pycache__/`, `sirius_ocl_checkpoints_v1.json`, `sirius_mode_checkpoints.json`, `sirius_block_ledger.json`, `dp_cache/` ve `*.dpbin` çalışma anı dosyalarının tamamı depo dışında tutulur.

---

## 4. Önbellek & Sürüm Eşleşmesi

| Bileşen | Değer |
| :--- | :--- |
| Service Worker (`sw.js`) | `btc-puzzle-v254-r8` |
| Web App Manifest (`manifest.json`) | `BTC puzzle v254` |
| Sayfa Başlığı (`index.html`) | `BTC puzzle v254` |
| Başlatıcı (`BASLAT.bat`) | `SiriuS Secp256k1 Puzzle Hunter v254` (`python -B`) |
| Belgeler (`README.md`, `CHANGELOG.md`, `KONTROL_LISTESI.md`) | `v254` · Vaka `#X-3333M` |

---

## 5. Kanıt Torbası — SHA-256 Bütünlük Özetleri (İlk 16 Hane)

```text
50bdcba16529e92c  index.html
1fd499c81797e9c5  sirius_opencl_bridge.py
08374a30a1cf61af  webgpu_engine.js
8901cd53071290c3  nova_wasm_engine.js
29a15a19f27378f9  kangaroo_engine.js
655b83354757565d  alt_engines.js
eaa574da98d80f0e  feistel_bayesian_engine.js
dc0de0de303d9392  safe_sweep.html
4397027042f421eb  sw.js
898793fe798e8497  manifest.json
f3564e4af8614807  BASLAT.bat
21c01a1923a98e58  all_160_puzzles.json
0b692e243742e07c  solved_puzzles_data.json
2acc7ca921ffcf4b  cozulen_bulmacalar_konumlari.txt
7c5e69203b7dc5bd  README.md
f7611ae913455fd9  CHANGELOG.md
d97c840a8de6e75f  .gitignore
d3fadde5aefa9b4c  LICENSE
```

---

> [!NOTE]
> **Dosya Kapanış Damgası — 30.12.2026 (`v254`)**  
> *"4B, 7B ve 19B `%100` korunarak `26B İkizkod (7+19)` ekosistemi — asal modüllü $\Lambda_{53} \oplus \mathcal{S}_{26,1}$ (`19×53 = 1.007, H = 503, %98,24` rekor K-önbellek doluluğu Standart / `7×53 = 371, H = 185` Mega-BSGS), kesin `CRT-133` (`Z/7Z × Z/19Z`) makro-blok bijeksiyonu ve `19T+7W` ($\gcd(19,7)=1$) Kanguru/Evrensel Tame-DP stratejisi — canlı AMD RX 580 üzerinde doğrulandı (`#71 MAX` `488,79 Mkey/s`, `0` tekrar, `12/12` canlı çözüm + tam çok-boyutlu regresyon); 18 dosyanın SHA-256 mührü ve tüm klasörler tam eşitlendi."*  
> **— Özel Ajan Fox Mulder** (`I WANT TO BELIEVE`)
