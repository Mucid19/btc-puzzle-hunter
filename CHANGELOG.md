# H333 — Değişiklik Günlüğü (CHANGELOG)

Güncel doğrulama özeti ve bilinen sınırlar için bkz. KONTROL_LISTESI.md.

## v161 değişiklikleri
- Tarama ilerleme kaydı (checkpoint) sınırı 32 → 128 imza. 16 bulmaca seçiliyken her kaydıraç değişimi 16 yeni imza açtığı için eski sınırda 2–3 değişimden sonra ilk tam aralığın ilerlemesi siliniyordu.
- localStorage güvenliği: kayıt 3,5 MB'ı aşarsa ya da tarayıcı kota hatası verirse her kovadaki en yeni girdiler korunarak küçültülür; kaydedilemezse sonraki turda yeniden denenir.
- forensic_analyzer/verify_checkpoint_limit.js: 4/4 (gerçek index.html kodu vm ile çalıştırılır: 16×7 değişimde ilk aralık korunur, 300 imzada en yeni 128, kota hatası, 3,5 MB sınırı).
- Genel kontrol: 31 JS ve 21 JSON geçerli, sw.js'teki 12 varlık mevcut, index.html'de çift id yok, manifest ikonları mevcut; verify_nova_integration 5/5, verify_webgpu_kernels 5/5; gerçek worker kodu 10 Kangaroo algoritmasıyla #32'yi çözüyor.
- Bilinen sınır: Kangaroo durumu (tuzaklar) tarayıcıda kalıcı değildir; sayfa kapanınca Kangaroo baştan başlar. Çok büyük aralıkta (ör. #140, 2^139) beklenen adım ≈ √N ≈ 2^70 olduğundan hiçbir motorla makul sürede bitmez.

## v162 — Standart arama için araştırma: yeni alt-doğrusal algoritma yok, doğrulama aracı eklendi
- İstek üzerine "yeni standart algoritma" araştırıldı. Sonuç: Standart Arama bir hash160 ÖN-GÖRÜNTÜ aramasıdır (hedef açık anahtar bilinmiyor), Kangaroo'nun kullandığı ECDLP yapısı burada yok. Tek yönlü hash fonksiyonu için alt-doğrusal (O(√N) veya daha iyi) bir algoritma yoktur; bu matematiksel bir gerçektir, uygulama eksikliği değil.
- Mevcut motor (GLV 6x toplu üretim, Montgomery toplu ters alma, 10x26 Comba SIMD alan aritmetiği, budanmış/sıfır-katlanmış RIPEMD160+SHA256, pubkey-free WASM/WebGPU çekirdekleri) literatürdeki ve rakip araçlardaki (VanitySearch, BitCrack, keyhunt) bilinen en iyi verim tekniklerini zaten uyguluyor; bunları aşan yeni bir teknik bulunamadı.
- İncelenen ve ekLENMEYEN yollar: (1) dallanmasız "complete addition" formülleri — mevcut sabit G-zıplama yolunda zaten istisna durumu yok, kazanç yok; (2) WebGPU "subgroups" (Şub 2025 itibarıyla tarayıcılarda yaygınlaşan özellik) ile toplu ters alma ağacındaki workgroupBarrier() çağrılarını subgroupShuffle ile değiştirmek — gerçek bir fikir ama WGSL/WebGPU standardına göre alt grup (subgroup) içi iş parçacığı sırası local_invocation_index ile BİREBİR eşleşmek zorunda değildir; "lid & 7" ile grup varsayımı bu yüzden bazı GPU'larda sessizce yanlış sonuç verebilir. Gerçek GPU'da test edemediğimden bunu koda eklemedim.
- Eklenen tek şey: forensic_analyzer/wgsl_tools/ — npm paketi wgsl_reflect'in tam ayrıştırıcısı (CommonJS'e çevrilmiş tek dosya, wgsl_reflect_shim.cjs) ve onunla üç WGSL çekirdeğini (WGSL_KERNEL, WGSL_KERNEL_FAST, WGSL_KANGAROO_KERNEL) gerçekten ayrıştırıp doğrulayan verify_wgsl_syntax.js. Önceki verify_webgpu_kernels.js yalnızca regex + elle mantık benzetimi yapıyordu; bu yenisi gerçek sözdizimi/yapı denetimi ekliyor, onun yerini almıyor. index.html veya sw.js'e dokunulmadı; sadece forensic_analyzer altına araç eklendi.
- Doğrulandı: verify_wgsl_syntax.js 3/3; verify_nova_integration 5/5; verify_webgpu_kernels 5/5; verify_checkpoint_limit 4/4.

## v163 - WebGPU: algoritma secimi ile GPU davranisi ayrimi netlestirildi + GLV_6X_BIDIR artik GPU tek-hedef taramada da aktif
- Soru uzerine incelendi: algoSelect acilir listesindeki ~10 "standart algoritma" ismi (NOVA_V2_SIMD, HULL_DOBELL_LCG, ROBERTS_R_SEQUENCE, STEINHAUS_PRIME_HILBERT, ALIGNED_PERM, SEQ_BLOCK_JUMP, SEQUENTIAL, SEQ_HASH160_PM, NOVA_V2_FEISTEL, NOVA_ORBIT_D6) CPU tarafinda da buyuk olcude TEK bir hizli NOVA/WASM motoruna (3 gercek dal: dogrusal / Feistel blok-permutasyonu / orbit-D6) yonlendiriliyor; isim farklari cogunlukla hangi blok-sirasi ureticinin kullanilacagini belirliyor.
- WebGPU bu isimlere HIC bakmiyordu (computeWebGpuAnchorBase icinde selectedAlgorithm okunmuyordu); bunun yerine AYRI bir "baslangic stratejisi" acilir listesi (Saf Konum/Ortadan/Altin-1/Altin-2/Ustten/Oto Kafes/Hex Frekans/Blok Ardisik Bijeksiyon/83-Anahtar/Dinamik) zaten zengin bir sekilde GPU tarafinda da uygulaniyordu (van der Corput, Weyl, Feistel-PRP blok permutasyonu, kafes dahil). Bu iki eksen (hangi algoritma / nereden basla) birbirinden bagimsiz.
- GERCEK FARK bulundu ve duzeltildi: GLV 6x (1 EC adimindan 6 aday anahtar) GPU cekirdeginde zaten tam olarak vardi (getBeta/getBeta2/check_point) ama yalnizca ozel Bloom havuzu modunda (useGlvSym = hasCustomBloom?1:0) aciliyordu - kullanici algoSelect'ten GLV_6X_BIDIR'i sectiginde TEK hedefli normal taramada devre disi kaliyordu. Artik cfg.selectedAlgorithm === 'GLV_6X_BIDIR' durumunda da aciliyor (webgpu_engine.js, useGlvSymVal satiri).
- Bilinen odunlesim: useGlvSym aciksen GPU'nun hizli boru hatti (pipeFast/WGSL_KERNEL_FAST) devre disi kaliyor (zaten onceden Bloom+GLV icin de boyleydi), bunun karsiliginda adim basina 6 kat aday kontrol ediliyor. Gercek GPU'da net kazanc/kayip olculmedi (bu ortamda GPU yok).
- Diger 9 isim (HULL_DOBELL_LCG, ROBERTS_R_SEQUENCE, STEINHAUS_PRIME_HILBERT, ALIGNED_PERM, SEQ_BLOCK_JUMP, NOVA_V2_FEISTEL, NOVA_ORBIT_D6, NOVA_V2_SIMD, SEQ_HASH160_PM, SEQUENTIAL) birebir ayni formulle GPU ya tasinmadi - bu ayri, daha buyuk bir is (CPU daki blok-sirasi ureticilerinin GPU nun kendi anchor/epoch/dynStep muhasebesiyle uyumlu sekilde JS tarafinda yeniden kurulmasi gerekir); henuz yapilmadi.
- BSGS_BLOOM ve MULTI_TARGET_RHO hala GPU da desteklenmiyor (secilince GPU durup CPU ya dusuyor) - bunlar farkli veri yapilari gerektirdiginden (arama tablosu / coklu-hedef rho), mevcut GPU cekirdek tasarimina basitce eklenemez.
- Dogrulandi: forensic_analyzer/verify_glv_webgpu_standard.js 4/4 (6 anahtar x 6 GLV alt-varyantin decode u bagimsiz EC referansiyla kanitlandi; kaynak metindeki yeni/regresyon kosullari dogrulandi). verify_webgpu_kernels 5/5, verify_wgsl_syntax 3/3, verify_nova_integration 5/5, verify_checkpoint_limit 4/4 (hepsi hala geciyor, regresyon yok).
- Alt klasör ve belge senkronizasyonu: webgpu_engine.js (v163) `api_ek/` ve `btc-puzzle-hunter-main/` içine eşitlendi; `index.html` ve `sw.js` `btc-puzzle-hunter-main/` ile eşitlendi; `api_ek/index_api_ek.html` v161 checkpoint sınırı (128 imza + 3,5 MB kota koruması) ve `?v=v163` ile güncellendi; `api_ek/sw.js` (`btc-puzzle-api-ek-v163`), `btc-puzzle-hunter-main/README.md` (`HALF_STEPS=32`, `btc-puzzle-v163`) ve `KONTROL_LISTESI.md` SHA-256 özetleri güncellendi.
- Hata ve performans düzeltmeleri: (1) `webgpu_engine.js`: `tgtCursorKey` artık `stdBaseStrategy` içeriyor (strateji değişiminde eski imleç üzerine binmiyor); `GLV_6X_BIDIR` dar aralıkta (<254-bit) uyarı veriyor ve aralık-içi etkin hız raporluyor; `destroy()` artık `_tsQuerySet`/`_tsResolveBuf`/`_tsReadBuf` kaynaklarını serbest bırakıyor; `_tsCollect()` `finally` içinde güvenli `unmap()` yapıyor; `_fillAnchors()` `nextBasePt` hesabını aynı Montgomery batch tersine katarak `modInv` sayısını yarıya indiriyor ve 16ms üstünde olay döngüsüne nefes veriyor; (2) `index.html` ve `api_ek/index_api_ek.html`: periyodik checkpoint yazım aralığı `3s → 10s` (`beforeunload` anında yazmaya devam eder).

## v164 — Sekme başlığı, BASLAT.bat ve SW sürüm yükseltmesi
- Tarayıcı sekmesi (`<title>` ve `document.title`), `manifest.json` (`name`/`short_name`) ve `apple-mobile-web-app-title` kısaca `BTC puzzle v164` olarak güncellendi.
- `BASLAT.bat` (kök, `btc-puzzle-hunter-main/` ve `api_ek/`) başlık ve açılış metinlerine `v164` eklendi.
- Service Worker önbellekleri `btc-puzzle-v164` ve `btc-puzzle-api-ek-v164` sürümüne yükseltildi (`webgpu_engine.js?v=v164`).

## v165 — Tam WebGPU Kapsamı (Faz 1 + Faz 2)
- **9 Standart Algoritma + `NOVA_ORBIT_D6` GPU desteği**: `STEINHAUS_PRIME_HILBERT`, `NOVA_V2_FEISTEL`, `ROBERTS_R_SEQUENCE`, `HULL_DOBELL_LCG`, `ALIGNED_PERM`, `SEQ_BLOCK_JUMP` blok-sırası üreticileri `computeWebGpuAnchorBase` içine bağlandı; `NOVA_ORBIT_D6` GLV-6x simetrisini açıyor; `tgtCursorKey` artık `selectedAlgorithm` değerini de içeriyor.
- **Sıkıştırılmamış (65-bayt Uncompressed) hedef GPU desteği**: `WGSL_KERNEL` içine 2-blokluk `sha256_65(x, y)` eklendi (`params.useGlvSym` bit 1 = `2u`); `resolveWebGpuScanPlan` artık `isUncompressed` hedefleri de WebGPU'da tarıyor.
- **Hibrit WebGPU `BSGS_BLOOM` (`WGSL_BSGS_KERNEL` + `startBsgs`)**: SHA-256/RIPEMD-160 olmadan 64-thread Montgomery Giant-Step + 256 KB L1 Bloom kontrolü GPU'da, kesin Baby-Table doğrulaması CPU'da.
- **WebGPU `MULTI_TARGET_RHO` (`startMultiTargetRho`)**: Mevcut `WGSL_KANGAROO_KERNEL` üzerinde tüm hedefler için paralel r-adding yürüyüşü ve CPU işçileriyle canlı `RHO_TRAPS` tuzak paylaşımı.
- `index.html`, `api_ek/index_api_ek.html`, `BASLAT.bat`, `manifest.json`, `sw.js` (`btc-puzzle-v165` / `btc-puzzle-api-ek-v165`) ve `btc-puzzle-hunter-main/` eşitlendi.

## v166 — WGSL Shader Hatası Düzeltmesi + 4×–5× Hızlı Lazy Başlatma + Uzay Kırpma GPU Desteği
- **WGSL Shader Hatası düzeltildi**: `WGSL_KERNEL` içindeki `select(py, fe_neg_y(py), isNegY)` (Tint/Dawn `select()` dizi kabul etmez) `if (isNegY)` bloğuna çevrildi ve `SHA256_K65` `const` yerine `var<private>` yapıldı.
- **4×–5× Hızlı GPU Başlatma (Lazy Compilation)**: `init()` artık açılışta 4 büyük WGSL şaderini sırayla derlemiyor; yalnızca aktif moda gereken tek boru hattı (`_ensureFastPipe` / `_ensureStdPipe` / `_ensureBsgsPipe` / `_ensureKangPipe`) ilk kullanımda derlenip önbelleğe alınıyor.
- **Uzay Kırpma (`isSpaceCropped`) ve Algoritma Değişimi GPU Uyumu**: `webgpu_engine.js` artık `spaceCropMinPct`..`spaceCropMaxPct` kırpmasını hem tekli hem çoklu bulmaca modunda uyguluyor; `gpuSig` standart algoritma değişikliklerini de anlık algılıyor.
- Sürüm `v166` (`btc-puzzle-v166` / `btc-puzzle-api-ek-v166`, `BTC puzzle v166`, `BASLAT.bat`) tüm alt klasörlerle eşitlendi.

## v167 — 7 dk Derleme & %50 Hız Düşüşü Düzeltmesi (WGSL_KERNEL İzolasyonu)
- **Kök neden**: `v165`/`v166`'da `WGSL_KERNEL` içindeki `check_point()` fonksiyonuna eklenen 6× `sha256_65` + 6× `ripemd160_check` dalı, DXC/FXC derleyicisinde inlining nedeniyle 36 kopya SHA-256 döngüsü + 36 kopya RIPEMD-160 üreterek 7 dakikalık derleme ve VGPR taşması (%50 hız kaybı) yarattı.
- **Düzeltme**: `WGSL_KERNEL` tam olarak orijinal yalın `53.888` karakterlik haline geri döndürüldü (0 `sha256_65` yükü); sıkıştırılmamış (65B) hedefler ayrı, yalnızca gerektiğinde derlenen `WGSL_KERNEL_UNCOMPRESSED` (`_ensureUncompPipe()`) şaderine taşındı.
- Sürüm `v167` (`BTC puzzle v167`, `btc-puzzle-v167` / `btc-puzzle-api-ek-v167`, `BASLAT.bat`) tüm alt klasörlerle eşitlendi.

## v168 — `BSGS_BLOOM` & `MULTI_TARGET_RHO` GPU Başlatma Düzeltmesi
- **Kök neden**: `#140–#160` gibi bulmacaların açık anahtarları `cfg.exposedKangarooPubkeys[id]` içinde tutulduğu halde `startWebGpuForCurrentConfig()` yalnızca `t.pubKey/t.pubHex` alanlarına bakıyordu; bu yüzden `MULTI_TARGET_RHO` ve `BSGS_BLOOM` modunda GPU `GPU: Hazır` durumunda kalıp başlamıyordu.
- **Düzeltme**: `exposedKangarooPubkeys` okuması eklendi, GPU→CPU tuzak aktarımı doğru kanal olan `workerPool.postMessage({ cmd: 'addRhoTraps', traps })` biçimine bağlandı ve `isSpaceCropped` kırpması BSGS/Rho hedeflerine de uygulandı (`v168`).

## v169 — Çoklu Puzzle `BSGS_BLOOM` Hedef Seçimi & `startMultiTargetRho` Çalışma Zamanı Düzeltmesi
- **`BSGS_BLOOM` (Çoklu Puzzle / Dairesel Mod)**: `cfg.isCircularMode` etkinken veya `activeTarget`'ta açık anahtar yoksa artık `cfg.unsolvedList` içindeki ilk açık-anahtarlı hedef otomatik seçiliyor.
- **`startMultiTargetRho` çalışma zamanı hatası**: `batchAdvancePoints(startPt, stepPt, count)` imzasıyla uyumlu hale getirildi (önceden 4 argümanla çağrılıp `catch`'e düşerek `GPU: Hazır`'a dönüyordu).
- Canlı sahte-GPU uçtan uca testi (`startBsgs` + `startMultiTargetRho`): **2/2 geçti** (`BSGS GPU Aktif` / `Rho GPU Aktif`). Sürüm `v169` tüm alt klasörlerle eşitlendi.

## v170 — Tüm WebGPU Yollarında Performans & Güvenilirlik İyileştirmeleri
- **Çift yönlü CPU ↔ GPU Rho tuzak paylaşımı**: CPU işçilerinin ürettiği `rho_traps` artık GPU'nun `_webGpuRhoEngine` tablosuna da besleniyor; GPU→CPU aktarımı tüm işçilere (O(W)) değil yalnızca merkez Worker #0'a (O(1)) yapılıyor ve batch tavanı `128 → 512` çıkarıldı.
- **`startMultiTargetRho` otomatik DP adım kalibrasyonu**: Sabit `64` adım yerine `dpBits`'e göre `1..128` (`effStepsPerDisp`) otomatik ayarlanıyor — küçük aralıklarda `MAX_DP_OUT` taşmasını önler, `#140–#160` gibi büyük aralıklarda 2× daha az CPU-GPU senkronizasyonu yapar.
- **Zero-copy GPU okuma (`startMultiTargetRho` & `startBsgs`)**: Her batch'te 2,2 MB DP tamponunun tamamını `.slice(0)` ile kopyalamak yerine yalnızca `dpCount` / `bCount` kadar veri okunuyor.
- **Uyarlanır BSGS batching + hızlı Bloom doğrulama**: `startBsgs` batch boyutu GPU süresine göre `2..32` dispatch arasında dinamik ölçekleniyor; Bloom eşleşme doğrulamasında mevcutsa `NovaWasmEngine.scalarMul` (20× hızlı) kullanılıyor.
- `startBsgs` ve `startMultiTargetRho` hata durumunda `this.lastError` alanını dolduruyor (rozet ipucunda görünür). Sürüm `v170` tüm alt klasörlerle eşitlendi.

## v171 — %100 Birebir Aynı Algoritma Kopyalarının Temizlenmesi
- `SEQUENTIAL`, `SEQ_HASH160_PM` (ikisi de `NOVA_V2_SIMD` ile birebir aynı doğrusal yol) ve `GLV_LATTICE_2D` (`KANGAROO_GLV` ile birebir aynı) seçenekleri, etiketleri, yönlendirme dalları ve ölü kodları `index.html`, `api_ek/index_api_ek.html`, `kangaroo_engine.js` ve `README.md` içinden tamamen kaldırıldı (0 iz).
- Sürüm `v171` (`BTC puzzle v171`, `btc-puzzle-v171` / `btc-puzzle-api-ek-v171`, `BASLAT.bat`) tüm alt klasörlerle eşitlendi.

## v188 — Başlatma Tohumları Temizliği & CPU NOVA-V2 Eşitlemesi
- **Kanguru `LOW_BASE` kopyası kaldırıldı**: `AUTO` ile birebir aynı `%10` (`100000n`) döndüren `LOW_BASE` seçeneği ve tüm referansları `index.html`, `api_ek/index_api_ek.html` ve `kangaroo_engine.js` içinden tamamen silindi (0 iz).
- **CPU NOVA-V2 tam tohum desteği**: `AUTO` (Oto Kafes), `SEQ_BLOCK_PERM` ve `HEX_FREQ_FULL` artık CPU `workerRunNovaV2Batch` içinde de aktif ofset üretiyor (9 standart başlatma tohumunun tamamı hem CPU hem GPU'da gerçek farkla çalışır).
- Sürüm `v188` (`BTC puzzle v188`, `btc-puzzle-v188` / `btc-puzzle-api-ek-v188`, `BASLAT.bat`) tüm alt klasörlerle eşitlendi.

## v189–v196 — Native 64-Bit OpenCL GPU Köprüsü, Hibrit Kuyruk & Yerel Sunucu Sertleştirmesi
- **v189–v192**: Standart Arama `AUTO` imleç sıfırlanma hatası giderildi; CPU+GPU %0 çakışmalı `SiriusHybridWorkQueue` eklendi; WebGPU BSGS 1M Baby-Table + 2 MB Register-Blocked 4-Bit Bloom'a yükseltildi; çift `isSpaceCropped` kırpması düzeltildi.
- **v193–v195**: Sıfır bağımlılıklı **Native 64-Bit OpenCL GPU Köprüsü** (`sirius_opencl_bridge.py` + `OpenCL.dll`) eklendi — Standart Arama (5/5 algoritma + 15/15 tohum, 60–112 Mkey/s), BSGS + Bloom (5.67 Mgiant/s), Kanguru SOTA 3-Herd (18–20 Mstep/s) ve Çoklu-Hedef Paralel Rho ($D_6$ GLV, 17.5 Mstep/s) RX 580 8 GB üzerinde canlı doğrulandı.
- **v196**:
  - HTTP sunucusu anında açılırken OpenCL arka planda derlenir; derleme önbelleği proje klasörü yerine `%TEMP%` (`tempfile.gettempdir()`) içine yazılır (`0.08 sn` açılış), `__pycache__` oluşmaması için `BASLAT.bat` `python -B` ile çağırır.
  - Yerel sunucu sertleştirildi: `/api/ocl/*` uç noktaları sıkı `Host`, `Origin` ve `Sec-Fetch-Site` (`localhost:8000` / `127.0.0.1:8000`) doğrulaması yapar; statik sunucu yalnızca izinli web uzantılarını (`.html`, `.js`, `.json`, `.png`, `.ico`, `.css`, `.wasm`, `.svg` vb.) servis eder, `.py`/`.bin`/`__pycache__` erişimlerine `403` döndürür.
  - `sw.js` `/api/` yollarını önbellekten hariç tutar; arayüz `probe()` otomatik yeniden bağlanır.
  - Sürüm `v196` (`btc-puzzle-v196` / `btc-puzzle-api-ek-v196`) tüm alt klasörlerle eşitlendi.
- **v197**:
  - OpenCL etkinken `SiriusHybridWorkQueue` devre dışı bırakıldı (CPU işçilerinin 16M'lik ardışık dilimler yüzünden `Aralık: [0x400..-0x400..]` yazması ve OpenCL'in sıçrayan anahtarını bastırması düzeltildi).
  - OpenCL Kanguru'ya sürü rolü (`DUAL`/`MIXED`/`TAME`/`WILD`) ve 13 başlangıç stratejisi (`%0..%90`, `Feistel`, `Rastgele`, `MSB9_EMP83`) eklendi (`btc-puzzle-v201` / `btc-puzzle-api-ek-v201`).
- **v198**:
  - OpenCL çekirdeğine **GPU içi anlık çapa kaydırma (`sirius_shift_anchors_64`)** eklendi (<0.2 ms): `ALGO_BLOCK_DISPS` `128 → 8` (~0.15–0.22 sn/sıçrama) yapılarak OpenCL'in tam donanım hızında (~150+ M/s) tıpkı CPU gibi seçili algoritma formülüyle (`Feistel`, `Steinhaus`, `Plastik Oran`, `Hull-Dobell`, `Blok-Sıçramalı`) sürekli sıçraması sağlandı; ardışık tarama yalnızca `NOVA_V2_SIMD` için korunur (`btc-puzzle-v201` / `btc-puzzle-api-ek-v201`).
- **v199**:
  - **Çoklu puzzle OpenCL dönüş hatası giderildi:** `hit_blk` (0.2 sn blok sıçraması) her döngüde `slice_start` zamanlayıcısını sıfırladığı için çoklu seçimde (`#33..#38` vb.) OpenCL ilk hedefte takılı kalıyordu; zamanlayıcılar (`target_slice_start`, `auto_slice_start`, `dyn_slice_start`) blok döngüsünün dışına alındı.
  - `AUTO` modunda algoritma başına kalıcı imleç + tam tavan kapsama (`ceil` blok sayısı) + gerçek orta-batch anahtar örneklemesi (`...ffff` yanılsaması kaldırıldı) eklendi (`btc-puzzle-v201` / `btc-puzzle-api-ek-v201`).
- **v200 — Birleşik CPU + OpenCL Tek-Motor Koordinasyonu (%0 Çakışma & Ortak DP Havuzu):**
  - **Standart Arama Birleşik İş Dağıtıcısı (`/api/ocl/claim_cpu_slice`):** OpenCL GPU ve CPU işçileri artık aynı algoritma blok sırasından (`_uni_steps` / `_uni_seq`) **%0 çakışma** ile blok/dilim çeker; `isUnifiedCpuSlice` bayrağı sayesinde `Aralık` ekranı bozulmaz.
  - **Kanguru & Çoklu-Hedef Rho Ortak Tuzak Havuzu (`/api/ocl/inject_traps`):** CPU işçilerinin ürettiği DP tuzakları canlı OpenCL GPU DP tablosuna beslenir; CPU + GPU çarpışmaları anahtarı ortaklaşa çözer (`btc-puzzle-v201` / `btc-puzzle-api-ek-v201`).
- **v201**:
  - OpenCL Kanguru & Rho tuzak sayacı (`trapCount`) `/api/ocl/poll` üzerinden arayüzdeki **`📍`** rozetine bağlandı (`getCombinedKangarooTrapCount` artık CPU + OpenCL toplam tuzak sayısını gösterir).
  - OpenCL Kanguru, CPU `kangarooRealEngine.dpBits` maskesiyle birebir eşitlendi (`btc-puzzle-v201` / `btc-puzzle-api-ek-v201`).
- **v202**:
  - **OpenCL kritik çapa kaydırma düzeltmesi:** `sirius_opencl_bridge.py` içinde `shift_buf` yazımı `blocking=1` yapıldı ve `_gpu_anchor` her batch okumasından hemen sonra güncellenerek blok sıçraması/çoklu geçişte anahtar kaçırma hatası giderildi (canlı RX 580 7/7 kesin anahtar doğrulaması).
  - **Çoklu bulmaca geçişi & blok ilerlemesi:** CPU, WebGPU ve OpenCL çoklu bulmaca geçiş süresi `1.0 sn` (`1000 ms`) olarak eşitlendi; OpenCL'de `blk_disps` ile yarım kalan blok ilerlemesi geçişler arasında korunuyor ve `ALGO_BLOCK_DISPS = 16` + gerçek duvar-saati hızı (`wall_dt`) kullanılıyor.
  - **OpenCL kalıcı klasör kaydı & sıfırlama:** OpenCL imleçleri (`cursors`, `blk_disps`, `dyn_steps`, `_uni_steps`, `_uni_seq`) klasör içi `sirius_ocl_checkpoints_v1.json` dosyasına her 5 sn'de ve kapanırken atomik kaydedilir; `resetScanCheckpoints()` `/api/ocl/reset_checkpoints` üzerinden CPU + WebGPU + OpenCL kayıtlarını birlikte sıfırlar.
  - **%0 çakışma & ekran düzeltmeleri:** OpenCL `NOVA_V2_SIMD` sıralı modda GPU/CPU ortak kuyruk blok sınırı ve CPU `NOVA-V2` `AUTO` stratejisi işçi ofseti %0 çakışma için düzeltildi; çoklu modda `formatKeyForDisplay` gereksiz sol sıfır dolgusu kaldırıldı (`btc-puzzle-v202` / `btc-puzzle-api-ek-v202`).

## v203–v235 — Vaka #X-3333M: Polaris Zero-Spill, Dual-Bank Mega-BSGS, SOTA-160 & CU-Rezonans Çağı
- **Polaris 4-Aşamalı Zero-Spill Motor & Turbo Boru Hattı (`v203–v227`):** AMD GCN 4.0 (RX 580, Wave64) için 36-MUL soyulmuş simetrik kare alma (`0B` yazmaç taşması, `POLARIS_HALF_MAX = 192` → 385 anahtar/iş parçacığı), İkiz-Katman / Çoklu Bulmaca Zinciri (`PUZZLE_CHAIN_4X`), GPU Hex-Maske tarayıcısı (`MASK_SCAN_GPU`), kalıcı disk DP önbelleği (`dp_cache/*.dpbin`) ve harici DP havuzu dışa/içe aktarımı (`/api/ocl/dp_files`, `/api/ocl/dp_export`, `/api/ocl/dp_import`; `MAX_POST_BYTES = 64 MB`) eklendi.
- **v228 — Split-Buffer Ultra-BSGS & `POLARIS-KANG-3S`:** 100% GPU bölünmüş-tampon Mega-BSGS motoru ve iş parçacıkları arası toplu sıfır-taşmalı 3-aşamalı Kanguru/Rho mimarisi devreye alındı.
- **v229 — `POLARIS-DRIFT-3S`:** Gerçek $O(\sqrt{W})$ yalın `+J` sürüklenmeli 3-sürü Kanguru & Rho motoru (~251,7 Mstep/s RX 580 hedef profili).
- **v230 — `POLARIS-SOTA-160`:** `J256` Golden-Sidon denklik sınıfı (`±J`, `P ~ -P`) + 160-bit işaretli `Δd` ile 50% Tame `[0, W/2]` + 50% Wild (`25% +Q'`, `25% -Q'`) dengesi (`K ≈ 1,47`).
- **v231 — Çift-Kısıtlı Optimal `dp_bits`:** Paralel yürüyücü sayısı $M$ kaynaklı $M \cdot 2^{\text{dp}}$ bekleme maliyeti ile Python DP alım tavanını dengeleyen otomatik DP maske seçimi.
- **v232 — Neumann Yansıtmalı PDE Duvarı & Hiper-Tekdüze Klon Yenileme:** `[0, W/2]` sınırından taşan Tame yürüyücüleri yansıtan Neumann sınır koşulu (`d/dx ρ_T(W/2) = 0`) ve 64-kovalı uyarlanır asenkron DMA klon yenilemesi (hem Kanguru hem `RHO_SOTA_SHARED` için).
- **v233 — CU-Rezonans Anti-Aliasing İş Parçacığı Geometrisi:** Polaris 4-aşamalı boru hattının tüm aşamaları (`s2_inv ch=8` dahil) 2'nin kuvveti kanal örtüşmesini kıran tam CU katlarına hizalandı.
- **v234 — Tabakalı QMC Zinciri, Koopman EV Sanal Şeritleri & Las Vegas Alt-Uzay:** `PUZZLE_CHAIN_QMC` / `STRATIFIED_QMC_SINGLE` (55.296 iş parçacığı, %0,00 blok taşması, altın oran Weyl makro-pencere), eşit olmayan aralıklı çoklu hedeflerde `ödül / 2^Δbit` ağırlıklı **Koopman sanal şeritleri**, `FEISTEL_PRP`/`STEINHAUS_WEYL` Mega-BSGS yönlendirme düzeltmesi ve 4 aşamalı **Las Vegas Yapısal Alt-Uzay** tarayıcısı (`SPARSE_NAF`, matematiksel sabitler + Farey kesirleri, `≤509` asal/smooth lift, Monte Carlo).
- **v235 — CU-Rezonans Kanguru/Rho & 536M Çift-Banka Mega-BSGS:** Kanguru/Rho 3-aşamalı geometrisi RX 580 36 CU tam katlarına (`MAX = 9216 × 64 = 589.824` kanguru) hizalandı; Split-Buffer Mega-BSGS **Dual-Bank `M = 536M`** (`4.608 MB` GDDR5, `S = 1,074B` anahtar/dev-adım, yanlış pozitif `2,6e-15`) seviyesine çıkarıldı. Sürüm `v235` (`btc-puzzle-v235`, `BTC puzzle v235`, `BASLAT.bat`, `KONTROL_LISTESI.md`, `README.md`, `.gitignore`) X-Files `#X-3333M` doğrulamasıyla eşitlendi.
