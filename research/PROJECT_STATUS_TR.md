# NNGA proje durum kaydı

Son güncelleme: 2026-12-16

## Tek güncel rapor ve savunma açıklamaları

- Yeni eğitim başlatılmadı. Takip deneyleri tek tam İngilizce raporda birleştirildi:
  [43 sayfalık güncel rapor](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf).
- Önceki ayrı beş sayfalık sonuç eki artık teslim belgesi değil. Kaynak Word dosyası kilitli
  olduğundan bütünleşik tam sürüm `Updated` adıyla kaydedildi; açık dosyaya müdahale edilmedi.
- 26 şeklin yorum ve olası hoca soruları, 6/10/12. epoch validation-loss artışları ve 12 noktalı
  ham eğrinin yakın görünümü Appendix D'de. Türkçe: [savunma rehberi](DEFENSE_GUIDE_TR.md).
- Bu son güncellemede GUI kullanılmadı. Değişen PDF sayfaları görsel kontrol edildi; yeni DOCX
  ek bölümünün Word'deki sayfa akışı yeniden render edilmedi. Ayrıntı: [doğrulama notu](../docs/RESULTS_UPDATE.md).
- Teslim odağı, gelecek çalışma seçenekleri ve kısa açıklama:
  [teslim notu](SUBMISSION_FOCUS_AND_NEXT_STEPS_TR.md).

## Güncel ek çalışma — kaynak verisiyle boya çeşitlendirmesi

- **Gerçek eğitim tamamlandı; paket doğrulandı.** Kontrol/stain kolları aynı orijinal
  last-block modelden başladı; yalnız mevcut 91.000 train ve 19.500 validation kullanıldı.
- Model26 sınıf arasından tahmin yapmaya devam eder; kullanıcı organ bilgisi vermez.
- 12 histoloji alt sınıfında H/E boya çeşitlendirmesi, iki kolda 6'şar epoch ve eşit seçim kuralı.
- Python3.10 yerel altyapı testleri ve train görüntülerinden renk önizlemesi doğrulandı;
  bunlar modelin dış veri başarısının iyileştiğini göstermez.
- Kontrol epoch 2, stain epoch 5 seçildi. Boya-proxy macro-F1 %98,8336 → %99,1457;
  temiz validation accuracy %99,7641 → %99,7385 (46 → 51 hata).
- Paket 24 dosya hash'iyle doğrulandı; iki modelin bildirilen checkpoint hash'leri sabitlendi.
  Ağırlıklar Drive'da; sonraki Colab gerçek dosyaları yeniden hash ile doğrulamalı.
- İki sabit checkpoint'in üç gerçek karşılaştırması tamamlandı ve paketler doğrulandı.
  Temiz test accuracy kontrol/stain %99,8000/%99,8051; CRC %10,1317/%16,8693
  (eski model %20,5674). LungHist'in dört yönteminde de boya kolu ilerledi;
  accuracy %13,0246–%37,6266 aralığında. Dış genelleme bütünüyle çözülmedi.
- Kanıt: [eğitim sonucu](SOURCE_ONLY_STAIN_TRAINING_V1_RESULT_TR.md).
- Karşılaştırma uygulaması hazır: [ayrı değerlendirme Colab'ı](../docs/SOURCE_ONLY_STAIN_COMPARISON.md).
  İlk 3 kod hücresi model/kanıt doğrular; 4–5 CRC, 6–7 LungHist700, 8–9 bütün iç test.
  CRC 1.974, LungHist 691 × 4, iç test 19.500 × 16 görüntü/koşul tam işlendi.
  779 kaynak dosya hash'i; 633.476 yeni tahmin/olasılık vektörü ve 312.000 eski vektör
  doğrulandı. Oturum kesintisi eksik sonuç bırakmadı; yeniden çalıştırma gerekmiyor.
- Sonuçlar: [tam karşılaştırma](SOURCE_ONLY_STAIN_COMPARISON_V1_RESULT_TR.md).
- Tasarım ve kullanım: [Source-only stain training](../docs/SOURCE_ONLY_STAIN_TRAINING.md).

Bu dosya, küçük bir pilotun yanlışlıkla bütün veri setinde tamamlanmış bir denetim gibi
anlatılmasını önlemek için projenin tek durum kontrol listesidir. Bir adım ancak aşağıdaki
tanımlara göre işaretlenir.

## Durumların anlamı

- **Tüm kapsamda doğrulandı:** Amaçlanan veri kapsamının tamamı işlendi, çıktı kaydedildi ve
  gerekli kontroller yapıldı.
- **Pilot tamamlandı:** Yöntem yalnızca açıkça belirtilen küçük/temsilci kapsamda çalıştırıldı.
  Bütün veri seti için sonuç sayılmaz.
- **Devam ediyor:** İşin bazı parçaları tamamlandı fakat kabul koşulları henüz karşılanmadı.
- **Başlamadı:** Kod taslağı veya düşünce bulunabilir; doğrulanmış uygulama henüz yoktur.
- **Öğrenme bekliyor:** Teknik çıktı hazır olsa bile Mehmet ile açıklama/geri anlatım kontrolü
  tamamlanmamıştır.

## 1. Kapsam ve etiket anlamı

| İş | Durum | Kapsam ve eksik |
|---|---|---|
| Profesör konuşmasının çözümlenmesi | Tüm kapsamda doğrulandı | Transcript incelendi; sekiz sınıflı image classification istendiği kaydedildi. |
| 8 üst grup / 26 alt sınıf envanteri | Tüm kapsamda doğrulandı | `config/label_taxonomy.json` ve ana veri denetim raporu hazır. |
| 26 etiketin Mehmet tarafından savunulabilecek düzeyde öğrenilmesi | Öğrenme bekliyor | Teknik tablo hazır; bütün etiketlerin anlamı birlikte tekrar edilmedi. |
| Nihai hedefin profesörle doğrulanması | Başlamadı / bilinçli ertelendi | Mehmet şimdilik mesaj göndermeme kararı verdi. Final deneyden önce yeniden değerlendirilecek. |

## 2. Bütün veri setine uygulanmış temel denetimler

Bu bölümdeki sonuçlar yalnızca iki sınıfa değil, 130.000 kabul edilen görüntünün tamamına aittir.

| İş | Durum | Kanıt |
|---|---|---|
| Dosya sayımı ve 8/26 klasör yapısı | Tüm kapsamda doğrulandı | 26 alt sınıf × 5.000 = 130.000 görüntü. |
| Görüntü açılabilirlik/bozulma kontrolü | Tüm kapsamda doğrulandı | 130.000/130.000 kabul edilen görüntü açıldı; bozuk görüntü yok. |
| Boyut, kanal ve gerçek dosya formatı | Tüm kapsamda doğrulandı | RGB; 129.997 adet 512×512, üç adet 640×640; 5.000 PNG içerikli `.jpg` belirlendi. |
| SHA-256 exact-duplicate denetimi | Tüm kapsamda doğrulandı | 1.318 grup, 2.673 grup üyesi, 1.355 fazladan birebir kopya; sınıflar arası exact grup yok. |
| Kaynak veri/provenance araştırması | Devam ediyor ama ana envanter hazır | Kaynak veri sayıları ve bilinen augmentation bilgisi kaydedildi; hasta/slide kimlikleri yerel dosyalardan geri getirilemiyor. |

## 3. Yakın kopya ve augmentation-family denetimi

Şu anda bulunduğumuz aşama burasıdır.

| Alt adım | Durum | Tam kapsam / eksik |
|---|---|---|
| pHash pilot kodu | Pilot altyapısı tamamlandı | Aday üretimi, uzaklık histogramı, örnekleme ve temas sayfaları çalışıyor. |
| İki-alt-sınıf pHash taraması | Pilot tamamlandı | Yalnızca `brain_glioma` ve `lung_scc`: 10.000 görüntü, 24.995.000 sınıf-içi çift. |
| Pair ID ve inceleme tablosu | Pilot altyapısı tamamlandı | `P0001`–`P0120`; CSV/JSON/temas sayfası eşleşme hatası 0. |
| SHA-256 pozitif kontrolü | Pilot kapsamında tamamlandı | Pilot içindeki 279 exact `lung_scc` çiftinin tamamı pHash 0. |
| İlk görsel yorum | Pilot kapsamında ön inceleme tamamlandı | Codex destekli ön inceleme raporlandı; bu, resmi ortak etiket tablosunun tamamlandığı anlamına gelmez. |
| Eski 120-pair pilotun izlenebilir etiketlenmesi | Devam ediyor / pilot kaydı | 8 exact satır hazır, 112 satır bekliyor; bu pHash-yanlı iki-sınıf örneklemi nihai kalibrasyon kümesi değildir. |
| Bütün 26 sınıflı resmi kalibrasyon kümesi | Development ve holdout değerlendirmesi tamamlandı | 1.342 çiftin 671 development ve 671 holdout bölümü işlendi; bu yöntem kalibrasyon/evaluation kümesidir, 130.000 görüntülük tarama değildir. |
| Kalibrasyon insan-inceleme paketi | Tüm 278 aday incelendi | Development 139/139 ve score-blind holdout 139/139 AI-destekli karar kaynağına sahiptir. Holdout kararı: 15 aynı-kaynak, 124 bağımsız. |
| Bağımsız negatif kontroller | Holdout ile doğrulandı | Holdout'taki 124 bağımsız referansın 120'si kesin `independent`, dördü güvenli `uncertain`; yanlış `same_source` 0. |
| Tekrar üretilebilir ORB/RANSAC doğrulaması | Holdout ile doğrulandı | Aynı scorer hash'iyle 671/671 holdout çifti skorlandı; kesinti sonrası 671 karar kayıtlı skorlardan yeniden üretildi. |
| Birleşik duplicate karar kuralı v1 | Dondurulmuş holdout değerlendirmesi tamamlandı | 547/547 aynı-kaynak bulundu; 120 bağımsız kesin ayrıldı; 4 MRI/CT çifti `uncertain`; kesin kararlarda hata 0. Bu kanser sınıflandırma başarısı değildir. |
| Uzaklık 12 üzerindeki recall/kaçırma kontrolü | Kontrollü sentetik kapsamda tamamlandı | 1.040 kesin sentetik pozitifin 552'si (%53,08) pHash 12 üzerindeydi; doğal akrabalar ve diğer aday kanalları henüz ölçülmedi. |
| Kan yayması mikroskopisi doğrulaması | Holdout tamamlandı | 102 çift; `uncertain` 0, kesin kararlarda hata 0. |
| Pap smear mikroskopisi doğrulaması | Holdout tamamlandı | 130 çift; `uncertain` 0, kesin kararlarda hata 0. |
| CT doğrulaması | Holdout tamamlandı | 51 çift; iki bağımsız çift güvenli `uncertain`, kesin kararlarda hata 0. |
| Diğer MRI alt sınıfları | Holdout tamamlandı | 75 çift; iki bağımsız çift güvenli `uncertain`, kesin kararlarda hata 0. |
| Diğer H&E histopatoloji alt sınıfları | Holdout tamamlandı | 313 çift; `uncertain` 0, kesin kararlarda hata 0. |
| Ölçeklenebilir aday üretimi v1 | Pilot tamamlandı / tam taramaya kabul edilmedi | 1.748 kalibrasyon görüntüsü: pHash ≤32 %100 recall fakat çiftlerin %94,5'i; ResNet18 top-50 %99,54 recall ve 5 kaçırma. |
| Ölçeklenebilir aday üretimi v2 | Kalibrasyon pilot kapısı geçti | 1.748 görüntüde robust top-10: 1.094/1.094 aynı-kaynak, 30/30 doğal çift; 18.012/224.926 (%8,01) aday. Tam veri sonucu değildir. |
| Daha büyük retrieval/capacity pilotu | Pilot tamamlandı / robust top-10 kapısı geçmedi | 8.248 görüntüde top-10 1.092/1.094; iki `brightness_1_20` çifti rank 24/27. 122.211 aday = 14,82 çift/görüntü. |
| Post-hoc pHash≤8 safety kontrolü | Exploratory tamamlandı / bağımsız doğrulama değil | `top-10 ∪ pHash≤8` iki scaled-pilot kaçağını 817 ek adayla geri aldı ve v2.1'i motive etti; sonraki frozen v2.1 holdout sonucu aşağıdadır. |
| Candidate Generator v2.1 kaynak-ayrık retrieval holdout | Frozen holdout tamamlandı / kabul kapısı geçmedi | Önceki yollar ve exact gruplarla kesişmeyen 7.644 görüntüde v2.1 birleşimi 1.039/1.040 kontrollü pozitif buldu; tek `combined_stress` kaçağı nedeniyle tam-recall kapısı geçmedi. Yük 14,991 çift/görüntü. |
| Candidate Generator v2.2 ikinci kaynak-ayrık retrieval holdout | Frozen holdout tamamlandı / kabul kapısı geçmedi | Önceki scaled pilot ve v2.1 yollarıyla kesişmeyen 7.644 görüntüde `top-15 ∪ pHash≤8`, 1.039/1.040 kontrollü pozitifi buldu. Tek `brightness_1_20` kaçağı nedeniyle tam-recall kapısı geçmedi; yük 21,765 çift/görüntü. |
| Candidate Generator v2.3 | Tam retrieval ara aşamaları tamamlandı / yük ve doğal-referans kapılarında durdu | `top-15 ∪ pHash≤12` kuralıyla 130.000 görüntünün 1.107 hash-kayıtlı retrieval artifact'ı tamamlandı. Salt-okunur birleşim 4.621.932 aday = 35,553 çift/görüntü buldu ve dondurulmuş 25 sınırını geçti. V2.4 tam-artifact analizi ayrıca v2.3 birleşiminin doğal referanslarda 22/23 kaldığını, `N000123` çiftinin full-index top-15 içinde olmadığını gösterdi. 1.393/1.393 exact çift kapsandı. Final candidate dosyaları yazılmadı. |
| Candidate Generator v2.4 modality-aware karşı-olgusal | Tam-artifact ablation tamamlandı / kabul kapısı geçmedi | Config `ee3d2c1e…92cb71` ile hash-kilitli salt-okunur değerlendirme 2.491.553 aday = 19,1658 çift/görüntü buldu. Exact 1.393/1.393, kontrollü 1.040/1.040, cross-group 0 ve yük kapısı geçti; doğal aynı-kaynak kapısı 22/23 kaldı. Eksik `N000123`, pHash=34 olan bir serviks çiftidir ve hem full v2.3 hem v2.4 birleşiminde yoktur. Rapor SHA-256 `01e0d5c7…980b25`; 17/17 bağımsız kontrol geçti. Kural kabul edilmedi; scoring/family/split/training başlamadı. Ayrıntı: `research/CANDIDATE_GENERATOR_V2_4_COUNTERFACTUAL_RESULT_TR.md`. |
| N000123 full-index rank-crowding tanısı | Tam-kapsam salt-okunur tanı tamamlandı / v2.5 seçilmedi | Dört kanalın full 25.000-serviks rank'ları ölçüldü; `N000123` için en iyi yön autocontrast+multicrop kanalında rank 34'tür. Önceden tanımlanmış grid içinde ilk kapsayan K=40, 2.994.870 aday = 23,037 çift/görüntü ile kapasiteyi geçmez; K=50 26,065 ile geçer. Frozen K=15 robust 355.588 ve full v2.4 2.491.553 birebir yeniden üretildi. 42/42 bağımsız kontrol geçti. Bu tek-pair tanısı K=40'ı v2.5 olarak kabul ettirmez; scoring/family/split/training başlamadı. Ayrıntı: `research/CANDIDATE_GENERATOR_V2_4_RANK_CROWDING_RESULT_TR.md`. |
| Candidate Generator v2.5 prospective doğrulama | Tamamlandı / kabul kapısı geçmedi | Dondurulmuş 256 görsel karar private strata ile tek seferlik açıldı: candidate bölgesinde 20 aynı-kaynak + 59 bağımsız + 1 belirsiz; outside bölgesinde 16 aynı-kaynak + 160 bağımsız + 0 belirsiz bulundu. Önceden gerekli outside aynı-kaynak sayısı 0 olduğu için V2.5 reddedildi. Outside kaçaklar brain MRI 6, kidney CT 6 ve lymphoma histology 4'tür. Diğer sekiz kapı geçti; 137/137 test başarılı. Scoring/family/split/training başlamadı. Ayrıntı: `research/CANDIDATE_GENERATOR_V2_5_PROSPECTIVE_AUDIT_RESULT_TR.md`. |
| V2.6 16-kaçak full-index rank tanısı | Tamamlandı / top-K yükseltme yolu uygun değil | Colab/T4 tanısı 139 artifact'ı doğruladı ve frozen top-15 union'ları birebir yeniden üretti. Altı brain MRI hedefini kapsayan minimum K=2.076; grid içinde recovery yoktur. Kidney minimum K=28 ve lymphoma K=29'dur, fakat lymphoma K=30 tek başına yükü 25,796 çift/görüntüye çıkarır. Üç gruba ortak K=20 bile 25,072 ile kapasiteyi aşar ve 16 hedefi kapsamaz. Rapor SHA-256 `88902b9c…6973f`; 142/142 test geçti. V2.6 seçilmedi; family tanımının same-2D augmentation ile patient/series arasında açıkça ayrılması gerekiyor. Ayrıntı: `research/CANDIDATE_GENERATOR_V2_6_MISSED_PAIR_RANK_DIAGNOSTIC_RESULT_TR.md`. |
| Same-2D leakage-family hedefi ve 16-çift geliştirme adjudication'ı | Tamamlandı / hedef donduruldu | `same_2d_augmentation_family_v1` Mehmet'in onayıyla donduruldu. Dondurulmuş scorer/rule 16 çiftte önce 4 aynı-kaynak, 7 bağımsız ve 5 belirsiz üretti; beş CT belirsizi orijinal çözünürlükte ayrı adjudication ile bağımsız kabul edildi. Nihai geliştirme referansı 4 aynı-2D + 12 bağımsız + 0 belirsizdir. K=2.076 isteyen MRI çifti farklı 2D kesit olduğu için same-2D hedefinde recall zorunluluğu değildir. Final CSV SHA-256 `e5b93fd2…79bca`; bu hasta-düzeyi gold standard değildir. Ayrıntı: `research/V2_6_SAME2D_DEVELOPMENT_RESULT_TR.md`. |
| V2.6 aynı-leaf rank 16–30 karşı-olgusalı | Tam-artifact tanı tamamlandı / kapasite kapısı geçmedi | Dört same-2D geliştirme çifti 4/4 bulundu ve frozen top-15 yeniden üretildi; ancak Kidney 112.337 + Lymphoma 249.922 = 362.259 yeni aday toplam yükü 3.357.129'a, yani 25,824 çift/görüntüye çıkardı. Frozen 25 sınırı 107.129 çift aşıldı. Rapor SHA-256 `1a3d1bed…540f9`; v2.6 reddedildi ve prospective audit/family/split/training başlamadı. Ayrıntı: `research/CANDIDATE_GENERATOR_V2_6_SAME_LEAF_COUNTERFACTUAL_RESULT_TR.md`. |
| V2.6a bounded same-leaf/channel grid | Full-artifact development tanısı geçti / prospective doğrulama bekliyor | Üç profil de 4/4 geliştirme çiftini buldu. All-channel 25,117 ile kapasiteyi geçemedi; önceden dondurulan seçim kuralı 3.116.598 aday = 23,974 çift/görüntü üreten Kidney-all/Lymphoma-raw-multicrop profilini seçti. Rapor SHA-256 `1b678e71…591bf7`; bu yalnız yeni prospective audit hipotezidir. Ayrıntı: `research/CANDIDATE_GENERATOR_V2_6A_BOUNDED_GRID_RESULT_TR.md`. |
| V2.6b path-disjoint score-blind prospective audit | Tamamlandı / iki prospective kapı geçmedi | Frozen 160 karar tek seferlik açıldı. Candidate 32 çiftte 9 aynı-2B + 23 bağımsız; outside 128 çiftte 15 aynı-2B + 112 bağımsız + 1 belirsiz bulundu. Outside pozitif 0 ve unresolved uncertain 0 kapıları kaldı; diğer yedi kapı geçti. V2.6b reddedildi; scoring/family/split/training başlamadı. Ayrıntı: `research/CANDIDATE_GENERATOR_V2_6B_PROSPECTIVE_AUDIT_RESULT_TR.md`. |
| V2.3 Colab/local çalıştırıcı ve throughput shard | Pilot tamamlandı / tarihsel preflight | Hash-korumalı notebook ve tek uygulama script'i hazırlandı. Yerel RTX 3050'de 26×10=260 görüntü: 3.169 birleşik aday, 12,188 çift/görüntü, source-group dışı çift 0; descriptor 17,139 saniye. Hash manifesti ve çıktı şekilleri doğrulandı. Bu küçük-shard sonucu full-run süre/adet tahmini veya model metriği değildir; sonraki tam çalışma ayrı satırlardadır. |
| V2.3 resumable full-retrieval orchestration | Tam retrieval çalıştırıldı / güvenli resume doğrulandı | Colab kesintisinden sonra aynı contract ile 1.107 artifact doğrulanıp yeniden hesaplanmadan kullanıldı. Descriptor, pHash, robust ve pHash-block retrieval tamamdır; finalleştirme 35,553 çift/görüntü yük kapısında güvenli biçimde durdu. Bu, veri kaybı veya bozuk run değildir. |
| V2.3 tam-veri yük tanısı | Tüm kapsamda doğrulandı / kapı geçmedi | İndirilen salt-okunur JSON'un SHA-256'sı `be990ff9…b298cb`. Global ve sekiz grup toplamları, union formülleri, 1.107 stage sayısı, 1.393/1.393 exact kapsamı ve 43,598 günlük seri süre hesabı bağımsız yeniden hesaplandı. Ayrıntı: `research/CANDIDATE_GENERATOR_V2_3_FULL_LOAD_GATE_TR.md`. |
| Natural near-duplicate audit v1 | Challenge-set, frozen-rule karşılaştırması ve ikinci-aşama adjudication tamamlandı | İlk güvenli konsensüs 21 aynı-kaynak ve 299 bağımsızdı. Kalan 25 çift score-aware, AI-destekli ve uzman-olmayan adjudication'da 2 aynı-kaynak + 23 bağımsız olarak sonuçlandı. Nihai 345 referans: 23 aynı-kaynak, 322 bağımsız, 0 belirsiz. Aynı-kaynakların 23/23'ü 6.604-görüntülük audit indeksinde candidate tarafındaydı; full 130.000 indeksinde `N000123` top-15 dışında kaldı ve v2.3/v2.4 üyeliği 22/23 oldu. Bu örneklenmiş challenge-set kanıtıdır, bütün doğal çiftlerde %100 recall garantisi değildir. |
| Yöntemin 26 alt sınıfın tamamına uygulanması | Retrieval tamamlandı / duplicate scoring başlamadı | 130.000 görüntünün 26 yaprağı descriptor ve pHash retrieval'dan geçti; birleşim yük kapısında durdu. Modality-aware v2.4 doğrulanmadan 4,62 milyon çift skorlanmayacak. |
| Sınıflar arası perceptual-duplicate kontrolü | Candidate retrieval tamamlandı / karar verilmedi | Aynı uyumlu kaynak grubu içindeki cross-leaf çiftlere izin veren tam retrieval çalıştı; fakat candidate olmak duplicate kararı değildir ve frozen scorer henüz uygulanmadı. |
| 130.000 görüntü için practical known-family componentleri | Tamamlandı / kapsamı sınırlı | Bütün exact gruplar ve frozen auditlerden gelen 85 benzersiz doğrulanmış/ihtiyatlı bağlantı transitif componentlere çevrildi. 128.560 component vardır; 1.402'si çok görüntülüdür. Bilinmeyen bütün same-2D veya patient/series bağları bulunmuş sayılmaz. |

## 4. Split durumu

| İş | Durum | Neden |
|---|---|---|
| Sabit naive 70/15/15 manifest | Başlamadı / yalnız literature-comparison için opsiyonel | Eski pilotların rastgele split'i final manifest değildir. Ana deney artık aşağıdaki sabit practical manifesti kullanacaktır. |
| Exact-duplicate-aware manifest | Tamamlandı | 130.000 görüntünün bütün 1.318 exact grubu aynı splitte tutuldu; cross-split exact grup 0. |
| Practical known-family-aware manifest | Tamamlandı / ana deney split'i | Exact gruplar ve 85 benzersiz doğrulanmış/ihtiyatlı review bağlantısı transitif componentlere dönüştürüldü. 26 leaf'in her birinde 3.500/750/750; toplam 91.000/19.500/19.500. Manifest SHA-256 `999bf7a9…cf171`. Bu bilinmeyen bütün near-duplicate veya patient/series bağlarını garanti etmez. |
| Split sızıntı doğrulaması | Bilinen aileler için tamamlandı | Cross-split exact=0, review edge=0, family component=0; 130.000 yol tam bir kez mevcut ve ikinci üretimde manifest hash'i değişmedi. Ayrıntı: `research/PRACTICAL_LEAKAGE_REDUCED_SPLIT_V1_TR.md`. |

## 5. Model ve sonraki aşamalar

| İş | Durum | Açıklama |
|---|---|---|
| Trainer altyapısı | Tamamlandı / ilk tam koşuda doğrulandı | 8/26 hedef ve dört mimari destekleniyor. Frozen practical manifest eğitim öncesi SHA-256 ile doğrulanıyor. 26 leaf tahminlerinden sekiz parent metriği, görüntü bazlı tahmin/olasılık CSV'si, iki seviyeli rapor/confusion matrix, öğrenme eğrileri, erken durdurma ve frozen-BatchNorm davranışı ilk tam baseline'da çalıştı. Ayrıntı: `research/TRAINER_HARDENING_V1_TR.md`. |
| SmallCNN smoke test | Smoke test tamamlandı | Yalnızca sistemin uçtan uca çalıştığını gösterir; performans sonucu değildir. |
| ResNet18 8-grup pilotu | Pilot tamamlandı | Rastgele image-level split nedeniyle final sonuç değildir. |
| DenseNet121 26-sınıf küçük reproduction | Pilot/reproduction tamamlandı | Küçük örnek ve rastgele split; final sonuç değildir. |
| ResNet18 26-leaf tam baseline | Tamamlandı / artifact paketi yerelde doğrulandı | Pretrained frozen-head ResNet18, sabit split ve seed 42 ile 13 epoch çalıştı; epoch 9 validation macro-F1 ile seçildi. Test leaf accuracy `0,913026`, macro-F1 `0,912455`, balanced accuracy `0,913026`; parent accuracy `0,997744`. 19.500 benzersiz test tahmini, manifest hash'i ve iç artifact hash'leri doğrulandı. Parent sonucu klinik kanser doğruluğu değildir. Ayrıntı: `research/RESNET18_26LEAF_BASELINE_RESULT_TR.md`. |
| SmallCNN 26-leaf baseline | Tamamlandı / artifact paketi yerelde doğrulandı | Sıfırdan öğrenen yaklaşık 97 bin parametreli SmallCNN, aynı frozen manifest ve seed 42 ile 25 epoch çalıştı; epoch 25 validation macro-F1 ile seçildi. Test leaf accuracy `0,955846`, macro-F1 `0,955916`, balanced accuracy `0,955846`; parent accuracy `0,999231`. Split, 19.500 tahmin, metrik aritmetiği ve artifact hash'leri doğrulandı. Ayrıntı: `research/SMALLCNN_26LEAF_BASELINE_RESULT_TR.md`. |
| Adil model karşılaştırması | İki baseline + bir kontrollü ablation tamamlandı | Aynı 19.500 test yolunda last-block ResNet18 leaf accuracy/macro-F1 `0,996462/0,996462` ile SmallCNN'in `0,955846/0,955916` ve frozen-head ResNet18'in `0,913026/0,912455` sonuçlarının üzerindedir. Fine-tune yalnız-correct sayısı SmallCNN'e karşı 832 (tersi 40), frozen-head modele karşı 1.660'tır (tersi 33). Bu shared-benchmark ve veri-setine özgü sonuçtur; klinik ya da dış veri üstünlüğü değildir. |
| ResNet18 last-block fine-tuning | Tamamlandı / artifact paketi yerelde doğrulandı | Önceki epoch-9 best checkpointten yeni optimizer/history ile yalnız `layer4 + fc` eğitildi. Epoch 11 validation macro-F1 ile seçildi. Test leaf accuracy `0,996462`, macro-F1 `0,996462`; parent accuracy `0,999897`. 19.500 test yolu, split/init hash'leri, artifact hash'leri, olasılıklar ve metrik aritmetiği doğrulandı. Sonuç shared-benchmark ablation'dır; klinik doğrulama değildir. Ayrıntı: `research/RESNET18_LASTBLOCK_FINETUNE_RESULT_TR.md`. |
| ResNet18 hata ve kalibrasyon audit'i | Tamamlandı / 69 görüntü görsel incelendi | 69 leaf hatasının 67'si aynı parent içinde, ikisi cross-parent'tır. Oral normal/SCC çifti 34 hata üretir. Yanlışların 23'ü >=0,90, yedisi >=0,99 confidence taşır. ECE `0,001032`, NLL `0,010893`, Brier `0,005630`, top-2 accuracy `0,999949` ölçüldü. 12 temas sayfası ve 17 hash-korumalı çıktı üretildi. Bu test-seti post-hoc audit'idir; klinik kalibrasyon değildir. Ayrıntı: `research/RESNET18_LASTBLOCK_ERROR_ANALYSIS_V1_TR.md`. |
| Genetik algoritma | Proxy search ve tam-veri validation-only doğrulama tamamlandı / test açılmadı | 24 benzersiz proxy trial sonrasında seçilen `GA_G01_C02` ve `RANDOM_002`, aynı 91.000/19.500/0 train/validation sözleşmesinde 12 epoch'a kadar yeniden eğitildi. GA full-validation macro-F1 `0,996103985`, random `0,995640228`; fark GA lehine yalnız `+0,0464` yüzde puandır. Elle seçilmiş baseline'a göre GA `+0,0156`, random `-0,0308` yüzde puandır. GA validation kazananıdır fakat tek seed ve küçük fark genel GA üstünlüğü kanıtlamaz. Paket SHA-256 `01bf6413…e0a8bb`; 17/17 artifact doğrulandı, test artifact'i 0 ve `test_evaluated=false`. Ayrıntılar: `research/GA_RESNET18_LASTBLOCK_V1_RESULT_TR.md`, `research/GA_RANDOM_FULL_CONFIRMATION_V1_PLAN_TR.md` ve `research/GA_RANDOM_FULL_CONFIRMATION_V1_RESULT_TR.md`. |
| GA/random shared-test değerlendirmesi | Tamamlandı / artifact ve tahminler bağımsız doğrulandı | Aynı 19.500 frozen test yolunda GA leaf accuracy/macro-F1 `0,995795/0,995794`, random `0,995744/0,995745` verdi. GA yalnız bir ek görüntü doğru bildi: GA-only 52, random-only 51, exact McNemar `p=1,0`; anlamlı üstünlük kanıtı yoktur. GA 82, random 83 leaf hatası üretirken önceki elle seçilmiş last-block baseline 69 hatayla ikisinden de iyi kaldı. ZIP SHA-256 `03ad9a66…4efd20`; 20/20 review ve 18/18 iç artifact hash'i, 39.000 prediction satırı, manifest üyeliği, probability/argmax ve metrik aritmetiği doğrulandı. Ayrıntı: `research/GA_RANDOM_SHARED_TEST_V1_RESULT_TR.md`. |
| Grad-CAM | Tamamlandı / artifact ve görsel denetim doğrulandı | Dondurulmuş 37 test görüntüsünde 37/37 tahmin yeniden üretildi; 37 panel ve yedi temas sayfası üretildi. Review ZIP SHA-256 `4f2bc74f…5b92`; iç manifestteki 48/48 dosya hash ve boyut olarak doğrulandı. Haritalar çoğunlukla doku/organ/hücre alanlarına yönelirken bazı örneklerde kenar, boş arka plan ve kaynak artefaktı etkisi görüldü. Bu post-hoc açıklanabilirlik audit'i performans veya klinik lokalizasyon sonucu değildir. Ayrıntı: `research/RESNET18_LASTBLOCK_GRADCAM_RESULT_TR.md`. |
| LungHist700 dış-genelleme v1 | Tamamlandı / paket ve 691 tahmin bağımsız doğrulandı | Değişmeyen modelin doğrudan 1200×1600→224×224 dış testinde native 26-way accuracy/macro-F1 `0,102750/0,147899`; yalnız üç lung logitine kısıtlı ikincil tanıda `0,489146/0,416867` ölçüldü. 567 native tahmin lung sınıfları dışındadır ve 499'u `breast_malignant` olmuştur. Review ZIP SHA-256 `b19a9a7c…00cdd`; 8/8 artifact ve 691/691 satır doğrulandı. Bu bağımsız domain-shift stres testidir. Ayrıntı: `research/LUNGHIST700_EXTERNAL_GENERALIZATION_V1_RESULT_TR.md`. |
| LungHist700 ölçek duyarlılığı v2 | Tamamlandı / 16 artifact ve 2.764 tahmin doğrulandı | Direct baseline sıfır farkla yeniden üretildi. Beş sabit 768 crop native accuracy/macro-F1'i `0,277858/0,357320`'ye; full+beş-crop ikincil lung-3 accuracy/macro-F1'i `0,574530/0,509562`'ye çıkardı. Crop ölçek uyumsuzluğunu kısmen düzeltti; fakat native lung-dışı tahmin 389 ve 20× native accuracy en iyi durumda `0,072423` kaldı. ZIP SHA-256 `26b8f828…05d9d7`; 16/16 hash, 2.764/2.764 anahtar ve 24/24 bootstrap satırı doğrulandı. Ayrıntı: `research/LUNGHIST700_SCALE_SENSITIVITY_V2_RESULT_TR.md`. |
| Rapor ve sunum | Başlamadı; kanıtlar birikiyor | Denetim raporları daha sonra ana rapora girdi olacak. |

## 6. Değiştirilemez ilerleme sırası

1. `research/NEAR_DUPLICATE_METHOD_PLAN_TR.md` yöntem ve kalibrasyon tasarımını Mehmet ile onayla. **Tamamlandı.**
2. Bütün 26 alt sınıftan exact/sentetik pozitif, rastgele/hard negative, >12 ve çapraz-sınıf
   örnekleri içeren `calibration-set v1` oluştur. Mevcut 120 çifti ayrı pilot kaydı olarak koru.
   **Tamamlandı; 139 development ve score-blind 139 holdout adayı incelendi.**
3. Yeni şemayla resmi çift etiketlemesini yap; eski pilotun 112 bekleyen satırını da pilot kaydı
   olarak kapat, fakat nihai kalibrasyon sonucu sayma. **Yeni kalibrasyonda 139/139 development ve
   139/139 holdout kararı AI-destekli olarak girildi; eski pilot kaydı ayrı açık borç olarak duruyor.**
4. pHash aday üretimi, ORB/RANSAC, ECC/phase correlation ve hizalanmış SSIM/NMI yöntemlerini
   tekrar üretilebilir kod ve CSV çıktısına dönüştür. **Development özellik çıkarımı tamamlandı;
   birleşik karar kuralı v1, holdout açılmadan önce JSON ve SHA-256 ile donduruldu.**
5. Kalibrasyon ile eşikleri geliştir; farklı kaynak görüntülerden oluşan hold-out çiftlerinde beş
   ana modaliteyi doğrula: kan yayması, MRI, H&E histopatoloji, Pap smear ve CT.
   **Tamamlandı; 671/671 holdout çifti tek seferlik frozen-rule değerlendirmesinden geçti.**
6. Aynı denetim protokolünü 26 alt sınıfın tamamına uygula. Modaliteye göre farklı karar kuralı
   gerekebilir; hiçbir alt sınıf kapsam dışı bırakılamaz. **Candidate generator v2 kalibrasyon
   kapısını geçti; 8.248 görüntülük scaled pilotta robust top-10 iki pozitif kaçırdı. Frozen v2.1
   (`top-10 ∪ pHash≤8`) ilk kaynak-ayrık holdout'ta 1.039/1.040 buldu ve tek `combined_stress`
   çifti kaçırdı. Sonucu görmeden dondurulan v2.2 (`top-15 ∪ pHash≤8`) ikinci yeni 7.644
   görüntülük holdout'ta yine 1.039/1.040 buldu; bu kez `brightness_1_20` çifti kaçtı. Post-hoc
   `top-15 ∪ pHash≤12` aynı çifti 22,501 çift/görüntü yükle geri aldı, fakat bu yalnız v2.3
   hipotezidir. Natural audit challenge kapısı daha sonra geçti; 25 konsensüs dışı
   çift ayrı score-aware adjudication ile tamamlandı. Nihai 23 aynı-kaynak referansın
   tamamı candidate bölgesinde, outside pozitif 0'dır. V2.3 config, yedi kod/config
   bağımlılığı ve ResNet18 checkpoint hash'iyle donduruldu; 130.000/26/8 envanteri
   doğrulandı. Hash-korumalı Colab/local notebook ve 260 görüntülük throughput shard
   tamamlandı; 3.169 aday, 12,188 çift/görüntü ve source-group dışı 0 çift ölçüldü.
   Parçalı/resumable full-retrieval orchestration yerel 26 görüntülük kesinti-devam
   smoke testini geçti. Dataset ZIP'i Drive'a yüklendi; Colab/T4 üzerinde 52
   görüntülük ortam smoke'u tamamlandı ve artifact'ları 15/15 kontrolden geçti.
   Yetkilendirilen tam retrieval 130.000 görüntüde çalıştı ve 1.107 ara artifact'ı
   tamamladı. Salt-okunur tanı 4.621.932 union aday = 35,553 çift/görüntü ölçtü;
   bu, dondurulmuş 25 sınırını geçtiği için finalleştirme doğru biçimde durdu.
   Exact kapsam 1.393/1.393'tür. Brain MRI ve kidney CT birlikte pHash-only yükün
   %98,32'sini üretmiştir. Modality-aware v2.4 karşı-olgusalı yükü 19,1658
   çift/görüntüye indirdi fakat full-index doğal referanslarda 22/23 kaldığı için
   kabul edilmedi. Eksik `N000123` çiftinin full-cervix minimum robust rank'ı 34
   ölçüldü. Grid içinde K=40 çifti 23,037 çift/görüntü yükle geri getirirken K=50
   26,065 ile kapasiteyi geçti. Prospective V2.5 deneyi daha sonra 176 outside çiftte 16
   aynı-kaynak kaçağı bulduğu için reddedildi. Kaçaklar brain MRI (6), kidney CT (6) ve
   lymphoma histology (4) gruplarındadır. Bu 16 çift artık yalnız development kanıtıdır.
   Full-index rank tanısı basit K artışının uygun olmadığını gösterdi. Mehmet'in onayıyla
   same-2D augmentation-family hedefi donduruldu; frozen scorer/rule ve ayrı adjudication
   sonunda bu 16 çiftin yalnız dördü aynı-2D, on ikisi bağımsız bulundu. Dört gerçek kaçak
   Kidney/Lymphoma aynı-leaf robust K<=30 içindedir. Geniş V2.6 yükte reddedildi; dondurulan
   V2.6a bounded grid daha sonra 4/4 geliştirme recall ve kapasite koşullarını geçen en geniş
   profili seçti: Kidney dört-kanal rank 16–20 + Lymphoma raw-multicrop rank 16–29. V2.6b
   score-blind prospective audit bu profil için 160 yeni çift/320 benzersiz yol kullandı.
   Tek seferlik unblinding sonucunda 128 outside çiftte 15 aynı-2B ve 1 belirsiz bulundu;
   önceden dondurulan iki kapı geçmediği için V2.6b reddedildi.**
7. Uyumlu görüntü modaliteleri/kaynakları arasında sınıflar arası perceptual-duplicate adaylarını
   denetle. Bunu bütün 130.000 dosyanın kör `N²` karşılaştırması yerine doğrulanmış aday-arama
   yöntemiyle yap. **Uyumlu source-group içi cross-leaf candidate retrieval tam kapsamda
   çalıştı; ancak modality-aware kural doğrulanmadığı ve scorer uygulanmadığı için duplicate
   kararları henüz oluşmadı.**
8. Exact ve dondurulmuş review bağlarını pratik aile bileşenlerine dönüştür. **Tamamlandı;
   bütün exact gruplar ve 85 benzersiz reviewed link transitif bileşenlere birleştirildi. Bilinmeyen
   bütün near-duplicate veya patient/series ilişkilerinin bulunduğu iddia edilmez.**
9. Aileleri bölmeden sabit 70/15/15 manifesti oluştur ve kesişim testini yap. **Tamamlandı;
   26 leaf'in her birinde 3.500/750/750, toplam 91.000/19.500/19.500; cross-split exact/review/
   component kesişimi sıfırdır. Frozen manifest SHA-256 `999bf7a9...cf171`'dir.**
10. Ancak bundan sonra adil model eğitimi ve karşılaştırmasına geç. **Başlandı; aynı manifestte
    ResNet18 frozen-head ve SmallCNN tam baseline'ları ile ResNet18 last-block ablation tamamlandı.
    Üç koşunun 19.500 test yolu birebir aynıdır; yeni deneyler yine ayrı sözleşme/onay gerektirir.**

Bir pilotta bulunan eşik veya kural, yukarıdaki 2–5. adımlarda doğrulanmadan bütün veri setine
uygulanamaz. Buna karşılık, nihai split hazırlanırken 26 alt sınıftan hiçbiri yalnızca pilotta yer
almadığı gerekçesiyle denetimsiz bırakılamaz.

## Güncel checkpoint — 12 Aralık 2026: internal robustness hazırlığı

Mehmet'in onayıyla sabit last-block ResNet18 için sentetik görüntü bozulma denetimi hazırlandı.
Kod: `src/evaluate_internal_robustness.py`; notebook:
`notebooks/resnet18_internal_robustness_colab.ipynb`; İngilizce kullanım/dosya haritası:
`docs/INTERNAL_ROBUSTNESS_AUDIT.md`. Orijinal + beş eksenin üçer seviyesi, aynı 19.500 test
görüntüsünde 312.000 tahmin üretecek. Her 1.500 görüntülük parça hash ile kaydedilir.
Önce bütün clean tahminlerin yeniden üretimi gerekir. Gerçek test görüntülerinin içerik hash'i,
kod, ortam, model ve config resume sözleşmesinde sabittir.

**Hazırlık doğrulandı:** altı odaklı test ve toplam 287/287 proje testi geçti. Sentetik dört-görüntü
smoke'u altyapı kanıtıdır. **Gerçek koşu daha sonra tamamlandı:** 396/396 artifact ve 312.000
tahmin bağımsız doğrulandı. Clean leaf uyuşmazlığı 0; confidence farkı en fazla 4,7684e-7.
Severe blur accuracy %72,39; 64px %67,55; JPEG15 %77,15; brightness0,45 %88,93;
grayscale %55,01. JPEG70 genel accuracy %94,90 iken MCL recall %0,80'dir.
İki ana grafik ve iki örnek panel incelendi; 130 panelin tümü tek tek incelenmedi.
LungHist700 v1/v2 dış kaynak sonuçları korunur. Bu yeni iç-veri bozulma denetimi onları değiştirmez.
Ayrıntılı sonuç: `research/INTERNAL_ROBUSTNESS_RESNET18_V1_RESULT_TR.md`.
Devam işi: İngilizce DOCX ve ana sonuç anlatımına dış kaynak + dayanıklılık bulgularını eklemek.
Bu denetimde DOCX değiştirilmedi; yeni eğitim/Colab koşusu gerekmiyor.

## Güncel checkpoint — 13 Aralık 2026: kontrollü dayanıklılık eğitimi

Mehmet, audit bulgularını gidermek için yeni eğitim karşılaştırmasının hazırlanmasını onayladı.
`src/train_controlled_robustness.py`, `src/compare_controlled_robustness.py`, config ve
`notebooks/resnet18_controlled_robustness_training_colab.ipynb` hazırlandı. Yeni control/robust
kollar aynı epoch-9 başlangıcından aynı split, bütçe ve validation seçim kuralıyla 12'şer epoch
çalışacak. Yalnız robust kolunda train bozulmaları var. Clean validation macro-F1 >=0,985
koşuluyla, full-clean ve beş bozulmalı validation-proxy ortak skoru checkpoint seçiyor.
Test/dış veri eğitim veya seçimde açılmıyor. Batch-level iki yuvalı checkpoint resume,
16-koşullu internal karşılaştırma ve dört-varyantlı LungHist700 aşaması ayrı tutuldu.

**Hazırlık doğrulandı:** yedi odaklı ve toplam **294/294** proje testi geçti.
**Gerçek preflight ve yeni eğitim henüz çalışmadı.** İlk kullanıcı adımı Colab/T4 1–3. kod
hücreleri. Plan: `research/ROBUSTNESS_TRAINING_RESNET18_V1_PLAN_TR.md`; İngilizce rehber:
`docs/CONTROLLED_ROBUSTNESS_TRAINING.md`. DOCX ve eski sonuçlar değiştirilmedi.

### Eğitim sonucu — aynı gün gelen paket doğrulandı

İki kol 12 epoch'u tamamladı. 15 artifact'in hash/boyutları, iki history, 3.900 validation-only
proxy ve seçim kuralı doğrulandı; iki öğrenme grafiği incelendi. Control epoch7 clean/corrupt
macro-F1 `0,993273/0,936607`; robust epoch12 `0,994625/0,990466`. Bozulmalı validation artışı
5,3859 yüzde puan. Checkpoint byte'ları pakette yoktur; karşılaştırma aşaması Drive hash'lerini
kontrol eder. Test/dış veri henüz değerlendirilmedi. Sonraki işlem **6. hücre** internal karşılaştırma,
ardından 7. hücre review ZIP. Sonuç: `research/CONTROLLED_ROBUSTNESS_TRAINING_V1_RESULT_TR.md`.

### Internal karşılaştırma sonucu — paket doğrulandı

649 source artifact ve 650 review kaydı hash/boyut olarak doğrulandı. 624.000 yeni ve 312.000
tarihsel olasılık vektöründen 48 model/koşul metriği ve 32 paired tablo yeniden üretildi.
Robust control'den 16/16 koşulda iyi; clean accuracy tarihsel/control/robust
%99,6462/%99,2615/%99,5282. Resolution64 %67,5538/%74,7949/%94,6974; grayscale
%55,0051/%65,5282/%84,5487. MCL JPEG70 recall %0,80/%1,87/%93,47. Tarihsel modele göre
clean'de 23 ek hata korunarak raporlanır; grayscale lung ACA recall robust'ta hâlâ %26.
Ana grafik ve üç panel incelendi; 130 panelin tümü tek tek incelenmedi. Kesintiye bağlı eksik/bozuk
artifact saptanmadı. Sonraki iş **8. hücre** LungHist700; **9. hücre** external review ZIP.
Yeni eğitim/4./6. hücre tekrarı gerekmiyor. Sonuç: `research/CONTROLLED_ROBUSTNESS_INTERNAL_V1_RESULT_TR.md`.

## Güncel checkpoint — 14 Aralık 2026: external karşılaştırma tamamlandı

LungHist700 paketinin 45 source artifact'i ve 46 review kaydı doğrulandı. 691 görüntü/45 hasta
üzerinde 5.528 yeni tahmin, metadata/olasılık/argmax, per-class/subgroup metrikler, 12 karşılaştırma
satırı ve 1.000 tekrarlı hasta bootstrap'ının 48 aralık satırı bağımsız yeniden üretildi.
Five-crop native accuracy tarihsel/control/robust %27,7858/%30,9696/%18,3792; restricted
%57,0188/%56,0058/%54,1245. Robust, control'den dört varyantın tamamında native/restricted
accuracy ve macro-F1 nokta tahmininde geride. İç dayanıklılık iyileşmesi dış kaynağa taşınmadı.

Ana grafikler ve robust five-crop iki confusion matrix incelendi. Bütün varyantlar korunuyor;
dış testten model/epoch yeniden seçilmedi. Hesaplamalar tamamlandı, yeni eğitim başlatılmadı.
Sonraki iş: bu negatif dış kaynak bulgusunu iç-test kazanımlarıyla birlikte İngilizce DOCX'e eklemek.
DOCX ve canlı demo checkpoint'i bu audit'te değiştirilmedi; kullanıcı kapak/deliverable değişiklikleri
korunuyor. Kanıt: `research/CONTROLLED_ROBUSTNESS_EXTERNAL_V1_RESULT_TR.md` ve
`research/model_results/resnet18_controlled_robustness_external_v1/`.

## Güncel checkpoint — 14 Aralık 2026: CRC-VAL-HE-7K girdi uygunluk denetimi

Kullanıcı yalnızca öğrenilmiş alt sınıflarla anlamlı eşleşen dış görüntülerin
değerlendirilmesini istedi. Resmî CRC-VAL-HE-7K arşivinin boyutu/MD5'i doğrulandı;
7.180 RGB TIFF224x224 görüntünün tamamı açıldı. TUM1.233 -> colon_aca ve NORM741 ->
colon_bnt olmak üzere1.974 görüntü aday dış-test kohortuna ayrıldı; diğer yedi doku
kategorisindeki5.206 görüntü kapsam dışında. Seçim model tahminlerine bakılmadan yapıldı.

Sabit130.000 manifest görüntüsüyle dosya-birebir örtüşme0;10.000 yerel kolon görüntüsüyle
kanonik RGB224 eşleşmesi0. 19.740.000 kolon pHash karşılaştırmasında en küçük uzaklık10;
eşik8 içinde komşu yok. Bu kontroller bilinmeyen crop/dönüşmüş akrabaların tamamını veya
hasta düzeyinde bağımsızlığı kanıtlamaz. Sekiz seed42 örnek çifti ve en yakın altı pHash
çifti görsel olarak açıldı; renk/doku alanı farklılığı görüldü, aynı fiziksel ölçek
doğrulanmadı. Anlam/modalite açısından sınırlı kolon karşılaştırmasına aday olarak uygun.

Denetim **tamamlandı**; yeni model testi, eğitim veya Colab notebook'u **başlamadı**.
Sonraki iş, checkpoint ve preprocessing seçimini tahminlerden önce sabitleyen Colab
değerlendirmesini hazırlamak. Bütün26 çıktı ana değerlendirmede korunacak; organ-kısıtlı
metrik varsa ayrı koşullu görev olacak. Eski LungHist700 sonucu korunuyor.
Kanıt ve görseller: `research/dataset_audits/crc_val_he_7k_v1/README.md`.

### CRC Colab değerlendirmesi — hazırlık tamamlandı, tahmin bekliyor

`notebooks/resnet18_external_crc7k_colab.ipynb` beş kod hücresiyle hazır. Sabit özgün
last-block checkpoint538f289... kullanılıyor; robust/control modeline geçiş veya
checkpoint seçimi yok. RGB/bilinear224/ImageNet preprocessing tek varyant. Ana sonuç
native26, ek sonuç ayrı koşullu colon2; macro-F1 iki destekli gerçek sınıfta ortalanır.
Diğer5.206 kategori ground-truth ile dışarıda. Sekiz görsel örneği audit'teki sabit
örnek manifestinden geliyor; tahmin sonucuna göre seçilmiyor.

Yerelde gerçek arşivden1.974 dosyanın tamamı çıkarıldı/açıldı/SHA-256 ile doğrulandı;
model yüklenmedi veya gerçek görüntüye forward uygulanmadı. Dokuz odaklı test geçti:
unknown kategori ekleme/etiket değiştirme/eksik uygun dosya, native26 dış-kolon hatası,
kesintisiz-kesintili aynı çıktı, tamamlanmış chunk atlama, bozuk chunk ve sözleşme
değişiminde durma, bozuk kaynak dosyasını koruma, sonlandırma/rapor kesintisinden
chunks ile kurtarma, notebook beş hücre syntax/hash kontrolleri. Sentetik test
skorları CRC model performansı değildir.

Kalıcı output: `MyDrive/NNGA_OUTPUTS/resnet18_external_crc7k_v1`. Modelin parametre ve
buffer durumları inference öncesi/sonrası parmak iziyle karşılaştırılacak;256 görüntüde
bir kayıt8parça olarak Drive'a yazılacak. İlk3 kod hücresi hazırlık/preflight;4.hücre
`AUTHORIZE_EXTERNAL_CRC7K=True` ile gerçek inference;5.hücre review ZIP indirir.
Orijinal Multi Cancer ZIP gerekli değil. Gerçek T4/checkpoint preflight ve CRC tahmini
**henüz çalışmadı**. Kullanım: `docs/EXTERNAL_CRC7K_EVALUATION.md`. Yerel hazırlık kanıtı:
`research/experiment_preparations/external_crc7k_v1/verification.json`.

### CRC gerçek değerlendirme — Colab tamamlandı, paket doğrulandı

38dosyalık ZIP'in37review ve29internal hash kaydı doğrulandı. 1.974satırın26native/
two-conditional olasılığı, argmax/confidence, CSV/JSON/8chunk eşitliği, source
manifestleri ve iki confusion-count tablosu kontrol edildi. Üç görevin metrikleri
scikit-learn ile bağımsız yeniden hesaplandı; gerçek model yerelde tekrar çalışmadı.

Native26:406/1.974doğru, accuracy%20,5674, macro-F1%29,3846, balanced%18,0794.
Conditionalcolon2:1.617/1.974doğru, accuracy%81,9149, macro-F1%77,8810, balanced%75,9917.
Her zaman colon_aca baseline accuracy%62,4620. Native1.566görüntüyü kolon dışına atıyor;
1.418breast_malignant. Conditional recall ACA1.230/1.233=%99,7567, normal387/741=%52,2267.
İki skor farklı görevdir;81,91'i otomatik26sınıflı başarı diye kullanma. Kapsam dışı
sınıflar giriş kohortuna eklenmedi; mevcut iki hedef kaynak değişiminde yanlış
leaflere yönleniyor. Yeni eğitim veya checkpoint değişimi yapılmadı.

Sekiz sabit örnek temas sayfasında,01/04/05/08panelleri ayrı açıldı. Bütün8panelin görüntü
pikselleri yerel denetlenmiş TIFF'lerle birebir eşleşti. Üç ham grafik ve türetilmiş
grafik incelendi; bütün1.974görüntü gözle tek tek incelenmedi. Görev **tamamlandı**.
Sonraki raporlama adımı iki görevi açıkça ayırarak İngilizce rapora eklemek; DOCX bu
audit'te değiştirilmedi. Kanıt:`research/model_results/resnet18_external_crc7k_v1/README.md`.

## Güncel kapsam kararı — 14 Aralık 2026: organ kullanıcıdan alınacak

Kullanıcı yeni eğitim verisi eklemeyi açıkça reddetti ve mevcut modelle organın
seçildiği kullanımı seçti. Yeni veri/eğitim/yeniden checkpoint seçimi yapılmıyor.
Yeni modda organ/örnek grubu kullanıcı girdisi; aynı26çıktının sadece o gruptaki
logitleri koşullu sonuç için karşılaştırılır. Eski native26 sonuçları korunur.
Bu, otomatik organ tespitindeki sorunun çözüldüğü veya ağırlıkların iyileştiği iddiası değil.

`notebooks/resnet18_organ_aware_demo_colab.ipynb` beş hücreyle hazır. Dördüncü hücrede
GROUP ve IMAGE_SOURCE seçilir; bilinen CRC örnekleri yalnız Colon ile kullanılabilir.
Diğer gruplar için uygun yükleme/Drive görüntüsü seçilir; program bilinmeyen görüntünün
gerçek organını otomatik doğrulamaz. Sekiz eski CRC örneği beşinci hücrede kayıtlı
native/conditional çıktılara karşı tekrar üretilecek;8/8tekrar üretim5/8doğru örnekten
farklıdır. Bütünörnekler, hatalar dahil, pakette korunur.

Dokuz seçilebilir grup vardır: eski Lung-and-Colon grubu arayüzde iki organa ayrılır;
orijinal8parent/26leaf eğitim etiketleri değişmez. ALL ve lymphoma örnek gruplarıdır.
Sekiz odaklı test geçti: grupkapsamı, logitmaskeleme, gerçeketiketin karar girdisi
olmaması, ağırlıkların değişmemesi, geçersiz seçimler,1.838sayısalkararlıCRCkaydıyla
uyum ve notebooksyntax/hash kontrolleri. Kaydedilmiş gerçek sample08'den arayüz
önizlemesi üretildi/açıldı; bu yeni modelforward değildir.

Yeni modun gerçekcheckpoint/T4replay'i henüz bekliyor. Kolona ait önceki dış kanıt
%81,91accuracy/%77,88macroF1; normalmukoza recall%52,23. Diğergruplar için aynıdışbaşarı
varsayılmaz. Eğitimkapsamı genişletilmeyecek. Kullanım:`docs/ORGAN_AWARE_DEMO.md`.

## Son açıklama — organ seçimi çözüm değil; özgün 26 sınıflı görev korunacak

Kullanıcı önceki yanıtının yanlış yorumlandığını açıkladı: amaç mevcut eğitim verisiyle
dış kaynakları tanıyan26çıktılı modeli geliştirmek; organı kullanıcıdan almak değil.
Organ seçilen prototip aktif öneriden çıkarıldı; geçmişi silinmedi. Yeni eğitim verisi
eklenmeyecek, inference'ta gerçekorgan/etiket verilmeyecek.

Yeni yön yalnız öneri olarak `research/SOURCE_ONLY_GENERALIZATION_PROPOSAL.md` içinde
kaydedildi: özgüntrain görüntülerinden H&E boya/stil çeşitliliği, gerekçelendirilebilen
ölçek/kadraj çeşitliliği, eşitbütçeli kontrol ve train/validation-only seçim. Eski genel
bozmaaugmentasyonun dışgenellemeyi artırmadığı biliniyor; aynıdeney tekrar önerilmiyor.
Yeni politika henüz kodlanmadı/eğitilmedi, sayısalbaşarı sözü verilmedi. %70 hedefi
accuracyyanında macroF1/recall ile de değerlendirilmeli. Testkohortları daha önce görüldü;
takipdeneyi exploratory olacak. Kötü dışsonuçlar gizleme amacıyla silinmedi; içbozma
testleri gerçekdayanıklılık katkısı olarak korunacak, bağımsız dışveri diye sunulmayacak.
