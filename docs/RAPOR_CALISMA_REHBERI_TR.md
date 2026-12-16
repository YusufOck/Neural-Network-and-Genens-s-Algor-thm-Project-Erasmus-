# Güncel DOCX için ayrıntılı Türkçe çalışma rehberi

16 Aralık 2026. Ana belge: [İngilizce güncel DOCX](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx).

**Sayfa eşleştirme notu:** GUI kullanılmadı ve bu ortamda başlıksız Word sayfalayıcısı bulunamadı. Bu nedenle fiziksel sayfa numaraları uydurulmadı. Aşağıdaki okuma birimleri rapordaki gerçek sırayı izler; her bölüm, alt başlık, tablo ve şekil kapsanır. Word’de başlığa/şekil numarasına göre bul. Bir bölüm bilgisayarındaki Word’de birden çok sayfaya yayılabilir.

## Kapak ve içindekiler

Kapakta adın MEHMET YUSUF OCAK, Erasmus ve ders/proje kimliği bulunur. Başlık sınıflandırma, kopya denetimi ve GA çalışmasını tarif eder; klinik ürün iddiası değildir. İçindekiler sayfa numarası uydurmayan bölüm navigasyonudur. Word’ün Gezinti Bölmesi ile aynı başlıklara ulaşabilirsin.

## 1. Rapor boyunca kullanacağın zihinsel harita

Veri/etiket → kopya denetimi → aileleri bölmeden split → üç baseline → hata ve Grad-CAM → eşit bütçeli GA/random → kaynak bozulmaları → matched robust eğitim → aynı bozulmalarda karşılaştırma. Train öğrenir, validation seçer, test değerlendirir.

## Okuma birimi 1: Abstract — Özet

**Bu sayfalarda ne anlatıyoruz?** 130.000 görüntüde 26 alt sınıfı tahmin ediyoruz. Önce bilinen kopya ilişkilerini denetledik, aynı aileyi aynı bölmede tuttuk; sonra modelleri aynı testte karşılaştırdık. Son olarak kaynak görüntüleri bozup performans değişimini ve eşit bütçeli robust eğitimi ölçtük.

**Hoca sorusu:** Projenin katkısı ne?

**Kısa cevap:** Tek bir yüksek accuracy değil; denetlenebilir split, model ve GA karşılaştırması, hata/ısı haritası analizi ve dayanıklılık deneyidir.

## Okuma birimi 2: Executive Summary — Yönetici özeti

**Bu sayfalarda ne anlatıyoruz?** Ana sayıları hızlı söyle: 91.000 train, 19.500 validation, 19.500 test; 26 leaf, 8 parent; son blok baseline %99,6462. Bu özet ilerideki deneylerin yerine geçmez.

**Hoca sorusu:** En iyi model hangisi?

**Kısa cevap:** Orijinal üç baseline içinde temiz kaynak testte last-block ResNet18. Bozulma dayanıklılığında eşit bütçeli robust model ayrı bir sonuçtur.

**Rapordaki alt başlıklar:**

- Table of Contents

### Şekil 1

İngilizce rapordaki açıklama: Figure 1. End-to-end experimental workflow. Each reportable result is linked to a frozen split and hash-verified artifact.



**Soru:** Neden doğrudan ağı eğitmek yerine kopya denetimiyle başladın?
**Cevap:** Aynı görüntünün türevleri iki bölmeye dağılırsa model yeni örneği tanımaktan
çok gördüğü kaynağı hatırlayabilir. Bu yüzden bilinen aile ilişkileri split'ten önce
oluşturuldu. Akış şeması işlemlerin sırasını gösterir; sızıntının tümüyle bittiğinin ölçümü değildir.



### Bu bölümdeki tablo 1 nasıl okunur?

Sütunlar: Area / Principal result / Interpretation

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Area: Dataset; Principal result: 130,000 images; 8 parents; 26 leaves; Interpretation: Balanced at 5,000 images per leaf; parent counts differ.
- Area: Exact duplicates; Principal result: 1,318 groups; 2,673 files; Interpretation: Exact copies were grouped before splitting.
- Area: Practical split; Principal result: 91,000 / 19,500 / 19,500; Interpretation: Fixed train/validation/test sets with known-family containment.
- Area: Best baseline; Principal result: 99.6462% leaf accuracy and macro-F1; Interpretation: Last-block ResNet18, best epoch 11.
- Area: Hierarchy; Principal result: 99.9897% parent accuracy; Interpretation: Most leaf errors remained inside the correct parent group.
- Area: Explainability; Principal result: 37/37 frozen predictions reproduced; Interpretation: Grad-CAM supplied coarse influence maps for audit.
- Area: GA vs random; Principal result: 99.5795% vs 99.5744% test accuracy; Interpretation: Negligible difference; McNemar p = 1.0.

## Okuma birimi 3: 1. Introduction — Giriş ve amaç

**Bu sayfalarda ne anlatıyoruz?** Amaç bütün kanserler için evrensel tanı değildir. Veri setinin heterojen 26 etiketini ayırt etmek ve bunun güvenilir değerlendirmesini kurmaktır. Bazı etiketler normal/benign, bazıları tümör türü, servikstekiler hücre morfolojisidir.

**Hoca sorusu:** Neden sadece sekiz grup değil?

**Kısa cevap:** 26 sınıflı tahmin daha ayrıntılıdır; sekiz grup aynı tahminden türetilir. Parent skorunu leaf skorunun yerine kullanmıyoruz.

**Rapordaki alt başlıklar:**

- 1.1 Motivation
- 1.2 Objectives
- 1.3 Contributions

### Bu bölümdeki tablo 2 nasıl okunur?

Sütunlar: Scope of the classification claim
The model predicts only labels represented in the dataset. It does not estimate cancer stage. It also cannot provide a universal healthy-versus-cancer decision for parent groups that contain no healthy control class. For example, the brain group contains glioma, meningioma and pituitary tumor images but no normal-brain category.

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.



## Okuma birimi 4: 2. Dataset Audit and Label Semantics — Veri ve etiketler

**Bu sayfalarda ne anlatıyoruz?** Her alt sınıfta 5.000 görüntü var. Üst gruplarda farklı sayıda leaf bulunduğu için parent toplamları eşit değil. Kan yayması, MRI, H&E, Pap smear ve CT aynı görüntü tipi değildir.

**Hoca sorusu:** 26 sınıfın hepsi kanser mi?

**Kısa cevap:** Hayır. Dataset etiketi ile klinik tanı/stage ayrımını koruyoruz. ALL early/pre/pro ilerleme evreleri diye yorumlanmaz.

**Rapordaki alt başlıklar:**

- 2.1 Dataset composition
- 2.2 Eight parent groups and 26 leaf classes
- 2.3 Semantic safeguards
- 2.4 Dataset provenance

### Şekil 2

İngilizce rapordaki açıklama: Figure 2. Representative images from the eight parent groups. The collection spans five broad imaging modalities.



**Soru:** Bunların hepsi aynı tür kanser görüntüsü mü; sekiz sınıfı ayırmak kolay değil mi?
**Cevap:** Hayır; MRI, CT ve farklı mikroskopi kaynakları var. Bu görsel farklar parent
sınıflamayı kolaylaştırabilir. Bu nedenle 26 leaf'i doğrudan tahmin ediyor ve leaf başarısını
ayrıca raporluyoruz. Görsel çeşitlilik tek başına hastalık biyolojisinin öğrenildiğini kanıtlamaz.



### Şekil 3

İngilizce rapordaki açıklama: Figure 3. Parent-group image counts. Leaf support is exactly balanced at 5,000 images per class.



**Soru:** Veri dengeli mi, dengesiz mi?
**Cevap:** Her leaf 5.000 olduğu için leaf düzeyinde dengeli. Parent'lar farklı sayıda
leaf içerdiğinden parent sayıları farklı. Kolon grafiği bu hiyerarşiyi gösteriyor. Bu yüzden
“her düzeyde tamamen dengeli” demiyoruz.



### Bu bölümdeki tablo 3 nasıl okunur?

Sütunlar: Parent group / Leaves / Images / Leaf meaning

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Parent group: ALL; Leaves: 4; Images: 20,000; Leaf meaning: Benign hematogone; Early Pre-B, Pre-B and Pro-B ALL
- Parent group: Brain Cancer; Leaves: 3; Images: 15,000; Leaf meaning: Glioma; meningioma; pituitary tumor
- Parent group: Breast Cancer; Leaves: 2; Images: 10,000; Leaf meaning: Benign; malignant
- Parent group: Cervical Cancer; Leaves: 5; Images: 25,000; Leaf meaning: Dyskeratotic; koilocytotic; metaplastic; parabasal; superficial-intermediate
- Parent group: Kidney Cancer; Leaves: 2; Images: 10,000; Leaf meaning: Normal; tumor
- Parent group: Lung and Colon Cancer; Leaves: 5; Images: 25,000; Leaf meaning: Colon ACA/BNT; lung ACA/BNT/SCC
- Parent group: Lymphoma; Leaves: 3; Images: 15,000; Leaf meaning: CLL; follicular lymphoma; mantle-cell lymphoma
- Parent group: Oral Cancer; Leaves: 2; Images: 10,000; Leaf meaning: Normal; oral SCC

## Okuma birimi 5: 3. Existing Work and Reproducibility Review — Önceki çalışmalar

**Bu sayfalarda ne anlatıyoruz?** RoupB cancer-app en yakın 26 sınıflı dış kod referansı olarak incelendi; kendi modelimiz ve sabit değerlendirmemiz kuruldu. Başka çalışmanın skoru farklı split ve protokoldeyse doğrudan bizim skorla yarışmaz.

**Hoca sorusu:** Bir çalışmadan yüksek skor yeterli mi?

**Kısa cevap:** Hayır. Aynı görüntüler, aynı ayrım ve aynı ölçüm koşulları olmadan adil karşılaştırma kurulamaz.

### Bu bölümdeki tablo 4 nasıl okunur?

Sütunlar: Evidence label / Meaning in this report

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Evidence label: Reported; Meaning in this report: A value stated by another author; not independently confirmed here.
- Evidence label: Reproduced; Meaning in this report: A result rerun locally from available code under a documented configuration.
- Evidence label: Project result; Meaning in this report: A hash-linked artifact produced by this repository on the frozen split.
- Evidence label: Diagnostic; Meaning in this report: An engineering or audit outcome that is not a classifier-performance claim.

## Okuma birimi 6: 4. Duplicate and Leakage Audit — Kopya ve leakage denetimi

**Bu sayfalarda ne anlatıyoruz?** SHA-256 tam dosya kopyasını; pHash görsel adayları; ORB/RANSAC ve hizalanmış ölçümler kaynak akrabalığı ihtimalini araştırır. Benzer görünen iki doku otomatik aynı görüntü değildir.

**Hoca sorusu:** Bütün kopyaları buldunuz mu?

**Kısa cevap:** Bilinen exact ve güvenilir gözden geçirilmiş ilişkileri grupladık. Örneklemdeki %95,65 retrieval, bütün veri setinde kusursuz recall demek değildir.

**Rapordaki alt başlıklar:**

- 4.1 Why duplicate control precedes model training
- 4.2 SHA-256 exact duplicates
- 4.3 Perceptual hashing
- 4.4 Geometric and aligned-similarity evidence
- 4.5 Modality-aware retrieval
- 4.6 Artifact registry and audit trace

### Şekil 4

İngilizce rapordaki açıklama: Figure 4. Perceptual-hash construction and its role as a candidate generator.



**Soru:** Yakın pHash iki dosyanın kesin aynı olduğunu gösterir mi?
**Cevap:** Hayır; genel düşük frekanslı görünümün benzerliğidir. Özellikle anatomik şekilleri
benzeyen MRI'larda yanlış aday verebilir. Dosya özdeşliği için SHA-256, görsel akrabalığı
araştırmak için geometrik/hizalama kanıtları kullanıldı. pHash bir tanı modeli değildir.



### Şekil 5

İngilizce rapordaki açıklama: Figure 5. A byte-identical pair and a non-identical histology pair accepted as a same-source candidate after visual and geometric review.



**Soru:** İki farklı hasta benzer görünebilir; neden aynı aileye koydun?
**Cevap:** Yalnız genel görünüm yetmez. Byte özdeşliği veya ortak nadir yerel yapıların tutarlı
geometrik eşleşmesi gibi kanıtları aradık. Doğal çiftlerdeki AI destekli inceleme uzman hasta
kimliği doğrulaması değildir. Görüntü ailesi ile hasta ailesi aynı kavram değildir.



### Şekil 6

İngilizce rapordaki açıklama: Figure 6. Candidate-pair load by modality group before and after the modality-aware counterfactual.



**Soru:** Aday sayısı düşünce yöntem daha doğru mu oldu?
**Cevap:** Bu grafik öncelikle hesap yükünü gösteriyor. Adayları azaltmak gereken çifti
kaçırabilir. Referans recall ve kapasite ayrı denetlendi. Daha az aday, daha yüksek accuracy
anlamına gelmez; bu grafikte ağın sınıflandırma accuracy'si hiç ölçülmüyor.



### Bu bölümdeki tablo 5 nasıl okunur?

Sütunlar: Method / How it works / Role in the audit

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Method: ORB; How it works: Detects repeatable local keypoints with FAST and encodes their neighborhoods using rotated BRIEF binary descriptors [3].; Role in the audit: Candidate-local correspondence
- Method: RANSAC; How it works: Fits a geometric transformation while rejecting mismatched keypoints as outliers [4].; Role in the audit: Number and ratio of geometrically consistent inliers
- Method: Phase correlation; How it works: Uses the normalized cross-power spectrum to estimate translational displacement.; Role in the audit: Initial x/y shift
- Method: ECC; How it works: Optimizes an image warp by maximizing the enhanced correlation coefficient [5].; Role in the audit: Subpixel registration under intensity change
- Method: SSIM; How it works: Compares luminance, contrast and structural pattern after alignment [6].; Role in the audit: Aligned structural similarity
- Method: NMI; How it works: Measures dependence between intensity distributions without requiring equal raw intensities.; Role in the audit: Aligned information overlap
- Method: Correlation; How it works: Measures linear co-variation of aligned pixel intensities.; Role in the audit: Aligned intensity agreement

## Okuma birimi 7: 5. Practical Leakage-Reduced Split — Split ve component

**Bu sayfalarda ne anlatıyoruz?** Görüntüler düğüm, güvenilir ilişkiler kenardır. A–B ve B–C bağlantılıysa üçü aynı component olur. Component parçalanmadan train/val/teste atanır. Her leaf 3.500/750/750 içerir.

**Hoca sorusu:** Neden hasta bazlı değil?

**Kısa cevap:** Birleşik kaynakta doğrulanmış hasta/seri kimliği yok. Dosya akrabalığı hasta kimliği değildir; hasta bağımsızlığı iddia etmiyoruz.

**Rapordaki alt başlıklar:**

- 5.1 Family graph construction
- 5.2 Assignment algorithm

### Şekil 7

İngilizce rapordaki açıklama: Figure 7. Fixed split proportions and connected-component containment.



**Soru:** Her modelde aynı ayrımı kullandığını nasıl gösterirsin?
**Cevap:** Aynı sabit CSV manifest ve SHA-256 kimliği kullanıldı. Bilinen component üyeleri
tek bölmede kaldı; her leaf'te 3.500/750/750 sayıldı. Bu kontrol eksik hasta kimliklerini
tamamlamaz; bilinen görüntü ilişkilerinin bölünmediğini gösterir.



### Bu bölümdeki tablo 6 nasıl okunur?

Sütunlar: Integrity check / Result

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Integrity check: Manifest rows; Result: 130,000
- Integrity check: Per-leaf train / validation / test; Result: 3,500 / 750 / 750
- Integrity check: Cross-split SHA-256 groups; Result: 0
- Integrity check: Cross-split reviewed same-source links; Result: 0
- Integrity check: Cross-split known components; Result: 0
- Integrity check: Frozen manifest SHA-256; Result: 999bf7a9bd1bba9f2957a9db0e13ae72adb3ecb8fdbc1f33cce40b083c1cf171

### Bu bölümdeki tablo 7 nasıl okunur?

Sütunlar: Interpretation of the split
This is the strongest practical split supported by the verified relations in the project. It prevents every known exact or reviewed same-source component from crossing splits. It does not claim that all possible augmented relatives in the 130,000-image collection have been discovered.

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.



## Okuma birimi 8: 6. Model Development and Evaluation Protocol — Model ve ölçüm protokolü

**Bu sayfalarda ne anlatıyoruz?** Train ağırlıkları günceller. Validation checkpoint seçer. Test seçilen modelin değerlendirmesidir. 224×224 RGB ve ImageNet normalizasyonu ortak; model/öğrenme stratejileri açıkça farklıdır.

**Hoca sorusu:** Model 19.500 görüntüyle mi eğitildi?

**Kısa cevap:** Hayır, eğitim 91.000 görüntüde; 19.500 validation ve ayrı 19.500 test var. Testte öğrenme yapılmaz.

**Rapordaki alt başlıklar:**

- 6.1 Shared training contract
- 6.2 Evaluation metrics
- 6.3 Frozen-head ResNet18
- 6.4 SmallCNN trained from scratch
- 6.5 Last-block ResNet18 fine-tuning
- 6.6 Reproducibility controls

### Şekil 8

İngilizce rapordaki açıklama: Figure 8. SmallCNN architecture used as a from-scratch baseline.



**Soru:** Küçük ağ neden gerekliydi?
**Cevap:** Önceden öğrenilmiş modelle karşılaştırılacak sıfırdan öğrenen bir baseline verdi.
Yaklaşık 97 bin parametreyle kaynakta %95,58'e ulaştı. Bu, bu koleksiyonun örüntülerinin
küçük modelle de öğrenilebildiğini gösterir; daha az parametre her zaman daha iyi değildir.



## Okuma birimi 9: 7. Baseline Results — Baseline sonuçları

**Bu sayfalarda ne anlatıyoruz?** Frozen-head %91,3026, SmallCNN %95,5846, last-block %99,6462 accuracy. Son baseline 19.431 doğru ve 69 leaf hatası yaptı. 67 hata doğru parent içinde kaldı.

**Hoca sorusu:** Skor neden bu kadar yüksek?

**Kısa cevap:** Transfer learning ve son blok uyarlaması etkili; aynı kaynak dağılımı, çoğaltılmış düzenli görüntüler ve kaynak/modality ipuçları da yardımcı olabilir. Katkı paylarını ayrı deneyle ölçmedik; yüksek skor tek başına sıfır leakage kanıtı değildir.

**Rapordaki alt başlıklar:**

- 7.1 Shared-test comparison
- 7.2 Learning dynamics of the best baseline
- 7.3 Leaf and parent confusion

### Şekil 9

İngilizce rapordaki açıklama: Figure 9. Accuracy and macro-F1 on the same 19,500-image test split. The truncated y-axis is used only to make differences visible.



**Soru:** Grafikteki fark büyük görünüyor; eksen sıfırdan mı başlıyor?
**Cevap:** Ekseni farkları görünür yapmak için kırpılmış grafiktir; mutlak değerler tabloda
var. Frozen head %91,30, SmallCNN %95,58, last-block %99,65. Bütün modeller aynı testi
kullandı; eğitim stratejileri ve bütçeleri farklı olduğundan her farkı tek faktöre bağlamıyoruz.



### Şekil 10

İngilizce rapordaki açıklama: Figure 10. Training and validation loss, accuracy and macro-F1 for last-block ResNet18.



**Soru:** Neden validation aşağıda ve neden fazla zikzak yok?
**Cevap:** Bölüm 3'teki dört uygulama farkı ve gerçek değerleri anlat. Loss'ta 6/10/12'de
artış var; 12 epoch ve 250 epoch grafikleri aynı görsel dalgalanmayı göstermez. Öğrenme
hızı, regularization ve kaynak özellikleri olası etkenlerdir; eğri şekli tek başına sızıntı testi değildir.



### Şekil 11

İngilizce rapordaki açıklama: Figure 11. Leaf-level confusion matrix for last-block ResNet18. Each row contains 750 test images.



**Soru:** Matris neredeyse kusursuz; yanlışlar nereye gitti?
**Cevap:** 19.431 doğru, 69 yanlış var. Her satır 750; büyük köşegen değerleri renk ölçeğini
baskılıyor, küçük hata hücreleri soluk kalıyor. Oral normal→SCC 18, ters yön 16 hata.
Hata yönleri Şekil 13'te büyütülüyor. Koyu köşegen, sıfır hata demek değildir.



### Şekil 12

İngilizce rapordaki açıklama: Figure 12. Parent-level confusion matrix derived from the same 26-class predictions.



**Soru:** Sekiz grupta neden daha da iyi?
**Cevap:** 69 leaf hatasının 67'si doğru parent'ın içinde. Parent'a dönüştürme bu alt sınıf
hatalarını birleştiriyor. Ana metrik leaf olarak kalıyor. Büyük parent gruplarının matris
ham sayıları daha yüksek; satır desteğini de okumak gerekir.



### Şekil 13

İngilizce rapordaki açıklama: Figure 13. Most frequent error directions. Oral normal versus oral SCC was the dominant confusion pair.



**Soru:** Neden oral sınıflar baskın; diğer kanserler çözülmüş mü?
**Cevap:** Bu kaynak testinde oral çiftinde 34 hata var ve gözlenen hataların büyük kısmını
oluşturuyor. Morfolojik benzerlik olası açıklamadır; uzman incelemesiyle nedenini doğrulamadık.
Diğer sınıfta az hata, dış kaynaklarda o sınıfın çözüldüğünü göstermiyor.



### Bu bölümdeki tablo 8 nasıl okunur?

Sütunlar: Model / Best epoch / Leaf accuracy / Macro-F1 / Balanced accuracy / Parent accuracy

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Model: Frozen-head ResNet18; Best epoch: 9; Leaf accuracy: 91.3026%; Macro-F1: 91.2455%; Balanced accuracy: 91.3026%; Parent accuracy: 99.7744%
- Model: SmallCNN; Best epoch: 25; Leaf accuracy: 95.5846%; Macro-F1: 95.5916%; Balanced accuracy: 95.5846%; Parent accuracy: 99.9231%
- Model: Last-block ResNet18; Best epoch: 11; Leaf accuracy: 99.6462%; Macro-F1: 99.6462%; Balanced accuracy: 99.6462%; Parent accuracy: 99.9897%
- Model: GA-selected ResNet18; Best epoch: 10; Leaf accuracy: 99.5795%; Macro-F1: 99.5794%; Balanced accuracy: 99.5795%; Parent accuracy: 99.9641%
- Model: Random-selected ResNet18; Best epoch: 11; Leaf accuracy: 99.5744%; Macro-F1: 99.5745%; Balanced accuracy: 99.5744%; Parent accuracy: 99.9590%

### Bu bölümdeki tablo 9 nasıl okunur?

Sütunlar: Epoch / Train loss / Val. loss / Train acc. / Val. acc. / Val. macro-F1

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Epoch: 1; Train loss: 0.229452; Val. loss: 0.119302; Train acc.: 92.5385%; Val. acc.: 96.5333%; Val. macro-F1: 96.5201%
- Epoch: 5; Train loss: 0.033340; Val. loss: 0.019881; Train acc.: 98.8527%; Val. acc.: 99.3846%; Val. macro-F1: 99.3859%
- Epoch: 11; Train loss: 0.015504; Val. loss: 0.012379; Train acc.: 99.4989%; Val. acc.: 99.5949%; Val. macro-F1: 99.5948%
- Epoch: 12; Train loss: 0.014832; Val. loss: 0.014815; Train acc.: 99.5154%; Val. acc.: 99.5179%; Val. macro-F1: 99.5183%

## Okuma birimi 10: 8. Error Analysis, Confidence and Explainability — Hata, güven ve açıklanabilirlik

**Bu sayfalarda ne anlatıyoruz?** Yanlış tahminlerin bir bölümü yüksek güvenlidir. Softmax güveni tıbbi kesinlik değildir. Grad-CAM sınıf skoruna etki eden son konvolüsyon bölgelerini gösterir; gerçek tümör maskesi üretmez.

**Hoca sorusu:** Amaç gerçekleşti mi?

**Kısa cevap:** 37 sabit örneğin tahmini yeniden üretildi ve etki haritaları üretildi. Açıklanabilirlik denetimi yapıldı; tıbbi lokalizasyon doğrulanmadı.

**Rapordaki alt başlıklar:**

- 8.1 Error structure
- 8.2 Confidence and calibration
- 8.3 Grad-CAM audit

### Şekil 14

İngilizce rapordaki açıklama: Figure 14. Six frozen error-audit examples. The set intentionally includes high-confidence and cross-parent errors.



**Soru:** Model yanlışken neden %99 güven verebiliyor?
**Cevap:** Softmax, öğrenilmiş 26 çıktı içindeki göreli skordur; doğruluk garantisi değildir.
Bu örnekler hata davranışını göstermek için önceden seçildi. Altı resimden genel hata
oranı çıkarılmaz; o oran bütün testten hesaplanır.



### Şekil 15

İngilizce rapordaki açıklama: Figure 15. Representative correct and incorrect predictions from the best baseline.



**Soru:** Bunları sonuç iyi görünsün diye mi seçtin?
**Cevap:** Bunlar açıklama örnekleridir; performans kanıtı tam test CSV'sidir. Gerçek
etiket, tahmin ve güven birlikte gösterilir. Kaynak örneğin path'iyle kayıtlı tahmini
eşleştirebiliriz; tek bir doğru resim 26 sınıfta genelleme kanıtı değildir.



### Şekil 16

İngilizce rapordaki açıklama: Figure 16. Reliability diagram for test predictions. Bubble area indicates bin support.



**Soru:** ECE çok düşükse dışarıda neden güvenilir değil?
**Cevap:** Kalibrasyon, ölçüldüğü dağılıma aittir. Aynı kaynak testte confidence-doğruluk
ilişkisi iyi olabilir; başka kaynaktaki ilişki farklıdır. Ortalama ECE, küçük alt grupları
gizleyebilir. Balon büyüklüğü o confidence binindeki örnek sayısını gösterir.



### Şekil 17

İngilizce rapordaki açıklama: Figure 17. Selected Grad-CAM panels. Each triplet shows model input, heatmap and overlay.



**Soru:** Ağ kenara bakmış; bu tanı doğru mu?
**Cevap:** Bu görsel etki denetimidir. Kenar etkisi shortcut ihtimalini araştırma gerekçesidir;
tek haritadan tıbbi doğruluk veya nedensellik çıkaramayız. 37 örnek bütün veri setinin
heatmap incelemesi değildir. Skor doğruluğunu etiket, tıbbi bölgeyi ise uzman maske doğrulayabilir.



### Bu bölümdeki tablo 10 nasıl okunur?

Sütunlar: Metric / Value / Meaning

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Metric: ECE; Value: 0.001032; Meaning: Weighted average gap between binned confidence and observed accuracy; lower is better.
- Metric: NLL; Value: 0.010893; Meaning: Mean negative log probability assigned to the correct class; heavily penalizes confident errors.
- Metric: Brier; Value: 0.005630; Meaning: Mean squared difference between predicted probabilities and one-hot targets; lower is better.
- Metric: Top-2 accuracy; Value: 99.9949%; Meaning: The true leaf appeared among the two highest scores for all but one test image.

## Okuma birimi 11: 9. Genetic Algorithm Hyperparameter Search — Genetik algoritma

**Bu sayfalarda ne anlatıyoruz?** GA üç hiperparametreyi aradı: learning rate, weight decay, dropout. Ağırlıklar optimizer ile öğrenildi. Eşit bütçeli 12 GA ve 12 random adayın her biri 4 proxy epoch gördü.

**Hoca sorusu:** GA kazandı mı?

**Kısa cevap:** Proxy/validation kazananı GA idi; ortak testte GA 82, random 83 hata yaptı, McNemar p=1,0. Genel üstünlük kanıtlanmadı.

**Rapordaki alt başlıklar:**

- 9.1 Search space and chromosome
- 9.2 Equal-budget proxy comparison
- 9.3 Full-data confirmation and shared test

### Şekil 18

İngilizce rapordaki açıklama: Figure 18. Genetic-algorithm search loop and equal-budget random-search control.



**Soru:** Genler ağın nöron ağırlıkları mı?
**Cevap:** Hayır; üç hiperparametre: learning rate, weight decay, dropout. Her adayı normal
optimizer eğitir. GA adayların seçimi ve yeni hiperparametrelerin üretilmesini düzenler.
Random search kontrolü aramanın aynı bütçedeki katkısını ölçmek için vardır.



### Şekil 19

İngilizce rapordaki açıklama: Figure 19. Proxy validation macro-F1 for all 12 GA and 12 random-search trials.



**Soru:** GA neden her nesilde daha iyi olmamış?
**Cevap:** Sonlu bütçede sürekli ilerleme garantisi yok. Kazanan ilk nesilde bulundu,
sonraki nesiller geçmedi. Grafikteki değer kısa proxy validation F1'idir; tam test accuracy'si
değildir. 12+12 aday ve dört proxy epoch bütçesini açıkça belirt.



### Şekil 20

İngilizce rapordaki açıklama: Figure 20. Shared-test scores and paired correctness counts for the GA- and random-selected candidates.



**Soru:** Bir görüntü daha iyi diye GA üstün mü?
**Cevap:** Hayır. GA'ya özgü doğrular 52, random'a özgü doğrular 51; p=1,0. Fark yalnız
0,0051 yüzde puandır; yüzde değişim değildir. Tek seeded
deney genel üstünlük veya kesin eşdeğerlik göstermez.



### Bu bölümdeki tablo 11 nasıl okunur?

Sütunlar: Element / Configuration

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Element: Genes; Configuration: Learning rate; weight decay; dropout
- Element: Population; Configuration: 4 candidates per generation
- Element: Generations; Configuration: 3
- Element: GA evaluations; Configuration: 12 unique candidates
- Element: Random-search evaluations; Configuration: 12 candidates
- Element: Proxy training; Configuration: 4 epochs per candidate
- Element: Proxy data; Configuration: 9,100 train; 3,900 validation; 0 test
- Element: Fitness; Configuration: Best proxy validation macro-F1
- Element: Variation; Configuration: Tournament selection, crossover and mutation probability 0.35

### Bu bölümdeki tablo 12 nasıl okunur?

Sütunlar: Method / Test accuracy / Macro-F1 / Correct images / Errors

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Method: GA-selected; Test accuracy: 99.5795%; Macro-F1: 99.5794%; Correct images: 19,418; Errors: 82
- Method: Random-selected; Test accuracy: 99.5744%; Macro-F1: 99.5745%; Correct images: 19,417; Errors: 83

## Okuma birimi 12: 10. Controlled Source-Image Robustness — Kontrollü görüntü bozulması ve dayanıklılık

**Bu sayfalarda ne anlatıyoruz?** 16 koşul aynı 19.500 test görüntüsüne uygulandı; toplam 312.000 görüntü-koşul değerlendirmesi/model. Temiz görüntü ve 15 tekil bozulma var. Yeni hastalar oluşturulmadı; test etiketleri değişmedi.

**Hoca sorusu:** Neyi iyileştirdiniz?

**Kısa cevap:** Robust model eşit bütçeli kontrolünü 16/16 koşulda accuracy ve macro-F1 bakımından geçti. Tarihsel orijinal baseline aynı seçim kuralını kullanmadığından nedensel kontrol olarak onun yerine geçmez.

**Rapordaki alt başlıklar:**

- 10.1 Source-image corruption audit and matched robustness training
- 10.2 Transformation parameters and matched selection
- 10.3 Detailed degradation, confusion and recovery

### Şekil 21

İngilizce rapordaki açıklama: Figure 21. Generic-corruption training: online train macro-F1, clean validation macro-F1, stress-validation macro-F1 and their selection score. The two arms have equal budgets but different training difficulty. Only source-validation curves select checkpoints.



**Soru:** Robust train skoru daha düşükken model nasıl daha dayanıklı olabilir?
**Cevap:** Robust kol eğitimde daha zor, bozulmuş görüntüler de görüyor. Train score o
girdilerin online skorudur; temiz validation farklı koşuldur. Seçim, temiz/stress validation
ortalaması ve temiz F1 tabanıyla yapıldı. Test seçim puanına katılmadı.



### Şekil 22

İngilizce rapordaki açıklama: Figure 22. All 16 internal conditions: original, matched control and generic-corruption model. Higher accuracy is better; clean is the reference condition. Adjacent x-axis conditions are named transformations, not an equally spaced physical severity scale.



**Soru:** Neden bütün koşullarda kontrolü geçtiği halde orijinali her yerde geçmiyor?
**Cevap:** Ana müdahale karşılaştırması aynı başlangıç ve bütçeli iki yeni koldur. Orijinal
model farklı seçim kuralına sahip tarihsel bağlamdır. Robust kontrolü 16/16 geçti ama
orijinal temiz accuracy %99,65, robust temiz %99,53. Sonuçta bir tradeoff var.



### Şekil 23

İngilizce rapordaki açıklama: Figure 23. Accuracy and macro-F1 across all clean/corrupted conditions. A lower point is a measured degradation; lines connect named conditions, not equal physical severity increments.

**Türkçe anlamı — Tüm koşullarda düşüş ve toparlanma:** Yatay eksen 16 koşul; üstte accuracy, altta macro-F1 yüzdesi. Çizgiler orijinal, matched control ve robust. Temizden sonraki düşüş, aynı görüntülerin bozulmuş sürümlerindeki ölçülen değişimdir.

**Hoca sorusu:** Neden düz bir çizgi veya sürekli azalma yok?

**Cevap:** Koşullar farklı işlemlerdir; brightness ile JPEG arası uzaklık fiziksel bir severity aralığı değildir. Tüm sayıları tek yüzdeye indirgemiyoruz.

**Kontrol:** temiz başarı, bozulmuş başarı ve matched kontrol karşılaştırmasını ayrı söyle. Görsel örnekten bütün veri başarısı çıkarma.

### Şekil 24

İngilizce rapordaki açıklama: Figure 24. Original-model clean confusion matrix; 19,431/19,500 correct. Class indices follow Appendix A.

**Türkçe anlamı — Temiz confusion matrix:** Satır gerçek sınıf, sütun tahmin. Hücrede adet; renk satırın 750 görüntüsüne göre oran. Toplam 19.431 doğru, 69 hata.

**Hoca sorusu:** Koyu diagonal kusursuzluk mu?

**Cevap:** Hayır; küçük off-diagonal sayılar büyük renk ölçeğinde zor görünür. Hata sayıları ve örnekleri ayrıca gösteriliyor.

**Kontrol:** temiz başarı, bozulmuş başarı ve matched kontrol karşılaştırmasını ayrı söyle. Görsel örnekten bütün veri başarısı çıkarma.

### Şekil 25

İngilizce rapordaki açıklama: Figure 25. Resolution-64 confusion: original model versus robust model on the identical test images. Matched control accuracy is 74.7949%; the historical comparison is descriptive.

**Türkçe anlamı — 64 pikselde confusion ve iyileşme:** Orijinal accuracy %67,5538; kontrol %74,7949; robust %94,6974. Orijinal ve robust matrisleri aynı görüntülerde; alt tablo nedensel matched kontrolü de verir.

**Hoca sorusu:** Ne kadar gelişti?

**Cevap:** Matched kontrol → robust farkı +19,9026 yüzde puandır. Orijinal → robust farkı farklı seçim kuralları nedeniyle tarihsel karşılaştırmadır; aynı şey değildir.

**Kontrol:** temiz başarı, bozulmuş başarı ve matched kontrol karşılaştırmasını ayrı söyle. Görsel örnekten bütün veri başarısı çıkarma.

### Şekil 26

İngilizce rapordaki açıklama: Figure 26. Grayscale confusion: original model versus robust model. Colour removal produces large class-specific failures; robust training reduces but does not eliminate them.

**Türkçe anlamı — Gri görüntüde confusion ve iyileşme:** Original %55,0051; matched control %65,5282; robust %84,5487. Renksiz görüntülerde bazı sınıfların off-diagonal hataları artar.

**Hoca sorusu:** Tam düzeldi mi?

**Cevap:** Hayır. İyileşme +19,0205 yüzde puan/control; %84,5487 hâlâ hatalar içerir. Bu koşul en önemli kalan zayıflıklardan biridir.

**Kontrol:** temiz başarı, bozulmuş başarı ve matched kontrol karşılaştırmasını ayrı söyle. Görsel örnekten bütün veri başarısı çıkarma.

### Şekil 27

İngilizce rapordaki açıklama: Figure 27. Per-class recall shows which true classes retain recognition and which collapse under grayscale. Each cell has the same 750-image support.

**Türkçe anlamı — Sınıf bazlı recall:** Her satır bir leaf, hücre o gerçek sınıfın 750 örneğinin ne kadarının doğru tanındığı. Temiz ve grayscale koşullarında modeller yan yana.

**Hoca sorusu:** Neden sadece genel accuracy değil?

**Cevap:** Ortalama iyi görünse de tek sınıf çok kötü olabilir. Recall haritası ortalamanın sakladığı sınıf çöküşünü gösterir.

**Kontrol:** temiz başarı, bozulmuş başarı ve matched kontrol karşılaştırmasını ayrı söyle. Görsel örnekten bütün veri başarısı çıkarma.

### Şekil 28

İngilizce rapordaki açıklama: Figure 28. Four stored review panels selected to illustrate two recoveries and two residual failures. This is an explanatory post-outcome selection; full-cohort metrics establish robustness.

**Türkçe anlamı — Gerçek bozulma örnekleri:** Kayıtlı review panellerinden iki düzeltilen hata ve iki kalan hata açıklama amacıyla seçildi. Sonuçlar görüldükten sonraki görsel seçimdir; rastgele accuracy örneklemi değildir. Böbrek normal/çözünürlük ve MCL/JPEG toparlanır; akciğer ACA/gri ve oral SCC/gri örneklerinde robust hatası sürer.

**Hoca sorusu:** Bunlardan başarı yüzdesi hesaplanır mı?

**Cevap:** Hayır; açıklayıcı seçilmiş örneklerdir. Sayısal başarı her koşulun 19.500 görüntüsünden hesaplanır.

**Kontrol:** temiz başarı, bozulmuş başarı ve matched kontrol karşılaştırmasını ayrı söyle. Görsel örnekten bütün veri başarısı çıkarma.

### Bu bölümdeki tablo 13 nasıl okunur?

Sütunlar: Model / experiment / Initialization and training / Checkpoint selection

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Model / experiment: Original last-block; Initialization and training: Head-only epoch 9; layer4 + fc; up to 12 epochs; Checkpoint selection: Original clean validation macro-F1; epoch 11
- Model / experiment: Generic control / robust; Initialization and training: Both from head-only epoch 9; 12 epochs each; robust adds sampled corruptions to 50% of training inputs; Checkpoint selection: Same mean clean/stress validation F1; clean F1 floor 98.5%; epochs 7 / 12

### Bu bölümdeki tablo 14 nasıl okunur?

Sütunlar: Condition / Original acc. / Control acc. / Robust acc. / Control F1 / Robust F1

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Condition: clean; Original acc.: 99.6462%; Control acc.: 99.2615%; Robust acc.: 99.5282%; Control F1: 99.2609%; Robust F1: 99.5287%
- Condition: blur_0_5; Original acc.: 98.8205%; Control acc.: 98.6923%; Robust acc.: 99.4103%; Control F1: 98.6854%; Robust F1: 99.4116%
- Condition: blur_1_0; Original acc.: 95.2000%; Control acc.: 96.1949%; Robust acc.: 99.1077%; Control F1: 96.1536%; Robust F1: 99.1095%
- Condition: blur_2_0; Original acc.: 72.3897%; Control acc.: 77.8821%; Robust acc.: 95.2974%; Control F1: 76.4551%; Robust F1: 95.2951%
- Condition: resolution_160; Original acc.: 96.2872%; Control acc.: 97.2103%; Robust acc.: 99.3333%; Control F1: 97.1578%; Robust F1: 99.3348%
- Condition: resolution_112; Original acc.: 90.9744%; Control acc.: 93.4667%; Robust acc.: 98.7949%; Control F1: 93.2534%; Robust F1: 98.7976%
- Condition: resolution_64; Original acc.: 67.5538%; Control acc.: 74.7949%; Robust acc.: 94.6974%; Control F1: 72.5996%; Robust F1: 94.6362%
- Condition: jpeg_70; Original acc.: 94.9026%; Control acc.: 95.1282%; Robust acc.: 99.1436%; Control F1: 93.7080%; Robust F1: 99.1432%
- Condition: jpeg_40; Original acc.: 93.1128%; Control acc.: 93.8410%; Robust acc.: 99.0462%; Control F1: 92.4330%; Robust F1: 99.0461%
- Condition: jpeg_15; Original acc.: 77.1538%; Control acc.: 82.2462%; Robust acc.: 93.3692%; Control F1: 81.7122%; Robust F1: 93.3051%
- Condition: brightness_0_85; Original acc.: 99.4615%; Control acc.: 98.8359%; Robust acc.: 99.4359%; Control F1: 98.8367%; Robust F1: 99.4363%
- Condition: brightness_0_65; Original acc.: 97.5692%; Control acc.: 95.1128%; Robust acc.: 99.2308%; Control F1: 95.1183%; Robust F1: 99.2308%
- Condition: brightness_0_45; Original acc.: 88.9333%; Control acc.: 86.4000%; Robust acc.: 98.1436%; Control F1: 86.1028%; Robust F1: 98.1406%
- Condition: saturation_0_7; Original acc.: 98.8872%; Control acc.: 98.7077%; Robust acc.: 99.4103%; Control F1: 98.7056%; Robust F1: 99.4106%
- Condition: saturation_0_4; Original acc.: 88.6256%; Control acc.: 91.1949%; Robust acc.: 98.8462%; Control F1: 91.1246%; Robust F1: 98.8423%
- Condition: saturation_0_0; Original acc.: 55.0051%; Control acc.: 65.5282%; Robust acc.: 84.5487%; Control F1: 61.1818%; Robust F1: 83.9678%

**Yorum:** her satır farklı bir koşuldur; her model için aynı 19.500 test örneği vardır. Accuracy ve F1 farklı kavramlardır. Clean ile fark bozulma etkisi; control ile robust fark matched müdahale etkisidir.

### Bu bölümdeki tablo 15 nasıl okunur?

Sütunlar: Operation / Robust training range / Declared test conditions

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Operation: Gaussian blur sigma; Robust training range: 0.3–1.2; Declared test conditions: 0.5 / 1.0 / 2.0
- Operation: Resolution (pixels); Robust training range: 96–192; Declared test conditions: 160 / 112 / 64; then back to 224
- Operation: JPEG quality; Robust training range: 35–90; Declared test conditions: 70 / 40 / 15
- Operation: Brightness multiplier; Robust training range: 0.6–1.2; Declared test conditions: 0.85 / 0.65 / 0.45
- Operation: Saturation multiplier; Robust training range: 0.35–1.0; Declared test conditions: 0.7 / 0.4 / 0.0 (grayscale)

### Bu bölümdeki tablo 16 nasıl okunur?

Sütunlar: Model / Accuracy / Macro-F1

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Model: historical; Accuracy: 67.5538%; Macro-F1: 65.7986%
- Model: control; Accuracy: 74.7949%; Macro-F1: 72.5996%
- Model: robust; Accuracy: 94.6974%; Macro-F1: 94.6362%

### Bu bölümdeki tablo 17 nasıl okunur?

Sütunlar: Model / Accuracy / Macro-F1

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Model: historical; Accuracy: 55.0051%; Macro-F1: 49.0976%
- Model: control; Accuracy: 65.5282%; Macro-F1: 61.1818%
- Model: robust; Accuracy: 84.5487%; Macro-F1: 83.9678%

## Okuma birimi 13: 11. Discussion — Tartışma ve sınırlar

**Bu sayfalarda ne anlatıyoruz?** Yüksek kaynak başarısı, kontrollü bozulmada düşüş ve robust iyileşmesi bir arada tutarlıdır. Ölçülen davranış ile neden tahminini ayır. Renk/sınır/doku etkilerini uzman açıklaması gibi sunma.

**Hoca sorusu:** Robust model her yönden daha iyi mi?

**Kısa cevap:** Hayır. Kontrolünü geçiyor ama temiz accuracy %99,5282; orijinal baseline %99,6462. Dayanıklılık ile temiz başarı arasında küçük tradeoff var.

**Rapordaki alt başlıklar:**

- 11.1 What produced the strongest improvement
- 11.2 Why source accuracy is high and corruptions reduce it
- 11.3 Interpretation of very high parent performance
- 11.4 Strengths
- 11.5 Limitations
- 11.6 Recommended future work

## Okuma birimi 14: 12. Conclusion — Sonuç

**Bu sayfalarda ne anlatıyoruz?** Kendi kaynağımızda ayrıntılı sınıflandırma, kopya denetimi, sabit split, model/GA karşılaştırması ve ölçülen sentetik dayanıklılık kazanımı elde edildi.

**Hoca sorusu:** Tek cümlelik kapanış?

**Kısa cevap:** Kaynak testte güçlü sınıflandırma elde ettim; bozulmaların açığa çıkardığı zayıflıkları eşit bütçeli augmentasyon deneyiyle büyük ölçüde azalttım.

## Okuma birimi 15: References — Kaynakça

**Bu sayfalarda ne anlatıyoruz?** Numaralı kaynaklar yöntemlerin özgün yayınları ve kullanılan uygulama belgeleridir. pHash/ORB/RANSAC/ECC/SSIM, ResNet/ImageNet, Grad-CAM ve GA için ilgili kaynağı tanı.

**Hoca sorusu:** Yöntemleri siz mi icat ettiniz?

**Kısa cevap:** Hayır. Bilinen yöntemleri veri setine uygun bir değerlendirme hattında uyguladım ve sonuçları kaydettim.

## Okuma birimi 16: Appendix A. Complete 26-Leaf Taxonomy — Bölüm açıklaması

**Bu sayfalarda ne anlatıyoruz?** Bu bölümdeki gerçek kayıtları ve şekilleri aşağıdaki okuma haritasıyla eşleştir.

**Hoca sorusu:** Ne gösteriliyor?

**Kısa cevap:** İlgili başlık ve şekil açıklamasına bak.

### Bu bölümdeki tablo 18 nasıl okunur?

Sütunlar: Leaf code / Parent / Display name / Modality / Semantic axis / Supported output

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Leaf code: all_benign; Parent: ALL; Display name: Benign hematogone; Modality: Peripheral blood smear microscopy; Semantic axis: Benign reference versus B-ALL subtype; Supported output: Benign hematogone reference class
- Leaf code: all_early; Parent: ALL; Display name: Early Pre-B ALL; Modality: Peripheral blood smear microscopy; Semantic axis: Benign reference versus B-ALL subtype; Supported output: Early Pre-B ALL subtype; not a disease-progression stage
- Leaf code: all_pre; Parent: ALL; Display name: Pre-B ALL; Modality: Peripheral blood smear microscopy; Semantic axis: Benign reference versus B-ALL subtype; Supported output: Pre-B ALL subtype; not a disease-progression stage
- Leaf code: all_pro; Parent: ALL; Display name: Pro-B ALL; Modality: Peripheral blood smear microscopy; Semantic axis: Benign reference versus B-ALL subtype; Supported output: Pro-B ALL subtype; not a disease-progression stage
- Leaf code: brain_glioma; Parent: Brain Cancer; Display name: Glioma; Modality: T1-weighted contrast-enhanced MRI slice; Semantic axis: Brain tumor type; Supported output: Glioma among the three tumor types represented
- Leaf code: brain_menin; Parent: Brain Cancer; Display name: Meningioma; Modality: T1-weighted contrast-enhanced MRI slice; Semantic axis: Brain tumor type; Supported output: Meningioma among the three tumor types represented
- Leaf code: brain_tumor; Parent: Brain Cancer; Display name: Pituitary tumor; Modality: T1-weighted contrast-enhanced MRI slice; Semantic axis: Brain tumor type; Supported output: Pituitary tumor among the three tumor types represented
- Leaf code: breast_benign; Parent: Breast Cancer; Display name: Benign breast lesion; Modality: H&E histopathology; Semantic axis: Benign versus malignant; Supported output: Benign breast histopathology class
- Leaf code: breast_malignant; Parent: Breast Cancer; Display name: Malignant breast lesion; Modality: H&E histopathology; Semantic axis: Benign versus malignant; Supported output: Malignant breast histopathology class
- Leaf code: cervix_dyk; Parent: Cervical Cancer; Display name: Dyskeratotic cell; Modality: Pap smear cell microscopy; Semantic axis: Cervical cell morphology; Supported output: Abnormal dyskeratotic cervical cell category; not a cancer stage
- Leaf code: cervix_koc; Parent: Cervical Cancer; Display name: Koilocytotic cell; Modality: Pap smear cell microscopy; Semantic axis: Cervical cell morphology; Supported output: Abnormal koilocytotic cervical cell category; not a cancer stage
- Leaf code: cervix_mep; Parent: Cervical Cancer; Display name: Metaplastic cell; Modality: Pap smear cell microscopy; Semantic axis: Cervical cell morphology; Supported output: Benign metaplastic cervical cell category; not a cancer stage
- Leaf code: cervix_pab; Parent: Cervical Cancer; Display name: Parabasal cell; Modality: Pap smear cell microscopy; Semantic axis: Cervical cell morphology; Supported output: Normal parabasal cervical cell category; not a cancer stage
- Leaf code: cervix_sfi; Parent: Cervical Cancer; Display name: Superficial-intermediate cell; Modality: Pap smear cell microscopy; Semantic axis: Cervical cell morphology; Supported output: Normal superficial-intermediate cervical cell category; not a cancer stage
- Leaf code: kidney_normal; Parent: Kidney Cancer; Display name: Normal kidney; Modality: Abdominal CT slice; Semantic axis: Normal versus tumor; Supported output: Normal kidney CT class
- Leaf code: kidney_tumor; Parent: Kidney Cancer; Display name: Kidney tumor; Modality: Abdominal CT slice; Semantic axis: Normal versus tumor; Supported output: Kidney tumor class; malignancy and stage are not supplied
- Leaf code: colon_aca; Parent: Lung and Colon Cancer; Display name: Colon adenocarcinoma; Modality: H&E histopathology; Semantic axis: Organ and tissue diagnosis; Supported output: Colon adenocarcinoma histology class
- Leaf code: colon_bnt; Parent: Lung and Colon Cancer; Display name: Benign colon tissue; Modality: H&E histopathology; Semantic axis: Organ and tissue diagnosis; Supported output: Benign colon tissue histology class
- Leaf code: lung_aca; Parent: Lung and Colon Cancer; Display name: Lung adenocarcinoma; Modality: H&E histopathology; Semantic axis: Organ and tissue diagnosis; Supported output: Lung adenocarcinoma histology class
- Leaf code: lung_bnt; Parent: Lung and Colon Cancer; Display name: Benign lung tissue; Modality: H&E histopathology; Semantic axis: Organ and tissue diagnosis; Supported output: Benign lung tissue histology class
- Leaf code: lung_scc; Parent: Lung and Colon Cancer; Display name: Lung squamous cell carcinoma; Modality: H&E histopathology; Semantic axis: Organ and tissue diagnosis; Supported output: Lung squamous cell carcinoma histology class
- Leaf code: lymph_cll; Parent: Lymphoma; Display name: Chronic lymphocytic leukemia / small lymphocytic lymphoma; Modality: H&E histopathology; Semantic axis: Malignant lymphoma subtype; Supported output: CLL/SLL class among three malignant lymphoid classes
- Leaf code: lymph_fl; Parent: Lymphoma; Display name: Follicular lymphoma; Modality: H&E histopathology; Semantic axis: Malignant lymphoma subtype; Supported output: Follicular lymphoma class among three malignant lymphoma classes
- Leaf code: lymph_mcl; Parent: Lymphoma; Display name: Mantle cell lymphoma; Modality: H&E histopathology; Semantic axis: Malignant lymphoma subtype; Supported output: Mantle cell lymphoma class among three malignant lymphoma classes
- Leaf code: oral_normal; Parent: Oral Cancer; Display name: Normal oral epithelium; Modality: H&E histopathology at 100x or 400x; Semantic axis: Normal versus OSCC; Supported output: Normal oral epithelium class
- Leaf code: oral_scc; Parent: Oral Cancer; Display name: Oral squamous cell carcinoma; Modality: H&E histopathology at 100x or 400x; Semantic axis: Normal versus OSCC; Supported output: Oral squamous cell carcinoma class

## Okuma birimi 17: Appendix B. Upstream Dataset Sources — Bölüm açıklaması

**Bu sayfalarda ne anlatıyoruz?** Bu bölümdeki gerçek kayıtları ve şekilleri aşağıdaki okuma haritasıyla eşleştir.

**Hoca sorusu:** Ne gösteriliyor?

**Kısa cevap:** İlgili başlık ve şekil açıklamasına bak.

### Bu bölümdeki tablo 19 nasıl okunur?

Sütunlar: Parent group / Upstream collection / Source URL

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Parent group: ALL; Upstream collection: Mehrad Aria leukemia dataset; Source URL: https://www.kaggle.com/datasets/mehradaria/leukemia
- Parent group: Brain Cancer; Upstream collection: Brain tumor dataset; Source URL: https://figshare.com/articles/dataset/brain_tumor_dataset/1512427
- Parent group: Breast Cancer; Upstream collection: Breast cancer dataset; Source URL: https://www.kaggle.com/datasets/anaselmasry/breast-cancer-dataset
- Parent group: Cervical Cancer; Upstream collection: SIPaKMeD cervical-cell dataset; Source URL: https://www.kaggle.com/datasets/prahladmehandiratta/cervical-cancer-largest-dataset-sipakmed
- Parent group: Kidney Cancer; Upstream collection: CT kidney dataset; Source URL: https://www.kaggle.com/nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone
- Parent group: Lung and Colon; Upstream collection: Lung and colon cancer histopathology; Source URL: https://www.kaggle.com/datasets/biplobdey/lung-and-colon-cancer
- Parent group: Lymphoma; Upstream collection: Malignant lymphoma classification; Source URL: https://www.kaggle.com/datasets/andrewmvd/malignant-lymphoma-classification
- Parent group: Oral Cancer; Upstream collection: Oral histopathology dataset; Source URL: https://www.kaggle.com/datasets/ashenafifasilkebede/dataset

## Okuma birimi 18: Appendix C. Reproducibility Evidence Map — Bölüm açıklaması

**Bu sayfalarda ne anlatıyoruz?** Bu bölümdeki gerçek kayıtları ve şekilleri aşağıdaki okuma haritasıyla eşleştir.

**Hoca sorusu:** Ne gösteriliyor?

**Kısa cevap:** İlgili başlık ve şekil açıklamasına bak.

### Bu bölümdeki tablo 20 nasıl okunur?

Sütunlar: Evidence / Artifact / Purpose

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Evidence: Label taxonomy; Artifact: config/label_taxonomy.json; Purpose: Defines 26-to-8 mapping and supported semantics.
- Evidence: Practical split; Artifact: research/splits/practical_leakage_reduced_split_v1.csv; Purpose: Frozen 130,000-row split manifest.
- Evidence: Exact duplicates; Artifact: artifacts/audit/exact_duplicates.json; Purpose: SHA-256 groups and file membership.
- Evidence: Best baseline; Artifact: resnet18_lastblock_finetune_v1 review package; Purpose: Metrics, predictions, curves, matrices and hashes.
- Evidence: Grad-CAM; Artifact: resnet18_lastblock_gradcam_v1 review package; Purpose: Frozen sample manifest and 37 panels.
- Evidence: GA search; Artifact: ga_resnet18_lastblock_search_v1 review package; Purpose: All 24 proxy trials and search summary.
- Evidence: Full confirmation; Artifact: ga_random_full_confirmation_v1 review package; Purpose: Validation-only retraining of two selected candidates.
- Evidence: Shared test; Artifact: ga_random_shared_test_v1 review package; Purpose: Predictions, paired counts and McNemar result.
- Evidence: Corruption robustness; Artifact: research/model_results/resnet18_controlled_robustness_internal_v1/; Purpose: All 16 conditions and both matched training arms.
- Evidence: Corruption audit; Artifact: research/model_results/resnet18_internal_robustness_v1; Purpose: All 16 original-model conditions and confusion counts.
- Evidence: Matched training; Artifact: research/model_results/resnet18_controlled_robustness_training_v1; Purpose: Equal budgets, validation scores and frozen checkpoints.
- Evidence: Matched internal comparison; Artifact: research/model_results/resnet18_controlled_robustness_internal_v1; Purpose: Full-cohort original/control/robust metrics and matrices.

## Okuma birimi 19: Appendix D. Interpreting Learning Curves and Report Figures — Bölüm açıklaması

**Bu sayfalarda ne anlatıyoruz?** Bu bölümdeki gerçek kayıtları ve şekilleri aşağıdaki okuma haritasıyla eşleştir.

**Hoca sorusu:** Ne gösteriliyor?

**Kısa cevap:** İlgili başlık ve şekil açıklamasına bak.

**Rapordaki alt başlıklar:**

- D.1 Validation shape: empirical checks and measurement conditions
- D.3 Figure-by-figure interpretation and examiner questions

### Şekil 29

İngilizce rapordaki açıklama: Figure 29. Recorded loss values and a labelled zoom of the same history. Epochs 6, 10 and 12 show validation-loss increases. The right panel restricts both axis ranges; it does not represent a new experiment.

**Türkçe anlamı — Ham validation kaydının yakın görünümü:** Sol ve sağ aynı train/validation loss kayıtları. Yakın görünüm ekseni daraltır; 6, 10, 12. epoch artışları görünür. Değerler değiştirilmez.

**Hoca sorusu:** Grafik neden dümdüz gibi?

**Cevap:** Az epoch ve geniş eksen küçük farkı saklayabilir. Smoothing yapılmadı; zorunlu bir zikzak şekli yoktur.

### Bu bölümdeki tablo 21 nasıl okunur?

Sütunlar: Epoch / Validation loss transition / Validation accuracy transition

Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.

- Epoch: 6; Validation loss transition: 0.019881 -> 0.025565; Validation accuracy transition: 99.3846% -> 99.1538%
- Epoch: 10; Validation loss transition: 0.012539 -> 0.015138; Validation accuracy transition: 99.5744% -> 99.5538%
- Epoch: 12; Validation loss transition: 0.012379 -> 0.014815; Validation accuracy transition: 99.5949% -> 99.5179%

## Ayrıntılı kavram dersleri

### 2. Neden 130.000 yerine 19.500 görüntüde test yaptık?

130.000 görüntünün tamamı kullanıldı; görevleri farklı:

| Bölme | Sayı | Her alt sınıfta | Görevi |
|---|---:|---:|---|
| Train | 91.000 | 3.500 | Ağırlıkların gradyanla öğrenilmesi |
| Validation | 19.500 | 750 | Epoch/checkpoint, scheduler ve önceden tanımlanan seçim kuralı |
| Test | 19.500 | 750 | Seçilmiş ağırlıkların raporlanacak değerlendirmesi |

Test, eğitim verisi değildir. “Modeli 19.500 görüntüyle eğittik” deme. “91.000 görüntüyle
eğittik, 19.500 validation ile seçim yaptık, ayrı 19.500 görüntüde test ettik” de.
Testi de ağırlık güncellemesine katsaydık aynı test artık ayrılmış bir değerlendirme olmazdı.

Sabit split dosyası: [manifest](../research/splits/practical_leakage_reduced_split_v1.csv).
Yöntem ve sınırları: [split protokolünü](../research/PRACTICAL_LEAKAGE_REDUCED_SPLIT_V1_TR.md) ve
[proje durumunu](../research/PROJECT_STATUS_TR.md) incele. Hash, dosyanın aynı kaldığını gösterir;
biyolojik bağımsızlık belgesi değildir. Hasta/slide kimlikleri eksik olduğu için tüm hasta
ilişkilerini bildiğimizi söyleyemeyiz.



### 3. Hoca: “Validation neden train'den daha iyi? Eğriler ters mi?”

**Kısa cevap:** “Eğrilerin etiketlerini kod ve CSV'den kontrol ettim. Train değeri eğitim
sırasında dönüşüm ve dropout açıkken, değişen ağırlıklarla birikiyor. Validation ise epoch
sonunda sabit ağırlıklarla ve dropout kapalıyken ölçülüyor. Dolayısıyla aynı koşulların
bire bir karşılaştırması değiller. Validation'ın daha iyi görünmesi bu düzende mümkün.”

Gerçek kayıtta 12 epoch'un tamamında val loss train loss'tan düşük; val accuracy train
accuracy'den yüksek. Grafiği sırf beklenen sıraya uysun diye değiştirmedik.

**“Validation mutlaka zikzaklı mı olmalı?”** Hayır. Gönderdiğin örnekte yaklaşık 250 epoch,
bizim fine-tuning grafiğimizde yalnız 12 epoch var. Bunlar farklı eğitim geçmişleridir.
Bizim validation loss da 6., 10. ve 12. epoch'ta yükseliyor; geniş eksende ve az noktada
dalgalanma daha az belirgin görünüyor. Çizim kodu epoch değerlerini doğrudan çiziyor;
hareketli ortalama veya başka bir smoothing uygulanmıyor.

| Geçiş | Validation loss | Validation accuracy |
|---|---|---|
| 5 → 6 | 0,019881 → 0,025565 | %99,3846 → %99,1538 |
| 9 → 10 | 0,012539 → 0,015138 | %99,5744 → %99,5538 |
| 11 → 12 | 0,012379 → 0,014815 | %99,5949 → %99,5179 |

Validation her epoch'ta aynı 19.500 görüntünün ortalamasıdır; rastgele validation
augmentation yoktur. Ağırlıklar epoch'lar arasında değiştiği için bu ortalama yine
dalgalanabilir. Büyük ortalama ve az epoch daha sakin bir görünümle uyumludur, fakat
görünümün nedenlerini ayrı ayrı ölçen bir deney yapmadık. Validation sırasında dropout
rastgeleliği açıkmış gibi açıklama yapma: bizde kapalıdır.

Gönderilen örnekte validation loss train'den yüksek ve daha oynaktır. Bu, daha zayıf
genelleme ile uyumlu olabilir; belirgin overfitting yorumu için validation'ın kalıcı biçimde
kötüleşmesine de bakılır. Örnekte validation genel olarak hâlâ azalıyor. Tek bir ders
grafiğinin biçimi bütün doğru deneyler için zorunlu bir şablon değildir.

**“Neden ilk noktadan başarı yüksek, loss düşük?”** Bu 12 epoch'luk koşu sıfırdan
başlamadı; daha önce eğitilmiş head-only epoch-9 ağırlıklarını kullandı. Üstelik grafikteki
ilk nokta, hiç öğrenmemiş modelin başlangıç ölçümü değil, ilk fine-tuning epoch'unun
toplu sonucudur. Başka modelin rastgele başlangıçlı 250 epoch eğrisiyle ilk noktaları
doğrudan aynı kabul etmemeliyiz.

| Epoch | Train loss | Val loss | Train accuracy | Val accuracy |
|---:|---:|---:|---:|---:|
| 1 | 0,229452 | 0,119302 | %92,5385 | %96,5333 |
| 5 | 0,033340 | 0,019881 | %98,8527 | %99,3846 |
| 11 | 0,015504 | 0,012379 | %99,4989 | %99,5949 |
| 12 | 0,014832 | 0,014815 | %99,5154 | %99,5179 |

**Görüntü dönüşümleri:** Train görüntüsü %50 olasılıkla yatay çevriliyor ve ±5 derece
rastgele döndürülüyor. Validation'da bu rastgele dönüşümler yok. İkisinde de RGB,
224×224 ve aynı ImageNet normalizasyonu var. Dönüşümlü train, temiz validation'dan daha
zor olabilir; bunun bizim farkımıza katkısını ayrı bir ablation ile ölçmedik.

**Dropout:** Son sınıflandırıcıda eğitim sırasında giriş özelliklerinin yaklaşık %30'u
rastgele sıfırlanıyor. Her adımda farklı bir alt özellik grubu kullanılması tek özelliklere
aşırı bağımlılığı azaltmayı amaçlar. Validation'da dropout kapalıdır; bütün özellikler
kullanılır. %30 dropout “eğitim görüntülerinin %30'u silindi” demek değildir.

**Epoch boyunca değişen model:** Birinci train batch'i görülürken ağırlıklar henüz daha
az öğrenmiştir. Son batch'e kadar binlerce güncelleme yapılır. History'deki train skoru,
bu farklı anların tahminlerini birlikte sayar. Validation, bu güncellemeler bittikten sonra
tek ağırlık durumu ile çalışır. İlk epoch'ta farkın daha büyük olması bu mekanizmayla uyumludur.

**BatchNorm ayrıntısı:** `set_training_mode` tamamen donmuş BatchNorm katmanlarını train
sırasında da eval modunda tutuyor. Açık `layer4` içindeki BatchNorm eğitim davranışını
kullanıyor. Validation'da bütün model eval moduna geçiyor. “Bütün BatchNorm katmanları
eğitimde değişti” demek bu kod için yanlış olur.

**Kesin söyleyemeyeceğimiz şey:** Bu dört etkinin farkın kaçta kaçını açıkladığını
ölçmedik. Aynı epoch sonu ağırlıklarıyla, augmentation ve dropout kapalı şekilde train
bölmesini yeniden ölçen bir eğri kaydedilmedi. Bunu mevcut online CSV'den üretemeyiz.
Eğrilerin yakınlığı da sızıntı olmadığını kanıtlamaz.

Kanıt: [history.csv](../research/model_results/resnet18_lastblock_finetune_v1/history.csv),
[train.py](../src/train.py) içindeki `build_transforms` ve `run_epoch`,
[training_support.py](../src/training_support.py) içindeki `set_training_mode` ve
`save_learning_curves`. Son fonksiyon `train_*` ve `val_*` sütunlarını doğru etiketlerle çiziyor.
Dropout/eval tanımı için [PyTorch belgesi](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Dropout.html).



### 4. Loss azalırken accuracy neden aynı kalabilir?

Accuracy sadece en yüksek skorlu sınıfa bakar. Doğru sınıfın olasılığı %55'ten %90'a
çıkarsa ikisi de “doğru” sayılır; accuracy değişmez. Cross-entropy, doğru sınıfa verilen
olasılığın negatif logaritmasıdır: `loss = -ln(p_doğru)`. %90 için yaklaşık 0,105,
%10 için yaklaşık 2,303 olur. Yanlış tahminde aşırı güven loss'u büyütür. Loss sınırsızdır;
accuracy ve F1 ise 0–1 aralığındadır. Eksenlerin farklı ölçeğini gözden kaçırma.

Epoch, eğitim bölmesinin bir geçişidir; batch, o geçişte birlikte işlenen küçük gruptur.
Optimizer her train batch'inde ağırlık günceller. Validation ve test sırasında gradyanla
öğrenme yoktur. Normalizasyon ise kanal değerlerini belirli ortalama/standart sapmaya
göre dönüştürür; yeni örnek üretmez ve hastalık teşhisi yapmaz.



### 5. Neden epoch 11'i seçtik, son epoch'u değil?

Orijinal last-block modelde seçim ölçütü **validation macro-F1** idi. En iyi değer
epoch 11'de %99,5948 oldu; epoch 12'de yaklaşık %99,5183'e düştü. Bu yüzden test için
epoch 11 checkpoint'i yüklendi. “Testte en iyi epoch'u aradık” deme. Train loss'un daha
düşük olması tek başına seçim ölçütü değildi. Checkpoint modelin o andaki ağırlık dosyasıdır.

Genel dayanıklılıkta temiz/stress validation F1 ortalaması ve %98,5 temiz F1 tabanı kullanıldı. Bunu
orijinal modelin seçim kuralıyla karıştırma.



### 11. Accuracy, precision, recall, F1 ve balanced accuracy

**Accuracy:** Bütün görüntülerde doğru sayısı / toplam. Orijinal modelde
`19.431 / 19.500 = %99,6462`. Yalnız bu oran hangi sınıfın karıştığını anlatmaz.

**Recall:** Gerçekte X olanların ne kadarını X bulduk? `TP/(TP+FN)`. Örneğin 750 gerçek
MCL görüntüsünün 600'ü MCL bulunursa recall %80'dir.

**Precision:** X dediğimiz görüntülerin ne kadarı gerçekten X? `TP/(TP+FP)`. Çok az X
diyen bir model yüksek precision ama çok düşük recall verebilir. Az sayıda pozitif tahmin yüksek precision fakat düşük recall üretebilir.

**F1:** Precision ve recall'un harmonik ortalaması, `2PR/(P+R)`. **Macro-F1** her sınıfın
F1'ini eşit ağırlıkla ortalar. **Balanced accuracy** sınıf recall'larının ortalamasıdır.
İç testte her sınıfta 750 görüntü olduğu için accuracy ve balanced accuracy eşittir;
bu, hesaplama hatası değildir. Macro-F1'in çok yakın olması dengeli, çok az hata içeren
bu sonuçla uyumludur; her zaman accuracy'ye eşit olmaz.

Dış CRC dengesizdir: 1.233 TUM ve 741 NORM. Orijinal sonuçta accuracy %20,5674 iken
balanced accuracy %18,0794'tür. Dış macro-F1 yalnız gerçek desteği olan iki kolon sınıfını,
akciğerde üç akciğer sınıfını ortalar. Yine de başka sınıfa yapılan tahminler yanlıştır.
Bu makro ortalamalar “26 sınıfın hepsini dışarıda sınadık” anlamına gelmez.



### 12. Parent accuracy neden daha yüksek?

Model 26 skor üretir. Örneğin `oral_normal` yerine `oral_scc` derse leaf yanlıştır.
İkisi de Oral Cancer ana klasörüne bağlı olduğu için türetilen parent doğru sayılır.
69 leaf hatasının 67'si doğru parent'ın içinde kaldı; yalnız iki hata başka parent'a geçti.
Bu nedenle parent accuracy %99,9897'dir. Asıl alt sınıf başarısı ayrıca ölçülür.
“Sekiz parent doğruysa hastalığı doğru teşhis etti” deme: ana klasörlerin etiket anlamları
ve görüntü türleri birbirinden farklıdır.



### 13. Üç ilk modeli nasıl eğittik?

**Frozen-head ResNet18:** ImageNet'ten gelen özellik çıkarıcı parametreler dondu.
Son başlık dropout + 26 çıkışlı doğrusal katmanla değişti. Optimizer yalnız açık
parametreleri güncelledi. “Donmuş model öğrenmedi” değil, başlık öğreniyordu.
Sonuç: %91,3026 accuracy; en iyi epoch 9.

**SmallCNN:** Yaklaşık 97 bin parametreli üç konvolüsyon bloğu, BatchNorm/ReLU,
pooling, ortalama havuzlama ve sınıflandırıcı. Başlangıç ağırlıkları rastgele; ImageNet
başlangıcı yok. Sonuç: %95,5846; en iyi epoch 25. Görece küçük bir modelin kaynak
koleksiyonundaki örüntüleri öğrenebildiğini gösterir.

**Last-block fine-tuning:** Head-only epoch-9 modelden başladık, `layer4 + fc` açıldı;
8.407.066 parametre öğrenildi. Önceki ağırlıklar aktarıldı, optimizer geçmişi yeniden
başlatıldı. Learning rate 1e-4; dropout 0,30; weight decay 1e-4; en fazla 12 epoch.
Epoch 11 seçildi. Sonuç: %99,6462. Daha önceki katmanlar genel özellikleri korurken
son blok kaynak görevine uyum sağladı. Bu başarı başka kaynağa aktarım garantisi değil.

**Learning rate** her gradyan adımının büyüklüğünü belirler. **Weight decay** büyük
ağırlıkları cezalandıran düzenlileştirmedir; dropout ile aynı işlem değildir.
**Fine-tuning** önceden öğrenilmiş ağırlıkların bir kısmını yeni görev için güncellemektir.



### 14. GA ne yaptı, random search neden vardı?

Bir aday, üç sayıdan oluşur: learning rate, weight decay, dropout. Ağ mimarisi ve
açık katmanlar sabittir. GA'da popülasyon adayları validation fitness ile değerlendirilir;
seçim, çaprazlama ve mutasyon yeni adaylar üretir. Ağırlıkları hâlâ PyTorch optimizer'ı
öğrenir; GA her sinir ağı ağırlığını doğrudan evrimleştirmedi.

İki yöntemde de 12 aday, aday başına dört proxy epoch kullanıldı. Proxy 9.100 train ve
3.900 validation içeriyordu; test sıfırdı. Kazanan adaylar tam train/validation'da
doğrulandı ve sonra aynı 19.500 testte karşılaştırıldı. GA proxy F1 %95,2281; random
%94,9612 idi. Bu kısa eğitimli küçük proxy sonucu, tam test accuracy'si değildir.

Son testte GA 82, random 83 hata yaptı. 19.366 görüntüyü ikisi de doğru, 31'i ikisi de
yanlış buldu. GA'ya özgü doğrular 52, random'a özgü doğrular 51 idi. McNemar p=1,0:
bu eşleştirilmiş deneyde ayırt edilebilir üstünlük bulunmadı. GA'nın kazananı ilk
nesilde zaten vardı; “her nesilde sürekli iyileşti” demiyoruz. Adil karşılaştırma
kurmak, GA'nın mutlaka büyük farkla kazanmasını sağlamaktan farklı bir ders katkısıdır.



### 16. Confidence ve kalibrasyon ölçülerini nasıl açıklarım?

Softmax skorlarının toplamı birdir. En yüksek skor confidence olarak gösterilir.
Bu değer yüzde yüz tıbbi kesinlik veya aynı girdinin gerçek dünyada doğru olma garantisi
değildir. Model, yanlış sınıfa da çok yüksek softmax verebilir.

Orijinal kaynak testinde ECE yaklaşık 0,001032, NLL 0,010893, Brier 0,005630 idi.
ECE confidence binlerinde ortalama güven ile ölçülen doğruluk farkını, bin desteğiyle
ağırlıklandırır. NLL gerçek sınıfın olasılığına, Brier bütün olasılık vektörünün karesel
hatasına bakar. Düşük değer daha iyidir; aynı ölçüm tanımıyla karşılaştırmak gerekir.
Kaynak testte düşük kalibrasyon hatası görmek dış veride iyi kalibrasyon göstermez.

Top-2 accuracy %99,9949: gerçek etiket en yüksek iki skorun içinde neredeyse hep var.
Ana görev hâlâ tek etiket seçimidir; Top-2'yi Top-1'in yerine kullanmıyoruz.
Orijinal 69 hatanın 23'ünde confidence en az %90, yedisinde en az %99 idi. Dolayısıyla
“confidence yüksekse yanılmıyor” savunması doğru değildir.



### 17. Grad-CAM amacı neydi, amaç gerçekleşti mi?

Sınıf skorunun son konvolüsyon özelliklerine duyarlılığından kaba bir etki haritası üretir.
37 görüntü ısı haritalarını görmeden seçildi: 26 sınıftan birer doğru, 11 hata örneği.
37/37 tahmin yeniden üretildi. Amaç modelin hangi bölgelerden etkilenebildiğini incelemekti;
bu görselleştirme amacı gerçekleşti. Tümör lokalizasyonunu doğrulamadık, çünkü bunun için
uzman bölge etiketleri yoktu. Yanlış sınıfın haritası da üretilebilir.

Kırmızı, harita içinde yüksek göreli etkidir. Haritalar tek tek normalize edildiğinden iki
görüntünün kırmızısını mutlak güç gibi karşılaştıramazsın. Kenar/arka plan etkisi gördüğümüzde
shortcut olasılığını not ettik; bunun tek başına nedensel kanıt olduğunu söylemedik.



### 18. Kopya denetimini ve split'i nasıl savunurum?

SHA-256 dosyanın byte içeriğini karşılaştırır; 1.318 exact grup, 2.673 dosya bulundu.
pHash görsel aday üretir: griye dönüştürme ve 32×32 küçültmeyle ayrıntı yükü azaltılır;
DCT yavaş değişen genel aydınlık/şekil örüntülerini frekans katsayılarıyla temsil eder;
düşük frekansların medyan karşılaştırmaları bit dizisi oluşturur. Hamming, farklı bit
sayısıdır. Düşük değer aday benzerliğidir, aynı hasta/kaynak kanıtı değildir.

ORB belirgin yerel özellikleri eşler; RANSAC bunların tek geometrik dönüşümle açıklanan
inlier'larını arar. ECC ve phase correlation hizalama/kaymayı araştırır. Hizalamadan sonra
SSIM yapısal benzerliğe, korelasyon piksel değişimlerinin beraberliğine, NMI yoğunluklar
arasındaki bilgi ilişkisine bakar. Bunlar kaynak akrabalığını araştıran kanıtlardır;
tanı koyan ağın sınıflandırma skoru değildir. Modaliteler farklı davrandığı için tek global
pHash eşiğine güvenmedik.

İlk doğal referans örneklemindeki %95,65 yakalama, yalnız o örnekleme aittir; bütün
130.000 görüntüdeki bilinmeyen kopyaların %95,65'ini bulduğumuzu söylemeyiz.
Bilinen güvenilir ilişkiler graph kenarı oldu; transitif bağlı component'lerin üyeleri aynı
split'e atandı. 128.560 component, bunların 1.402'sinde birden fazla görüntü, bu gruplarda
2.842 görüntü ve en büyük grup boyutu dört. Tek başına olanların sayısı 127.158'dir;
127.158 + 2.842 = 130.000 kontrolü yapılabilir.



## Bozulma deneyini sıfırdan anlatma

Temiz görüntüyü önce 224×224'e getiriyoruz. Sonra tek seferde bir işlem uyguluyoruz:
Gaussian blur sigma 0,5/1/2; çözünürlük 160/112/64'e düşürülüp geri büyütme;
JPEG quality 70/40/15; parlaklık çarpanı 0,85/0,65/0,45; doygunluk 0,7/0,4/0.
Geri büyütmek silinen ayrıntıyı geri getirmez. Doygunluk 0 gri görüntüdür.
Her koşulun etiketi ve split üyeliği aynı kalır. Koşullar birbiriyle birleştirilmez.

Robust eğitim yalnız 91.000 train görüntüsünde, görüntülerin %50'sine rastgele tek bozulma
uygular. Eğitim aralıkları: blur 0,3–1,2; çözünürlük 96–192; JPEG 35–90; brightness
0,6–1,2; saturation 0,35–1. Testteki 64 piksel/sigma 2/grayscale gibi koşullar eğitimden
daha ağır olabilir. Kontrol kolunda sadece ortak flip/rotation vardır. İkisi aynı
başlangıç, AdamW, LR 1e-4, weight decay 1e-4, dropout 0,30, 12 epoch ve seçim kuralına sahiptir.

Seçim puanı = (tam temiz validation macro-F1 + beş sabit stress koşulunun proxy F1 ortalaması)/2.
Temiz validation F1 en az %98,5 olmalıdır. Bu taban test accuracy'si veya her stress
koşulunda asgari başarı garantisi değildir. Kontrolde epoch 7, robustta epoch 12 seçildi.

Neden düşüyor? Düşük çözünürlük ince yapıları, blur yüksek frekanslı sınırları, JPEG
kuantizasyonu ayrıntıları, karartma kontrastı, griye dönüşüm renk ipuçlarını değiştirebilir.
Bunlar işlemin mekanizmasına uygun açıklamalardır; hangi hücre özelliğinin hangi hatayı
oluşturduğu uzman maskeleriyle kanıtlanmadı. Augmentasyon bu değişimlere daha az duyarlı
özellikler öğrenmeye yardımcı olabilir; deneyin doğrudan kanıtı control/robust ölçüm farkıdır.

## Yerel demo: hangi sayıyı nasıl söyleyeceğim?

`NNGA_Demo/demo.py` orijinal checkpoint ile 12 görüntüyü yeniden işler. 10 doğru–2 yanlış
özellikle seçildiği için demo accuracy %83,33'tür; genel başarı değildir. Demoda sınıf
desteği olan sınıflarda macro-F1 %83,33, balanced accuracy %85 olabilir: bunların eşit
çıkması zorunlu değildir. Tam test accuracy %99,6462 ve loss 0,010893 ayrı kayıt panelidir.
Görüntü loss'u yalnız ekrandaki etiketin olasılığından hesaplanır; F1 tek görüntünün skoru değildir.
Sol/sağ oklar, önceki/sonraki örnek; Esc kapatır. Bütün tahmin ve haritalar açılışta hesaplanır.
Grad-CAM kırmızısı göreli etkidir; tıbbi doğruluk veya tümör sınırı değildir.

## Görüşmeden önce kendini sınama

1. 91.000 / 19.500 / 19.500 neyi ayırıyor?
2. 26 leaf ile 8 parent accuracy neden farklı?
3. Orijinal model ile matched control neden aynı şey değil?
4. Blur/çözünürlük/renk bozulması arasındaki fark ne?
5. 64 pikselde %67,5538 / %74,7949 / %94,6974 hangi modellere ait?
6. Gri görüntüde neden hâlâ hata var?
7. Validation neden train'den iyi görünebilir, neden zorunlu zikzak yok?
8. GA neden bütün ağ ağırlıklarını doğrudan evrimleştirmedi?
9. 12/12 replay neden %100 test accuracy demek değil?
10. Bilinmeyen hasta ilişkileri ve seçilmiş örnekler hangi iddiaları sınırlar?

Hoca ayrı dış kaynak sorarsa `External_Test_Evidence/OPEN_FIRST_TR.md` klasörünü aç.
Ana raporun kapsamı kaynak verisi ve kontrollü bozulmadır; başka bir deneyin sonucu
bu kapsamdaki bir grafik yerine kullanılmaz.
