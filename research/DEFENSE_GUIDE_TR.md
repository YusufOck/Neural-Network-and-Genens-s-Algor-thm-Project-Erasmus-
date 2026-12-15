# NNGA savunma çalışma rehberi

16 Aralık 2026. Bu dosya Mehmet'in öğrenme notudur; hocaya verilecek ayrı bir ek rapor değildir.
Teslim belgesi, güncellenmiş tek İngilizce ana rapordur. Teknik çalışmanın tamamlanması,
bu kavramların öğrenildiği anlamına gelmez. Aşağıdaki cevapları kendi sözlerinle açıklayabilmelisin.

## 1. Projeyi bir dakikada nasıl anlatırım?

“Hocam, verdiğiniz Multi Cancer koleksiyonundaki 130.000 görüntü üzerinde çalıştım.
Sekiz ana klasörün altında 26 farklı etiket var. Model doğrudan bu 26 etiketten birini
tahmin ediyor; sekiz ana grup sonucunu bu tahminden türetiyorum. Önce kopya ve veri
sızıntısı riskini araştırıp bilinen ilişkili görüntüleri aynı bölmede tuttum. Aynı sabit
veri ayrımında üç model yaklaşımını karşılaştırdım. Genetik algoritmayı da eşit bütçeli
random search ile test ettim. Daha sonra görüntü bozulmasına dayanıklılığı ve iki farklı
kaynaktaki aktarımı ölçtüm. Kontrollü bozulmalara dayanıklılığı artırdım; bağımsız kaynaklara
aktarımın ise sınırlı kaldığını gördüm.”

Üç ayrı değerlendirme vardır: **aynı kaynakta sınıflandırma**, **aynı görüntülerin bozulmuş
sürümlerine dayanıklılık**, **başka kaynağa aktarım**. Birindeki başarı diğerinin yerine geçmez.

## 2. Neden 130.000 yerine 19.500 görüntüde test yaptık?

130.000 görüntünün tamamı kullanıldı; görevleri farklı:

| Bölme | Sayı | Her alt sınıfta | Görevi |
|---|---:|---:|---|
| Train | 91.000 | 3.500 | Ağırlıkların gradyanla öğrenilmesi |
| Validation | 19.500 | 750 | Epoch/checkpoint, scheduler ve önceden tanımlanan seçim kuralı |
| Test | 19.500 | 750 | Seçilmiş ağırlıkların raporlanacak değerlendirmesi |

Test, eğitim verisi değildir. “Modeli 19.500 görüntüyle eğittik” deme. “91.000 görüntüyle
eğittik, 19.500 validation ile seçim yaptık, ayrı 19.500 görüntüde test ettik” de.
Testi de ağırlık güncellemesine katsaydık aynı test artık ayrılmış bir değerlendirme olmazdı.

Sabit split dosyası: [manifest](splits/practical_leakage_reduced_split_v1.csv).
Yöntem ve sınırları: [split protokolünü](PRACTICAL_LEAKAGE_REDUCED_SPLIT_V1_TR.md) ve
[proje durumunu](PROJECT_STATUS_TR.md) incele. Hash, dosyanın aynı kaldığını gösterir;
biyolojik bağımsızlık belgesi değildir. Hasta/slide kimlikleri eksik olduğu için tüm hasta
ilişkilerini bildiğimizi söyleyemeyiz.

## 3. Hoca: “Validation neden train'den daha iyi? Eğriler ters mi?”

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

Kanıt: [history.csv](model_results/resnet18_lastblock_finetune_v1/history.csv),
[train.py](../src/train.py) içindeki `build_transforms` ve `run_epoch`,
[training_support.py](../src/training_support.py) içindeki `set_training_mode` ve
`save_learning_curves`. Son fonksiyon `train_*` ve `val_*` sütunlarını doğru etiketlerle çiziyor.
Dropout/eval tanımı için [PyTorch belgesi](https://docs.pytorch.org/docs/2.14/generated/torch.nn.Dropout.html).

## 4. Loss azalırken accuracy neden aynı kalabilir?

Accuracy sadece en yüksek skorlu sınıfa bakar. Doğru sınıfın olasılığı %55'ten %90'a
çıkarsa ikisi de “doğru” sayılır; accuracy değişmez. Cross-entropy, doğru sınıfa verilen
olasılığın negatif logaritmasıdır: `loss = -ln(p_doğru)`. %90 için yaklaşık 0,105,
%10 için yaklaşık 2,303 olur. Yanlış tahminde aşırı güven loss'u büyütür. Loss sınırsızdır;
accuracy ve F1 ise 0–1 aralığındadır. Eksenlerin farklı ölçeğini gözden kaçırma.

Epoch, eğitim bölmesinin bir geçişidir; batch, o geçişte birlikte işlenen küçük gruptur.
Optimizer her train batch'inde ağırlık günceller. Validation ve test sırasında gradyanla
öğrenme yoktur. Normalizasyon ise kanal değerlerini belirli ortalama/standart sapmaya
göre dönüştürür; yeni örnek üretmez ve hastalık teşhisi yapmaz.

## 5. Neden epoch 11'i seçtik, son epoch'u değil?

Orijinal last-block modelde seçim ölçütü **validation macro-F1** idi. En iyi değer
epoch 11'de %99,5948 oldu; epoch 12'de yaklaşık %99,5183'e düştü. Bu yüzden test için
epoch 11 checkpoint'i yüklendi. “Testte en iyi epoch'u aradık” deme. Train loss'un daha
düşük olması tek başına seçim ölçütü değildi. Checkpoint modelin o andaki ağırlık dosyasıdır.

Diğer deneylerin seçimi farklıdır: genel dayanıklılıkta temiz/stress validation F1 ortalaması,
boya deneyinde temiz/stain-proxy ortalaması ve %98,5 temiz F1 tabanı kullanıldı. Bunları
orijinal modelin seçim kuralıyla karıştırma.

## 6. Hoca: “Kendi verinde %99,65; dışarıda neden %20?”

**Kısa cevap:** “İlk sayı, aynı kaynak koleksiyonundan ayrılan testin sonucudur. Dış test,
farklı hazırlama ve görüntüleme koşullarındaki aktarımı ölçüyor. Etiketleri eşleştirdik,
fakat aynı etiket aynı piksel dağılımını garanti etmiyor. Modelin kaynak koleksiyonuna
uyumunun, kaynak değişimine dayanıklılığından daha güçlü olduğunu ölçtük.”

Train/validation/test rastgele birer dosya listesi olsa bile aynı koleksiyonun renk,
arka plan, kadraj ve üretim izlerini paylaşabilir. Koleksiyon zaten artırılmış örnekler
içeriyor. Ayrıca MRI, CT ve farklı mikroskopi kaynakları bazı grupları görsel olarak kolayca
ayırabiliyor. Son katmanları veri setine uyarlamak bu koleksiyonda çok etkili oldu.

Kopya denetimi bilinen ilişkileri aynı bölmede tuttu; bulunamamış aynı hasta/slide ya da
augmentation ilişkilerinin hiç kalmadığını kanıtlamadı. Bu belirsizlik iç skorun yorumunu
daraltır. “Kesin sızıntı var, bütün sonuçlar yanlış” da demiyoruz; bunu gösterecek kimlik
kanıtı yok. “Kesin hiç sızıntı yok” da demiyoruz.

Renk/boya, büyütme, doku görüş alanı ve çekim koşulları olası etkenler. İki somut gözlemimiz
var: farklı kadrajlarla akciğer skoru değişti; boya eğitimi akciğer aktarımını kısmen artırdı.
Ancak bunlar her nedenin payını belirleyen nedensel deneyler değildir. “Dış görüntülerin
kalitesi kötü, o yüzden yanlış” şeklinde kesin bir açıklama yapma.

## 7. Dış görüntüler modelin bilmediği sınıflar mıydı?

Değerlendirilenlerin gerçek etiketleri bilinen sınıflarla eşleştirildi:

| Dış kaynak | Kullanılan gerçek etiketler | Kapsam |
|---|---|---|
| LungHist700 | ACA→lung_aca, normal→lung_bnt, SCC→lung_scc | 691 görüntü, 45 hasta |
| CRC-VAL-HE-7K | TUM→colon_aca, NORM→colon_bnt | 1.974 görüntü |

CRC'nin yağ, mukus, stroma gibi diğer yedi doku kategorisindeki 5.206 görüntü, etiket
uyumsuzluğu nedeniyle **tahminlere bakılmadan** dışlandı. Kalan 1.974 görüntünün tamamı
hesaplandı. Model yine 26 sınıf arasında serbest seçim yaptı. Dolayısıyla başarısızlığı
“bilmediği etiket gösterildi” diye açıklayamıyoruz. Normal mukozanın daha dar bir doku
etiketi olması gibi semantik sınırlar raporda ayrıca var.

## 8. %81,91 veya %87,34 kolon sonucu neydi?

Koşullu tanılayıcı hesap yalnız iki kolon sınıfının skorunu karşılaştırır; diğer 24 sınıfı
karar yarışından çıkarır. Bu, sisteme önceden “bu kolon görüntüsüdür” bilgisi ekler.
Orijinal modelde bu ikili hesap %81,9149 olurken serbest 26-sınıf accuracy %20,5674'tür.
Bunlar farklı görevlerdir. Ana sonuç %20,5674'tür. Koşullu sonucu onun yerine kullanmadık.

Orijinal modelde 406 doğru, 1.568 yanlış vardır. 1.566 tahmin kolon dışına gitmiştir;
kalan iki yanlış, kolon içindeki iki sınıf arasında karışmıştır. Bu sayılar toplam 1.974'ü
tamamlar. Düşüşün önemli kısmı dış kaynakta organ/sınıf yönlendirmesindedir.

## 9. Tam olarak neyi iyileştirdik?

**Genel bozulma eğitimi:** İki model aynı head-only başlangıcından ve aynı bütçeyle
eğitildi. Robust kol, training girdilerinin %50'sinde bir rastgele bozulma gördü. Seçim
validation ile yapıldı. Sonra bütün 19.500 test görüntüsü 16 koşulda değerlendirildi.

| Koşul | Eşit bütçeli kontrol | Robust kol |
|---|---:|---:|
| Resolution 64 | %74,7949 | %94,6974 |
| Blur 2 | %77,8821 | %95,2974 |
| JPEG 15 | %82,2462 | %93,3692 |
| Grayscale | %65,5282 | %84,5487 |
| Temiz | %99,2615 | %99,5282 |

Accuracy ve macro-F1'de 16/16 koşulda kontrolü geçti. Fakat orijinal temiz model
%99,6462 ile robust kolun temiz sonucundan daha iyiydi. Akciğer dış aktarımında robust
kol kendi kontrolünden dört protokolde de kötüydü. Kontrollü bozulma dayanıklılığını
iyileştirdik; bunu bağımsız laboratuvar genellemesi çözülmüş gibi anlatmıyoruz.

**Boya eğitimi:** Ayrı iki kol bu kez orijinal last-block modelden başladı; altışar epoch
eğitildi. Yeni veri eklenmedi. Histoloji train görüntülerinde H/E görünümü çeşitlendirildi.

| Dış test protokolü | Orijinal | Boya deneyinin kontrolü | Boya kolu |
|---|---:|---:|---:|
| CRC | %20,5674 | %10,1317 | %16,8693 |
| Akciğer: tam küçültme | %10,2750 | %6,6570 | %13,0246 |
| Akciğer: merkez kare | %16,0637 | %15,0507 | %23,0101 |
| Akciğer: 5 kadraj | %27,7858 | %24,4573 | %37,6266 |
| Akciğer: tam + 5 kadraj | %25,6151 | %21,5630 | %34,5876 |

Akciğerde dört protokolde de iki karşılaştırmayı geçti; mutlak başarı hâlâ düşüktü.
CRC'de kontrolünü geçti ama orijinali geçemedi. İç temiz testte kontrol/boya %99,8000/
%99,8051 (39/38 hata) oldu. 16 iç koşulun yedisinde ilerledi, dokuzunda geriledi.
“Bütün sorunları boya eğitimiyle çözdük” diyemeyiz.

Model isimleri önemlidir. Genel bozulma kontrolü ile boya kontrolü aynı checkpoint değildir.
Birinin iyi stres sonucu ile diğerinin iyi temiz sonucunu tek bir modelin skoru gibi birleştirme.

## 10. Görüntüyü bozduk; bu yeni dataset sayılır mı?

Yeni bir **test koşulu** ürettik. Aynı 19.500 görüntünün etiketini koruyarak piksel
görünümünü değiştirdik. Aynı görüntünün 16 sürümü 16 bağımsız hasta değildir. Sonuç,
belirlediğimiz değişikliklere duyarlılığı ölçer. Sınırsız gerçek hayat bozulmasını kapsamaz.
Etiketi koruma varsayımı çok ağır bozulmalarda ayrıca dikkat ister.

Train'deki rastgele bozulmalar ağırlık öğrenimi içindi. Testteki sabit bozulmalar yalnız
ölçüm içindi. Test görüntüsü eğitimde kullanılmadı. Sonraki tasarımlar önceki testleri
gördükten sonra geliştirildiği için takip çalışmalarını keşifsel olarak nitelendiriyoruz.

## 11. Accuracy, precision, recall, F1 ve balanced accuracy

**Accuracy:** Bütün görüntülerde doğru sayısı / toplam. Orijinal modelde
`19.431 / 19.500 = %99,6462`. Yalnız bu oran hangi sınıfın karıştığını anlatmaz.

**Recall:** Gerçekte X olanların ne kadarını X bulduk? `TP/(TP+FN)`. Örneğin 750 gerçek
MCL görüntüsünün 600'ü MCL bulunursa recall %80'dir.

**Precision:** X dediğimiz görüntülerin ne kadarı gerçekten X? `TP/(TP+FP)`. Çok az X
diyen bir model yüksek precision ama çok düşük recall verebilir. Dış kolon normal
sınıfında yüksek precision görmek, bütün normal görüntüleri yakaladığımız anlamına gelmez.

**F1:** Precision ve recall'un harmonik ortalaması, `2PR/(P+R)`. **Macro-F1** her sınıfın
F1'ini eşit ağırlıkla ortalar. **Balanced accuracy** sınıf recall'larının ortalamasıdır.
İç testte her sınıfta 750 görüntü olduğu için accuracy ve balanced accuracy eşittir;
bu, hesaplama hatası değildir. Macro-F1'in çok yakın olması dengeli, çok az hata içeren
bu sonuçla uyumludur; her zaman accuracy'ye eşit olmaz.

Dış CRC dengesizdir: 1.233 TUM ve 741 NORM. Orijinal sonuçta accuracy %20,5674 iken
balanced accuracy %18,0794'tür. Dış macro-F1 yalnız gerçek desteği olan iki kolon sınıfını,
akciğerde üç akciğer sınıfını ortalar. Yine de başka sınıfa yapılan tahminler yanlıştır.
Bu makro ortalamalar “26 sınıfın hepsini dışarıda sınadık” anlamına gelmez.

## 12. Parent accuracy neden daha yüksek?

Model 26 skor üretir. Örneğin `oral_normal` yerine `oral_scc` derse leaf yanlıştır.
İkisi de Oral Cancer ana klasörüne bağlı olduğu için türetilen parent doğru sayılır.
69 leaf hatasının 67'si doğru parent'ın içinde kaldı; yalnız iki hata başka parent'a geçti.
Bu nedenle parent accuracy %99,9897'dir. Asıl alt sınıf başarısı ayrıca ölçülür.
“Sekiz parent doğruysa hastalığı doğru teşhis etti” deme: ana klasörlerin etiket anlamları
ve görüntü türleri birbirinden farklıdır.

## 13. Üç ilk modeli nasıl eğittik?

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

## 14. GA ne yaptı, random search neden vardı?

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

## 15. Bütün grafikler için okuma haritası

Raporun şekil numarası ile dosya adındaki sayı bazı eski figürlerde farklıdır.
Sunarken aşağıdaki **rapor şekil numarasını** kullan.

| Şekil | Ne gösterir, nasıl okunur? | Ana sonuç / sınır |
|---|---|---|
| 1 | Veriden denetime, split'e, modellere, GA'ya akış | Yöntem sırası; performans grafiği değil |
| 2 | Sekiz ana kaynaktan örnek görüntüler | Modalite çeşitliliği/source cues; kanser evresi tablosu değil |
| 3 | Parent görüntü sayıları | Parent'lar eşit değil; her leaf 5.000 |
| 4 | Gri görüntü → küçültme → DCT → bit özeti → Hamming | pHash aday benzerliği; tek başına kaynak kanıtı değil |
| 5 | Exact ve aynı-kaynak adayı görüntü çiftleri | Dosya özdeşliği ile görsel akrabalık ayrımı |
| 6 | Candidate yükünün eski/yeni yöntemle karşılaştırması | Hesap yükü; model accuracy'si veya tüm kopyaları bulma oranı değil |
| 7 | 70/15/15 ve component sınırları | Bilinen aile bölünmez; hasta kimlikleri eksik |
| 8 | SmallCNN katmanları ve boyutlar | Mimari; eğitilmiş başarı değeri değil |
| 9 | Aynı testte üç baseline accuracy/macro-F1 | Last-block en yüksek; y ekseni kırpılmış, tablodaki değerleri de oku |
| 10 | X epoch; Y loss, accuracy, macro-F1; train/val çizgileri | Online eğitim koşulları farklı; açıklama Bölüm 3–5 |
| 11 | 26×26 confusion matrix; satır gerçek, sütun tahmin | Köşegen doğru; her satır 750; hata hücreleri küçük ama var |
| 12 | Türetilmiş sekiz parent confusion matrix | Parent satır toplamları eşit değil; leaf hatasını gizlememeli |
| 13 | Yönlü yanlış sınıf çiftlerinin sayıları | Oral normal/SCC baskın; ters yön ayrı sayılır |
| 14 | Önceden seçilmiş altı hata örneği | Güvenli yanlışlar da var; tüm testin yerine geçmez |
| 15 | Doğru ve yanlış tahmin örnekleri | Gerçek label, tahmin, confidence birlikte okunur |
| 16 | Confidence bin ortalaması ve o binin doğruluğu; balon destek | İdeal doğru çizgiye yakınlık; küçük binler kararsız olabilir |
| 17 | Girdi, Grad-CAM ve üst üste bindirme | Göreli etkilenme; tümör sınırı veya uzman doğrulaması değil |
| 18 | GA döngüsü ve eşit bütçeli random kontrol | Arama mantığı; genler üç hiperparametre |
| 19 | 12+12 adayın proxy validation F1'i | Test değil; GA kazananı ilk nesilde |
| 20 | Ortak test ve eşleştirilmiş doğru/yanlış sayıları | Bir görüntülük net fark; p=1,0 |
| 21 | Genel robust/kontrol train, temiz/stress validation, seçim eğrileri | İki eğitim kolu ve daha zor eğitim; seçim yalnız validation |
| 22 | Genel robust deneyinde 16 koşulun tamamı | Robust kontrolü 16/16 geçti; orijinal temiz skoru yine daha yüksek |
| 23 | Altı epoch boya/kontrol validation ve seçim skorları | Seçilen epoch son epoch olmak zorunda değil |
| 24 | İki ayrı deneyin dört akciğer protokolündeki serbest 26-sınıf başarısı | İki paneldeki kontroller farklı; protokoller sıralı şiddet ölçeği değil |
| 25 | Boya deneyinde 16 iç koşulun tamamı | Accuracy'de 7 ilerleme, 9 gerileme; temiz skora bakıp genelleme yapma |

Şekil 21 ve 23'te dört eğriden “selection score”, clean/stress validation F1 ortalamasıdır.
Train score bunun bir bileşeni değildir. Temiz F1 %98,5 tabanını geçmeyen epoch seçilemez.
Başlıkta iki kontrol bulunması yanlışlık değil; farklı başlangıç ve ayrı deneylerdir.

## 16. Confidence ve kalibrasyon ölçülerini nasıl açıklarım?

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

## 17. Grad-CAM amacı neydi, amaç gerçekleşti mi?

Sınıf skorunun son konvolüsyon özelliklerine duyarlılığından kaba bir etki haritası üretir.
37 görüntü ısı haritalarını görmeden seçildi: 26 sınıftan birer doğru, 11 hata örneği.
37/37 tahmin yeniden üretildi. Amaç modelin hangi bölgelerden etkilenebildiğini incelemekti;
bu görselleştirme amacı gerçekleşti. Tümör lokalizasyonunu doğrulamadık, çünkü bunun için
uzman bölge etiketleri yoktu. Yanlış sınıfın haritası da üretilebilir.

Kırmızı, harita içinde yüksek göreli etkidir. Haritalar tek tek normalize edildiğinden iki
görüntünün kırmızısını mutlak güç gibi karşılaştıramazsın. Kenar/arka plan etkisi gördüğümüzde
shortcut olasılığını not ettik; bunun tek başına nedensel kanıt olduğunu söylemedik.

## 18. Kopya denetimini ve split'i nasıl savunurum?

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

## 19. Canlı demoda neyi ispatlarım?

Önce checkpoint ve preprocessing kimliğini göster. Aynı kayıtlı modelin görüntüyü RGB224
ve aynı normalizasyonla işlediğini, 26 skor ürettiğini, tahmini ve türetilen parent'ı
gösterdiğini anlat. Bilinen klasör etiketi yalnız tahmin sonrası karşılaştırma içindir;
modele organ/gerçek sınıf girdiği anlamına gelmez. Checkpoint'te eğitim yapılmaz.

Doğru bulunan tek beyin görüntüsü programın bu örnekte çalıştığını gösterir. Bütün kaynak
ve dış doğruluğun kanıtı CSV'ler ve tam test hesaplarıdır. Dış örnekte yanlış tahmin de
aynı programın gerçek sonucu olabilir. Demoyu seçilmiş bir doğru görüntüye indirgemek
performans kanıtının yerini tutmaz.

## 20. Kanıtı hangi dosyada açarım?

| Soru | Açılacak yer |
|---|---|
| Tek güncel rapor | [Ana Word raporu](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx), [sabit PDF](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf) |
| Train/val sayıları | [Orijinal history](model_results/resnet18_lastblock_finetune_v1/history.csv) |
| Modellerin eğitimi | [src/train.py](../src/train.py), [training_support.py](../src/training_support.py) |
| Sınıf eşlemesi | [label_taxonomy.json](../config/label_taxonomy.json) |
| Baseline test | [test_metrics.json](model_results/resnet18_lastblock_finetune_v1/test_metrics.json) |
| Grad-CAM | [Grad-CAM kayıtları](model_results/resnet18_lastblock_finetune_v1/gradcam_v1/) |
| İlk modellerin bütün figürleri | [final_report/figures](final_report/figures/) |
| Genel robust 16 koşul | [summary](model_results/resnet18_controlled_robustness_internal_v1/summary.json) |
| Genel robust dış sonuçları | [summary](model_results/resnet18_controlled_robustness_external_v1/summary.json) |
| Boya eğitim seçimi | [training_summary](model_results/resnet18_source_only_stain_training_v1/training_summary.json) |
| Boya dış kolon | [CRC README](model_results/resnet18_source_only_stain_crc_v1/README.md) |
| Boya dış akciğer | [Lung README](model_results/resnet18_source_only_stain_lunghist_v1/README.md) |
| Boya iç koşullar | [Internal README](model_results/resnet18_source_only_stain_internal_v1/README.md) |
| GA/test karşılaştırması | [shared_test_summary](model_results/ga_random_shared_test_v1/shared_test_summary.json) |

## 21. Görüşmeden önce kendini kontrol et

Şu soruları ezberlemeden cevaplayabilirsen temel akışa hâkimsin:

1. 91.000/19.500/19.500'ün üç farklı görevi ne?
2. Train skoru neden epoch sonundaki modelin temiz train skoru değil?
3. Dropout %30 tam olarak neye uygulanıyor?
4. Validation'ın train'den iyi görünmesi neden hem mümkün hem de sızıntı denetiminden ayrı?
5. Accuracy ile macro-F1, loss ile confidence arasındaki fark ne?
6. Parent doğruyken leaf nasıl yanlış olabilir?
7. 26 sınıflı dış test ile koşullu iki sınıflı hesap neden farklı?
8. Genel robust model hangi testte ilerledi, hangi dış testte ilerlemedi?
9. Boya eğitimi akciğer ve kolonda ne yaptı?
10. GA 82, random 83 hata yapınca neden genel üstünlük iddia etmiyoruz?

Eksik hissettiğin yerde “bunu ayrı deneyle ölçmedim” diyebilmek, kanıtı olmayan neden
uydurmaktan daha doğru bir teknik cevaptır. Burada olası açıklamalar ölçülmüş etkilerden
ayrı yazıldı; ek eğitim veya yeni başarı sonucu üretilmedi.

## 22. Her şekil için hocanın sorabileceği soru ve cevap

### Şekil 1 — İş akışı

**Soru:** Neden doğrudan ağı eğitmek yerine kopya denetimiyle başladın?
**Cevap:** Aynı görüntünün türevleri iki bölmeye dağılırsa model yeni örneği tanımaktan
çok gördüğü kaynağı hatırlayabilir. Bu yüzden bilinen aile ilişkileri split'ten önce
oluşturuldu. Akış şeması işlemlerin sırasını gösterir; sızıntının tümüyle bittiğinin ölçümü değildir.

### Şekil 2 — Modalite örnekleri

**Soru:** Bunların hepsi aynı tür kanser görüntüsü mü; sekiz sınıfı ayırmak kolay değil mi?
**Cevap:** Hayır; MRI, CT ve farklı mikroskopi kaynakları var. Bu görsel farklar parent
sınıflamayı kolaylaştırabilir. Bu nedenle 26 leaf'i doğrudan tahmin ediyor ve leaf başarısını
ayrıca raporluyoruz. Görsel çeşitlilik tek başına hastalık biyolojisinin öğrenildiğini kanıtlamaz.

### Şekil 3 — Sınıf sayıları

**Soru:** Veri dengeli mi, dengesiz mi?
**Cevap:** Her leaf 5.000 olduğu için leaf düzeyinde dengeli. Parent'lar farklı sayıda
leaf içerdiğinden parent sayıları farklı. Kolon grafiği bu hiyerarşiyi gösteriyor. Bu yüzden
“her düzeyde tamamen dengeli” demiyoruz.

### Şekil 4 — pHash

**Soru:** Yakın pHash iki dosyanın kesin aynı olduğunu gösterir mi?
**Cevap:** Hayır; genel düşük frekanslı görünümün benzerliğidir. Özellikle anatomik şekilleri
benzeyen MRI'larda yanlış aday verebilir. Dosya özdeşliği için SHA-256, görsel akrabalığı
araştırmak için geometrik/hizalama kanıtları kullanıldı. pHash bir tanı modeli değildir.

### Şekil 5 — Kopya örnekleri

**Soru:** İki farklı hasta benzer görünebilir; neden aynı aileye koydun?
**Cevap:** Yalnız genel görünüm yetmez. Byte özdeşliği veya ortak nadir yerel yapıların tutarlı
geometrik eşleşmesi gibi kanıtları aradık. Doğal çiftlerdeki AI destekli inceleme uzman hasta
kimliği doğrulaması değildir. Görüntü ailesi ile hasta ailesi aynı kavram değildir.

### Şekil 6 — Candidate yükü

**Soru:** Aday sayısı düşünce yöntem daha doğru mu oldu?
**Cevap:** Bu grafik öncelikle hesap yükünü gösteriyor. Adayları azaltmak gereken çifti
kaçırabilir. Referans recall ve kapasite ayrı denetlendi. Daha az aday, daha yüksek accuracy
anlamına gelmez; bu grafikte ağın sınıflandırma accuracy'si hiç ölçülmüyor.

### Şekil 7 — Split

**Soru:** Her modelde aynı ayrımı kullandığını nasıl gösterirsin?
**Cevap:** Aynı sabit CSV manifest ve SHA-256 kimliği kullanıldı. Bilinen component üyeleri
tek bölmede kaldı; her leaf'te 3.500/750/750 sayıldı. Bu kontrol eksik hasta kimliklerini
tamamlamaz; bilinen görüntü ilişkilerinin bölünmediğini gösterir.

### Şekil 8 — SmallCNN

**Soru:** Küçük ağ neden gerekliydi?
**Cevap:** Önceden öğrenilmiş modelle karşılaştırılacak sıfırdan öğrenen bir baseline verdi.
Yaklaşık 97 bin parametreyle kaynakta %95,58'e ulaştı. Bu, bu koleksiyonun örüntülerinin
küçük modelle de öğrenilebildiğini gösterir; daha az parametre her zaman daha iyi değildir.

### Şekil 9 — Baseline karşılaştırması

**Soru:** Grafikteki fark büyük görünüyor; eksen sıfırdan mı başlıyor?
**Cevap:** Ekseni farkları görünür yapmak için kırpılmış grafiktir; mutlak değerler tabloda
var. Frozen head %91,30, SmallCNN %95,58, last-block %99,65. Bütün modeller aynı testi
kullandı; eğitim stratejileri ve bütçeleri farklı olduğundan her farkı tek faktöre bağlamıyoruz.

### Şekil 10 — Öğrenme eğrileri

**Soru:** Neden validation aşağıda ve neden fazla zikzak yok?
**Cevap:** Bölüm 3'teki dört uygulama farkı ve gerçek değerleri anlat. Loss'ta 6/10/12'de
artış var; 12 epoch ve 250 epoch grafikleri aynı görsel dalgalanmayı göstermez. Öğrenme
hızı, regularization ve kaynak özellikleri olası etkenlerdir; eğri şekli tek başına sızıntı testi değildir.

### Şekil 11 — Leaf confusion matrix

**Soru:** Matris neredeyse kusursuz; yanlışlar nereye gitti?
**Cevap:** 19.431 doğru, 69 yanlış var. Her satır 750; büyük köşegen değerleri renk ölçeğini
baskılıyor, küçük hata hücreleri soluk kalıyor. Oral normal→SCC 18, ters yön 16 hata.
Hata yönleri Şekil 13'te büyütülüyor. Koyu köşegen, sıfır hata demek değildir.

### Şekil 12 — Parent confusion matrix

**Soru:** Sekiz grupta neden daha da iyi?
**Cevap:** 69 leaf hatasının 67'si doğru parent'ın içinde. Parent'a dönüştürme bu alt sınıf
hatalarını birleştiriyor. Ana metrik leaf olarak kalıyor. Büyük parent gruplarının matris
ham sayıları daha yüksek; satır desteğini de okumak gerekir.

### Şekil 13 — Hata yönleri

**Soru:** Neden oral sınıflar baskın; diğer kanserler çözülmüş mü?
**Cevap:** Bu kaynak testinde oral çiftinde 34 hata var ve gözlenen hataların büyük kısmını
oluşturuyor. Morfolojik benzerlik olası açıklamadır; uzman incelemesiyle nedenini doğrulamadık.
Diğer sınıfta az hata, dış kaynaklarda o sınıfın çözüldüğünü göstermiyor.

### Şekil 14 — Seçilmiş hata örnekleri

**Soru:** Model yanlışken neden %99 güven verebiliyor?
**Cevap:** Softmax, öğrenilmiş 26 çıktı içindeki göreli skordur; doğruluk garantisi değildir.
Bu örnekler hata davranışını göstermek için önceden seçildi. Altı resimden genel hata
oranı çıkarılmaz; o oran bütün testten hesaplanır.

### Şekil 15 — Doğru ve yanlış görüntüler

**Soru:** Bunları sonuç iyi görünsün diye mi seçtin?
**Cevap:** Bunlar açıklama örnekleridir; performans kanıtı tam test CSV'sidir. Gerçek
etiket, tahmin ve güven birlikte gösterilir. Kaynak örneğin path'iyle kayıtlı tahmini
eşleştirebiliriz; tek bir doğru resim 26 sınıfta genelleme kanıtı değildir.

### Şekil 16 — Reliability

**Soru:** ECE çok düşükse dışarıda neden güvenilir değil?
**Cevap:** Kalibrasyon, ölçüldüğü dağılıma aittir. Aynı kaynak testte confidence-doğruluk
ilişkisi iyi olabilir; başka kaynaktaki ilişki farklıdır. Ortalama ECE, küçük alt grupları
gizleyebilir. Balon büyüklüğü o confidence binindeki örnek sayısını gösterir.

### Şekil 17 — Grad-CAM

**Soru:** Ağ kenara bakmış; bu tanı doğru mu?
**Cevap:** Bu görsel etki denetimidir. Kenar etkisi shortcut ihtimalini araştırma gerekçesidir;
tek haritadan tıbbi doğruluk veya nedensellik çıkaramayız. 37 örnek bütün veri setinin
heatmap incelemesi değildir. Skor doğruluğunu etiket, tıbbi bölgeyi ise uzman maske doğrulayabilir.

### Şekil 18 — GA akışı

**Soru:** Genler ağın nöron ağırlıkları mı?
**Cevap:** Hayır; üç hiperparametre: learning rate, weight decay, dropout. Her adayı normal
optimizer eğitir. GA adayların seçimi ve yeni hiperparametrelerin üretilmesini düzenler.
Random search kontrolü aramanın aynı bütçedeki katkısını ölçmek için vardır.

### Şekil 19 — Proxy araması

**Soru:** GA neden her nesilde daha iyi olmamış?
**Cevap:** Sonlu bütçede sürekli ilerleme garantisi yok. Kazanan ilk nesilde bulundu,
sonraki nesiller geçmedi. Grafikteki değer kısa proxy validation F1'idir; tam test accuracy'si
değildir. 12+12 aday ve dört proxy epoch bütçesini açıkça belirt.

### Şekil 20 — GA/random ortak test

**Soru:** Bir görüntü daha iyi diye GA üstün mü?
**Cevap:** Hayır. GA'ya özgü doğrular 52, random'a özgü doğrular 51; p=1,0. Fark yalnız
0,0051 yüzde puandır; yüzde değişim değildir. Tek seeded
deney genel üstünlük veya kesin eşdeğerlik göstermez.

### Şekil 21 — Genel robust eğitim eğrileri

**Soru:** Robust train skoru daha düşükken model nasıl daha dayanıklı olabilir?
**Cevap:** Robust kol eğitimde daha zor, bozulmuş görüntüler de görüyor. Train score o
girdilerin online skorudur; temiz validation farklı koşuldur. Seçim, temiz/stress validation
ortalaması ve temiz F1 tabanıyla yapıldı. Test seçim puanına katılmadı.

### Şekil 22 — Genel robust 16 koşul

**Soru:** Neden bütün koşullarda kontrolü geçtiği halde orijinali her yerde geçmiyor?
**Cevap:** Ana müdahale karşılaştırması aynı başlangıç ve bütçeli iki yeni koldur. Orijinal
model farklı seçim kuralına sahip tarihsel bağlamdır. Robust kontrolü 16/16 geçti ama
orijinal temiz accuracy %99,65, robust temiz %99,53. Sonuçta bir tradeoff var.

### Şekil 23 — Boya eğitimi

**Soru:** Boya proxy'si iyileştiyse dış başarı neden sınırlı?
**Cevap:** Proxy, kaynak validation'da tanımlanan dört yaklaşık H/E değişikliğini ölçüyor.
Gerçek dış kaynakta ölçek, doku bağlamı ve başka hazırlama farkları da olabilir. Proxy'ye
uyumun bağımsız kaynağa tam aktarılacağını garanti edemeyiz; zaten ayrı ölçtük.

### Şekil 24 — Dört akciğer protokolü

**Soru:** En iyi çıkan beş kadrajı seçip final accuracy diye yazabilir miyiz?
**Cevap:** Dört protokolü de aynı 691 görüntüyle raporluyoruz. Gördükten sonra en yüksek
sonucu yeni bağımsız doğrulama gibi sunamayız. Boya eğitimi dört protokolde de ilerledi,
bu olumlu; fakat beş-kadraj %37,63 ile genelleme sorunu hâlâ var. İki paneldeki kontroller farklıdır.

### Şekil 25 — Boya iç test

**Soru:** Temiz skor daha yüksek ama bazı stres skorları neden kötü?
**Cevap:** Temiz iç accuracy ile farklı bozulmalara dayanıklılık aynı hedef değil. Boya
kolu kontrolden bir temiz görüntü daha iyi, 16 koşulun yedisinde iyi ve dokuzunda kötü.
Renk çeşitlendirme tek başına güçlü blur veya çözünürlük kaybını öğretmek zorunda değildir.

### Şekil 26 — Ham validation dalgalanmalarının yakın görünümü

**Soru:** Bu yeni eğitim mi; eğriyi elle daha oynak mı yaptın?
**Cevap:** Hayır. Aynı 12 CSV satırının tam ve yakınlaştırılmış görünümleri. 6/10/12'deki
artışlar işaretlendi; smoothing, yeni ölçüm veya yapay gürültü yok. Yakın panelin y ekseni
daraltıldı ve bu açıkça yazıldı. Amaç mevcut küçük dalgalanmaları okunur kılmak.
