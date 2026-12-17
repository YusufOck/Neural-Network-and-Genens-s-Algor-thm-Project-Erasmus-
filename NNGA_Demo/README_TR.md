# NNGA yerel demo

**Güncel model seçimi:** Varsayılan **Robust ResNet18**. Sağ alttaki listeden
**Original ResNet18** seçilebilir. Aynı görüntüler korunur; tahmin, Grad-CAM ve metrikler
seçilen modelle yeniden hesaplanır. Orijinal dosya `model/best_model.pth`, robust dosya
`model/best_model_robust.pth` olmalıdır. Robust Drive yolu:
`MyDrive/NNGA_OUTPUTS/resnet18_controlled_robustness_training_v1/robust/best_model.pth`.
Orijinal modeli doğrudan açmak için: `py -3.10 demo.py --model original`.

Arayüz İngilizcedir: `Select images...`, `Previous`, `Next`. Tek etiketli görüntüde
veya tek hücreli seçimde confusion matrix yerine `Selection summary` gösterilir.
Çok sınıflı seçimlerde matris korunur; koyu hücrelerde sayılar beyazdır. Windows'un
yerel dosya seçme penceresindeki sistem düğmeleri işletim sistemi dilinde kalabilir.

**Bankanın dışından kendi dataset fotoğrafını seçme:** demo ana proje içindeyken
`archive/Multi Cancer/Multi Cancer` içindeki orijinal fotoğrafların etiketi sabit split
kataloğundan bulunur. Aynı isimle `artifacts` gibi başka klasöre kopyaladığın fotoğraf,
orijinaliyle byte/hash eşleşiyorsa yine tanınır. İlk seçimde katalog bir kez yüklenir;
bütün görüntüler taranmaz. Ekrandaki `Split` train/validation/test üyeliğini gösterir:
eğitim fotoğrafının başarısı test başarısı gibi sunulmamalı. Etiket modele verilmez.
Farklı içerikli dosyaya yalnız aynı adı vermek etiket kazandırmaz. Dosya adı değiştirilmiş,
bozulmuş veya proje dışından gelen fotoğrafın etiketi doğrulanamıyorsa Unknown kalır.
Demo klasörü tek başına taşındığında 130'luk banka çalışır; proje kataloğu/orijinalleri
yanında değilse bankanın dışındaki dosyaların etiketi otomatik doğrulanamaz.

**Terminal açmadan başlat:** Windows'ta `Demo_Ac.vbs` dosyasına çift tıkla.
Python 3.10 `pyw` ile açılır; hata varsa mesaj ve `output/window.log` kaydı gösterilir.
Ardından demo penceresindeki **Select images...** düğmesini kullan.

## Yeni: hocanın istediği fotoğrafları dosya yoluyla yükle

**Pencereden seçim:** normal `py -3.10 demo.py` ile aç. Alttaki **Select images...**
düğmesine bas (veya `O` tuşu). Açılan pencere doğrudan `bank` klasöründen başlar.
Sınıf klasörüne gir, Ctrl ile birden fazla fotoğraf seç ve Aç'a bas. Seçimin yeni
gösterim grubu olur; tahmin/Grad-CAM arka planda yeniden hesaplanır. Sonra oklarla gez.
Vazgeçersen mevcut görüntüler korunur. Hesaplanırken kısa durum mesajı gösterilir;
başarısız dosyada önceki grup korunur. Banka dışındaki görüntünün etiketi bilinmiyorsa
doğruluk ve loss N/A olur. Bu işlem için terminale yeni komut yazman gerekmez.

`bank/` altında **26 sınıfın her birinden 5, toplam 130 gerçek test fotoğrafı** bulunur.
Seçim seed 20261216 ile, doğru/yanlış veya confidence'a göre filtrelenmeden yapıldı.
Bu küçük gösterim bankası yeni bir genel başarı tahmini değildir.

Bu klasörün terminalinde, iki dosyayı doğrudan yüklemek için:

```powershell
py -3.10 demo.py --images "bank/brain_glioma/01.jpg" "bank/brain_glioma/02.jpg"
```

Mutlak yollar da kabul edilir. Windows yolunda boşluk varsa çift tırnak kullan.
İstersen kısa seçim:

```powershell
py -3.10 demo.py --class brain_glioma --count 3
py -3.10 demo.py --class brain_menin --count 5
py -3.10 demo.py --class breast_malignant --count 3
py -3.10 demo.py --list-classes
```

`--class` yalnız klasörden hangi dosyaların yükleneceğini belirler. Bu bilgi modele
girdi olarak verilmez; tahmin yine serbest 26 sınıftır. Gerçek etiket yalnız ölçüm ve
ayrı true-class Grad-CAM için kullanılır. Dosya yoluyla seçimde bankadaki görüntülerin
etiketi hash'li kayıttan bulunur. Keyfî dış fotoğrafta gerçek etiket bilinmiyorsa
doğru/yanlış, loss ve doğruluk metrikleri N/A gösterilir; yalnız tahmin ve predicted-class
Grad-CAM bulunur. Gerçek etiketi ayrıca biliyorsan `--true-labels` ile her dosyaya bir
etiket verebilirsin; bilinen banka etiketiyle çelişen etiket reddedilir.

`--all-bank` 130 dosyayı birden yükler. Normal `py -3.10 demo.py` eski 10 doğru–2 yanlış
12 örneği açmaya devam eder. Başka klasörden çalışırken `demo.py` yerine tam script
yolunu yaz veya önce `NNGA_Demo` klasörüne geç.

Bu klasör tek başına çalışır: repo, Colab, internet veya ImageNet ağırlığı indirmesi gerekmez.
Python 3.10 ve listelenen paketler önceden kurulu olmalıdır. Bu bilgisayarda paketler zaten
bulundu; demo modelin gerçek ağırlığıyla CPU ve GPU üzerinden doğrulandı.

## Çalıştır

VS Code'da bu klasörü aç, terminalde:

```powershell
py -3.10 demo.py
```

Proje kökünden çalıştırıyorsan `py -3.10 NNGA_Demo/demo.py` yaz.
Sol/sağ ok önceki/sonraki görüntü; Esc kapatır. Ekrandaki butonlar da aynı işi yapar.
Tahminler ve Grad-CAM açılışta hesaplanır, oklarla geçerken yeniden hesaplanmaz.
GPU yoksa CPU seçilir. Gerekirse `py -3.10 demo.py --device cpu` kullan.
İlk açılışta Python/PyTorch yüklemesi birkaç saniye sürebilir; terminalde 1/12–12/12 ilerler.

Pencere açmadan hesaplama ve çizim kontrolü:

```powershell
py -3.10 demo.py --verify
```

Sonuç `output/verification.json`; çizilmiş doğru/yanlış örnekler `output/demo_preview.png`
ve `output/demo_error_preview.png` içinde bulunur. Bu dosyalar, ana pencere çalıştırıldığında
yeniden hesaplanan model çıktısının yerine kullanılmaz.

## Gereken dosyalar

- `model/best_model.pth`: orijinal last-block model; SHA-256
  `538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d`.
- `images/`: orijinal veri setinden 12 gerçek görüntü; her biri hash ile doğrulanır.
- `config/samples.json`: gerçek etiketler, sabit seçim, eski tahmin/güven kayıtları.
- `config/model_contract.json`: 26 sınıfın sırası ve ön işleme sözleşmesi.
- `config/full_test_metrics.json`: daha önce ölçülen 19.500 görüntülük tam test sonucu.

Klasörü başka bilgisayara taşırsan Python 3.10 ve `requirements.txt` paketlerini bir defa
kurman gerekir: `py -3.10 -m pip install -r requirements.txt`. Paket kurulumu internet
gerektirebilir; demo çalışırken internet gerekmez. Model ve görüntüler klasörün içindedir.
Özgün veri setinin kaynak/lisans kayıtları ana projede bulunur; klinik kullanım amaçlanmaz.

## Ekran nasıl okunur?

Üstte gerçek görüntü, tahmin sınıfının Grad-CAM katmanı ve (yanlışsa) gerçek sınıfın
Grad-CAM katmanı vardır. Harita modelin 224×224 girdi koordinatlarındadır. Orijinal
görüntü paneli büyük kaynak görüntüyü gösterir; harita için RGB ve bilinear 224×224
dönüşümü kullanılır. Isı haritası tümör maskesi veya tıbbi doğruluk kanıtı değildir.

Altta gerçek/tahmin etiketleri, confidence, gerçek sınıf olasılığı, görüntü cross-entropy
loss'u ve ilk üç sınıf gösterilir. Loss = gerçek etiket olasılığının negatif logaritması;
F1 tek fotoğrafın skoru değildir. Çok yüksek confidence yanlış tahminde de görülebilir.

12 görüntü özellikle 10 doğru–2 yanlış tarihsel tahminden seçildi. Bu nedenle %83,33 demo
accuracy'si genel model başarısı değildir. Macro ölçümler bu seçilmiş örneklerde gerçek
desteği olan sınıfları kapsar. İki yanlış örneğin etkisi farklı sınıflara dağıldığından
balanced accuracy %85 olabilir. Tam test accuracy %99,6462, macro-F1 %99,6462 ve loss
0,010893 ayrı kayıt panelidir; tam test bu demoda yeniden koşturulmaz.

Model 26 seçeneğin tamamından tahmin yapar; gerçek etiket/organ modele verilmez.
Gerçek etiket yalnız ölçüm ve (yanlış örnekte) ayrı açıklama haritası içindir.
Model ağırlıkları güncellenmez. T4 referansıyla sayısal tutarlılık için yerel GPU'da TF32
kapalıdır. Eski tahmin veya confidence toleransı uyuşmazsa uygulama hata verir.

Bu bilgisayarda penceresiz gerçek hesaplama/çizim doğrulandı. Kullanıcı talebi gereği
masaüstü penceresi açılıp klavye etkileşimi otomasyonla denenmedi.
