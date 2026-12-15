# Sabit kaynak-only modellerin karşılaştırması — tamamlanan sonuçlar

15 Aralık 2026. **CRC, LungHist700 ve bütün iç test paketleri tamamlandı ve sayısal olarak
doğrulandı. Oturum kesintisi sonuçlarda eksik parça bırakmamış. Yeniden çalıştırma gerekmiyor.**

Aynı kontrol epoch 2 ve boya kolu epoch 5 ağırlıkları üç aşamada da kullanılmış. Dosya
hash'leri, kod/config bağımlılıkları, kayıtlı tahminlerin 26 sınıflı argmax değerleri, gerçek
etiketlerle eşleşmeleri ve raporlanan metrikleri kontrol edildi. Yerelde yeni eğitim veya model
inference yapılmadı; ağırlıkların gerçek byte kontrolü sabit kodla Colab çalışmasında yapılmış.

## Accuracy sonuçları

| Veri / koşul | Eski orijinal model | Eşit bütçeli kontrol | Boya çeşitlendirmesi |
|---|---:|---:|---:|
| Temiz iç test — 19.500 görüntü | %99,6462 | %99,8000 | %99,8051 |
| CRC dış veri — 1.974 görüntü | %20,5674 | %10,1317 | %16,8693 |
| LungHist — tam görüntüyü küçültme | %10,2750 | %6,6570 | %13,0246 |
| LungHist — merkez kare | %16,0637 | %15,0507 | %23,0101 |
| LungHist — beş sabit kırpmanın ortalama logiti | %27,7858 | %24,4573 | %37,6266 |
| LungHist — tam görüntü + beş sabit kırpma | %25,6151 | %21,5630 | %34,5876 |

Bu tabloda her giriş **26 sınıftan serbest tahmin** sonucudur. Modele doğru organ verilmedi.
CRC'nin iki, LungHist'in üç gerçek etiket içermesi modelin seçeneklerini sınırlandırmaz;
diğer sınıfa verilen cevaplar hatadır. Ayrı koşullu tanılayıcı skorlar ana sonuç yerine geçmez.

## Sonuç ne söylüyor?

- Temiz testte boya kolu 19.500 görüntüde 38 hata yaptı; kontrol 39, eski model 69 hata yaptı.
  Yeni iki kol arasındaki fark yalnızca bir görüntü; genel üstünlük iddiasına yeterli değil.
- Boya kolu, LungHist'in dört girdi yönteminde de kontrol ve eski modelden daha yüksek native
  accuracy/macro-F1 verdi. Beş-kırpma yönteminde kontrol 169, boya kolu 260 doğru tahmin yaptı.
  Yine de %37,63 dış accuracy, dış genellemenin çözüldüğü anlamına gelmez.
- CRC'de kontrol 200, boya kolu 333, eski model 406 doğru tahmin yaptı. Boya kolu kontrolü
  iyileştirdi, fakat eski modeli geçemedi. Boya kolunda 1.633 görüntü hâlâ kolon dışı sınıflara
  atandı; bunların 1.468'i `breast_malignant` oldu. Bu, bilinmeyen gerçek sınıflar testi değil;
  bilinen sınıfların farklı kaynaktaki görüntülerinde bir başarısızlık.
- İç bozulma testlerinde sonuç karışık: boya kolu kontrolün accuracy'sini 16 koşulun 7'sinde
  yükseltti, 9'unda düşürdü. JPEG 15'te %77,16 → %80,72, saturation 0,4'te %90,30 → %92,01;
  grayscale'de %57,95 → %57,25. Önceki genel dayanıklılık eğitimiyle aynı deney değil.

%99'luk kaynak-içi sonuç, her kaynaktan gelen görüntüler için %99 doğruluk iddiası değildir.
Deney, eğitim politikasının etkisinin veri kaynağına ve bozulma türüne bağlı olduğunu gösterir.
Hasta/slide kimliği olmayan, önceden artırılmış kaynak veriyle yapılan iç değerlendirme ile
bağımsız kaynak karşılaştırması raporda ayrı anlatılmalı. Dış başarının %70'i geçtiği söylenmez.

## Doğrulama kapsamı ve dosyalar

- CRC: **37** kaynak dosya hash'i; **3.948** yeni olasılık vektörü/tahmin; **16** inference
  parçası; **8** önceden sabit görsel yolu. Native ve koşullu metrikler ayrı yeniden hesaplandı.
- LungHist: **93** kaynak dosya hash'i; **5.528** yeni tahmin; **691** yol ve **45** hasta,
  her model/varyantta tam kapsam; **48** hasta-bootstrap aralığı tekrar üretildi.
- İç test: **649** kaynak dosya hash'i; **624.000** yeni olasılık vektörü ve CSV tahmini;
  **312.000** eski vektör tekrar denetlendi; **48** model/koşul metriği ve **32** eşleştirilmiş
  karşılaştırma yeniden hesaplandı. **130** görsel panelin örnek seçim yolları doğrulandı.

Kanıt klasörleri:

- [CRC](model_results/resnet18_source_only_stain_crc_v1/README.md)
- [LungHist700](model_results/resnet18_source_only_stain_lunghist_v1/README.md)
- [Bütün iç koşullar](model_results/resnet18_source_only_stain_internal_v1/README.md)

Tam iç test NPZ parçaları ve 624.000 satırlık CSV'ler orijinal review ZIP/Drive'da korunuyor;
GitHub'da tekrar çoğaltılmıyor. Bütün parçalar denetlendi; kaynak manifestleri, metrikler,
grafikler ve sabit görsel paneller repoda saklanıyor. Mevcut DOCX raporu bu işlemde değiştirilmedi.
