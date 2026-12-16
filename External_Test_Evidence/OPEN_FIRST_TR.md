# Hoca dış veri sorarsa açılacak kanıtlar

Bu klasör ana rapordan ayrıdır. Yeni deney veya eğitim yapılmadı; önceki kayıtlar toplandı.

## İlk açılacak dosyalar

**Yan yana fotoğraf karşılaştırması:** `source_vs_external/OPEN_COMPARISON.html`.
Üç aynı akciğer sınıfı için bizim veri ve dış veri birlikte gösterilir. Her satırda
sabit rastgele kaynak referansı da vardır; ikinci kaynak örneği renk farkını göstermek
için özellikle seçilmiştir. Bu seçim tipik dağılım veya başarısızlığın nedeni için
kanıt değildir. Dış görüntüler mevcut inceleme sayfasından çıkarılmış küçük görüntülerdir;
ham çözünürlük/çekim kalitesi karşılaştırması yapmak için kullanılmamalıdır.

1. `results/best_observed_native26.json`: en yüksek gözlenen serbest 26-sınıf akciğer sonucu.
2. `results/lung_comparison_all_protocols.png`: orijinal, eşit bütçeli kontroller ve modeller.
3. `example_images/LungHist700_original_model_frozen_examples.jpg`: aynı dış veri setinden birkaç gerçek görüntüyü içeren kayıtlı inceleme sayfası.
4. `results/best_lung_native26_confusion.png`: en yüksek gözlenen protokolün bütün 691 girdideki hataları.

## Söylenecek kısa açıklama

“Kaynak testine ek olarak farklı kaynaktan akciğer histolojisinde de denedim. Kaynak eğitim
verisiyle yapılan ayrı boya augmentasyonu modelinin beş 768-piksel kadraj protokolünde
gözlenen accuracy %37,6266, macro-F1 %41,6980 idi. Aynı protokolde eşleştirilmiş kontrol
accuracy'si %24,4573 idi. Bu, güçlü genel dış başarı değildir; gözlenen protokoller içindeki
en yüksek sonuçtur. Ana rapor, dersin istenen kaynak-veri ve kontrollü bozulma kapsamına odaklanıyor.”

Önemli: bu model orijinal yerel demodaki checkpoint değildir. Ayrı stain deneyi, ayrı
ağırlıktır; beş kadrajın logit ortalaması kullanılır. Gerçek organ modele verilmez, 26
çıktının tamamı açıktır. Kısıtlı organ skorları bu başarı yerine kullanılmaz.

## Fotoğrafları nasıl açıklayacağım?

Örnek klasöründeki JPG'ler arşivlenmiş inceleme sayfalarıdır; gerçek dış görüntüleri ve
orijinal modelin o zamanki tahminlerini gösterir. Bunlar en iyi stain modelinin yeni
tahminleri değildir. Stain modelinin bütün görüntülerdeki gerçek tahminleri
`results/best_lung_predictions_all691.csv` içindedir. Yalnız doğru örnekler seçilmedi;
inceleme görüntüleri önceden sabitlenmiş örneklerdir. JPG sayfaları ham tam çözünürlüklü
veri setinin yerine geçmez; burada yeni indirme yapılmadı.

## Diğer sonuçlar

Orijinal CRC serbest-26 accuracy %20,5674; BACH %19,5. CRC'nin yalnız iki kolon çıktısına
kısıtlanmış %81,9149 değeri farklı bir sorudur, asıl model accuracy'si diye sunulmaz.
Kaynak testindeki %99,6462 de dış veri başarısı değildir. Sonuçları saklamak veya kaynak
bozulmalarını bağımsız veri gibi tanıtmak yerine her deneyin kapsamını söyle.

Veri kaynağı: LungHist700, DOI 10.1038/s41597-024-03944-3.
