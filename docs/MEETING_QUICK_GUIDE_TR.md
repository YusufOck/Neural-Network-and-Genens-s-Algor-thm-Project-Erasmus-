# Görüşmeden önce 10 dakikalık tekrar

16 Aralık 2026. Gönderilecek belge, tek tam güncel `Updated` raporudur; eski ayrı
sonuç ekini kullanma. Rapor 43 sayfa. Bu kısa not senin hazırlığın içindir.

## Açılacak üç şey

1. [Güncel PDF](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.pdf).
2. [Türkçe ayrıntılı soru-cevap rehberi](../research/DEFENSE_GUIDE_TR.md).
3. [Canlı demo Colab](https://colab.research.google.com/github/YusufOck/Neural-Network-and-Genens-s-Algor-thm-Project-Erasmus-/blob/main/notebooks/resnet18_live_demo_colab.ipynb).

Canlı demo için özgün Drive hesabında `NNGA_DATA/Multi Cancer.zip` ve
`NNGA_OUTPUTS/resnet18_lastblock_finetune_v1/best_model.pth` gerekir. Var olan
notebook'u kullan; görüşme öncesi eğitim veya yeni deney açma. Beklenen kanıt:
37/37 sabit tahminin yeniden üretilmesi. Bu tekrar program/ağırlık tutarlılığını
gösterir, dış başarı garantisi değildir. Adımlar: [LIVE_DEMO.md](LIVE_DEMO.md).

## İki dakikalık proje anlatımı

“Veri setinin 26 alt sınıfını doğrudan tahmin eden bir sistem geliştirdim. Önce kopya
ve split risklerini inceledim, bilinen ilişkili görüntüleri aynı bölmede tuttum.
Aynı sabit split üzerinde üç model ve eşit bütçeli GA/random search karşılaştırması
yaptım. En güçlü orijinal baseline kaynak testte %99,65 leaf accuracy verdi.
Kontrollü bozulma eğitimiyle görüntü dayanıklılığını artırdım. Bağımsız kaynak testleri
ise aktarımın sınırlı olduğunu gösterdi; kaynak accuracy'si evrensel bir başarı değil.”

## Sayılar ve anlamları

| Sayı | Anlamı |
|---|---|
| 130.000 / 26 / 8 | Görüntü / leaf / türetilen parent |
| 91.000 / 19.500 / 19.500 | Train / validation / test; her leaf 3.500 / 750 / 750 |
| %99,6462 ve 69 hata | Orijinal last-block modelin kaynak test başarısı |
| 67/69 | Leaf hatası olup doğru parent içinde kalanlar |
| Epoch 11 | Teste bakmadan validation macro-F1 ile seçilen checkpoint |
| 6, 10, 12 | Validation loss'un yükseldiği epoch'lar; eğri tamamen monoton değil |
| %74,79 → %94,70 | Genel robust: 64 piksel koşulunda eşit bütçeli kontrol → robust |
| 16/16 | Genel robust kolun iç koşullarda accuracy ve F1 bakımından kontrolünü geçtiği koşul sayısı |
| %20,57 / %16,87 | CRC'de orijinal / boya kolu serbest 26-sınıf accuracy |
| %37,63 | Boya kolunun akciğer beş-kadraj protokolü; genel dış başarı değil |
| 82 / 83 / p=1,0 | GA/random test hata sayısı; anlamlı üstünlük gösterilmedi |

## Hoca sorarsa açılacak yer ve kısa cevap

- **“Val neden daha iyi ve neden zikzak az?”** PDF 17 ve 39. Train dönüşüm/dropout
  açıkken, değişen ağırlıklarla online ölçülüyor; val epoch sonunda sabit ağırlıkla
  ölçülüyor. 12 nokta var, smoothing yok; 6/10/12'de artışlar gösterildi. Zikzak şart
  değil. Her etkenin payını ayrı ablation ile ölçmedik.
- **“Dışarıda neden düşük?”** PDF 27–33 ve 40. Kaynak test aynı veri dağılımını,
  dış test farklı kaynaklara aktarımı ölçüyor. Etiketler uyumlu, görünüm aynı değil.
  Renk/kadraj/ölçek olası etkenler; tek nedeni kanıtlamadık. Kaynak hasta kimlikleri
  olmadığı için hasta bağımsızlığı veya sıfır artık leakage iddiası kurmuyoruz.
- **“Bu kadar yüksek kaynak skoru nasıl oluyor?”** Transfer learning, sınıf
  dengesi, veri setinin görsel düzeni ve aynı kaynak test koşulu katkı sağlayabilir.
  Kopya kontrolü bilinen ilişkileri korur; bilinmeyenleri tamamen dışladığını söylemez.
  Yüksek kaynak skorundan dışarıda da aynı başarının çıkması gerekmez.
- **“Ne iyileşti?”** PDF 27–31. Genel robust iç bozulmalarda güçlü; dış akciğerde
  kontrolünü geçmedi. Ayrı boya modeli akciğerde ilerledi ama CRC'de orijinali geçemedi.
- **“GA ne kattı?”** PDF 24–26. Eşit bütçeli arama ve karşılaştırma; bu tek koşuda
  genel GA üstünlüğü gösterilmedi.
- **“Görüntü üzerinde göster.”** PDF 18–23; canlı demo ve sabit 37 tahmin tekrar kanıtı.
  37/37, bu seçilmiş örneklerin eski tahminlerinin tekrarıdır; %100 test accuracy değildir.
- **“Kaynak ile dış görüntü ne kadar farklı?”** [Yan yana görüntü](../research/dataset_audits/external_search_20261216/source_vs_crc_colon_aca.png).
  İki gerçek etiket de `colon_aca`. Orijinal model bu dış örneği doğru tanıdı.
  Görsel fark, bütün hataların nedenini tek başına açıklamaz; piksel boyutundan fiziksel
  büyütme çıkaramayız.
- **“Başka uygun veri yok mu?”** [Araştırma notu](../research/EXTERNAL_DATASET_CANDIDATES_20261216.md).
  Yeni oral ve BACH adayları bulundu. Henüz test yapılmadı; belirli accuracy söylenmez.

## Teslim ve dosyalar

Hazırlanan `NNGA_Submission_Mehmet_Yusuf_Ocak_Erasmus.zip` içinde güncel PDF/Word,
commit'e bağlı kaynak kod arşivi, canlı demo kanıtı ve İngilizce kullanım notu bulunur.
Ham veri ve ağırlıklar Drive'da kalır. Başka bilgisayarda canlı demo için ayrıca gerekir.
Kaynak arşivinde eski araştırma kayıtları da vardır; sunulacak güncel belge dış paketteki
`Report.pdf` dosyasıdır. Ayrı slayt hazırlanmadı.

“Bunu ayrı deneyle ölçmedim; şu kanıt elimde var, şu sınırı var” gerektiğinde doğru
cevaptır. Tıbbi kesinlik, bütün hastanelerde %99, tüm kopyaların bulunduğu, GA'nın genel
üstünlüğü veya yeni adayda %80 alındığı iddialarını kullanma.
