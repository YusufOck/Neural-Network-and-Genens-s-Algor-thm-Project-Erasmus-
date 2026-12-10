# LungHist700 dış-genelleme deneyi v1 — dondurulmuş plan

Tarih: 2026-12-07
Durum: **Kodlama ve yerel sözleşme doğrulaması devam ediyor; dış görüntü inference'ı başlamadı.**

## Amaç

Profesörün 26 Kasım 2026 tarihli ilk yüz yüze görüşmedeki iki sorusunu kontrollü biçimde
yanıtlamak:

1. Eğitim/validation eğrilerinde validation sonucunun neden daha iyi görünebildiğini gerçek eğitim
   kodu ve epoch kayıtlarıyla açıklamak.
2. Mevcut en iyi modeli değiştirmeden, eğitim kaynağından bağımsız ve görsel olarak daha çeşitli
   bir veri setinde test etmek.

Bu çalışma yeni model eğitimi, fine-tuning, checkpoint seçimi veya hiperparametre ayarı değildir.
Deney türü `external_generalization_audit` olarak kaydedilir.

## Dondurulmuş model

- Mimari: ResNet18, yalnız `layer4 + fc` fine-tune edilmiş model.
- Çıktı uzayı: mevcut 26 leaf sınıf.
- Checkpoint SHA-256:
  `538f2891075f0870e450cd6aa7eda0a5e06ecb73eefd14a4f6a0cd869759d54d`
- Görüntü girişi: 224 × 224 RGB.
- Normalization: ImageNet.
- Inference modu: `model.eval()` ve `torch.inference_mode()`.
- Dış veri model ağırlıklarını, checkpoint seçimini veya herhangi bir eğitim kararını değiştiremez.

## Dış veri

LungHist700, Hospital Clínico Universitario de Valladolid'de 45 hastadan elde edilen 691 H&E
histopatoloji görüntüsünden oluşur. Görüntüler 1200 × 1600 piksel, 20× veya 40× büyütmededir.
Resmî veri makalesi DOI'si `10.1038/s41597-024-03944-3`, Figshare DOI'si
`10.6084/m9.figshare.25459174.v1`'dir.

Resmî Figshare API metadata'sı 7 Aralık 2026'da kontrol edildi:

- dosya: `LungHist700.rar`;
- file id: `45206104`;
- boyut: `670356405` byte;
- MD5: `82cb8790152631eba41da228522ad0ef`.

Beklenen envanter:

- toplam: 691 görüntü, 45 hasta;
- 20×: 359, 40×: 332;
- adenocarcinoma: 280;
- normal: 151;
- squamous-cell carcinoma: 260.

## Sonuç görülmeden dondurulan etiket eşlemesi

| LungHist700 superclass | Mevcut 26-leaf model etiketi |
|---|---|
| `aca` | `lung_aca` |
| `nor` | `lung_bnt` |
| `scc` | `lung_scc` |

Eşleme sonuçtan sonra değiştirilmeyecektir.

## İki ayrı değerlendirme

### Birincil: native 26-way argmax

Modelin 26 çıktısının tamamı korunur. En yüksek olasılıklı sınıf başka organ/leaf ise yanlış sayılır.
Bu, dondurulmuş sistemin gerçek dış-veri davranışıdır.

### İkincil: restricted lung-3 diagnostic

Yalnız `lung_aca`, `lung_bnt` ve `lung_scc` logitleri karşılaştırılır. Bu analiz, görüntünün akciğer
histolojisi olduğu bilindiğinde alt tür ayrımının ne kadar taşındığını gösterir. Ana model sonucu
olarak sunulmaz.

Her iki analiz için accuracy, macro-F1, balanced accuracy ve sınıf bazlı precision/recall/F1
hesaplanır. Sonuçlar ayrıca 20×/40× ve `bd`/`md`/`pd`/normal metadata gruplarında raporlanır.

## Görsel denetim

Temas sayfası sonuçtan bağımsız seçilir: seed 42 ile her gerçek sınıftan dört görüntü seçilir.
Yanlış veya yüksek-confidence örnek avı yapılmaz. Aynı dondurulmuş örnekler gerçek etiket, native
tahmin ve restricted tahmin ile gösterilir.

## Kabul ve yorumlama

Önceden minimum accuracy kapısı konulmaz; amaç modeli dış veride iyi göstermek değil, gerçek domain
shift davranışını ölçmektir. Düşüş bir deney hatası sayılmaz. Sonuç yalnız bu veri seti ve bu
checkpoint için raporlanır; klinik doğrulama olarak sunulmaz.

## Çıktılar

- `preflight_report.json`
- `predictions.csv`
- `summary.json`
- `subgroup_metrics.csv`
- native 26-way ve restricted lung-3 confusion matrixleri
- subgroup accuracy grafiği
- seed-kilitli temas sayfası
- `hash_manifest.json`

## Uygulama sırası

1. Config, evaluator ve otomatik testleri yerelde tamamla.
2. Colab notebook'un ilk hücrelerinde Drive, Git, arşiv hash'i, checkpoint hash'i ve 691/45
   envanterini doğrula.
3. Preflight sonucunu Mehmet ile incele.
4. Ayrı `AUTHORIZE_EXTERNAL_AUDIT=True` onayından sonra 691 görüntüyü ilk ve tek raporlanabilir
   inference koşusunda aç.
5. Çıktı paketini yerelde hash ve metrik aritmetiğiyle yeniden doğrula.
6. Ancak bundan sonra raporun eğri açıklaması ve dış-genelleme bölümünü güncelle.

## Çalıştırma kaydı

- 10 Aralık 2026: Colab resmî Figshare arşivini `670356405` byte ve
  `82cb8790152631eba41da228522ad0ef` MD5 ile doğruladı. Dolayısıyla indirilen arşiv bozuk veya
  eksik değildir.
- Aynı koşuda Colab `unar` aracı 72 dosyada `Attempted to read more data than was available`, eski
  `7z` ise `Unsupported Method` hatası verdi. Çıkarma tamamlanmadı; preflight ve model inference'ı
  başlamadı.
- Notebook, sonuç görülmeden yalnız altyapı düzeltmesi olarak, SHA-256 değeri
  `759b4b6aa0d9f77131882162951193f3a0e54bf60e1d8dc4255aa308accab588` olan resmî RARLAB Linux
  `unrar 7.23` paketini öncelikle kullanacak ve her başarısız çıkarıcı denemesinden önce yarım
  çıktı klasörünü temizleyecek şekilde güncellendi.
- Resmî RARLAB aracıyla çıkarma daha sonra tamamlandı ve preflight programı başlatıldı; fakat
  evaluator'ın `image_id` alanını küresel benzersiz sanan hatalı kapısı nedeniyle inference
  öncesinde durdu. Resmî CSV'de 691 satır/45 hasta bulunmasına rağmen yalnız 134 farklı
  `image_id` değeri vardır ve 115 ID değeri birden fazla satırda kullanılır. Benzersiz kayıt
  anahtarı tam göreli görüntü yoludur. Bu kapı gerçek metadata düzenine göre düzeltildi; bu
  başarısız preflight sırasında dış görüntü inference'ı başlamadı.
