# Teslim odağı ve sonraki adımlar

15 Aralık 2026. Amaç, mevcut ders projesini ölçtüğümüz sonuçlara uygun anlatmak ve teslimi
yetiştirmek. Notlandırma ölçütlerini bilmiyoruz; belirli bir not garantisi verilemez.

## Şimdi yapılacak iş

Yeni uzun eğitim başlatmıyoruz. İlk raporu, veri denetimi ve NN/GA deneylerinin ayrıntılı
kaydı olarak koruyoruz. Tamamlanmış takip deneyleri için beş sayfalık İngilizce sonuç eki hazır:
`deliverables/NNGA_Results_Update_Mehmet_Yusuf_Ocak_Erasmus.docx`.
Bu belge eski raporun discussion, limitations ve conclusion bölümlerini güncelleyen bir
tamamlayıcıdır; eski dosyanın kapağını veya içeriğini sessizce değiştirmez.
Aynı içerikli PDF de aynı klasörde hazır. PDF'nin beş sayfası görsel olarak kontrol edildi.
PDF, ReportLab ile bağımsız dizildi; Word otomasyonu yanıt vermediği için DOCX'in Word'deki
sayfa akışı ayrıca doğrulanamadı. Görüşmede sabit düzenli PDF kullanılabilir.

Sunum/görüşmede üç farklı soruyu ayır:

1. **Aynı kaynakta sınıflandırma:** 130.000 görüntü denetlendi; aynı sabit split üzerinde
   SmallCNN, frozen-head ve fine-tuned ResNet18 karşılaştırıldı. %99'luk sonuç bu kapsamda.
2. **Görüntü bozulmasına dayanıklılık:** Genel corruption eğitimi eşit bütçeli kontrolünü
   16 koşulun tamamında geçti. Resolution64 accuracy %74,7949 → %94,6974; grayscale
   %65,5282 → %84,5487. Bunlar özgün test görüntülerinin sentetik bozulmalarıdır.
3. **Kaynak değişiminde genelleme:** Son boya eğitimi LungHist'te dört yöntem altında da
   ilerleme sağladı; mutlak accuracy %13,02–%37,63. CRC'de %16,87 ile eski %20,57'nin altında
   kaldı. Bunlar çalışmanın açık sınırlılığıdır; bağımsız kaynak sorunu çözülmüş değildir.

GA ders katkısını ayrı anlat: 12 GA + 12 random aday, eşit proxy bütçesi, validation ile seçim,
aynı testte 82/83 hata; exact McNemar p=1.0. GA'nın genel olarak üstün olduğu iddia edilmez.
Veri hazırlama, kod, deney tasarımı ve sonucun sınırını anlayabilmek projenin esas parçalarıdır.

## Hocaya söylenebilecek kısa açıklama

“Modelin kendi veri koleksiyonundaki başarısını, görüntü bozulmalarına dayanıklılığını ve
başka veri kaynağına aktarımını ayrı değerlendirdim. Kontrollü dayanıklılık eğitiminde
iyileşme ölçtüm. Bağımsız kaynaklardaki başarı ise daha düşük ve kaynağa bağlı; dolayısıyla
%99'luk iç sonucu genel bir kanser teşhis başarısı olarak sunmuyorum. GA'yı da eşit bütçeli
random search ile karşılaştırdım ve güçlü bir üstünlük bulmadım.”

## Mevcut veriyle daha sonra ne denenebilir?

- Kaynak görüntülerinin gerçek tanı etiketini koruduğu denetlenmiş ölçek/kadraj çeşitlendirmesi.
  Dış akciğer testindeki farklı görüntüleme yöntemlerine duyarlılık bu ekseni araştırmaya değer
  kılıyor; bütün başarısızlığın tek sebebinin çözünürlük olduğunu kanıtlamıyor.
- Daha geniş kaynak-only görünüm çeşitlendirmesi ve daha derin fine-tuning için tek, sınırlı
  ablation. Daha fazla epoch'un otomatik iyileştireceği söylenmez: mevcut kontrol, CRC'de
  eski modelden daha düşük çıktı.
- Gerçek dış testleri tekrar tekrar seçim ölçütü yapmadan, eğitim kaynağından türetilen açık
  bir validation-stress protokolü. Model seçiminin kendisi domain generalization probleminin
  önemli parçasıdır: [Gulrajani ve Lopez-Paz](https://arxiv.org/abs/2007.01434).
- Boya çeşitliliği için metodolojik dayanak:
  [Tellez ve arkadaşları](https://arxiv.org/abs/1902.06543). Bu çalışmanın başarısı bizim
  veri/model kombinasyonumuz için belirli bir accuracy garantisi değildir.

Bu seçenekler **henüz yapılmadı**, teslimden önce denenmiş sonuç gibi yazılmayacak. Mevcut
dış sonuçlar silinmez, sentetik bozulma testi bağımsız veri gibi adlandırılmaz ve %87'lik
koşullu kolon tanılayıcısı serbest 26-sınıf başarısı diye sunulmaz. Raporun ağırlığı kanıtlanmış
katkılarda olabilir; olumsuz bulgular kısa, sayısal ve açık bir sınırlılık bölümüyle korunur.
