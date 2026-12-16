"""Turkish study guide mapped to the current DOCX sections, tables and 29 figures."""
import json
from pathlib import Path
import re

from docx import Document
from docx.oxml.ns import qn
from docx.text.paragraph import Paragraph
from docx.table import Table

ROOT=Path(__file__).resolve().parents[1]
REPORT=ROOT/'deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx'
OUT=ROOT/'docs/RAPOR_CALISMA_REHBERI_TR.md'
OLD=(ROOT/'research/DEFENSE_GUIDE_TR.md').read_text(encoding='utf-8-sig')

SECTIONS={
'Abstract':('Özet','130.000 görüntüde 26 alt sınıfı tahmin ediyoruz. Önce bilinen kopya ilişkilerini denetledik, aynı aileyi aynı bölmede tuttuk; sonra modelleri aynı testte karşılaştırdık. Son olarak kaynak görüntüleri bozup performans değişimini ve eşit bütçeli robust eğitimi ölçtük.','Projenin katkısı ne?','Tek bir yüksek accuracy değil; denetlenebilir split, model ve GA karşılaştırması, hata/ısı haritası analizi ve dayanıklılık deneyidir.'),
'Executive Summary':('Yönetici özeti','Ana sayıları hızlı söyle: 91.000 train, 19.500 validation, 19.500 test; 26 leaf, 8 parent; son blok baseline %99,6462. Bu özet ilerideki deneylerin yerine geçmez.','En iyi model hangisi?','Orijinal üç baseline içinde temiz kaynak testte last-block ResNet18. Bozulma dayanıklılığında eşit bütçeli robust model ayrı bir sonuçtur.'),
'1.':('Giriş ve amaç','Amaç bütün kanserler için evrensel tanı değildir. Veri setinin heterojen 26 etiketini ayırt etmek ve bunun güvenilir değerlendirmesini kurmaktır. Bazı etiketler normal/benign, bazıları tümör türü, servikstekiler hücre morfolojisidir.','Neden sadece sekiz grup değil?','26 sınıflı tahmin daha ayrıntılıdır; sekiz grup aynı tahminden türetilir. Parent skorunu leaf skorunun yerine kullanmıyoruz.'),
'2.':('Veri ve etiketler','Her alt sınıfta 5.000 görüntü var. Üst gruplarda farklı sayıda leaf bulunduğu için parent toplamları eşit değil. Kan yayması, MRI, H&E, Pap smear ve CT aynı görüntü tipi değildir.','26 sınıfın hepsi kanser mi?','Hayır. Dataset etiketi ile klinik tanı/stage ayrımını koruyoruz. ALL early/pre/pro ilerleme evreleri diye yorumlanmaz.'),
'3.':('Önceki çalışmalar','RoupB cancer-app en yakın 26 sınıflı dış kod referansı olarak incelendi; kendi modelimiz ve sabit değerlendirmemiz kuruldu. Başka çalışmanın skoru farklı split ve protokoldeyse doğrudan bizim skorla yarışmaz.','Bir çalışmadan yüksek skor yeterli mi?','Hayır. Aynı görüntüler, aynı ayrım ve aynı ölçüm koşulları olmadan adil karşılaştırma kurulamaz.'),
'4.':('Kopya ve leakage denetimi','SHA-256 tam dosya kopyasını; pHash görsel adayları; ORB/RANSAC ve hizalanmış ölçümler kaynak akrabalığı ihtimalini araştırır. Benzer görünen iki doku otomatik aynı görüntü değildir.','Bütün kopyaları buldunuz mu?','Bilinen exact ve güvenilir gözden geçirilmiş ilişkileri grupladık. Örneklemdeki %95,65 retrieval, bütün veri setinde kusursuz recall demek değildir.'),
'5.':('Split ve component','Görüntüler düğüm, güvenilir ilişkiler kenardır. A–B ve B–C bağlantılıysa üçü aynı component olur. Component parçalanmadan train/val/teste atanır. Her leaf 3.500/750/750 içerir.','Neden hasta bazlı değil?','Birleşik kaynakta doğrulanmış hasta/seri kimliği yok. Dosya akrabalığı hasta kimliği değildir; hasta bağımsızlığı iddia etmiyoruz.'),
'6.':('Model ve ölçüm protokolü','Train ağırlıkları günceller. Validation checkpoint seçer. Test seçilen modelin değerlendirmesidir. 224×224 RGB ve ImageNet normalizasyonu ortak; model/öğrenme stratejileri açıkça farklıdır.','Model 19.500 görüntüyle mi eğitildi?','Hayır, eğitim 91.000 görüntüde; 19.500 validation ve ayrı 19.500 test var. Testte öğrenme yapılmaz.'),
'7.':('Baseline sonuçları','Frozen-head %91,3026, SmallCNN %95,5846, last-block %99,6462 accuracy. Son baseline 19.431 doğru ve 69 leaf hatası yaptı. 67 hata doğru parent içinde kaldı.','Skor neden bu kadar yüksek?','Transfer learning ve son blok uyarlaması etkili; aynı kaynak dağılımı, çoğaltılmış düzenli görüntüler ve kaynak/modality ipuçları da yardımcı olabilir. Katkı paylarını ayrı deneyle ölçmedik; yüksek skor tek başına sıfır leakage kanıtı değildir.'),
'8.':('Hata, güven ve açıklanabilirlik','Yanlış tahminlerin bir bölümü yüksek güvenlidir. Softmax güveni tıbbi kesinlik değildir. Grad-CAM sınıf skoruna etki eden son konvolüsyon bölgelerini gösterir; gerçek tümör maskesi üretmez.','Amaç gerçekleşti mi?','37 sabit örneğin tahmini yeniden üretildi ve etki haritaları üretildi. Açıklanabilirlik denetimi yapıldı; tıbbi lokalizasyon doğrulanmadı.'),
'9.':('Genetik algoritma','GA üç hiperparametreyi aradı: learning rate, weight decay, dropout. Ağırlıklar optimizer ile öğrenildi. Eşit bütçeli 12 GA ve 12 random adayın her biri 4 proxy epoch gördü.','GA kazandı mı?','Proxy/validation kazananı GA idi; ortak testte GA 82, random 83 hata yaptı, McNemar p=1,0. Genel üstünlük kanıtlanmadı.'),
'10.':('Kontrollü görüntü bozulması ve dayanıklılık','16 koşul aynı 19.500 test görüntüsüne uygulandı; toplam 312.000 görüntü-koşul değerlendirmesi/model. Temiz görüntü ve 15 tekil bozulma var. Yeni hastalar oluşturulmadı; test etiketleri değişmedi.','Neyi iyileştirdiniz?','Robust model eşit bütçeli kontrolünü 16/16 koşulda accuracy ve macro-F1 bakımından geçti. Tarihsel orijinal baseline aynı seçim kuralını kullanmadığından nedensel kontrol olarak onun yerine geçmez.'),
'11.':('Tartışma ve sınırlar','Yüksek kaynak başarısı, kontrollü bozulmada düşüş ve robust iyileşmesi bir arada tutarlıdır. Ölçülen davranış ile neden tahminini ayır. Renk/sınır/doku etkilerini uzman açıklaması gibi sunma.','Robust model her yönden daha iyi mi?','Hayır. Kontrolünü geçiyor ama temiz accuracy %99,5282; orijinal baseline %99,6462. Dayanıklılık ile temiz başarı arasında küçük tradeoff var.'),
'12.':('Sonuç','Kendi kaynağımızda ayrıntılı sınıflandırma, kopya denetimi, sabit split, model/GA karşılaştırması ve ölçülen sentetik dayanıklılık kazanımı elde edildi.','Tek cümlelik kapanış?','Kaynak testte güçlü sınıflandırma elde ettim; bozulmaların açığa çıkardığı zayıflıkları eşit bütçeli augmentasyon deneyiyle büyük ölçüde azalttım.'),
'References':('Kaynakça','Numaralı kaynaklar yöntemlerin özgün yayınları ve kullanılan uygulama belgeleridir. pHash/ORB/RANSAC/ECC/SSIM, ResNet/ImageNet, Grad-CAM ve GA için ilgili kaynağı tanı.','Yöntemleri siz mi icat ettiniz?','Hayır. Bilinen yöntemleri veri setine uygun bir değerlendirme hattında uyguladım ve sonuçları kaydettim.'),
'Appendix A':('26 sınıflı taksonomi','Kod, parent, modalite ve güvenli etiket anlamı bu tabloda. Confusion matrix 24–26 içindeki 1–26 numaraları bu sırayı izler.','Kodun anlamını bilmiyorsan?','Bu tabloyu aç; örneğin lymph_mcl mantle cell lymphoma etiketi, cervix sınıfları hücre morfolojisi etiketleridir.'),
'Appendix B':('Kaynak veri koleksiyonları','Multi Cancer tek bir hastaneden çekilmiş homojen veri değildir; farklı kaynakların derlemesidir. Kaynak isimlerini ve organ/modality eşleşmesini burada bulursun.','Bu çeşitlilik neyi değiştirir?','Parent tanıma görsel kaynak ayrımından yararlanabilir. Sadece organ başarısıyla ayrıntılı hastalık başarısını eşitlemeyiz.'),
'Appendix C':('Kanıt dosyaları','Sabit split, model sonuçları, eğitim ve karşılaştırma kayıtlarının nerede bulunduğu listelenir. SHA-256 dosya kimliğini doğrular, tıbbi bağımsızlığı değil.','Tekrarlanabilirlik kanıtı ne?','Aynı manifest, ağırlık hash’i, kayıtlı tahminler ve yeniden üretilebilen demo sonuçları.'),
'Appendix D':('Grafiklerin yorumu','Bu ek her şeklin anlamını ve beklenen soruları açıklar. Şekil 29 aynı ham öğrenme geçmişinin ölçek farkını gösterir.','Neden eğri ders örneği gibi görünmüyor?','12 epoch ortalaması ile 250 epoch eğrisi aynı görsel yoğunlukta değildir. Ham kayıtları ve ölçüm koşullarını açıklıyoruz; grafiği beklenen şekle uydurmuyoruz.')}

FIGURES={
23:('Tüm koşullarda düşüş ve toparlanma','Yatay eksen 16 koşul; üstte accuracy, altta macro-F1 yüzdesi. Çizgiler orijinal, matched control ve robust. Temizden sonraki düşüş, aynı görüntülerin bozulmuş sürümlerindeki ölçülen değişimdir.','Neden düz bir çizgi veya sürekli azalma yok?','Koşullar farklı işlemlerdir; brightness ile JPEG arası uzaklık fiziksel bir severity aralığı değildir. Tüm sayıları tek yüzdeye indirgemiyoruz.'),
24:('Temiz confusion matrix','Satır gerçek sınıf, sütun tahmin. Hücrede adet; renk satırın 750 görüntüsüne göre oran. Toplam 19.431 doğru, 69 hata.','Koyu diagonal kusursuzluk mu?','Hayır; küçük off-diagonal sayılar büyük renk ölçeğinde zor görünür. Hata sayıları ve örnekleri ayrıca gösteriliyor.'),
25:('64 pikselde confusion ve iyileşme','Orijinal accuracy %67,5538; kontrol %74,7949; robust %94,6974. Orijinal ve robust matrisleri aynı görüntülerde; alt tablo nedensel matched kontrolü de verir.','Ne kadar gelişti?','Matched kontrol → robust farkı +19,9026 yüzde puandır. Orijinal → robust farkı farklı seçim kuralları nedeniyle tarihsel karşılaştırmadır; aynı şey değildir.'),
26:('Gri görüntüde confusion ve iyileşme','Original %55,0051; matched control %65,5282; robust %84,5487. Renksiz görüntülerde bazı sınıfların off-diagonal hataları artar.','Tam düzeldi mi?','Hayır. İyileşme +19,0205 yüzde puan/control; %84,5487 hâlâ hatalar içerir. Bu koşul en önemli kalan zayıflıklardan biridir.'),
27:('Sınıf bazlı recall','Her satır bir leaf, hücre o gerçek sınıfın 750 örneğinin ne kadarının doğru tanındığı. Temiz ve grayscale koşullarında modeller yan yana.','Neden sadece genel accuracy değil?','Ortalama iyi görünse de tek sınıf çok kötü olabilir. Recall haritası ortalamanın sakladığı sınıf çöküşünü gösterir.'),
28:('Gerçek bozulma örnekleri','Kayıtlı review panellerinden iki düzeltilen hata ve iki kalan hata açıklama amacıyla seçildi. Sonuçlar görüldükten sonraki görsel seçimdir; rastgele accuracy örneklemi değildir. Böbrek normal/çözünürlük ve MCL/JPEG toparlanır; akciğer ACA/gri ve oral SCC/gri örneklerinde robust hatası sürer.','Bunlardan başarı yüzdesi hesaplanır mı?','Hayır; açıklayıcı seçilmiş örneklerdir. Sayısal başarı her koşulun 19.500 görüntüsünden hesaplanır.'),
29:('Ham validation kaydının yakın görünümü','Sol ve sağ aynı train/validation loss kayıtları. Yakın görünüm ekseni daraltır; 6, 10, 12. epoch artışları görünür. Değerler değiştirilmez.','Grafik neden dümdüz gibi?','Az epoch ve geniş eksen küçük farkı saklayabilir. Smoothing yapılmadı; zorunlu bir zikzak şekli yoktur.')}


def old_section(number):
    match=re.search(rf'^## {number}\. .*?(?=^## |\Z)',OLD,re.M|re.S)
    return match.group(0) if match else ''


def main():
    doc=Document(REPORT)
    guide=['# Güncel DOCX için ayrıntılı Türkçe çalışma rehberi\n',
           '16 Aralık 2026. Ana belge: [İngilizce güncel DOCX](../deliverables/NNGA_Final_Report_Mehmet_Yusuf_Ocak_Erasmus_Updated.docx).\n',
           '**Sayfa eşleştirme notu:** GUI kullanılmadı ve bu ortamda başlıksız Word sayfalayıcısı bulunamadı. Bu nedenle fiziksel sayfa numaraları uydurulmadı. Aşağıdaki okuma birimleri rapordaki gerçek sırayı izler; her bölüm, alt başlık, tablo ve şekil kapsanır. Word’de başlığa/şekil numarasına göre bul. Bir bölüm bilgisayarındaki Word’de birden çok sayfaya yayılabilir.\n',
           '## Kapak ve içindekiler\n\nKapakta adın MEHMET YUSUF OCAK, Erasmus ve ders/proje kimliği bulunur. Başlık sınıflandırma, kopya denetimi ve GA çalışmasını tarif eder; klinik ürün iddiası değildir. İçindekiler sayfa numarası uydurmayan bölüm navigasyonudur. Word’ün Gezinti Bölmesi ile aynı başlıklara ulaşabilirsin.\n',
           '## 1. Rapor boyunca kullanacağın zihinsel harita\n',
           'Veri/etiket → kopya denetimi → aileleri bölmeden split → üç baseline → hata ve Grad-CAM → eşit bütçeli GA/random → kaynak bozulmaları → matched robust eğitim → aynı bozulmalarda karşılaştırma. Train öğrenir, validation seçer, test değerlendirir.\n']
    heading_keys=list(SECTIONS)
    units=[];current=None;table_no=0;pending_table_number=None
    for element in doc.element.body:
        if element.tag==qn('w:p'):
            p=Paragraph(element,doc._body);text=p.text.strip()
            if p.style.name.lower()=='heading 1' and text!='Table of Contents':
                current={'title':text,'headings':[],'captions':[],'tables':[]};units.append(current)
            elif current and p.style.name.lower().startswith('heading') and not text.startswith('Figure '):current['headings'].append(text)
            elif current and p.style.name.lower()=='caption' and text.startswith('Figure '):current['captions'].append(text)
            elif p.style.name.lower()=='caption' and text.startswith('Table '):
                pending_table_number=int(re.match(r'Table (\d+)',text)[1])
        elif element.tag==qn('w:tbl') and current:
            table_no+=1;t=Table(element,doc._body)
            if pending_table_number is not None:
                current['tables'].append((pending_table_number,[[c.text for c in r.cells] for r in t.rows]))
                pending_table_number=None
    for index,u in enumerate(units,1):
        key=next((k for k in heading_keys if u['title']==k or u['title'].startswith(k+' ') or (k.endswith('.') and u['title'].startswith(k))),None)
        values=SECTIONS.get(key,('Bölüm açıklaması','Bu bölümdeki gerçek kayıtları ve şekilleri aşağıdaki okuma haritasıyla eşleştir.','Ne gösteriliyor?','İlgili başlık ve şekil açıklamasına bak.'))
        guide += [f'## Okuma birimi {index}: {u["title"]} — {values[0]}\n',f'**Bu sayfalarda ne anlatıyoruz?** {values[1]}\n',f'**Hoca sorusu:** {values[2]}\n\n**Kısa cevap:** {values[3]}\n']
        if u['headings']:guide.append('**Rapordaki alt başlıklar:**\n\n'+'\n'.join('- '+x for x in u['headings'])+'\n')
        for caption in u['captions']:
            n=int(re.match(r'Figure (\d+)',caption)[1]);guide.append(f'### Şekil {n}\n\nİngilizce rapordaki açıklama: {caption}\n')
            if n<=22:
                match=re.search(rf'^### Şekil {n} — .*?(?=^### |\Z)',OLD,re.M|re.S)
                if match:guide.append('\n'+match.group(0).split('\n',1)[1].replace('Şekil 26','Şekil 29')+'\n')
            else:
                title,explanation,question,answer=FIGURES[n]
                guide.append(f'**Türkçe anlamı — {title}:** {explanation}\n\n**Hoca sorusu:** {question}\n\n**Cevap:** {answer}\n')
            if n in range(23,29):guide.append('**Kontrol:** temiz başarı, bozulmuş başarı ve matched kontrol karşılaştırmasını ayrı söyle. Görsel örnekten bütün veri başarısı çıkarma.\n')
        for number,rows in u['tables']:
            guide.append(f'### Bu bölümdeki tablo {number} nasıl okunur?\n\nSütunlar: '+ ' / '.join(rows[0])+'\n')
            guide.append('Aşağıdaki kayıtlar rapordaki tabloyla aynı sıradadır; yüzde, adet ve model kimliklerini karıştırma.\n')
            # Keep all table records for learning, not just a selectively favourable row.
            guide.append('\n'.join('- '+'; '.join(f'{header}: {value}' for header,value in zip(rows[0],row)) for row in rows[1:])+'\n')
            if any('Condition' in x for x in rows[0]):guide.append('**Yorum:** her satır farklı bir koşuldur; her model için aynı 19.500 test örneği vardır. Accuracy ve F1 farklı kavramlardır. Clean ile fark bozulma etkisi; control ile robust fark matched müdahale etkisidir.\n')
    guide.append('## Ayrıntılı kavram dersleri\n')
    for number in [2,3,4,5,11,12,13,14,16,17,18]:
        text=old_section(number)
        text=text.replace('## ', '### ',1).replace('Şekil 26','Şekil 29')
        # Remove historical outside-cohort examples; keep general measurement limits.
        text=re.sub(r'Dış kolon normal\s+sınıfında.*?anlamına gelmez\.','Az sayıda pozitif tahmin yüksek precision fakat düşük recall üretebilir.',text,flags=re.S)
        text=text.replace('Diğer deneylerin seçimi farklıdır: genel dayanıklılıkta temiz/stress validation F1 ortalaması,\nboya deneyinde temiz/stain-proxy ortalaması ve %98,5 temiz F1 tabanı kullanıldı. Bunları','Genel dayanıklılıkta temiz/stress validation F1 ortalaması ve %98,5 temiz F1 tabanı kullanıldı. Bunu')
        guide.append(text+'\n')
    guide.append('''## Bozulma deneyini sıfırdan anlatma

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
''')
    text='\n'.join(guide)
    for old,new in [('](model_results/','](../research/model_results/'),('](final_report/','](../research/final_report/'),('](splits/','](../research/splits/')]:text=text.replace(old,new)
    for name in ['PRACTICAL_LEAKAGE_REDUCED_SPLIT_V1_TR.md','PROJECT_STATUS_TR.md']:
        text=text.replace(']('+name+')','](../research/'+name+')')
    OUT.write_text(text,encoding='utf-8')
    print('Guide:',OUT,'reading units:',len(units),'words:',len(OUT.read_text(encoding='utf-8').split()))


if __name__=='__main__':main()
