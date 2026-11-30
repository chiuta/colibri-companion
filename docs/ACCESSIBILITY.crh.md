# Erişilebilirlik

Colibri Companion mümkün qadar çoq insan tarafından qullanıla bilmek içün yapılğan. Aşağıdaki er şeye üst çubuqtaki **Accessibility** (yaki `Ctrl+Shift+A`) arqalı eriş.

## Neler bar

| Ihtiyaç | İlâve ne yapa |
| --- | --- |
| Zayıf körüv | Yazı büyüklügi 80% ilâ 300%; yüksek qontrastlı körünüş; Atkinson Hyperlegible yazı çeşidi (SIL OFL); satırlar ve töşmeler arasında daa çoq boşluq; klaviatura turğan ögeniñ etrafında qalın çerçeve |
| Körlik | İnterfeys AccessKit vasıtasınen ekran oquvcılarına açıla; er cevap kompyuterniñ öz sesi ile yuqarı ses ile oquluna bile (töşme, `Ctrl+Shift+S`, yaki özbaşına) |
| Renk körlügi | Üç körünişniñ barısında yeşil/qırmızı yerine mavi/portakal palitra |
| El ve areket | 64 punktqa qadar yüksek töşmeler; bütün ilâve yalıñız klaviatura ile çalışa; hiç bir vaqıt sürüklemek yaki ince areket talap etilmey. Esc açıq pencereni qapata, metin qutusından da, ve hiç bir pencere ekrandan büyük olmay. |
| Eşitüv | İlâve hiç bir ses çıqarmay ve tıñlamağa hiç bir vaqıt talap etmey; cevap azır olğanda vazife paneli yanıp-sönebile |
| Disleksiya, diqqat, bilgi yükü | Oquması kolay yazı çeşidi, daa keñ satırlar, animatsiyasız, sade menülär ve *añlaşıqlı til* cevap üslübi (qısqa cümleler, kündelik sözler) |

Yedi azır ayar (zayıf körüv, körlik, qontrol etilmegen areketler, disleksiya, kolay oquv, renk körlügi, eşitüv) bir basuv ile mantıqlı toplamlarnı qura; soñra er saylav ayrı olaraq deñiştirilebile.

## Nasıl tekşerile

* İnterfeys qullanğan er metin ve fon renk çifti, üç körünişte de ve renk körlügi palitrası açıq yaki qapalı olğanda da, 4.5 : 1 qontrastqa yetmeli (adiy metin içün WCAG AA). Bu bir birim sınavıdır (`theme::tests::every_look_is_readable`), şuña köre onı bozğan renk deñişikligi qurmanı muvafaqiyetsiz ete.
* Renk körlügi palitrasındaki yahşı/fena renkler parlaqlıqta da farq etmeli, şuña köre gri tonlarda da ayırt etile.
* Sesli oquv programmasına yollanğan metin standart kirdi yaki ortam deñişkeni ile keçe, hiç bir vaqıt komanda satırı içinde degil, şuña köre cevap hiç bir vaqıt saylav sayılmay (birim sınavı ile tekşerilgen).

## Neler tekşerilmegen

* İlâve hqiqiy ekran oquvcı ile (NVDA, JAWS, Narrator, VoiceOver, Orca) sınalmağan. Erişilebilirlik ağacı egui/AccessKit'ten kele; yalıñız nışanlı töşmeler yaramay haber etilebile. Bildirüvler memnuniyetnen qarşılana.
* Yuqarı ses ile oquv Linux'ta `espeak-ng`/`espeak`/`spd-say`'nı, macOS'ta `say`'nı ve Windows'ta PowerShell vasıtasınen System.Speech'ni qullana. Yalıñız komanda qurulışı sınalğan; sesniñ özü bu yerde eşitilmegen. macOS ve Windows'ta ses tili sistemada saylanğan tildir.
* Ses *kirdisi* işletim sistemasınıñ diktovkasına qaldırılğan (Windows `Win+H`, macOS `Fn` eki kere). İlâve içinde ofline diktovka (whisper.cpp) `ROADMAP-INTERCONNECT.md` içinde planlaştırılğan.
* Almaştırğıç-erişim ve köz-qayt etüv taramaları icra etilmegen; işletim sistemasınıñ vasıtaları klaviatura desteginiñ üstünde çalışa.
