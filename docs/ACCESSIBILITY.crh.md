# Erişilebilirlik

Colibri Companion mümkün olğanca çoq insan tarafından qullanılabilmek içün yapılğan. Aşağıdaki er şey üstki satırdaki **Accessibility** (yaki `Ctrl+Shift+A`) arqalı erişilebile.

🌐 **27:** Română · English · Français · Italiano · Español · Português · Deutsch · Magyar · Shqip · Български · Hrvatski · Čeština · Ελληνικά · Македонски · Polski · Romani čhib · Русский · Русиньскый · Српски · Slovenčina · Qırımtatarca · Türkçe · Українська · Esperanto · Latina · Հայերեն · ייִדיש

## Ne bar

| İhtiyac | Programma ne yapa |
| --- | --- |
| Zayıf körüv | Metin ölçüsi 80%’dan 300%’ğa qadar; yüksek kontrastlı körünüş; Atkinson Hyperlegible şrifti (SIL OFL); satırlar ve düymeler arasında daa fazla boşluq; klaviatura turğan elementniñ çevresinde qalıñ çerçeve |
| Körmemek | Interfeys AccessKit arqalı ekran oqucılarığa açıq; er cevap kompüterniñ öz sesi ile oqulabile (düyme, `Ctrl+Shift+S` yaki avtomatik) |
| Renk körmemek | Üç körünüşniñ de er yerinde yeşil/qırmızı yerine mavı/qarışıq sarı palitra |
| Qollar ve areket | 64 punktqa qadar yüksek düymeler; bütün programma yalñız klaviatura ile çalışa; sürüklemek yaki ince areket asla kerek degil Esc açıq pencereni, metin kutusından da, qapata ve hiç bir pencere ekrandan büyümey. |
| İşitüv | Programma asla ses çıqarmay ve tınlamağa asla soramay; cevap azır olğanda vazife paneli yanıp-sönebile |
| Disleksiya, diqqat, bilgi yükü | Oqulışlı şrift, daa serbest satırlar, animatsiya yoq, sade menyular ve *adiy til* cevap üslübi (qısqa cümleler, künlik sözler) |

Yedi azır ayar (zayıf körüv, körmemek, areketni idare etmek zor, disleksiya, daa kolay oquv, renk körmemek, işitüv) bir basuv ile aqılğa uyğun toplamlarnı qura; soñra er ihtiyarnı ayrıca deñiştirebilirsiñiz.

## Nasıl teşkerile

* Interfeysniñ qullanğan er metin ve fon renk çifti, üç körünüşte de ve renk körmegenler palitrası açıq yaki qapalı olğanda, 4.5 : 1 kontrastqa yetmek kerek (adiy metin içün WCAG AA). Bu bir unit sınaq (`theme::tests::every_look_is_readable`); şuña köre bunı bozğan renk deñişikligi yığuvnı muvafaqiyetsiz ete.
* Renk körmegenler palitrasındaki yahşı/yaman renkler parlaqlıqta da farqlı olmaq kerek, şuña köre kül renkte de ayırt etile.
* Sesli oquv programmasına yollanğan metin standart kiriş ile yaki ortam deñişkeni ile keçe, asla komanda satırınıñ içinde degil, şuña köre cevap asla ihtiyar olaraq añlaşılmay (unit sınaq ile teşkerildi).

## Neler **teşkerilmedi**

* Programma real ekran oqucı ile (NVDA, JAWS, Narrator, VoiceOver, Orca) sınalmadı. Erişilebilirlik ağacı egui/AccessKit’ten kele; yalñız ikonlı düymeler yaramaz aytılabile. Hesabatlar qarşılana.
* Sesli oquv Linux’ta `espeak-ng`/`espeak`/`spd-say`, macOS’ta `say` ve Windows’ta PowerShell arqalı System.Speech qullana. Yalñız komanda qurulışı sınaldı; sesniñ özü burada işitilmedi. macOS ve Windows’ta ses tili — sistemada saylanğan til.
* Ses *kirişi* operatsion sistemanıñ öz diktovkasına qaldırıldı (Windows’ta `Win+H`, macOS’ta `Fn` eki kere). Programma içinde oflayn diktovka (whisper.cpp) `ROADMAP-INTERCONNECT.md` içinde planlaştırılğan.
* Şalter erişimi ve köz izlev tarav yoq; operatsion sistema vastaları klaviatura desteginiñ üstünde çalışa.
