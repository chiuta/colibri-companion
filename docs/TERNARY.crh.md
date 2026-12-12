# Üçlük ağırlıqlar (TQ2_0)

Motor üçlük tenzorlarnı oquy, çoğalta, yaza ve yarata: er bir ağırlıq −1, 0 ya da +1 olıp, 256 ağırlıqlı blok başına bir ölçek faktorına çoğaltıla (ağırlıq başına 2 bit, blok başına 66 bayt). GGUF türü 35, adı `TQ2_0`.

## Ne bar

- Dekodlama, kvantlanğan matritsa çoğaltması ve GGUF'qa yazuv.
- Er bloknıñ eñ yahşı ölçegini tam qıdıruvnen tapqan kvantlayıcı (berilgen olsa, emiyet matritsasınen ölçengen).
- `corbul quantize` buyruğınıñ `TQ2_0` retsepti; embeddingler ve çıqış qatlamı 6 bitte qala.
- Testler: barıp-kelüv çevirüvi, duşman baytlar ve qıymetler, em de çevirilgen, saqlanğan, kene yüklengen ve çalıştırılğan bütün bir kiçik model.

## Ölçengen

Bir aqım, 1024 × 4096 matritsa, sintetik malümat, AVX-512 VNNI, 2 çekirdekli virtual maşina, 2026 senesi dekabrniñ 12-si: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. Bu tek matritsa çoğaltmasıdır, modelniñ saniyede tokenleri degil; başqa protsessorlarda raqamlar başqa olur.

## Sıñırlar

- Retsept üçlük ağırlıqlarnen ögretilgen modeller içündir. Üç qıymetke sıqıştırılğan adiy model keyfiyetiniñ çoqusını ğayıp ete (test modelinde logitlerniñ nisbiy hatası 0,63, Q4_0 içün 0,15).
- Bitlerniñ tertibi formatnıñ açıq tarifine köre yazıldı ve tek öz kodlayıcımıznen teşkerildi; başqa aletnen yapılğan iç bir fayl oqulmadı.
- openset-llm model faylı (`PTQ1_0`) desteklenmey: onıñ qurulışı oqulğan saifelerde vesiqalanmağan.

## Temiz oda

openset-llm, llama.cpp ya da Locally Uncensored menba kodu oqulmadan yazıldı; tek olarnıñ açıq saifeleri oquldı.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
