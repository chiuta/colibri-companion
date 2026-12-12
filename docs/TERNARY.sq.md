# Pesha ternare (TQ2_0)

Motori lexon, shumëzon, shkruan dhe prodhon tensorë ternarë: çdo peshë është −1, 0 ose +1 shumëzuar me një faktor shkalle për bllok prej 256 peshash (2 bit për peshë, 66 bajt për bllok). Lloji GGUF 35, emri `TQ2_0`.

## Çfarë ekziston

- Dekodimi, prodhimi matricor i kuantizuar dhe shkrimi GGUF.
- Një kuantizues që gjen shkallën më të mirë të çdo blloku me kërkim të saktë (të peshuar me matricën e rëndësisë, kur jepet).
- Receta `TQ2_0` e `corbul quantize`; embedding-et dhe shtresa e daljes mbeten në 6 bit.
- Teste: vajtje-ardhje, bajte dhe vlera armiqësore, si dhe një model i vogël i plotë i konvertuar, i ruajtur, i ringarkuar dhe i ekzekutuar.

## E matur

Një fije, matricë 1024 × 4096, të dhëna sintetike, AVX-512 VNNI, makinë virtuale me 2 bërthama, 12 dhjetor 2026: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. Ky është vetëm prodhimi matricor, jo tokenët në sekondë të një modeli; procesorë të tjerë do të japin shifra të tjera.

## Kufizime

- Receta është për modele të trajnuara me pesha ternare. Një model i zakonshëm i ngjeshur në tre vlera humbet pjesën më të madhe të cilësisë (gabimi relativ i logit-eve 0,63 në modelin e testit, kundrejt 0,15 për Q4_0).
- Renditja e biteve u shkrua nga përshkrimi publik i formatit dhe u verifikua vetëm me koduesin tonë; nuk u lexua asnjë skedar i bërë nga një mjet tjetër.
- Skedari i modelit të openset-llm (`PTQ1_0`) nuk mbështetet: struktura e tij nuk është e dokumentuar në faqet e lexuara.

## Dhomë e pastër

Shkruar pa lexuar kodin burimor të openset-llm, llama.cpp ose Locally Uncensored; u lexuan vetëm faqet e tyre publike.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
