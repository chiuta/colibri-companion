# Ponderi ternare (TQ2_0)

Motorul citește, înmulțește, scrie și produce tensori ternari: fiecare pondere este −1, 0 sau +1 înmulțit cu un factor de scară pe bloc de 256 de ponderi (2 biți pe pondere, 66 de octeți pe bloc). Tipul GGUF 35, numele `TQ2_0`.

## Ce există

- Decodarea, produsul matriceal cuantizat și scrierea în GGUF.
- Un cuantizor care găsește cel mai bun factor de scară al fiecărui bloc prin căutare exactă (ponderată cu matricea de importanță, când există).
- Rețeta `TQ2_0` din `corbul quantize`; încorporările și stratul de ieșire rămân la 6 biți.
- Teste: dus-întors, octeți și valori ostile și un model mic întreg convertit, salvat, reîncărcat și rulat.

## Măsurat

Un fir de execuție, matrice 1024 × 4096, date sintetice, AVX-512 VNNI, mașină virtuală cu 2 nuclee, 12 decembrie 2026: TQ2_0 0,53 ms · Q4_K 2,07 ms · Q4_0 3,57 ms · Q8_0 3,67 ms · Q2_K 4,98 ms. Este doar produsul matriceal, nu tokeni pe secundă ai unui model; pe alte procesoare cifrele vor fi altele.

## Limite

- Rețeta este pentru modele antrenate cu ponderi ternare. Un model obișnuit redus la trei valori își pierde cea mai mare parte din calitate (eroare relativă a logiților 0,63 pe modelul de test, față de 0,15 la Q4_0).
- Aranjarea biților a fost scrisă din descrierea publică a formatului și verificată doar cu propriul nostru codificator; nu a fost citit niciun fișier făcut de alt program.
- Fișierul de model al openset-llm (`PTQ1_0`) nu este acceptat: structura lui nu este documentată în paginile citite.

## Clean room

Scris fără a citi codul sursă al openset-llm, llama.cpp sau Locally Uncensored; au fost citite doar paginile lor publice.

<https://ai-tldr.dev/tools/openset-llm/> · <https://computingforgeeks.com/openset-llm-linux/> · <https://github.com/PurpleDoubleD/locally-uncensored>
