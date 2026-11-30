# Paketa konteksti

Ripërdorni punën e bërë mbi një tekst kur ai shfaqet sërish brenda një prompt-i tjetër (vetëm motori corbul; clean-room, kod origjinal).

Një cache prefiksi godet vetëm kur teksti i përbashkët vjen i pari. Një *paketë* është cache-i KV i një teksti të llogaritur vetëm dhe mbajtur në një raft (depo fotografish e nënshkruar, me kufi LRU).

`compose` i vë paketat njëra pas tjetrës: rreshtat kopjohen dhe çelësat e tyre rrotullohen me diferencën e pozicionit (e saktë), pastaj fillimi i çdo pakete të mëvonshme rillogaritet në dritare në rritje derisa ndryshimi i matur i rreshtave bie nën një tolerancë. Pyetja llogaritet gjithmonë nga e para.

`tolerance = 0` rillogarit gjithçka dhe barazohet me një prefill të plotë. Modelet me shtresa me dritare rrëshqitëse, cache-e të nxjerra ose cache-e përshpejtuesish refuzohen dhe kthehen te një prefill i zakonshëm.

Jo i saktë derisa të riparohet: një gjendje me rreshta të zhvendosur brenda raporton `is_exact() == false` dhe nuk shkruhet kurrë në disk.

Kufizime: motori colibri i JustVugg nuk mund t'i eksportojë cache-et, kështu që kjo punon vetëm me corbul. Testuar në modele të vogla sintetike; cilësia në modele real ende nuk është matur.

## Rreshti i komandës

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` i vë në raft të gjithë skedarët një herë, pastaj përgjigjet duke përdorur paketat e ruajtura në çdo rend. `--check` ekzekuton edhe një prefill të plotë dhe shtyp diferencën e pikëve dhe kohën e secilit.

## Serveri

`corbul serve MODEL --packs DIR [--packs-cap 2g]` shton `POST /v1/packs/complete` me `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. Përgjigjja ka `text`, `usage` dhe një objekt `packs` (cilat tekste ishin tashmë në raft, rreshta të kopjuar, të rillogaritur, të rinj dhe të ruajtur, dhe ndryshimi i matur në çdo bashkim). Plotësim i thjeshtë teksti, i lakmueshëm; pa shabllon bisede.

## Në Colibri Companion

Me dokumentet të ndezura, shënoni *Ripërdor punën e mëparshme*. Çdo pasazh i marrë bëhet një paketë e etiketuar nga burimi i tij (jo nga rangu), kështu që i njëjti pasazh ripërdoret cilido të jetë rendi. Kërkon që corbul të nisë me `--packs`; me çdo motor tjetër cilësimi shpërfillet dhe ekzekutohet bisedimi i zakonshëm. Përgjigjja mbërrin e plotë, jo fjalë për fjalë.
