# Paketa konteksti

Ripërdor punën e bërë mbi një tekst kur ai shfaqet përsëri brenda një kërkese tjetër (vetëm motori corbul; clean-room, kod origjinal).

Një cache prefiksi funksionon vetëm kur teksti i përbashkët vjen i pari. Një *paketë* është cache KV e një teksti të llogaritur më vete dhe e mbajtur në një raft (depo fotografish e nënshkruar, me kufi LRU).

`compose` vendos paketat njëra pas tjetrës: rreshtat kopjohen dhe çelësat e tyre rrotullohen sipas diferencës së pozicionit (e saktë), pastaj fillimi i çdo pakete të mëvonshme rillogaritet në dritare që rriten, derisa ndryshimi i matur i rreshtave bie nën një tolerancë. Pyetja llogaritet gjithmonë nga e para.

`tolerance = 0` rillogarit gjithçka dhe është e barabartë me një prefill të plotë. Modelet me shtresa me dritare rrëshqitëse, cache të nxjerra jashtë ose cache të përshpejtuesve refuzohen dhe kthehen te një prefill i zakonshëm.

Jo e saktë derisa të riparohet: një gjendje me rreshta të zhvendosur raporton `is_exact() == false` dhe nuk shkruhet kurrë në disk.

Kufizime: motori colibri i JustVugg nuk mund të eksportojë cache, ndaj kjo funksionon vetëm me corbul. Provuar me modele të vogla sintetike; cilësia me modele realë nuk është matur ende.

## Linja e komandave

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` vendos në raft çdo skedar një herë, pastaj përgjigjet duke përdorur paketat e ruajtura në çdo renditje. `--check` ekzekuton edhe një prefill të plotë dhe printon diferencën e rezultatit dhe kohën e secilit.

## Serveri

`corbul serve MODEL --packs DIR [--packs-cap 2g]` shton `POST /v1/packs/complete` me `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. Përgjigja ka `text`, `usage` dhe një objekt `packs` (cilët tekste ishin vënë tashmë në raft, rreshta të kopjuar, të rillogaritur, të rinj dhe të ruajtur, dhe ndryshimi i matur në çdo bashkim). Plotësim lakmitar me tekst të thjeshtë; pa shabllon bisede.

## Në Colibri Companion

Me dokumentet të ndezura, shëno *Reuse earlier work*. Çdo pasazh i marrë bëhet një paketë e etiketuar sipas burimit të tij (jo sipas renditjes), ndaj i njëjti pasazh ripërdoret cilado qoftë renditja. Kërkon corbul të nisur me `--packs`; me çdo motor tjetër cilësimi shpërfillet dhe zhvillohet biseda e zakonshme. Përgjigjja vjen e plotë, jo fjalë për fjalë.
