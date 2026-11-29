# Pachetura le kontekstosko

Hasnisar pale e buči kerdi pe jekh teksto kana ašel pale ande jekh aver prompt (numa le motorea corbul; clean-room, originalo kodo).

Jekh prefix cache lel numa kana o teksto so si le but thana ačhel angle. Jekh *pachet* si o KV cache le jekhe tekstosko kerdo korkoro thaj ćhido pe jekh raftu (semnisardo, rakhipen le snapshoturengo le LRU limitaha).

`compose` thol e pachetura jekh palal jekh: e riga si kopirisarde thaj lengere čabi si rotisarde le diferencijasa le than (exakto), pale o začetko sakone paluneskero pachet si pale kalkulisardo ande bare prozorja dži kaj o merimo pharuvipen le rigengo tikjol tela jekh tolerancija. O phučipen si sakodrom kalkulisardo nevo.

`tolerance = 0` pale kalkulil sa thaj si jekh le jekh le pherdo prefill. E modelja le layerencar le prozorea so ćirdon pe, e cache so si čhivde avri vaj e cache le akseleratorengere si refuzisarde thaj irin pe ke jekh normalo prefill.

Naj exakto dži kaj te ovel reparisardo: jekh stari le riga thode andre phenel `is_exact() == false` thaj khonikor ni ramol pe pe disko.

Limiturja: o motori colibri le JustVugg ni šaj te exportil cache, vaš kodo kada kerel buči numa le corbul. Probime pe tikne sintetike modelja; i kvaliteta pe čače modelja dži akana ni merisardi.

## Linija de komande

`corbul packs MODEL --session DIR --pack FILE… --question TEXT [--tolerance 0.02] [--probe 8] [--max-new 64] [--check]` thol sako fišieri pe raftu jekhvar, pale del javapi le pachetenca rakhle ande sako ordine. `--check` vi startil jekh pherdo prefill thaj sikavel i diferencija le skorosko thaj o vakti vaš sakone.

## Server

`corbul serve MODEL --packs DIR [--packs-cap 2g]` thol `POST /v1/packs/complete` le `{"packs": [text, …], "question": "…", "max_tokens": 64, "tolerance": 0.02, "probe": 8}`. O javapi si les `text`, `usage` thaj jekh objekto `packs` (save teksturja sas dži akana pe raftu, riga kopirisarde, pale kalkulisarde, nevo thaj rakhle, thaj o pharuvipen merisardo ande sako phandipen). Kompletipen greedy le uje tekstosa; bi chat template.

## Ande Colibri Companion

Kana si o dokumenturja phundrade, thav tik pe *Hasnisar pale i buči anglunri*. Sako kotor arakhlo si jekh pachet le nav le izvoreskoro (na le rangoskoro), vaš kodo o isto kotor si hasnisardo pale sar te avel o ordine. Trebul te si corbul startisardo le `--packs`; le sako aver motori o setari ni dikhlol pe thaj kerel buči o normalo chat. O javapi avel sasto, na lav pe lav.
