# Pharuvipena vaš sigurancia thaj zorapen

[English](CHANGES-SECURITY.md) · [Română](CHANGES-SECURITY.ro.md) · [Français](CHANGES-SECURITY.fr.md) · [Italiano](CHANGES-SECURITY.it.md) · [Español](CHANGES-SECURITY.es.md) · [Português](CHANGES-SECURITY.pt.md) · [Deutsch](CHANGES-SECURITY.de.md) · [Magyar](CHANGES-SECURITY.hu.md) · **Romani**

Aver dokumentura: [ENGINE.md](ENGINE.rom.md) · [QUICKSTART.md](QUICKSTART.rom.md)

Kada patrin phenel so arakhlas jekh adversarial kontrola le motoreski thaj le `corbul`, thaj so kerdas pe vaš kodola, te šaj te gindis dži kaj ci šaj te patives jekhe funkcijake. Si jekh lista le zoralipnaskiri thaj le limiturjengiri, na jekh sertifikati vaš sigurancia: khanči kote ni sas auditisardo katar jekh trito rig.

## Server

- **Mangipena andar aver site.** E mangipena so pharuven e stari keren verifikacija le `Origin` thaj mangen jekh JSON `Content-Type`, so jekh web patrin so dikhes na šaj te kerel te bičhavel o browseri po lokalo `corbul serve`. E browserja si ličenca numa andar e origine so ramos len le `--cors`.
- **Admin drumurja.** `/api/create`, `/api/delete`, `/models/load` thaj `/models/unload` mangen o master token. Kolen so si len API-kluči šaj hasnisaren len numa te startines o server le `--allow-admin`.
- **E garade fišierja ar e komanda-riga.** `--token-file`, `--key-file`, `--receipt-key-file` thaj e variable `CORBUL_TOKEN` thaj `CORBUL_MESH_KEY` ni mukhen e garade te dikhen pe ande lista le procesurengiri. O sade `--token`, `--key` thaj `--receipt-key` kerel buči vi akana thaj si dikhle le aver userenge le kompjuterosko.
- **Limiturja le resursenge.** `--max-kv` ni lel o mangipen kai o KV cache ovela but baro (implicito 8g); `--max-heavy` limitil e mangipena tokenize, template thaj verify so keren buči andek vakti (implicito 4); e limiturja le rate andar `--keys-file` phanden sako drom so xarčil kalkulacija; o dekoderi le bute kotorengo si linijaro; `POST /v1/quotes/verify` si les limiturja vaš o baripen le tekstosko thaj le izvorengo.
- **Jurnalurja.** O teksto le prompteskoro ni ramol pe ando jurnali te naj mangle le `--log-prompts`; `--no-log` skinel o jurnali.
- **Web interfejso.** I patrin korkori si publiko (ni garavel khanči garado); sako mangipen so kerel lel o token.
- **Limiti so ačhel:** o server vakerel sade HTTP. Phand les ko `127.0.0.1` (implicito) vaj thov TLS angla leste.

## Mesh

- Mutuali HMAC-SHA256 handshake le jekhe maškarutne kluči le minimum 8 karakterendar, jekh MAC pe sako frame, limiturja pe baripen le handshake thaj le frame.
- UDP discovery si opt-in (`--discovery`, `--discovery-port`) thaj e javapa naj maj bare sar o probe, aleske jekh worker ni šaj te hasnisarel pe sar amplifikatori.
- **Limiti so ačhel:** o trafiko si autentifikisardo, ama ni kriptisardo; o kluči si le sarenge andar o mesh; probime numa pe loopback.

## Fišierja, ladinipena thaj merge-urja

- O parsing le GGUF lel o čačo baripen le fišierosko (`parse_with_len`); o tokenizeri si kerdo le jekhe trie le limitosa pe baripen le kotorengo; e fišierja ćhinde vaj xalade delen error ande adversarial testura.
- Ladinipena: pinning le commit-SHA, limiturja pe baripen, mudaripen le redirecturenge pe sade http, anonimo `wget` fallback (o token ni del pe leske khonikor), verifikacije SHA-256.
- E merge-urja ni džan palal symlinkurja thaj ni ramon pe palpale jekh avri-fišieri te naj mangle le `--overwrite`; e formurja thaj e raftura si verifikisarde angla o ramipen.
- E dekoderi le imagengere phenen `Limits` angla te del pe memorija thaj limitin o baripen le deflate; o genipen le WAV si les limiturja vaš fišierja so keren kaštipen.

## Dekodipen thaj verifikacija

- O dekodipen le grammar, le regular expression thaj le JSON-schema si les bugeturja vaš buči; o quote lock si linijaro le limiturjenca thaj phenel `limit_hit` kana jekh limiti ačhavel les.
- E receipturja si les limiturja pe baripen; e snapshoturja šaj te pecatisaren pe le jekhe HMAC le klučesa; e receipturja thaj e snapshoturja hasnisaren SHA-256 ćirdimata.
- Koreksiji so arakhlas pe ande kontrola: palpale probabiliteturja pala top-k/top-p (akana normalizisarde pale), o alias `typ_p`, o decimali vrama ande kalkulacija le numrenge, limiturja le lookahead pala o kontekst, o group score DeepSeek-V2, i exactness le batch-eski le kvantizisarde (`exact_batch`).

## So na kerdas pe vaj na verifikisardas pe

- Naj audit katar jekh trito rig, naj fuzzing kampanija maj dur andar e adversarial testura le repozitorjoske, naj penetration test le `corbul serve`.
- `ToolStream::push` šaj te skanil pale but drom peskoro buffer (kvadratiko ande lungimata le avri-tekstosko dži ko `--max-tokens`).
- O `GrammarCache` si, ama o CLI ni hasnisarel les dži akana.
- E licence le dependencijengere si verifikisarde angluno drom le `cargo-deny` ko commit b496ba5.
- E CI workflows ni startisardine khonikor; e drumurja le kodosko vaš ARM, macOS thaj Windows ni sas startisarde kote.
