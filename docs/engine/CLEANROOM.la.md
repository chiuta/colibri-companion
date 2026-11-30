# Processus clean-room

[English](CLEANROOM.md) · [Română](CLEANROOM.ro.md) · [Français](CLEANROOM.fr.md) · [Italiano](CLEANROOM.it.md) · [Español](CLEANROOM.es.md) · [Português](CLEANROOM.pt.md) · [Deutsch](CLEANROOM.de.md) · [Magyar](CLEANROOM.hu.md) · **Latina**

Nota brevis et sincera de modo quo machina in `crates/engine` et `crates/engine-cli` scripta sit, et de eo quod “clean-room” hic significat et non significat. Declaratio processus est, non opinio iuridica.

## Regulae quas secuti sumus

1. **Fontes.** Specificationes et commentationes publicae: formae fasciculorum GGUF et safetensors, campi `config.json` et `tokenizer.json` Hugging Face, descriptiones editae formarum quantizationis per blocos, norma formatorum quae decoders imaginum et soni sustinent (RFC 1950/1951, specificatio PNG, ITU T.81, descriptiones BMP et Netpbm, RIFF/WAVE), et commentationes quae singulis technis subsunt (variantes attentionis, directio MoE, Mamba, RWKV, decodificatio speculativa, H2O, StreamingLLM, SnapKV, TIES, DARE, watermarking per green-list, HNSW, BM25, ViT, CLIP, SigLIP, Whisper…).
2. **Nulla copiatio, nulla consultatio codicis fontis.** Codex fontis colibri, llama.cpp et aliarum machinarum inferentiae non apertus nec copiatus est dum machina scribebatur. Cum forma obscura esset, opus ad descriptionem publicam substitit et incertitudo in codice et in documentis scripta est.
3. **Oracula pro imitatione.** Omnis nucleus celer contra versionem scalarem simplicem prius scriptam probatur; omnis quantizator contra blocos manu computatos et circuitus ad originem; viae divisae (mesh, streaming, caches) contra viam machinae singularis, bit pro bit ubi documenta id promittunt. Pro tokenizatore etiam cum **fasciculis datorum referentiae** (fasciculi vocabulorum et successiones tokenum exspectatae) comparamus, in repositorio llama.cpp editis et ut data pura allatis: haec ingressus probationum et exitus exspectati sunt, non codex, et eventus (46 ex 46 casibus, 12 familiae) nihil de comportamento exemplarium totorum dicit.
4. **Licentiae permissivae solae.** Bibliotheca tempore cursus a `serde_json` et `memmap2` pendet. Linea imperativa nihil addit praeter bibliothecam et `serde_json`. Crate GPU `wgpu` et `pollster` sub facultate `wgpu` (ex defectu exstincta) et `naga` ad probationes addit. Licentiae cum `cargo-deny` ad commissionem b496ba5 verificatae sunt; mutationes posteriores nondum iterum verificatae sunt, itaque assertio “permissivae solae” pro illa commissione verificata est et pro arbore praesenti exspectata, non probata.
5. **Ingressus hostilis normalis est.** Magnitudines et offsets ex fasciculis lecti ante omnem allocationem verificantur, contra limitem qui valet: veram longitudinem fasciculi ubi forma id sinit (analysis GGUF longitudinem fasciculi accipit), alioquin summum documentatum (`Limits` imaginum, limites depositionum, budgeta operis grammaticae et clausurae citationum, limites fragmentorum tokenizatoris, limites apocharum et salutationis). Probationes fuzz et adversariae fasciculos truncatos et corruptos praebent et errorem, non ruinam, accipere debent. Hoc periculum minuit; non est probatio nullum ingressum panic causare posse.

## Quid hoc non asserit

- Clean-room processus est, non garantia. Exemplar quod codicem scripsit, sicut omne exemplar, in textu publico exercitatum est qui codicem apertum includere potest, et excludere non possumus quin proiecta supra memorata viderit. Ea non consuluimus, et processum visibilem facere conati sumus oracula, probationes et fontem cuiusque formulae in codice servando.
- Plures formulae (Mamba, RWKV-6/7, MLA, Jamba/Bamba, imatrix et additamenta GGUF, blocos visionis et soni) ex descriptionibus editis et ex memoria earum scriptae sunt et solum de constantia interna verificatae, quia nullum exemplar verum (checkpoint) praesto erat. Possunt in particulis a referentia differre; tractentur ut non verificatae donec aliquis ea in exemplaribus veris curret.
- Compatibilitas cum fasciculis aliarum machinarum propositum est, non factum verificatum (vide “Verificata et non verificata” in [ENGINE.md](ENGINE.la.md)).
- Declaratio codicem comprehendit, non exemplaria quae curris: exemplaria suas licentias habent.

Si locum invenis ubi machina codicem alterius nimis propinque reddit, quaeso quaestionem (issue) aperi; eum denuo scribemus.
