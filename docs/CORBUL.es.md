# Ejecutar archivos GGUF con corbul

Colibri solo importa las familias de modelos que implementa (Qwen3.x, DeepSeek, GLM, Mistral-Large, MiMo y alguna más). Un GGUF de otra familia, Gemma por ejemplo, no se importa. Colibri Companion prueba entonces su propio motor, **corbul**, que lee el `.gguf` directamente.

- En *Mis modelos → Cargar modelos GGUF desde una carpeta* cada archivo tiene el botón *Ejecutar con corbul* (aparece cuando `corbul` está junto a la aplicación o en el PATH; los archivos de versión lo incluyen).
- Cuando una importación falla, el mensaje nombra el archivo, su arquitectura declarada y las últimas líneas del registro, y se prueba corbul automáticamente.
- corbul responde en la dirección fijada en Ajustes (`server_url`, por defecto `http://127.0.0.1:8000`), de modo que CartaColibri y otros programas que miran ahí pueden verlo; si ese puerto está ocupado, usa otro y la aplicación lo avisa. Espera medio segundo a que el modelo anterior libere el puerto. El estante de paquetes de contexto está en la carpeta de datos de la aplicación (véase CONTEXT-PACKS). Se detiene cuando detienes el modelo, inicias otro o cierras la aplicación. El registro se ve con *Mostrar el registro*.
- *Motor para archivos .gguf* (ventana Modelos y Ajustes): corbul (propio, directo) o colibri (nativo, convierte primero). corbul es el predeterminado si está instalado; *Convertir y usar* usa siempre colibri, y un `.gguf` de una familia que corbul no implementa va a colibri aunque se elija corbul. *Ejecutar con corbul* también inicia una carpeta de modelo safetensors.
- *Recomendados para el motor corbul* tiene un botón de descarga por modelo (requiere Python 3.10 o posterior): trae los archivos listados en el repositorio de Hugging Face del modelo a `<carpeta de modelos>/<propietario>__<nombre>`, comprueba el espacio libre, muestra el progreso, se puede cancelar, reanuda un archivo a medio escribir y comprueba los tamaños con la lista del repositorio. Los repositorios restringidos que exigen iniciar sesión se señalan, no se eluden. Probado solo contra un servidor de pruebas local, no contra Hugging Face mismo.
- *Elegir carpeta…* (junto al campo de la carpeta de archivo, y *Elegir…* junto a Ajustes > Modelos) abre el diálogo de carpetas del propio sistema (PowerShell en Windows, `osascript` en macOS, `zenity` o `kdialog` en Linux); si no hay ninguno, se te avisa y pegar la ruta sigue funcionando. *Cargar modelos desde una carpeta* examina las carpetas añadidas y las de dentro y lista cada `.gguf` y carpeta de modelo. No probado en un escritorio real.
- Límites: corbul es más lento que colibri en modelos muy grandes, sin streaming de expertos desde disco, y admite las familias de su propio motor; si no puede cargar el archivo, el mensaje dice por qué.

## Imágenes, sonido, i-quants, RoBERTa (alpha.24)
Se activan a mano con `corbul serve`: `--mmproj PROYECTOR.gguf` permite imágenes en los mensajes (`image_url`, solo URI `data:`); `--whisper CARPETA` sirve `POST /v1/audio/transcriptions` (solo WAV); los archivos i-quant (IQ1–IQ3) se ejecutan en la CPU; las carpetas RoBERTa/XLM-RoBERTa funcionan con `--encoder`. Comprobado solo en modelos sintéticos pequeños y vectores de referencia, nunca con un archivo real.

## Leer rápido una pregunta larga (alpha.27)

Gemma 4 lee la pregunta en trozos de hasta 256 tokens: cada matriz de pesos se lee una vez por trozo y no una vez por token. Escribir la respuesta sigue siendo un token cada vez. Novedad de alpha.27: ante una pregunta larga la aplicación prueba la tarjeta gráfica y el procesador en los primeros trozos, se queda con el más rápido y apaga la tarjeta si su respuesta difiere de la del procesador; `CORBUL_PREFILL_DEVICE=gpu` o `=cpu` fuerza un lado. Cuánto más rápido es en un ordenador real aún no se ha medido.

```
corbul bench model.gguf --prompt-tokens 32,128,512
```

`corbul bench` mide la velocidad de lectura y escritura de un modelo en este ordenador. Envía su salida junto con un informe sobre la velocidad.

Tras una pregunta larga (768 tokens o más), corbul guarda el estado del modelo en la carpeta `state` de los datos de la aplicación (o en `--state-dir` / `CORBUL_STATE_DIR`; límite 2 GB, `--state-max`). Una pregunta nueva sobre el mismo texto parte de ahí en lugar de releerlo, incluso tras reiniciar. Solo Gemma 4 puede hacerlo. Los archivos solo los puede leer su propietario y derivan de tu texto: borra la carpeta para eliminarlos. Un punto de control solo se guarda si leer hasta él tardó al menos 5 segundos (`--state-min-secs`), para que los textos rápidos no llenen el disco.
