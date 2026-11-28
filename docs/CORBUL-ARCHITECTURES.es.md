# Modelos que corbul ejecuta y colibri no

Companion arranca **corbul**, su propio motor, para todo GGUF que colibri no puede importar. Desde alpha.18 va **directamente** allí para las familias de abajo, sin un import fallido antes.

## Qué ejecuta corbul
- **Gemma 4** (E2B, E4B, 26B-A4B con expertos, 31B), desde un `.gguf`: atención mixta deslizante y global, tamaños de cabeza por capa, claves usadas como valores en las capas globales, RoPE proporcional, K/V compartido en las últimas capas, embeddings por capa, el MLP denso junto a los expertos enrutados, límite de los logits finales.
- **GPT-2, GPT-J, GPT-NeoX/Pythia, Falcon, BLOOM, MPT**, desde un `.gguf`: LayerNorm, QKV fusionado o separado, posiciones aprendidas / rotatorias / ALiBi, residual paralelo. Probados solo con modelos sintéticos pequeños. OPT no tiene conversión GGUF.
- **DeepSeek-V2/V3 y Kimi-K2, Llama 4, Grok-1, Hunyuan-MoE, Ernie 4.5 (denso y MoE)**, desde un `.gguf`, cada uno con su propio modelo y la GPU para atención, capas densas y expertos. Escritos a partir de las arquitecturas publicadas; los nombres de tensores y claves siguen mi lectura de los conversores habituales y **no están comprobados con archivos reales**.
- **`corbul scan [CARPETA…]`** encuentra los modelos `.gguf` de un disco o carpeta e imprime, por archivo, lo que dice la cabecera (arquitectura, tamaño, cuantización, contexto, expertos, plantilla de chat, llamadas a herramientas), si corbul lo ejecuta, si cabe en la memoria y la tarjeta gráfica de este equipo y una velocidad de decodificación **estimada** en tokens/s en CPU y GPU. Los datos del archivo son exactos; las velocidades salen de un modelo de ancho de banda de memoria (el de la CPU se mide en el momento, el de la tarjeta sale de una tabla por nombre) y no son mediciones. La misma información aparece bajo cada archivo en la ventana Modelos.
- **DBRX, Phi-3.5-MoE**, desde un `.gguf` (modelo propio, expertos leídos por token). Phi-3.5-MoE usa solo los factores rope cortos, así que los contextos de más de 4096 aún no se escalan. Solo pruebas sintéticas.
- **gpt-oss (20B, 120B)**, desde un `.gguf` (incluidos expertos MXFP4): sumideros de atención, ventana deslizante, YaRN, activación de experto acotada. Probado solo con modelos sintéticos pequeños. **GraniteMoE, GLM-4.5/4.6 MoE**: también desde `.gguf`.
- **Gemma 1–3, Phi, OLMo, Granite, Cohere, InternLM2, StableLM, StarCoder2, EXAONE, Baichuan, MiniCPM, SmolLM3**, Llama y Mistral, Qwen y las demás familias con expertos que el motor ya tenía.
- **Mamba, Mamba-2, RWKV-6/7, Jamba, Bamba** (recurrentes e híbridos).

`corbul serve MODELO` responde a `/health`, `/v1/models`, `/v1/chat/completions` y `/v1/completions` (también en flujo) con la plantilla de chat del modelo, `stop`, `max_tokens`, `temperature`, `top_p`, `top_k` y `seed`. Una conversación que continúa la anterior no vuelve a leer su historial.

## Qué no hace con estos modelos
Llamadas a herramientas, salida estructurada, varias respuestas por petición, embeddings, paquetes de contexto (Companion usa entonces el chat normal), imágenes de entrada, varios modelos a la vez. Gemma 4 se lee solo de `.gguf`, no de carpetas safetensors. Un GGUF sin vocabulario propio puede usar un `tokenizer.json` colocado a su lado.

## Qué no está comprobado
Todo está probado con **modelos sintéticos pequeños** (invariantes propias: caché igual a recalcular, ventanas deslizantes, K/V compartido, enrutado, expertos cuantizados, las respuestas HTTP). **Nada se ha comparado con un archivo Gemma 4 real.** Si las respuestas de un archivo real parecen erróneas, ejecuta tú mismo `corbul serve ARCHIVO.gguf` y envía la salida; lo primero que se revisa es el patrón deslizante/global y las tablas RoPE.

## Aún no soportado
Todavía no: atención, softmax y routers de las familias con modelo propio en la GPU (siguen en la CPU; solo se envían las matrices grandes), velocidad en hardware real y HQQ con scale/zero cuantizados o `view_as_float`. Todas las demás arquitecturas listadas funcionan como modelo propio desde GGUF o una carpeta safetensors (BF16/F16/F32, FP8, MXFP4, GPTQ, AWQ), con GPU y reserva en CPU; solo pruebas sintéticas.
