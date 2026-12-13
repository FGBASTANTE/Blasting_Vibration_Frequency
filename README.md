<p align="center">
  <img src="docs/img/logo.svg" width="112" alt="Icono de la app: semiciclo entre dos cruces por cero sobre barras de espectro">
</p>

<h1 align="center">Frecuencia de vibración en voladuras</h1>

<p align="center"><b>Herramienta docente y de investigación</b> · FFT · técnica del semiperiodo · PPV · criterios UNE 22381 y DIN 4150-3</p>

<p align="center">Fernando García Bastante · <a href="https://orcid.org/0000-0003-1974-1549">ORCID 0000-0003-1974-1549</a><br>
CINTECX, Universidade de Vigo · GESSMin · Escola de Enxeñaría de Minas e Enerxía</p>

<p align="center"><a href="https://doi.org/10.5281/zenodo.25018208"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25018208.svg" alt="DOI 10.5281/zenodo.25018208"></a></p>

Aplicación web interactiva para la **docencia** y la **investigación** en el análisis de frecuencia de registros de vibración del terreno producidos por voladuras. Reproduce los cálculos del script [`blasting_frecuency.py`](https://github.com/FGBASTANTE/Blasting_Vibration_Frequency) y los amplía con preprocesado de la señal, criterios de prevención de daños y análisis complementarios, todo con representación gráfica.

<p align="center">
  <img src="docs/img/vista-general.png" width="900" alt="Vista general de la app: resultados principales y registro de velocidad"><br>
  <sub>Vista general: frecuencia dominante, frecuencia principal, PPV y criterio de daño sobre el registro de velocidad. Todas las figuras de este documento se han generado con la propia app y la señal sintética de voladura secuenciada (datos de demostración), en modo mejorado.</sub>
</p>

**Uso:** descargar `index.html` de este repositorio y abrirlo en un navegador actual. No requiere instalación ni servidor. Solo el informe PDF necesita conexión a internet, para cargar la librería jsPDF desde cdnjs.

**Contenido del repositorio:**

| Fichero | Descripción |
|---|---|
| `index.html` | App interactiva (un único fichero HTML con todo el código). |
| `blasting_frecuency.py` | Script original en Python (FFT y técnica del semiperiodo). |
| `tests/` | Batería de pruebas automáticas (pytest + Playwright). |
| `docs/img/` | Logo y figuras de este documento. |
| `README.md` | Este documento. |
| `CITATION.cff` | Datos para citar el repositorio (GitHub los muestra en «Cite this repository»). |
| `CLAUDE.md` | Convenciones del proyecto para Claude y otros colaboradores. |
| `.github/workflows/` | Ejecución automática de las pruebas en cada pull request (GitHub Actions). |
| `LICENSE` | Licencia MIT. |

## Carácter docente e investigador

**Docencia.** La app es material de apoyo en asignaturas de voladuras, vibraciones y tratamiento de señales. Permite ver cómo influye cada decisión de cálculo (método, filtro, ventana, resolución) en la frecuencia y en la evaluación del riesgo de daños. La sección «Actividades propuestas» recoge ejercicios para el aula.

**Investigación.** La app permite:

- comparar sobre un mismo registro los estimadores de frecuencia (FFT, semiperiodo, centroide espectral, frecuencias equivalentes y máximo del espectro de respuesta) y analizar por qué divergen;
- estudiar la sensibilidad de la frecuencia, la PPV y la evaluación del daño a las decisiones de procesado: filtros, ventana, relleno de ceros, resolución y ancho de banda;
- reanalizar registros de sismógrafo con un procesado documentado: el informe PDF recoge los parámetros y los resultados, y los cálculos están verificados con 310 pruebas automáticas frente a numpy, scipy y el script original;
- obtener la PPV de cada registro para ajustar la ley de propagación de vibraciones con la app del repositorio relacionado (véase «Repositorio relacionado»);
- citar la versión exacta empleada (véase «Cómo citar»).

Hoy procesa un registro y una componente cada vez (véase «Limitaciones»).

**En ambos usos:**

- Los resultados **no sustituyen** un estudio de vibraciones conforme a norma, el software certificado del sismógrafo ni el criterio de un técnico competente.
- Los umbrales de las normas se incluyen como **referencia**. Hay que contrastarlos con la edición vigente de cada norma.
- Las señales sintéticas son de demostración y no representan ningún registro real.

## Funcionamiento

<p align="center">
  <img src="docs/img/flujo.svg" width="900" alt="Diagrama: señal, preprocesado, tres métodos de análisis y salidas"><br>
  <sub>Flujo de cálculo. El preprocesado solo se aplica en el modo mejorado.</sub>
</p>

### 1. Fuente de la señal

| Fuente | Descripción |
|---|---|
| Sintética | Suma de componentes `A·sin(2πf(t−t₀))·e^(−b(t−t₀))` para t ≥ t₀, con ruido gaussiano opcional (semilla fija para que sea reproducible). Incluye presets: voladura secuenciada, barreno único y onda superficial de baja frecuencia. Las componentes se pueden editar, añadir y quitar. |
| Ejemplo 1 del script | Onda amortiguada de 10 Hz, 0,4 s, fs = 2048 Hz. |
| Ejemplo 2 del script | 10 Hz durante 0,2 s seguida de 30 Hz durante 0,2 s. Muestra la diferencia entre la frecuencia dominante y la principal. |
| Fichero del sismógrafo | CSV o TXT con separador coma, punto y coma (admite coma decimal) o tabulador, y cabecera opcional. Admite el formato del script (`Time`, `Channel: 1…6`). Si hay columna de tiempo, el muestreo se calcula a partir de ella. Se puede cargar el fichero o pegar los datos. |

Las unidades de entrada (mm/s, cm/s, m/s, in/s) se convierten internamente a mm/s.

### 2. Modo de análisis

- **Réplica exacta del script.** Analiza la señal tal como llega, sin preprocesar. Hace la FFT de las N muestras sin ventana y busca el máximo con f ≥ 0, incluido 0 Hz. Reproduce `crossings_freq` paso a paso: recorte de ceros, marcador inicial, cruces por cambio de signo y `freq[pos−1]`. Se ha comprobado que da los mismos valores que el script con numpy en los dos ejemplos.
- **Análisis mejorado.** Aplica el preprocesado y las técnicas descritas más abajo. La FFT resta siempre la media y toma el mayor máximo local, de modo que 0 Hz queda excluida. Si la PPV cae en el semiciclo inicial, que está incompleto, la frecuencia principal se estima con el cuarto de periodo entre el pico y el primer cruce; el script tomaría en ese caso el último semiciclo del registro (`freq[−1]`), y la réplica exacta mantiene ese comportamiento con un aviso.

### 3. Resultados y gráficas

<p align="center">
  <img src="docs/img/registro.png" width="860" alt="Registro de velocidad con cruces por cero y PPV de cada semiciclo"><br>
  <sub>Registro de velocidad: cruces por cero (+), PPV de cada semiciclo (×) y semiciclo de la PPV sombreado. En gris discontinuo, la señal original antes del preprocesado.</sub>
</p>

- **Registro de velocidad.** Muestra los cruces por cero (+), la PPV de cada semiciclo (×, dibujada en su cruce inicial, como en el script) y el semiciclo que contiene la PPV, sombreado. Se amplía arrastrando con el ratón y se restablece con doble clic.
- **Método 1, FFT.** Espectro |X(f)|, tabla de picos, resolución Δf y centroide espectral.
- **Método 2, semiperiodo.** Diagrama frecuencia–ppv de los semiciclos y tabla copiable.
- **Comparación de estimaciones.** Escala logarítmica con todas las estimaciones de frecuencia.
- **PPV por bandas.** Velocidad pico de la señal filtrada en cada banda de 1/3 de octava o de octava, y registro filtrado de la banda elegida.
- **Criterio de daños.** Par (f, PPV) frente a las curvas de la UNE 22381 o la DIN 4150-3.
- **Análisis complementarios.** Espectrograma, velocidad, desplazamiento y aceleración, espectro de respuesta y energía acumulada.

<p align="center">
  <img src="docs/img/estimaciones.png" width="860" alt="Todas las estimaciones de frecuencia sobre una escala logarítmica"><br>
  <sub>Comparación de estimaciones: en un registro con varias llegadas, cada método da una frecuencia distinta (de 10 a 52 Hz en este ejemplo).</sub>
</p>

### 4. Descargas

- **Datos simulados (CSV).** Solo aparece con señales sintéticas o con los ejemplos. El fichero usa el formato que lee el script (`Time,Channel: 1`, punto decimal, separador coma), así que se puede analizar también con `blasting_frecuency.py`:
  ```python
  import pandas as pd
  df_x = pd.read_csv('senal_sintetica_2048Hz.csv', sep=",")
  data = df_x['Channel: 1']
  ```
- **Informe PDF.** Lo genera el navegador e incluye: los parámetros de la señal y del preprocesado, los resultados principales, todas las gráficas en su estado actual (también la ampliación que se esté viendo), las tablas de picos y de semiciclos, las estimaciones de frecuencia, la PPV por bandas, la evaluación del criterio de daños y las notas de cálculo.

<p align="center">
  <img src="docs/img/informe-pdf.png" width="900" alt="Primeras cuatro páginas del informe PDF"><br>
  <sub>Primeras páginas del informe PDF generado por la app.</sub>
</p>

## Métodos de cálculo

### Frecuencia dominante (FFT)

Es la frecuencia de mayor magnitud en el espectro de Fourier de todo el registro, es decir, la que concentra más energía. La resolución espectral es

  Δf = f_s / N = 1 / T  (T: duración del registro).

Ejemplo: con 0,4 s de registro, Δf ≈ 2,5 Hz. En el ejemplo 1 el pico cae en 9,99 Hz porque 10 Hz no coincide exactamente con ninguna muestra del espectro.

<p align="center">
  <img src="docs/img/fft.png" width="860" alt="Espectro de Fourier con la frecuencia dominante y la principal marcadas, y tabla de picos"><br>
  <sub>Espectro |X(f)| y tabla de picos. La frecuencia dominante (azul, 20,0 Hz) no coincide con la principal (rojo discontinuo, 23,2 Hz).</sub>
</p>

### Frecuencia principal (semiperiodo)

1. Se localizan los cambios de signo de la señal.
2. El instante exacto de cada cruce se obtiene por **interpolación lineal** entre las dos muestras que lo rodean:
   c = i − v_i / (v_{i+1} − v_i)
3. Cada semiciclo, entre dos cruces consecutivos, da f = f_s / (2·(c_{j+1} − c_j)) y su pico |v|.
4. La frecuencia principal es la del semiciclo que contiene la PPV.

<p align="center">
  <img src="docs/img/semiperiodo.png" width="860" alt="Diagrama frecuencia–ppv de los semiciclos y tabla de semiciclos"><br>
  <sub>Cada punto es un semiciclo (frecuencia, ppv). En rojo, el que contiene la PPV; la línea azul marca la frecuencia dominante de la FFT.</sub>
</p>

La FFT pondera todo el registro; el semiperiodo describe solo el instante de la PPV. Cuando el registro mezcla llegadas de distinta frecuencia, las dos estimaciones divergen, y ver esa diferencia es uno de los objetivos didácticos de la app.

## Herramientas de tratamiento de señal

### Eliminación de la media

Resta el valor medio del registro. Elimina el desplazamiento de cero del sensor, que en la FFT aparece como un pico en 0 Hz y en la réplica exacta puede quedar como «frecuencia dominante».

### Filtros paso alto y paso bajo (Butterworth)

Son filtros Butterworth de 2º orden (biquad, Q = 1/√2) aplicados **en ida y vuelta** (*filtfilt*):

- **Fase cero.** No desplazan la señal en el tiempo. Así no se alteran ni la posición de la PPV ni los cruces por cero, algo imprescindible para el método del semiperiodo.
- La doble pasada duplica el orden efectivo: atenuación de unos 24 dB/octava y −6 dB en la frecuencia de corte.
- **Paso alto** (por defecto 2 Hz): elimina derivas y componentes casi continuas. Es necesario para integrar la velocidad y obtener el desplazamiento.
- **Paso bajo** (por defecto 200 Hz): reduce el ruido de alta frecuencia, que crea cruces por cero espurios con frecuencias aparentes muy altas. No corrige el *aliasing*: eso depende del filtro antialias del sismógrafo.
- En los extremos del registro aparecen transitorios de borde. Si la PPV está muy cerca del inicio o del final, conviene comparar con la señal sin filtrar, que se dibuja en gris.

<p align="center">
  <img src="docs/img/filtrado.png" width="860" alt="Señal original y señal filtrada en los primeros 300 ms"><br>
  <sub>Primeros 300 ms ampliados: señal original (gris discontinuo) y señal analizada tras quitar la media y filtrar (rojo). Los cruces por cero y la PPV no se desplazan en el tiempo.</sub>
</p>

La banda útil habitual de los sismógrafos de voladuras está entre unos 2 Hz y 250 Hz. Filtrar dentro de esa banda no debería cambiar mucho la PPV. Si la cambia, es señal de que había ruido o deriva importantes.

### Ventana: rectangular (por defecto) o de Hann

La ventana rectangular deja la señal como está. La de Hann la multiplica antes de la FFT por

  w[n] = 0,5 − 0,5·cos(2πn/(N−1)).

- **Reduce la fuga espectral.** La FFT trata el registro como si fuera periódico, y un corte brusco reparte energía por frecuencias vecinas. El primer lóbulo lateral baja de −13 dB (rectangular) a −31 dB (Hann).
- A cambio, el lóbulo principal se ensancha: dos picos muy próximos se separan peor.
- **Atenúa los extremos del registro, y en voladuras eso puede cambiar el resultado.** Las llegadas directas de los barrenos suelen estar al principio del registro y la ventana les resta peso; las ondas lentas que duran hasta el final ganan importancia relativa. En la señal sintética de voladura secuenciada, la frecuencia dominante pasa de unos 20 Hz (rectangular) a 7,1 Hz (Hann).
- Un registro de voladura empieza y termina en reposo, así que no tiene el corte brusco que la ventana pretende suavizar. Por eso la app usa la **ventana rectangular por defecto**. La de Hann es útil en registros que se cortan con vibración todavía presente.

<p align="center">
  <img src="docs/img/ventana.png" width="900" alt="Espectro del mismo registro con ventana rectangular y con ventana de Hann"><br>
  <sub>El mismo registro con las dos ventanas: la frecuencia dominante pasa de 20,0 Hz (rectangular) a 7,1 Hz (Hann), porque Hann resta peso a las llegadas del principio del registro.</sub>
</p>

### Relleno de ceros

La señal se prolonga con ceros hasta 2ⁿ × (1, 2, 4 u 8) muestras. Así se obtiene un espectro con más puntos (un Δf de cálculo más fino), que equivale a interpolar el espectro original.

**No aumenta la resolución real**: dos frecuencias separadas menos de ≈ 1/T siguen sin poder distinguirse. Lo que mejora es la localización del pico.

### Interpolación parabólica del pico

**Objetivo:** estimar la frecuencia del pico del espectro con más precisión que la separación entre sus muestras (Δf). El máximo real casi nunca coincide con una muestra del espectro. La app ajusta una parábola a la muestra máxima y a sus dos vecinas, y toma su vértice como frecuencia del pico. Combinada con el relleno de ceros, el error queda muy por debajo de Δf.

Para saber más:

- J. O. Smith III, *Spectral Audio Signal Processing*, CCRMA, Universidad de Stanford, apartado [«Quadratic Interpolation of Spectral Peaks»](https://ccrma.stanford.edu/~jos/sasp/Quadratic_Interpolation_Spectral_Peaks.html). Libro en línea de acceso libre.
- E. Jacobsen y P. Kootsookos, «Fast, Accurate Frequency Estimators», *IEEE Signal Processing Magazine*, vol. 24, n.º 3, 2007, pp. 123–125.

### Interpolación lineal en los cruces por cero

La precisión del método del semiperiodo depende de cuántas muestras tenga cada semiciclo. A 2048 Hz, un semiciclo de 100 Hz tiene unas 10 muestras, y sin interpolar el error de frecuencia podría llegar al 10 %. La interpolación lineal lo reduce mucho mientras la señal sea casi lineal cerca del cruce.

## PPV por bandas de frecuencia

**El espectro de la FFT no da una velocidad pico.** |X(f)| mide cuánta sinusoide de frecuencia f hay en el conjunto del registro. Con 2|X|/N se obtiene una amplitud *media*, que en un transitorio es muy inferior al pico local. Además, la FFT no conserva el instante de cada suceso, que queda repartido en la fase. Por eso la frecuencia dominante no lleva asociada una PPV.

Para asociar una velocidad pico a una frecuencia, la app:

1. Filtra la señal en una banda (1/3 de octava u octava) centrada en la frecuencia elegida. Usa un filtro ideal en el dominio de la frecuencia: ganancia unidad dentro de la banda, transiciones suaves en coseno y fase cero.
2. Vuelve al dominio del tiempo y toma el pico de la señal filtrada: la **PPV de banda**.
3. Calcula también la fracción de la energía del registro asignada a la banda. Las fracciones de todas las bandas suman el 100 %.

<p align="center">
  <img src="docs/img/bandas.png" width="860" alt="PPV de cada banda de tercio de octava y señal filtrada en la banda seleccionada"><br>
  <sub>Arriba, PPV de cada banda de 1/3 de octava (en rojo, la banda de la frecuencia dominante). Abajo, la señal filtrada en esa banda: su pico es de 3,2 mm/s, frente a una PPV del registro de 11,0 mm/s.</sub>
</p>

Las bandas son complementarias: la suma de todas reconstruye la señal. Sin embargo, **el pico de la suma no es la suma de los picos**, porque los máximos de cada banda ocurren en instantes distintos. Ninguna PPV de banda coincide con la PPV del registro.

**Límite de resolución.** Una banda solo se separa bien si su ancho supera la resolución del registro, 1/T (unos 1,7 Hz para 0,6 s). Las bandas de 1/3 de octava por debajo de unos 8–10 Hz son demasiado estrechas para registros cortos: el pico de banda se subestima y la app lo avisa. En ese caso conviene usar bandas de octava.

## Interpretación del espectrograma

El espectrograma (transformada de Fourier de tiempo corto, STFT) divide el registro en ventanas de Hann de `nw` muestras, con un avance de nw/8 (solape del 87,5 %), y calcula el espectro de cada una. Se representa en dB respecto al máximo, con un rango de 60 dB.

- **Eje horizontal:** tiempo (centro de cada ventana). **Eje vertical:** frecuencia. **Color:** energía, de azul oscuro (baja) a amarillo (alta).
- **Compromiso tiempo–frecuencia:** Δf ≈ f_s/nw y Δt ≈ nw/f_s. No se pueden afinar ambos a la vez.

| nw (a 2048 Hz) | Δf | Duración de la ventana |
|---|---|---|
| 64 | 32 Hz | 31 ms |
| 128 | 16 Hz | 62 ms |
| 256 | 8 Hz | 125 ms |
| 512 | 4 Hz | 250 ms |

<p align="center">
  <img src="docs/img/espectrograma.png" width="860" alt="Espectrograma del registro con la PPV marcada"><br>
  <sub>Espectrograma con ventana de 128 muestras: la energía de las llegadas de los barrenos se concentra por debajo de 50 Hz y antes de unos 170 ms; después solo queda energía en la banda baja (onda de 7 Hz).</sub>
</p>

**Cómo leer los patrones habituales:**

- **Manchas sucesivas en una banda de frecuencia:** llegadas de barrenos o cargas por retardo. Con una ventana más corta que el intervalo entre retardos se distinguen una a una.
- **Banda baja que aparece más tarde y dura más:** ondas superficiales (tipo Rayleigh), de menor frecuencia y más peligrosas para las estructuras. Es la causa típica de que la frecuencia dominante FFT sea más baja que la principal.
- **Frecuencia que disminuye con el tiempo:** dispersión de las ondas al propagarse, o amortiguamiento del terreno o de la estructura.
- **Línea horizontal constante en todo el registro:** ruido eléctrico (50 Hz y armónicos) o resonancia del anclaje del geófono o de la propia estructura.
- **Franja vertical de banda ancha:** evento impulsivo (golpe, disparo del sensor o acoplamiento de la onda aérea).
- Los primeros y los últimos nw/2 instantes no quedan cubiertos por ninguna ventana completa.

## Análisis complementarios

- **Desplazamiento:** integración trapezoidal de la velocidad, con media eliminada y corrección lineal de la deriva. **Aceleración:** diferencias centrales. Se muestran PPD (mm) y PPA (mm/s² y g).
- **Frecuencias equivalentes:** PPV/(2π·PPD) y PPA/(2π·PPV). Son exactas para una sinusoide pura y orientativas en registros reales.
- **Espectro de respuesta en pseudovelocidad:** respuesta máxima de un oscilador de un grado de libertad con amortiguamiento ξ (5 % por defecto), excitado en la base con la aceleración del registro, PSV = ω·u_máx. Se calcula con el método de Newmark de aceleración media y 1 s de vibración libre añadido al final. Indica qué frecuencias propias de estructura se amplifican; el cociente PSV/PPV es la amplificación.
- **Energía acumulada y duración significativa:** integral normalizada de v². La duración significativa es el intervalo entre el 5 % y el 95 % de la energía.
- **Centroide espectral** (ponderado por la potencia) y **frecuencia media** (ponderada por la amplitud).

<p align="center">
  <img src="docs/img/vda.png" width="900" alt="Velocidad, desplazamiento y aceleración del registro"><br>
  <sub>Velocidad, desplazamiento y aceleración obtenidos del mismo registro.</sub>
</p>

<p align="center">
  <img src="docs/img/respuesta-energia.png" width="900" alt="Espectro de respuesta en pseudovelocidad y energía acumulada"><br>
  <sub>Izquierda: espectro de respuesta (ξ = 5 %); la línea discontinua es la PPV. Derecha: energía acumulada, con la duración significativa sombreada.</sub>
</p>

## Criterios de prevención de daños (referencia)

**UNE 22381:1993** (velocidad pico en mm/s; desplazamiento en mm en el tramo intermedio):

| Tipo de estructura | 2–15 Hz | 15–75 Hz | > 75 Hz |
|---|---|---|---|
| I · Industriales, resistentes | 20 mm/s | 0,212 mm | 100 mm/s |
| II · Viviendas, oficinas | 9 mm/s | 0,095 mm | 45 mm/s |
| III · Sensibles, monumentos | 4 mm/s | 0,042 mm | 20 mm/s |

**DIN 4150-3** (cimentación, vibración de corta duración, mm/s; interpolación lineal entre tramos):

| Línea | < 10 Hz | 10–50 Hz | 50–100 Hz |
|---|---|---|---|
| 1 · Comerciales e industriales | 20 | 20 → 40 | 40 → 50 |
| 2 · Viviendas | 5 | 5 → 15 | 15 → 20 |
| 3 · Especialmente sensibles | 3 | 3 → 8 | 8 → 10 |

Se evalúa la frecuencia principal y, de forma más exigente, cada semiciclo cuya ppv supere un porcentaje de la PPV que se puede ajustar.

<p align="center">
  <img src="docs/img/criterio.png" width="900" alt="Par frecuencia–PPV frente a los umbrales de la UNE 22381"><br>
  <sub>Criterio UNE 22381, tipo II: la frecuencia principal queda al 80 % del umbral y el peor semiciclo, al 89 %. El rombo azul es el par (frecuencia dominante, PPV), que se muestra pero no se evalúa.</sub>
</p>

## Actividades propuestas

1. **Dominante frente a principal.** Con el ejemplo 2, explicar por qué la FFT y el semiperiodo coinciden o difieren. Después, con el preset de voladura secuenciada, aumentar la amplitud de la componente de 7 Hz y observar cuándo cambia la frecuencia dominante.
2. **Resolución.** Con el ejemplo 1 en modo réplica, justificar el valor de 9,99 Hz a partir de Δf. Pasar al modo mejorado y comparar el resultado sin relleno de ceros y con relleno ×8.
3. **Componente continua.** Sumar una constante a una señal (con el CSV descargado) y analizarla en modo réplica. Explicar el pico en 0 Hz y cómo lo resuelve la eliminación de la media.
4. **Ruido y cruces espurios.** Subir el ruido sintético al 10 % y ver cómo aparecen semiciclos de alta frecuencia. Probar después el filtro paso bajo y el umbral de semiciclos relevantes.
5. **Espectrograma.** Con la voladura secuenciada, buscar la ventana STFT que separa las llegadas de cada barreno (intervalo de 25 ms) y relacionarla con el compromiso Δt·Δf.
6. **PPV y frecuencia dominante.** Explicar por qué la amplitud 2|X|/N a la frecuencia dominante no coincide con la PPV de banda ni con la PPV del registro. Comparar el pico de banda a 7 Hz con bandas de 1/3 de octava y de octava, y relacionar el resultado con 1/T.
7. **Ventana.** Comparar la frecuencia dominante con ventana rectangular y de Hann en la voladura secuenciada, y explicar la diferencia con el espectrograma.
8. **Riesgo estructural.** Comparar la evaluación UNE y DIN de un mismo registro y relacionarla con el máximo del espectro de respuesta.

## Limitaciones

- Se analiza una sola componente cada vez. No se calcula la velocidad resultante (vectorial) de tres componentes.
- Los filtros son de 2º orden por pasada. Para trabajos profesionales se recomiendan los filtros y la instrumentación especificados en la norma aplicable.
- La integración para obtener el desplazamiento es sensible a la deriva y al filtro paso alto elegido.
- Los resultados no se exportan todavía en un formato reprocesable (CSV o JSON); el informe PDF recoge los parámetros y los resultados.
- Los cálculos se ejecutan en el navegador; los ficheros cargados no se envían a ningún servidor.

## Pruebas automáticas

La carpeta `tests/` contiene 310 pruebas que se ejecutan en Chromium con Playwright:

| Fichero | Pruebas | Qué comprueba |
|---|---|---|
| `test_core.py` | 247 | Cálculos de la app frente a numpy y scipy, y frente a la lógica de `blasting_frecuency.py` (copiada literalmente en `ref_script.py`): FFT, semiperiodo, filtros, espectro de respuesta, umbrales de las normas y PPV por bandas. |
| `test_ui.py` | 50 | Interfaz completa: todas las combinaciones de fuente y modo, lectura de distintos formatos de CSV, registros largos, gráficos, criterio de daños, tema oscuro y pantallas estrechas. |
| `test_descargas.py` | 9 | CSV de datos simulados (compatible con el script) e informe PDF. |
| `test_estatico.py` | 4 | Sintaxis JavaScript, estructura del HTML y recursos externos. |

Ejecución, desde la raíz del repositorio:

```bash
pip install -r tests/requirements.txt
python -m playwright install chromium
pytest -q tests
```

Requisitos adicionales: `node` (comprobación de sintaxis) y `pdfinfo`/`pdftotext` (paquete `poppler-utils`). El test del informe PDF carga jsPDF de cdnjs; sin conexión, se puede usar una copia local con `npm i jspdf@2.5.1`. Para usar un Chrome o Chromium propio en lugar del de Playwright, indique su ruta en la variable `CHROME`. La ejecución completa tarda unos 4 minutos. GitHub Actions repite todas las pruebas en cada pull request y en cada cambio de `main` (`.github/workflows/pruebas.yml`).

## Repositorio relacionado

[**Vibration_Attenuation_Law_Bootstrap**](https://github.com/FGBASTANTE/Vibration_Attenuation_Law_Bootstrap) es una app del mismo autor que ajusta la ley de propagación de vibraciones, PPV = K·(D/W^β)^−α, a partir de registros de campo. Calcula los límites superiores de predicción y de tolerancia, por teoría normal y por bootstrap, y con ellos la carga máxima por ventana de tiempo a cada distancia o la distancia mínima para una carga dada.

Las dos apps cubren pasos sucesivos del estudio de vibraciones:

| Esta app | Ley de propagación |
|---|---|
| Analiza cada registro: PPV, frecuencia principal y dominante, y criterio de daño. | Relaciona la PPV de muchos registros con la distancia D y la carga por ventana de tiempo W. |

La PPV de cada registro obtenida aquí, junto con su distancia y su carga, forma una fila `D, W, PPV` de la tabla que lee la app de la ley de propagación (formato descrito en su README). Con la ley ajustada se predice la PPV en un punto; con esta app se analizan la frecuencia asociada y el criterio de daño.

## Cómo citar

Si utiliza este software en un trabajo docente o de investigación, cítelo con los datos de [`CITATION.cff`](CITATION.cff). GitHub los ofrece en formato APA y BibTeX con el botón «Cite this repository» de la columna derecha.

> García Bastante, F. (2026). *Frecuencia de vibración en voladuras: herramienta docente y de investigación (Blasting_Vibration_Frequency)* (versión 1.0.1) [Software]. Zenodo. https://doi.org/10.5281/zenodo.25018209

Para citar el software sin fijar una versión, use el DOI común a todas las versiones, que resuelve siempre a la última: [10.5281/zenodo.25018208](https://doi.org/10.5281/zenodo.25018208).

```bibtex
@software{garcia_bastante_2026,
  author    = {García Bastante, Fernando},
  title     = {Frecuencia de vibración en voladuras: herramienta docente y de investigación (Blasting\_Vibration\_Frequency)},
  version   = {1.0.1},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25018209},
  url       = {https://doi.org/10.5281/zenodo.25018209}
}
```

## Licencia

MIT, como el repositorio original.
