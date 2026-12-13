# CLAUDE.md

Instrucciones para Claude (y cualquier colaborador) en este repositorio.

## Qué es

App web docente y de investigación para analizar registros de sismógrafo de voladuras:
frecuencia dominante (FFT), frecuencia principal (técnica del semiperiodo), PPV y criterio
de daños según UNE 22381 y DIN 4150-3. Amplía el script original `blasting_frecuency.py`.
Autor: Fernando García Bastante (CINTECX, Universidade de Vigo).

## Idioma y estilo

- Todo en **español**: interfaz, mensajes, README, comentarios, commits y PR.
- Números en formato es-ES en la interfaz (coma decimal, punto de miles: 1.234,56 Hz).
  Las pruebas leen los resultados con ese formato (`num()` y `tol()` en `tests/conftest.py`).
- Terminología: frecuencia **dominante** = la de mayor energía del espectro (FFT);
  frecuencia **principal** = la del semiciclo de la PPV (semiperiodo). No las confundas.
- Mensajes de commit breves, en español, que digan qué cambia.
- Trabaja en una rama y abre un pull request; no hagas push directo a `main`.

## Arquitectura (no romper)

- **Un solo fichero, `index.html`**, con HTML, CSS y JavaScript puro, sin paso de
  compilación. Debe abrirse con doble clic. Únicos recursos externos permitidos
  (lo comprueba `test_estatico.py`): Google Fonts y jsPDF 2.5.1 de cdnjs, que solo se
  carga al generar el informe PDF.
- El **núcleo de cálculo** va entre `/*CORE-START*/` y `/*CORE-END*/`. Las pruebas lo
  extraen y cargan aparte con las funciones de `CORE_NAMES` (`tests/conftest.py`).
  Si añades o renombras una función del núcleo, actualiza `CORE_NAMES`.
- Sin `console.log`, `debugger`, `alert`, `confirm`, `prompt` ni `window.print` en el JS.
- `blasting_frecuency.py` es el script original. `tests/ref_script.py` copia literalmente
  su lógica como referencia: no lo "arregles"; la app debe reproducirla.
- Los umbrales de las normas son una referencia docente: cualquier cambio debe citar la
  norma y su edición (en el README figura UNE 22381:1993 y DIN 4150-3).

## Pruebas

```bash
pip install -r tests/requirements.txt
python -m playwright install chromium     # o: export CHROME=/ruta/a/chrome
pytest -q tests                           # 310 pruebas, ~4 min
```

- Requiere también `node` (sintaxis JS) y `pdfinfo`/`pdftotext` (`poppler-utils`).
- Sin acceso a cdnjs: `npm i jspdf@2.5.1` y `JSPDF=/ruta/a/jspdf.umd.min.js`.
- Ejecuta las pruebas antes de proponer cualquier cambio en `index.html`. El CI
  (`.github/workflows/pruebas.yml`) las repite en cada pull request.
- Cada cálculo se contrasta con numpy/scipy o con `ref_script.py`. Si añades una
  función o un cálculo, añade su prueba en el fichero que corresponda
  (`test_core.py` cálculo, `test_ui.py` interfaz, `test_descargas.py` CSV y PDF).
- Al cambiar el número de pruebas, actualiza la tabla de «Pruebas automáticas» del README.

## Documentación y publicación

- `README.md`: mantener el aviso de **uso docente y de investigación** (no sustituye un
  estudio conforme a norma ni el software certificado del sismógrafo). Las figuras de
  `docs/img/` se generan con la propia app; regenéralas si cambia la interfaz de forma visible.
- `CITATION.cff`: al publicar una versión, actualizar `version`, `date-released` y el DOI
  de la versión. El DOI común de Zenodo (badge del README) no cambia.
- Repositorio relacionado: Vibration_Attenuation_Law_Bootstrap (ley de propagación).
