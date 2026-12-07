# -*- coding: utf-8 -*-
"""Bloque 3 · Descarga de datos simulados e informe PDF."""
import re, subprocess
import numpy as np
import pandas as pd
import pytest
from conftest import make_app, num, tol
import ref_script as ref

MOCK_OK = """window.claude={use:async n=>n==='downloads'?{save:async r=>{window.__saved={filename:r.filename,
  kind:typeof r.data==='string'?'string':(r.data&&r.data.constructor&&r.data.constructor.name),size:r.data.length??r.data.size};return{status:'saved'}}}:null}"""
MOCK_DECLINE = "window.claude={use:async n=>({save:async r=>{throw {code:'declined',message:'no'}}})}"
MOCK_NULL = "window.claude={use:async n=>null}"


def descargar(a, boton, timeout=30000):
    with a.pg.expect_download(timeout=timeout) as d:
        a.pg.click(boton)
    return d.value


@pytest.mark.parametrize('src', ['syn', 'ex1', 'ex2'])
def test_csv_simulado_formato_y_valores(browser, tmp_path, src):
    a = make_app(browser)
    try:
        a.set('#src', src)
        a.mode('exact')
        d = descargar(a, '#dlCsv')
        f = tmp_path / d.suggested_filename
        d.save_as(f)
        assert re.fullmatch(r'(senal_sintetica|ejemplo1_script|ejemplo2_script)_\d+Hz\.csv', d.suggested_filename)
        df = pd.read_csv(f, sep=',')                      # mismo código que el script
        assert list(df.columns) == ['Time', 'Channel: 1']
        sr = int(re.search(r'_(\d+)Hz', d.suggested_filename).group(1))
        assert np.allclose(np.diff(df['Time']), 1 / sr, atol=1e-6)
        data = df['Channel: 1'].to_numpy()
        if src != 'syn':
            assert np.allclose(data, ref.ejemplo(int(src[-1])), atol=1e-9)
        # el script original, aplicado al fichero descargado, da lo mismo que la app
        assert a.val('#kFd') == pytest.approx(ref.fourier_freq(data, sr)[0], abs=tol(a.text('#kFd')))
        fp, ppv, *_ = ref.crossings_freq(data, sr)
        assert a.val('#kFp') == pytest.approx(fp, abs=tol(a.text('#kFp')))
        assert a.val('#kPpv') == pytest.approx(ppv, abs=tol(a.text('#kPpv')))
        # recargar el fichero en la app da los mismos resultados
        antes = [a.text(k) for k in ('#kFd', '#kFp', '#kPpv')]
        a.set('#src', 'csv')
        a.pg.set_input_files('#csvF', str(f)); a.settle()
        assert [a.text(k) for k in ('#kFd', '#kFp', '#kPpv')] == antes
        assert a.pg.is_hidden('#dlCsv')
        assert a.errors == []
    finally:
        a.pg.context.close()


@pytest.mark.parametrize('tema', [None, 'dark'])
def test_informe_pdf(browser, tmp_path, tema):
    a = make_app(browser, theme=tema)
    try:
        d = descargar(a, '#dlPdf')
        f = tmp_path / 'informe.pdf'
        d.save_as(f)
        assert re.fullmatch(r'informe_vibracion_\d{8}\.pdf', d.suggested_filename)
        info = subprocess.run(['pdfinfo', str(f)], capture_output=True, text=True).stdout
        paginas = int(re.search(r'Pages:\s+(\d+)', info).group(1))
        assert 5 <= paginas <= 8
        txt = subprocess.run(['pdftotext', '-layout', str(f), '-'], capture_output=True, text=True).stdout
        for h in ['1. Señal y parámetros', '2. Resultados principales', '3. Método 1', '4. Método 2', '5. Estimaciones',
                  '6. PPV por bandas', '7. Criterio', '8. Análisis complementarios', '9. Notas de cálculo', 'fines docentes']:
            assert h in txt, h
        for k in ('#kFd', '#kFp'):
            assert a.text(k).replace(' ', ' ') in txt.replace(' ', ' '), k
        assert '�' not in txt
        assert re.search(rf'{paginas}\s*/\s*{paginas}', txt)
        assert a.pg.get_attribute('html', 'data-theme') == tema
        assert a.errors == []
    finally:
        a.pg.context.close()


def test_pdf_sin_conexion(browser):
    a = make_app(browser, jspdf=False)
    try:
        a.pg.click('#dlPdf'); a.pg.wait_for_timeout(800)
        assert 'No se pudo cargar el generador de PDF' in a.text('#dlM')
        a.errors = [e for e in a.errors if 'ERR_FAILED' not in e and 'Failed to load resource' not in e]
        assert a.errors == []
    finally:
        a.pg.context.close()


def test_capacidad_downloads_de_claude(browser):
    a = make_app(browser, init_script=MOCK_OK)
    try:
        a.pg.click('#dlCsv'); a.pg.wait_for_timeout(300)
        s = a.pg.evaluate('window.__saved')
        assert s['filename'].endswith('.csv') and s['kind'] == 'string' and s['size'] > 1000
        assert 'guardado' in a.text('#dlM')
        a.pg.click('#dlPdf'); a.pg.wait_for_function('window.__saved&&window.__saved.filename.endsWith(".pdf")', timeout=30000)
        assert a.pg.evaluate('window.__saved.kind') == 'Blob'
        assert a.errors == []
    finally:
        a.pg.context.close()


@pytest.mark.parametrize('mock,esperado', [(MOCK_DECLINE, 'Descarga cancelada.'), (MOCK_NULL, 'no está disponible')])
def test_capacidad_downloads_rechazo(browser, mock, esperado):
    a = make_app(browser, init_script=mock)
    try:
        a.pg.click('#dlCsv'); a.pg.wait_for_timeout(300)
        assert esperado in a.text('#dlM')
        assert a.errors == []
    finally:
        a.pg.context.close()
