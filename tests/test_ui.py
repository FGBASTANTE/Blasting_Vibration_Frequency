# -*- coding: utf-8 -*-
"""Bloque 2 · Interfaz de extremo a extremo en Chromium."""
import itertools, math, re, time
import numpy as np
import pytest
from conftest import make_app, num, tol, CORE, CORE_NAMES
import ref_script as ref

FIGS = ['fWave', 'fSpec', 'fHalf', 'fBb', 'fBt', 'fCrit', 'fSpg', 'fV', 'fD', 'fA', 'fPsv', 'fEn']


def kpis(a):
    return {k: a.text('#' + k) for k in ('kFd', 'kFp', 'kPpv', 'kVer')}


def assert_dibujado(a):
    c = {x['id']: x for x in a.canvases()}
    assert sorted(c) == sorted(FIGS)
    vacios = [k for k, v in c.items() if v['w'] == 0 or v['ink'] < 50]
    assert not vacios, f'gráficos vacíos: {vacios}'


def test_carga_inicial(app):
    k = kpis(app)
    assert all(v != '—' for v in k.values()), k
    assert_dibujado(app)
    assert app.pg.title() == 'Frecuencia de vibración en voladuras'


# ---------------------------------------------------------------- matriz de combinaciones
COMB = [(s, m, w, p) for s, m in itertools.product(['syn:seq', 'syn:mono', 'syn:low', 'ex1', 'ex2'], ['exact', 'imp'])
        for w, p in ([('rect', 1), ('hann', 8)] if m == 'imp' else [('rect', 4)])]


@pytest.mark.parametrize('src,modo,win,pad', COMB, ids=['-'.join(map(str, c)) for c in COMB])
def test_matriz_fuentes_y_modos(app, src, modo, win, pad):
    s, _, preset = src.partition(':')
    app.set('#src', s)
    if preset:
        app.set('#synP', preset)
    app.mode(modo)
    if modo == 'imp':
        app.set('#oWin', win)
        app.set('#oPad', pad)
    k = kpis(app)
    assert k['kPpv'] != '—' and k['kFp'] != '—', k
    assert_dibujado(app)
    assert app.pg.is_hidden('#pImp') == (modo == 'exact')
    assert app.pg.is_hidden('#lgRaw') == (modo == 'exact')
    assert app.pg.is_disabled('#sr') == (s in ('ex1', 'ex2'))


@pytest.mark.parametrize('n', [1, 2])
def test_ejemplos_coinciden_con_el_script(app, n):
    app.set('#src', f'ex{n}')
    app.mode('exact')
    x = ref.ejemplo(n)
    fd = ref.fourier_freq(x, 2048)[0]
    fp, ppv, *_ = ref.crossings_freq(x, 2048)
    assert app.val('#kFd') == pytest.approx(fd, abs=tol(app.text('#kFd')))
    assert app.val('#kFp') == pytest.approx(fp, abs=tol(app.text('#kFp')))
    assert app.val('#kPpv') == pytest.approx(ppv, abs=tol(app.text('#kPpv')))


@pytest.mark.parametrize('u,factor', [('cm', 10), ('m', 1000), ('in', 25.4)])
def test_unidades(app, u, factor):
    base = {k: app.val('#' + k) for k in ('kFd', 'kFp', 'kPpv')}
    app.set('#un', u)
    assert app.val('#kPpv') == pytest.approx(base['kPpv'] * factor, rel=2e-3)
    assert app.val('#kFd') == pytest.approx(base['kFd'], abs=0.01)
    assert app.val('#kFp') == pytest.approx(base['kFp'], abs=0.01)


@pytest.mark.parametrize('sr', [1024, 4096])
def test_muestreo_sintetica(app, sr):
    app.set('#synN', 0)
    fp0 = app.val('#kFp')
    app.set('#sr', sr)
    assert app.val('#kFp') == pytest.approx(fp0, rel=0.03)


def test_presets_y_edicion_de_componentes(app):
    filas = lambda: app.pg.locator('#synB tr').count()
    for p, n, dur in [('seq', 7, '0.6'), ('mono', 1, '0.4'), ('low', 3, '1.2')]:
        app.set('#synP', p)
        assert filas() == n and app.pg.input_value('#synD') == dur
    app.pg.click('#synAdd'); app.settle()
    assert filas() == 4
    antes = app.text('#kPpv')
    app.pg.fill('#synB tr:nth-child(1) input[data-j="0"]', '40'); app.settle()
    assert app.text('#kPpv') != antes
    while filas():
        app.pg.click('#synB tr:first-child button'); app.pg.wait_for_timeout(50)
    app.settle()
    assert filas() == 0


def test_senal_nula(app):
    """Sin componentes y sin ruido: la señal es idénticamente cero."""
    app.set('#synN', 0)
    while app.pg.locator('#synB tr').count():
        app.pg.click('#synB tr:first-child button'); app.pg.wait_for_timeout(50)
    app.settle()
    for modo in ('exact', 'imp'):
        app.mode(modo)
        assert app.val('#kPpv') == 0
        info = app.text('#enI')
        assert 'NaN' not in info and not re.search(r't₅ = -', info), info
        assert 'NaN' not in app.text('#bInfo') + app.text('#psvI') + app.text('#fftI')


def test_senal_constante_csv(app):
    app.set('#src', 'csv')
    app.pg.fill('#csvT', '\n'.join(['Time,Channel: 1'] + [f'{i/1000:.3f},2.5' for i in range(500)]))
    app.settle()
    app.mode('exact')
    assert app.val('#kFd') == 0
    assert 'NaN' not in app.text('#hcI') + app.text('#enI')


# ---------------------------------------------------------------- lectura de ficheros
def ficheros_csv():
    t = np.arange(1500) / 2000
    v = 4 * np.sin(2 * np.pi * 30 * t) * np.exp(-6 * t)
    w = -2 * np.sin(2 * np.pi * 12 * t) * np.exp(-3 * t)
    coma = 'Time,Channel: 1,Channel: 2\n' + '\n'.join(f'{a:.6f},{b:.6f},{c:.6f}' for a, b, c in zip(t, v, w))
    pyc = 'Tiempo;Canal 1;Canal 2\n' + '\n'.join(f'{a:.6f};{b:.6f};{c:.6f}'.replace('.', ',') for a, b, c in zip(t, v, w))
    tab = 'Time\tChannel: 1\tChannel: 2\r\n' + '\r\n'.join(f'{a:.6f}\t{b:.6f}\t{c:.6f}' for a, b, c in zip(t, v, w))
    meta = 'Sismógrafo X-100\nNº serie: 1234\nFecha: 07/12/2026\n\n' + coma
    sin_cab = '\n'.join(f'{b:.6f}' for b in v)
    comillas = '"Time","Channel: 1"\n' + '\n'.join(f'"{a:.6f}","{b:.6f}"' for a, b in zip(t, v))
    basura = coma.replace('\n0.000500,', '\nerror,lectura,\n0.000500,', 1) + '\nfin del registro'
    return [('coma', coma, 2000, 2), ('punto_y_coma_decimal_coma', pyc, 2000, 2), ('tabulador_crlf', tab, 2000, 2),
            ('metadatos_previos', meta, 2000, 2), ('sin_cabecera', sin_cab, None, 1), ('comillas', comillas, 2000, 1),
            ('filas_no_numericas', basura, 2000, 2)], v


CSVS, V_REF = ficheros_csv()


@pytest.mark.parametrize('nombre,txt,sr,ncan', CSVS, ids=[c[0] for c in CSVS])
def test_lectura_csv(app, nombre, txt, sr, ncan):
    app.set('#src', 'csv')
    if sr is None:
        app.set('#sr', 2000)
    app.pg.fill('#csvT', txt)
    app.settle()
    app.mode('exact')
    opts = app.pg.eval_on_selector_all('#csvC option', 'o=>o.map(x=>x.textContent)')
    assert len(opts) == ncan, opts
    assert not any(re.fullmatch(r'(?i)time|tiempo', o) for o in opts)
    if sr:
        assert f'{sr} Hz' in app.text('#csvI') and app.pg.input_value('#sr') == str(sr)
    fd = ref.fourier_freq(V_REF, 2000)[0]
    fp, ppv, *_ = ref.crossings_freq(V_REF, 2000)
    assert app.val('#kFd') == pytest.approx(fd, abs=tol(app.text('#kFd')))
    assert app.val('#kFp') == pytest.approx(fp, abs=tol(app.text('#kFp')))
    assert app.val('#kPpv') == pytest.approx(ppv, abs=tol(app.text('#kPpv')))


def test_csv_con_ceros_con_signo(app):
    """Exportación redondeada con '0.000' y '-0.000' (caso que también rompe el script original)."""
    t = np.arange(1200) / 2000
    v = 2 * np.sin(2 * np.pi * 25 * t) * np.exp(-5 * t)
    v[np.abs(v) < 0.05] = 0
    lineas = [f'{a:.6f},{b:.3f}' for a, b in zip(t, v)]
    lineas = [l.replace(',0.000', ',-0.000') if i % 2 else l for i, l in enumerate(lineas)]
    app.set('#src', 'csv')
    app.pg.fill('#csvT', 'Time,Channel: 1\n' + '\n'.join(lineas)); app.settle()
    for modo in ('exact', 'imp'):
        app.mode(modo)
        assert 'NaN' not in app.text('#hcI') + app.text('#kFp') + app.text('#hcB')
    assert app.val('#kFp') == pytest.approx(25, rel=0.15)


def test_csv_vacio_o_invalido(app):
    app.set('#src', 'csv')
    for txt in ['', 'hola\nmundo', 'a;b\nc;d']:
        app.pg.fill('#csvT', txt); app.settle()
        assert app.pg.locator('#csvC option').count() == 0
    app.pg.fill('#csvT', 'Time,Channel: 1\n0,1\n0.001,2\n0.002,-1'); app.settle()
    assert app.text('#kPpv') == '—'


def test_csv_cabecera_maliciosa_se_escapa(app):
    app.set('#src', 'csv')
    cab = '<img src=x onerror=window.__x=1>'
    app.pg.fill('#csvT', f'Time,{cab}\n' + '\n'.join(f'{i/1000},{math.sin(i/5)}' for i in range(300)))
    app.settle()
    assert app.pg.eval_on_selector('#csvC option', 'o=>o.textContent') == cab
    assert app.pg.evaluate('window.__x') is None


@pytest.mark.parametrize('segundos', [60, 120])
def test_registro_largo(browser, tmp_path, segundos):
    a = make_app(browser)
    try:
        fs = 2048
        n = segundos * fs
        t = np.arange(n) / fs
        v = 5 * np.sin(2 * np.pi * 25 * t) * np.exp(-0.2 * t) + 0.05 * np.random.default_rng(0).normal(size=n)
        f = tmp_path / 'largo.csv'
        f.write_text('Time,Channel: 1\n' + '\n'.join(f'{a:.6f},{b:.5f}' for a, b in zip(t, v)))
        a.set('#src', 'csv')
        corto = tmp_path / 'corto.csv'
        corto.write_text('Time,Channel: 1\n' + '\n'.join(f'{a:.6f},{b:.5f}' for a, b in zip(t[:500], v)))
        a.pg.set_input_files('#csvF', str(corto))
        a.settle()
        assert a.pg.input_value('#csvT') == corto.read_text()
        t0 = time.time()
        a.pg.set_input_files('#csvF', str(f))
        a.settle()
        dur = time.time() - t0
        assert a.text('#kPpv') != '—'
        assert a.errors == [], a.errors
        assert dur < 20, f'análisis lento: {dur:.1f} s'
        # el fichero largo se analiza entero, pero no se copia en el cuadro de texto
        assert f'{n} filas' in a.text('#csvI') and 'fichero largo' in a.text('#csvI')
        assert a.pg.input_value('#csvT') == ''
    finally:
        a.pg.context.close()


# ---------------------------------------------------------------- interacción con gráficos
def test_zoom_y_lectura_de_cursor(app):
    cv = app.pg.locator('#fWave canvas')
    cv.scroll_into_view_if_needed()
    b = cv.bounding_box()
    img0 = cv.evaluate('c=>c.toDataURL()')
    app.pg.mouse.move(b['x'] + 200, b['y'] + 150)
    assert app.pg.is_visible('#fWave .rd') and 't (ms)' in app.text('#fWave .rd')
    app.pg.mouse.down(); app.pg.mouse.move(b['x'] + 420, b['y'] + 150, steps=5); app.pg.mouse.up()
    assert cv.evaluate('c=>c.toDataURL()') != img0
    app.pg.mouse.dblclick(b['x'] + 300, b['y'] + 150)
    assert cv.evaluate('c=>c.toDataURL()') == img0


def test_herramienta_de_bandas(app):
    app.pg.click('#bFp'); app.settle()
    assert float(app.pg.input_value('#bFc')) == pytest.approx(app.val('#kFp'), abs=0.01)
    app.pg.click('#bFd'); app.settle()
    assert float(app.pg.input_value('#bFc')) == pytest.approx(app.val('#kFd'), abs=0.01)
    app.pg.locator('#fBb canvas').scroll_into_view_if_needed()
    b = app.pg.locator('#fBb canvas').bounding_box()
    app.pg.mouse.click(b['x'] + b['width'] * 0.55, b['y'] + b['height'] * 0.6); app.settle()
    fc = float(app.pg.input_value('#bFc'))
    assert min(abs(fc - 1000 * 2 ** (j / 3)) for j in range(-40, 10)) < 0.006, fc
    app.pg.fill('#bFc', '7'); app.settle()
    assert 'Aviso' in app.text('#bInfo')
    app.set('#bW', '1')
    assert 'Aviso' not in app.text('#bInfo')
    assert app.val('#bPpv') > 0


def test_criterio_de_danos(app):
    C = app.pg
    for norma, tipos in (('une', 3), ('din', 3)):
        app.set('#nrm', norma)
        assert C.locator('#typ option').count() == tipos
        for tipo in range(1, tipos + 1):
            app.set('#typ', tipo)
            fp, ppv = app.val('#kFp'), app.val('#kPpv')
            lim = C.evaluate(f'()=>{{{CORE};return lim("{norma}",{tipo},{fp})}}')
            assert app.val('#kVer') == pytest.approx(100 * ppv / lim, abs=1.0)
            assert ('supera' in app.text('#kVerT')) == (ppv / lim > 1)
    app.set('#thr', 100)
    assert app.text('#vW') == app.text('#vP')


def test_tabla_de_semiciclos_limitada(app):
    app.set('#synN', 60)
    app.set('#synD', 3)
    app.mode('exact')
    assert app.pg.locator('#hcB tr').count() <= 400
    assert 'se muestran 400' in app.text('#hcI')


# ---------------------------------------------------------------- tema, tamaños y accesibilidad
def test_tema_oscuro(browser):
    a = make_app(browser, theme='dark')
    try:
        a.set('#fmx', 170)
        claro = a.pg.evaluate("""()=>{const c=document.querySelector('#fWave canvas'),d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
            let n=0;for(let i=0;i<d.length;i+=4)if(d[i+3]>200&&d[i]>170&&d[i+1]>170&&d[i+2]>170)n++;return n}""")
        assert claro > 100, 'en tema oscuro los textos del gráfico deberían ser claros'
        bg = a.pg.evaluate('getComputedStyle(document.body).backgroundColor')
        assert bg in ('rgb(18, 22, 25)',), bg
        assert a.errors == []
    finally:
        a.pg.context.close()


@pytest.mark.parametrize('ancho', [360, 390, 768, 1024])
def test_sin_desbordamiento_horizontal(browser, ancho):
    a = make_app(browser, viewport=(ancho, 800))
    try:
        assert a.pg.evaluate('document.documentElement.scrollWidth') <= ancho
        assert_dibujado(a)
        assert a.errors == []
    finally:
        a.pg.context.close()


def test_botones_copiar(browser):
    a = make_app(browser, init_script="Object.defineProperty(navigator,'clipboard',{value:{writeText:async t=>{window.__clip=t}}})")
    try:
        a.pg.click('#cpH'); a.pg.wait_for_timeout(100)
        clip = a.pg.evaluate('window.__clip').split('\n')
        nsemi = int(re.search(r'(\d+) semiciclos', a.text('#hcI')).group(1))
        assert clip[0] == 'n;t_ms;semiperiodo_ms;f_Hz;ppv_mm_s' and len(clip) == nsemi + 1
        a.pg.click('#cpS'); a.pg.wait_for_timeout(100)
        s = a.pg.evaluate('window.__clip')
        assert 'PPV (mm/s);' in s and 'Semiperiodo' in s and a.text('#cpM') == 'Resumen copiado.'
    finally:
        a.pg.context.close()


def test_ids_unicos_y_controles_etiquetados(app):
    dup = app.pg.evaluate("()=>{const c={};document.querySelectorAll('[id]').forEach(e=>c[e.id]=(c[e.id]||0)+1);return Object.keys(c).filter(k=>c[k]>1)}")
    assert dup == []
    sin = app.pg.evaluate("""()=>[...document.querySelectorAll('input,select,textarea,button')].filter(e=>
        !(e.closest('label')||e.getAttribute('aria-label')||(e.tagName==='BUTTON'&&e.textContent.trim()))).map(e=>e.id||e.outerHTML.slice(0,60))""")
    assert sin == []
    assert app.pg.get_attribute('html', 'lang') == 'es'


def test_iconos(app):
    r = app.pg.evaluate("""async()=>{const o=[];for(const l of document.querySelectorAll('link[rel=icon],link[rel=apple-touch-icon]')){
        const i=new Image();i.src=l.href;await i.decode().then(()=>o.push(i.naturalWidth),()=>o.push(0))}return o}""")
    assert len(r) == 2 and all(r)
