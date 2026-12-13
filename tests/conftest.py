# -*- coding: utf-8 -*-
"""Configuración común de la batería de pruebas de la app (pytest + Playwright/Chromium).

Uso, desde la raíz del repositorio:  pytest -q tests
Variables opcionales: APP_HTML (ruta de la app), JSPDF (copia local de jsPDF 2.5.1),
CHROME (ruta de un Chrome/Chromium propio en lugar del de `playwright install chromium`).
"""
import os, re, pathlib
import pytest
from playwright.sync_api import sync_playwright

RAIZ = pathlib.Path(__file__).resolve().parent.parent
APP = pathlib.Path(os.environ.get('APP_HTML', RAIZ / 'index.html')).resolve()
# Copia local opcional de jsPDF (npm i jspdf@2.5.1); sin ella, el informe PDF la carga de cdnjs
JSPDF = pathlib.Path(os.environ.get('JSPDF', RAIZ / 'node_modules/jspdf/dist/jspdf.umd.min.js'))
HTML = APP.read_text(encoding='utf-8')
CORE = HTML.split('/*CORE-START*/')[1].split('/*CORE-END*/')[0]
CORE_NAMES = 'TAU,fft2,dft,example,biquad,filtfilt,fourier,crossings,lim,sdof,bandSetup,bandMask,bandSig'


def tol(s):
    """Media unidad del último decimal mostrado (precisión real de la pantalla)."""
    m = re.search(r'-?\d[\d.]*(?:,(\d+))?', s)
    return 0.5 * 10 ** -(len(m.group(1)) if m and m.group(1) else 0) + 1e-9


def num(s):
    """Convierte un número mostrado en formato es-ES ('1.234,56 Hz') a float."""
    m = re.search(r'-?\d[\d.]*(?:,\d+)?', s)
    if not m:
        return float('nan')
    return float(m.group(0).replace('.', '').replace(',', '.'))


@pytest.fixture(scope='session')
def pw():
    with sync_playwright() as p:
        yield p


@pytest.fixture(scope='session')
def browser(pw):
    b = pw.chromium.launch(**({'executable_path': os.environ['CHROME']} if os.environ.get('CHROME') else {}))
    yield b
    b.close()


@pytest.fixture(scope='session')
def core(browser):
    """Página en blanco con el núcleo de cálculo de la app cargado en window.C."""
    pg = browser.new_page()
    pg.set_content(f'<script>{CORE};window.C={{{CORE_NAMES}}}</script>')
    assert pg.evaluate('typeof window.C.fourier') == 'function'
    yield pg
    pg.close()


class App:
    def __init__(self, page):
        self.pg = page
        self.errors = []
        page.on('pageerror', lambda e: self.errors.append('pageerror: ' + str(e)))
        page.on('console', lambda m: self.errors.append('console: ' + m.text) if m.type == 'error' else None)

    def text(self, sel):
        return self.pg.inner_text(sel)

    def val(self, sel):
        return num(self.pg.inner_text(sel))

    def settle(self):
        """Espera a que termine el análisis (debounce de 120-400 ms) y el texto de resultados se estabilice."""
        js = "()=>['kFd','kFp','kPpv','kVer','bPpv','hcI','fftI'].map(i=>document.getElementById(i).textContent).join('|')"
        self.pg.wait_for_timeout(450)
        prev = None
        for _ in range(120):
            cur = self.pg.evaluate(js)
            if cur == prev:
                return cur
            prev = cur
            self.pg.wait_for_timeout(250)
        raise AssertionError('los resultados no se estabilizan')

    def set(self, sel, value):
        tag = self.pg.eval_on_selector(sel, 'e=>e.tagName')
        if tag == 'SELECT':
            self.pg.select_option(sel, str(value))
        else:
            self.pg.fill(sel, str(value))
            self.pg.dispatch_event(sel, 'change')
        return self.settle()

    def mode(self, m):
        self.pg.check(f'[name=md][value={m}]')
        return self.settle()

    def canvases(self):
        return self.pg.evaluate("""()=>[...document.querySelectorAll('.fig canvas')].map(c=>{
            let n=0;if(c.width&&c.height){const d=c.getContext('2d').getImageData(0,0,c.width,c.height).data;
            for(let i=3;i<d.length;i+=28)if(d[i])n++}return {id:c.parentElement.id,w:c.width,h:c.height,ink:n}})""")


def make_app(browser, init_script=None, viewport=(1280, 900), jspdf=True, theme=None):
    ctx = browser.new_context(viewport={'width': viewport[0], 'height': viewport[1]}, accept_downloads=True)
    if init_script:
        ctx.add_init_script(init_script)
    pg = ctx.new_page()
    pg.route('https://fonts.googleapis.com/**', lambda r: r.fulfill(body='', content_type='text/css'))
    if jspdf:
        if JSPDF.exists():
            lib = JSPDF.read_text()
            pg.route('https://cdnjs.cloudflare.com/**', lambda r: r.fulfill(body=lib, content_type='application/javascript'))
    else:
        pg.route('https://cdnjs.cloudflare.com/**', lambda r: r.abort())
    a = App(pg)
    pg.goto(APP.as_uri())
    if theme:
        pg.evaluate(f"document.documentElement.setAttribute('data-theme','{theme}')")
    a.settle()
    return a


@pytest.fixture
def app(browser):
    a = make_app(browser)
    yield a
    errs = list(a.errors)
    a.pg.context.close()
    assert errs == [], f'errores de JavaScript/consola: {errs}'
