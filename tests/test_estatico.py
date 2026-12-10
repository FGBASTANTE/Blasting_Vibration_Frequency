# -*- coding: utf-8 -*-
"""Bloque 4 · Comprobaciones estáticas del fichero HTML."""
import re, subprocess, tempfile
from conftest import HTML

SCRIPTS = re.findall(r'<script>(.*?)</script>', HTML, flags=re.S)


def test_sintaxis_javascript():
    for i, s in enumerate(SCRIPTS):
        with tempfile.NamedTemporaryFile('w', suffix='.js', delete=False) as f:
            f.write(s)
        r = subprocess.run(['node', '--check', f.name], capture_output=True, text=True)
        assert r.returncode == 0, f'script {i}: {r.stderr}'


def test_estructura_basica():
    assert HTML.startswith('<!DOCTYPE html>')
    assert '<html lang="es">' in HTML
    assert re.search(r'<meta name="viewport" content="width=device-width', HTML)
    m = re.search(r'<meta name="claude:search" content="([^"]*)"', HTML)
    assert m and len(m.group(1)) < 600


def test_solo_recursos_externos_permitidos():
    # recursos que carga la página (scripts, hojas de estilo, fuentes); los enlaces <a href> pueden ir a cualquier sitio
    sin_enlaces = re.sub(r'<a\s[^>]*>', '', HTML)
    urls = re.findall(r'(?:src|href)\s*=\s*["\'](https?://[^"\']+)', sin_enlaces) + re.findall(r"s\.src='(https?://[^']+)'", HTML)
    permitidos = ('https://fonts.googleapis.com', 'https://cdnjs.cloudflare.com/')
    malos = [u for u in urls if not u.startswith(permitidos)]
    assert malos == [], malos
    assert 'jspdf/2.5.1/jspdf.umd.min.js' in HTML


def test_sin_restos_de_depuracion():
    js = '\n'.join(SCRIPTS)
    assert 'console.log' not in js and 'debugger' not in js
    assert not re.search(r'\balert\(|\bconfirm\(|\bprompt\(|window\.print', js)
