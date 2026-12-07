# -*- coding: utf-8 -*-
"""Bloque 1 · Núcleo numérico de la app (ejecutado en Chromium) frente a numpy/scipy
y frente a la lógica literal de blasting_frecuency.py."""
import json, math
import numpy as np
import pytest
from scipy import signal
import ref_script as ref


def js(core, body, *args):
    # Los argumentos viajan como JSON: el serializador de Playwright convierte todo 0.0 en -0
    return core.evaluate(f'(s)=>{{const a=JSON.parse(s),C=window.C;{body}}}', json.dumps(list(args)))


def cross_js(core, x, sr):
    return js(core, "const r=C.crossings(a[0],a[1]);return {fp:r.fp,ppvmax:r.ppvmax,freq:Array.from(r.freq),ppv:Array.from(r.ppv),pos:r.pos,warn:r.warn,ok:r.ok}", list(map(float, x)), sr)


def four_js(core, x, sr, **o):
    o.setdefault('exact', True); o.setdefault('win', 'rect'); o.setdefault('pad', 1)
    return js(core, "const r=C.fourier(a[0],a[1],a[2]);return {fd:r.fd,kb:r.kb,df:r.df,M:r.M,cen:r.cen,mf:r.mf,peaks:r.peaks,f:Array.from(r.f),mag:Array.from(r.mag)}", list(map(float, x)), sr, o)


# ------------------------------------------------------------------ señales de prueba
def senales():
    rng = np.random.default_rng(12345)
    S = [('ejemplo1', ref.ejemplo(1), 2048), ('ejemplo2', ref.ejemplo(2), 2048)]
    for sr in (500, 1024, 2048, 4096):
        for f in (3.0, 7.3, 25.0, 55.5, 120.0):
            if f >= sr / 4:
                continue
            for ph in (0.0, 0.7, math.pi):
                t = np.arange(int(0.8 * sr)) / sr
                S.append((f'sin_{f}Hz_{sr}_{ph:.1f}', 3 * np.sin(2 * np.pi * f * t + ph) * np.exp(-4 * t), sr))
    for k in range(20):
        n = int(rng.integers(200, 3000))
        S.append((f'ruido_{k}', rng.normal(0, 1, n), 2048))
    base = 2 * np.sin(2 * np.pi * 18 * np.arange(800) / 2048) * np.exp(-5 * np.arange(800) / 2048)
    S.append(('ceros_iniciales', np.r_[np.zeros(37), base[5:]], 2048))
    S.append(('ceros_finales', np.r_[base, np.zeros(50)], 2048))
    S.append(('ceros_inicio_y_negativa', np.r_[np.zeros(10), -base[3:]], 2048))
    clip = np.sign(base) * np.maximum(np.abs(base) - 0.4, 0)
    S.append(('ceros_intermedios', np.r_[0.3, clip[1:]], 2048))
    return S


SENALES = senales()


# ------------------------------------------------------------------ DFT
@pytest.mark.parametrize('n', [1, 2, 3, 5, 7, 8, 12, 17, 64, 100, 127, 820, 1000, 1229, 4096, 4099])
def test_dft_igual_a_numpy(core, n):
    x = np.random.default_rng(n).normal(size=n)
    r = js(core, 'const r=C.dft(a[0]);return [Array.from(r.re),Array.from(r.im)]', list(x))
    X = np.fft.fft(x)
    err = np.max(np.abs(np.array(r[0]) + 1j * np.array(r[1]) - X))
    assert err <= 1e-10 * max(1, np.max(np.abs(X))), err


# ------------------------------------------------------------------ ejemplos
@pytest.mark.parametrize('n', [1, 2])
def test_ejemplos_identicos_al_script(core, n):
    r = js(core, 'const e=C.example(a[0]);return [e.sr,Array.from(e.d)]', n)
    x = ref.ejemplo(n)
    assert r[0] == 2048 and len(r[1]) == len(x) == 820
    assert np.max(np.abs(np.array(r[1]) - x)) < 1e-14


# ------------------------------------------------------------------ réplica exacta de fourier_freq
@pytest.mark.parametrize('nombre,x,sr', SENALES, ids=[s[0] for s in SENALES])
def test_fft_replica_exacta(core, nombre, x, sr):
    r = four_js(core, x, sr, exact=True)
    fd_ref = ref.fourier_freq(x, sr)[0]
    assert r['fd'] == pytest.approx(fd_ref, abs=1e-9)


# ------------------------------------------------------------------ réplica exacta de crossings_freq
@pytest.mark.parametrize('nombre,x,sr', SENALES, ids=[s[0] for s in SENALES])
def test_semiperiodo_replica_exacta(core, nombre, x, sr):
    r = cross_js(core, x, sr)
    try:
        fp, ppvmax, freq, ppv = ref.crossings_freq(x, sr)
    except IndexError:
        assert not r['ok'] and r['warn'], 'el script falla y la app debería avisar'
        return
    assert r['ok']
    assert r['fp'] == pytest.approx(fp, rel=1e-12)
    assert r['ppvmax'] == pytest.approx(ppvmax, rel=1e-12)
    assert np.allclose(r['freq'], freq, rtol=1e-12)
    assert np.allclose(r['ppv'], ppv, rtol=1e-12)


def test_semiperiodo_pico_antes_del_primer_cruce(core):
    x = np.r_[5.0, 4, 3, -1, 1, -1, 1, -0.5, 0.5]
    r = cross_js(core, x, 100)
    fp = ref.crossings_freq(x, 100)[0]          # el script devuelve freq[-1]
    assert r['pos'] == 0 and r['warn'] and r['fp'] == pytest.approx(fp)


def test_semiperiodo_mejorado_pico_en_semiciclo_inicial(core):
    # la señal no empieza en cero y la PPV está antes del primer cruce: cuarto de periodo
    fs, f = 2000, 25
    t = np.arange(600) / fs
    x = 2 * np.cos(2 * np.pi * f * t)          # pico en t=0, primer cruce en T/4
    r = js(core, "const r=C.crossings(a[0],a[1],true);return {fp:r.fp,pj:r.pj,ok:r.ok,warn:r.warn}", list(x), fs)
    assert r['ok'] and r['pj'] == -1 and r['fp'] == pytest.approx(f, rel=0.01) and 'cuarto de periodo' in r['warn']
    e = js(core, "return C.crossings(a[0],a[1]).fp", list(x), fs)
    assert e == pytest.approx(ref.crossings_freq(x, fs)[0])   # la réplica exacta mantiene freq[-1]


def test_semiperiodo_sin_cruce_tras_el_pico(core):
    x = np.r_[-1.0, 1, 2, 3]
    with pytest.raises(IndexError):
        ref.crossings_freq(x, 100)
    r = cross_js(core, x, 100)
    assert not r['ok'] and (r['fp'] is None or math.isnan(r['fp']))
    assert 'fallaría' in r['warn']


def test_semiperiodo_senal_nula_no_rompe(core):
    r = cross_js(core, np.zeros(100), 100)
    assert not r['ok'] and r['warn']


def test_semiperiodo_cero_negativo(core):
    # signbit(-0.0) es True en numpy; la app debe tratarlo igual
    r = js(core, 'const d=[1,0.5,-0,-0.5,-1,-0.4,0.3,0.8,0.2,-0.1];return Array.from(C.crossings(d,100).cr)')
    x = np.array([1, 0.5, -0.0, -0.5, -1, -0.4, 0.3, 0.8, 0.2, -0.1])
    idx = np.where(np.diff(np.signbit(x)))[0]
    assert len(r) == len(idx) and np.allclose(r, [i - x[i] / (x[i + 1] - x[i]) for i in idx])


# ------------------------------------------------------------------ análisis mejorado
@pytest.mark.parametrize('win', ['rect', 'hann'])
@pytest.mark.parametrize('pad', [1, 4, 8])
@pytest.mark.parametrize('f', [7.37, 23.6, 61.1])
def test_fft_mejorada_precision_del_pico(core, win, pad, f):
    sr, n = 1000, 1000
    t = np.arange(n) / sr
    x = np.sin(2 * np.pi * f * t) + 0.2
    r = four_js(core, x, sr, exact=False, win=win, pad=pad)
    df_real = sr / n
    tol = 0.25 * df_real if pad == 1 else 0.06 * df_real
    assert abs(r['fd'] - f) < tol, (r['fd'], f)


@pytest.mark.parametrize('win', ['rect', 'hann'])
@pytest.mark.parametrize('pad', [1, 4])
def test_fft_mejorada_excluye_continua(core, win, pad):
    # señal con offset y sin quitar la media: el lóbulo de 0 Hz no debe tomarse como pico
    t = np.arange(800) / 800
    x = 50 + np.sin(2 * np.pi * 12 * t)
    assert four_js(core, x, 800, exact=True)['fd'] == 0
    assert abs(four_js(core, x, 800, exact=False, win=win, pad=pad)['fd'] - 12) < 0.3


def test_fft_lista_de_picos_coherente(core):
    t = np.arange(4096) / 1024
    x = 3 * np.sin(2 * np.pi * 50 * t) + 1 * np.sin(2 * np.pi * 120 * t)
    r = four_js(core, x, 1024, exact=True)
    p = r['peaks']
    assert p[0]['f'] == pytest.approx(50) and p[1]['f'] == pytest.approx(120)
    assert p[0]['m'] >= p[1]['m'] >= p[2]['m']
    assert r['cen'] == pytest.approx((9 * 50 + 1 * 120) / 10, rel=0.01)


# ------------------------------------------------------------------ filtros
@pytest.mark.parametrize('fc', [2, 20, 200, 800])
@pytest.mark.parametrize('hp', [True, False])
def test_biquad_igual_a_butterworth_scipy(core, fc, hp):
    fs = 2048
    imp = np.zeros(512); imp[0] = 1
    y = np.array(js(core, 'return Array.from(C.biquad(a[0],a[1],a[2],a[3]))', list(imp), fs, fc, hp))
    b, a = signal.butter(2, fc, btype='highpass' if hp else 'lowpass', fs=fs)
    assert np.max(np.abs(y - signal.lfilter(b, a, imp))) < 1e-10


@pytest.mark.parametrize('f,hp,fc,gan', [(20, False, 20, 0.5), (20, True, 20, 0.5), (5, False, 100, 1.0), (200, True, 10, 1.0), (300, False, 30, 0.0)])
def test_filtfilt_ganancia(core, f, hp, fc, gan):
    fs = 2048
    t = np.arange(8 * fs) / fs
    x = np.sin(2 * np.pi * f * t)
    y = np.array(js(core, 'return Array.from(C.filtfilt(a[0],a[1],a[2],a[3]))', list(x), fs, fc, hp))
    mid = slice(2 * fs, 6 * fs)
    assert np.max(np.abs(y[mid])) == pytest.approx(gan, abs=0.01)


def test_filtfilt_fase_cero(core):
    fs = 2048
    t = np.arange(fs) / fs
    x = np.exp(-((t - 0.5) / 0.03) ** 2) * np.cos(2 * np.pi * 30 * (t - 0.5))
    y = np.array(js(core, 'let y=C.filtfilt(a[0],2048,2,true);y=C.filtfilt(y,2048,200,false);return Array.from(y)', list(x)))
    assert abs(int(np.argmax(np.abs(y))) - int(np.argmax(np.abs(x)))) <= 1


# ------------------------------------------------------------------ oscilador (espectro de respuesta)
def sdof_ref(ag, dt, f, xi):
    w = 2 * np.pi * f
    sys = signal.lti([[0, 1], [-w * w, -2 * xi * w]], [[0], [-1]], [[1, 0]], [[0]])
    t = np.arange(len(ag)) * dt
    _, y, _ = signal.lsim(sys, ag, t)
    return w * np.max(np.abs(y))


@pytest.mark.parametrize('f,tol', [(2, 0.02), (10, 0.02), (40, 0.03), (100, 0.05), (200, 0.10)])
def test_sdof_frente_a_lsim(core, f, tol):
    fs = 2048
    rng = np.random.default_rng(3)
    ag = signal.filtfilt(*signal.butter(4, [3, 150], 'bandpass', fs=fs), rng.normal(size=fs))
    ag = np.r_[ag, np.zeros(fs)] * 1000
    r = js(core, 'return C.sdof(a[0],a[1],[a[2]],a[3])[0]', list(ag), 1 / fs, f, 0.05)
    assert r == pytest.approx(sdof_ref(ag, 1 / fs, f, 0.05), rel=tol)


def test_sdof_resonancia_estacionaria(core):
    fs, f, xi, A = 2048, 10, 0.05, 1000.0
    t = np.arange(4 * fs) / fs
    ag = A * np.sin(2 * np.pi * f * t)
    r = js(core, 'return C.sdof(a[0],a[1],[a[2]],a[3])[0]', list(ag), 1 / fs, f, xi)
    assert r == pytest.approx(A / (2 * xi * 2 * np.pi * f), rel=0.02)


# ------------------------------------------------------------------ umbrales de las normas
UNE = [(1, 1.99, None), (1, 2, 20), (1, 14.99, 20), (1, 15, 2 * np.pi * 15 * 0.212), (1, 75, 2 * np.pi * 75 * 0.212), (1, 75.01, 100),
       (2, 2, 9), (2, 40, 2 * np.pi * 40 * 0.095), (2, 100, 45), (3, 10, 4), (3, 30, 2 * np.pi * 30 * 0.042), (3, 80, 20)]
DIN = [(1, 0.99, None), (1, 1, 20), (1, 10, 20), (1, 30, 30), (1, 50, 40), (1, 75, 45), (1, 100, 50), (1, 300, 50),
       (2, 5, 5), (2, 30, 10), (2, 75, 17.5), (2, 150, 20), (3, 5, 3), (3, 30, 5.5), (3, 75, 9), (3, 150, 10)]


@pytest.mark.parametrize('norma,tabla', [('une', UNE), ('din', DIN)])
def test_umbrales(core, norma, tabla):
    for tipo, f, esperado in tabla:
        v = js(core, 'return C.lim(a[0],a[1],a[2])', norma, tipo, f)
        if esperado is None:
            assert v is None or math.isnan(v), (norma, tipo, f, v)
        else:
            assert v == pytest.approx(esperado, rel=1e-9), (norma, tipo, f, v)


def test_umbrales_une_continuos_en_15_y_75hz(core):
    for tipo in (1, 2, 3):
        for f in (15, 75):
            a = js(core, 'return C.lim("une",a[0],a[1])', tipo, f - 1e-6)
            b = js(core, 'return C.lim("une",a[0],a[1])', tipo, f + 1e-6)
            assert a == pytest.approx(b, rel=0.015)   # la norma redondea: 0,212 mm·2π·15 Hz = 19,98 mm/s


# ------------------------------------------------------------------ PPV por bandas
def bandas_js(core, x, sr, n, fcs):
    return js(core, 'const B=C.bandSetup(a[0]);return a[3].map(fc=>{const b=C.bandSig(B,a[1],fc,a[2]);return {ppv:b.ppv,ip:b.ip,frac:b.frac,y:Array.from(b.y)}})', list(x), sr, n, fcs)


def centros(n, fmin=0.2, fmax=1100):
    return [1000 * 2 ** (j / n) for j in range(-150, 60) if fmin <= 1000 * 2 ** (j / n) <= fmax]


@pytest.mark.parametrize('n', [1, 3])
def test_bandas_reconstruyen_la_senal(core, n):
    fs = 2048
    t = np.arange(2 * fs) / fs
    x = np.sin(2 * np.pi * 5 * t) + 0.5 * np.sin(2 * np.pi * 20 * t) + 0.2 * np.sin(2 * np.pi * 80 * t)
    r = bandas_js(core, x, fs, n, centros(n))
    suma = np.sum([b['y'] for b in r], axis=0)
    assert np.max(np.abs(suma - x)) < 1e-6
    assert sum(b['frac'] for b in r) == pytest.approx(1, abs=1e-6)


@pytest.mark.parametrize('n', [1, 3])
def test_banda_ganancia_unidad_y_rechazo(core, n):
    fs = 2048
    t = np.arange(4 * fs) / fs
    x = 3 * np.sin(2 * np.pi * 20 * t)
    dentro, fuera = bandas_js(core, x, fs, n, [20, 80])
    mid = slice(fs, 3 * fs)                          # lejos de los bordes (Gibbs por el corte brusco)
    assert np.max(np.abs(dentro['y'][mid])) == pytest.approx(3, rel=0.01)
    assert np.max(np.abs(fuera['y'][mid])) < 0.03


def test_banda_senal_que_arranca_en_reposo(core):
    # una voladura empieza y acaba en reposo: sin sobreoscilación apreciable en el pico de banda
    fs = 2048
    t = np.arange(2 * fs) / fs
    x = 3 * np.sin(2 * np.pi * 20 * (t - 0.1)) * np.exp(-3 * (t - 0.1)) * (t >= 0.1)
    x = x * np.minimum(1, (t - 0.1).clip(0) / 0.02)
    b = bandas_js(core, x, fs, 1, [20])[0]
    assert b['ppv'] == pytest.approx(np.max(np.abs(x)), rel=0.05)


def test_banda_fase_cero(core):
    fs = 2048
    t = np.arange(fs) / fs
    x = np.exp(-((t - 0.4) / 0.05) ** 2) * np.cos(2 * np.pi * 40 * (t - 0.4))
    b = bandas_js(core, x, fs, 1, [40])[0]
    assert abs(b['ip'] / fs - 0.4) <= 0.5 / 40
