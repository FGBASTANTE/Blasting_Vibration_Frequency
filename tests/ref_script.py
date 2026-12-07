# -*- coding: utf-8 -*-
"""Referencia: lógica de cálculo de blasting_frecuency.py copiada literalmente,
sin las órdenes de dibujo (matplotlib), para comparar con la app."""
import numpy as np


def fourier_freq(data, sampling_rate):
    data = np.asarray(data, dtype=float)
    ppvmax = np.max(abs(data))
    fft_data = np.fft.fft(data)
    n_data = len(fft_data)
    freqs = np.fft.fftfreq(n_data) * sampling_rate
    magnitud = np.abs(fft_data)
    sort_magnitud_index = np.argsort(magnitud)[::-1]
    magnitud_sort = magnitud[sort_magnitud_index]
    freq_sort = freqs[sort_magnitud_index]
    freq_sort = freq_sort[freq_sort >= 0]
    dominant_freq = freq_sort[0]
    return dominant_freq, ppvmax, freq_sort, magnitud_sort


def crossings_freq(data, sampling_rate):
    data = np.asarray(data, dtype=float)
    if data[0] == 0:
        data = np.trim_zeros(data)
        if data[0] > 0:
            data = np.insert(data, 0, -0.00000001)
        elif data[0] < 0:
            data = np.insert(data, 0, 0.000000001)
    ppv_max = np.max(abs(data))
    ppv_ind = np.argmax(abs(data))
    index = np.where(np.diff(np.signbit(data)))[0]
    ppv = np.zeros(shape=index.shape)
    for i in range(len(index) - 1):
        start = index[i]
        end = index[i + 1]
        ppv[i] = np.max(abs(data[start:end]))
    crossings = [i - data[i] / (data[i + 1] - data[i]) for i in index]
    dist = crossings - ppv_ind
    pos = np.array(np.where(dist > 0))[0][0]
    freq = sampling_rate / (np.diff(crossings) * 2)
    principal_freq = freq[pos - 1]
    return principal_freq, ppv_max, freq, ppv


def ejemplo(n):
    sampling_rate = 2048
    ts = 1.0 / sampling_rate
    if n == 1:
        time = np.arange(0, 4 / 10, ts)
        return (0.75 * np.sin(2 * np.pi * 10. * time)) * np.exp(-8 * time)
    time = np.arange(0, 2 / 10, ts)
    data1 = 0.75 * np.sin(2 * np.pi * 10. * time) * np.exp(-8 * time)
    time = np.arange(2 / 10, 2 / 10 + 6 / 30, ts)
    data2 = 0.5 * np.sin(2 * np.pi * 30. * time) * np.exp(-8 * time)
    return np.concatenate((data1, data2))
