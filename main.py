from matplotlib import pyplot as plt
import numpy as np

# Вычисление спектра сигнала в децибелах (дБ)
def spectrum(signal, Ts):
    amp = np.fft.fft(signal)
    amp_db = np.fft.fftshift(20 * np.log10(np.abs(amp) / len(signal)))
    freq = np.fft.fftshift(np.fft.fftfreq(len(amp), Ts))
    
    return amp_db, freq

# Повышение частоты дискретизации в L раз
def upsampling(signal, L):
    upsampled_signal = np.zeros(len(signal) * L)
    for i in range(0, len(signal)):
        upsampled_signal[i * L] = signal[i]
        
    return upsampled_signal

# Генерирует ИХ ФНЧ (окно Хемминга)
def LPF(M, fc):
    M = int(M)
    if (M % 2 == 0):
        M += 1
    
    h = np.zeros(M)
    
    for idx, n in enumerate(range(-(M // 2), M // 2 + 1)):
        if n == 0:
            h[idx] = fc * 2
            continue
        
        h[idx] = np.sin(2 * np.pi * fc * n) / (np.pi * n)
        h[idx] *= 0.54 + 0.46 * np.cos(2 * np.pi * n / (M - 1))
        
    return h
    
# Интерполяция: вставка нулей + сглаживающий ФНЧ
def interpolator(signal, L, M, fc):
    upsampled_signal = upsampling(signal, L)
    h = LPF(M, fc)
    interpolated_signal = np.convolve(upsampled_signal, h, mode="same")
    
    return interpolated_signal * L

# Понижение частоты дискретизации в L раз
def decimator(upsampled_signal, L):
    return upsampled_signal[::L]

# Расчет средней абсолютной ошибки (MAE) между сигналами в децибеллах (дБ)
def MAE_calc(decimated_signal, signal):
    return 20 * np.log10(np.mean(np.abs(signal - decimated_signal)))
    
fs = 1000 # Исходная частота дискретизации
Ts = 1/fs # Исходный период дискретизации
f = 250   # Частота синуса (250 Гц)
L = 3     # Коэффициент интерполяции/децимации

fs_new = fs * L # Новая частота дискретизации после интерполяции
Ts_new = 1/fs_new

# Расчет параметров фильтра
fc = (fs / 2) / fs_new
M = 3.3 / (((fs / 2) - f) / fs_new)

# Генерация исходного сигнала и его спектра
t = np.arange(0, 1, Ts)
signal = np.sin(2 * np.pi * f * t)
amp, freq = spectrum(signal, Ts)

# Интерполяция
interpolated_signal = interpolator(signal, L, M, fc)
interpolated_amp, interpolated_freq = spectrum(interpolated_signal, Ts_new)

# Децимация
decimated_signal = decimator(interpolated_signal, L)
decimated_amp, decimated_freq = spectrum(decimated_signal, Ts)

# Визуализация результатов
plt.figure(1)
plt.subplot(2, 1, 1)
plt.plot(signal)
plt.title(f'Исходный сигнал, f: {f}, fs: {fs}')
plt.xlabel("Семпл, n")
plt.ylabel("Амплитуда")
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(freq, amp)
plt.title(f'Спектр исходного сигнала, f: {f}, fs: {fs}')
plt.xlabel("Частота, Гц")
plt.ylabel("Амплитуда, дБ")
plt.grid()

plt.tight_layout()
plt.savefig("images/Signal")

plt.figure(2)
plt.subplot(2, 1, 1)
plt.plot(interpolated_signal)
plt.title(f'Сигнал после интерполяции, f: {f}, fs: {fs_new}')
plt.xlabel("Семпл, n")
plt.ylabel("Амплитуда")
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(interpolated_freq, interpolated_amp)
plt.title(f'Спектр сигнала после интерполяции, f: {f}, fs: {fs_new}')
plt.xlabel("Частота, Гц")
plt.ylabel("Амплитуда, дБ")
plt.grid()

plt.tight_layout()
plt.savefig("images/Interpolated_Signal")

plt.figure(3)
plt.subplot(2, 1, 1)
plt.plot(decimated_signal)
plt.title(f'Сигнал после децимации, f: {f}, fs: {fs}')
plt.xlabel("Семпл, n")
plt.ylabel("Амплитуда")
plt.grid()

plt.subplot(2, 1, 2)
plt.plot(decimated_freq, decimated_amp)
plt.title(f'Спектр сигнала после децимации, f: {f}, fs: {fs}')
plt.xlabel("Частота, Гц")
plt.ylabel("Амплитуда, дБ")
plt.grid()

plt.tight_layout()
plt.savefig("images/Decimated_Signal")

# Анализ ошибки по диапазону частота от 1 Гц до Найквиста
MAE_list = []
for f in range(1, 500):
    signal = np.sin(2 * np.pi * f * t)
    interpolated_signal = interpolator(signal, L, M, fc)
    decimated_signal = decimator(interpolated_signal, L)
    
    MAE_list.append(MAE_calc(decimated_signal, signal))

plt.figure(4)
plt.plot(np.arange(1, 500), MAE_list)
plt.title('Зависимость ошибки MAE от частоты сигнала')
plt.xlabel('Частота, Гц')
plt.ylabel("Средняя абсолютная ошибка, дБ")
plt.grid()

plt.savefig("images/MAE")