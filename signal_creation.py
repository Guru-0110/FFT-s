import numpy as np
import matplotlib.pyplot as plt

fs = 500
duration = 1
t = np.linspace(0, duration, fs, endpoint=False)
f1=50
f2 = 120
signal = np.sin(2 * np.pi * f1 * t) + 0.5 * np.sin(2 * np.pi * f2 * t)

# FFT
fft_vals = np.fft.fft(signal)   # consists of complex numbers with magnitude and phase
fft_freqs = np.fft.fftfreq(len(t), 1/fs)     # consists of corresponding frequency values for respective 
# fft_values and this have positive and negative mirror images 


# Take only positive frequencies
half_n = len(t) // 2          # to remove the negative images we split it only to half 
positive_freqs = fft_freqs[:half_n]   # and here we take only the half part that is only the positive part of the frequencies
positive_magnitude = np.abs(fft_vals[:half_n]) / (fs / 2)      # similarly we have the positive half values for the fft_values that is only magnitude part


# Find the dominant frequency
max_index = np.argmax(positive_magnitude)  # provides the index value of the maximum magnitude present in positive_magnitude 
dominant_frequency = positive_freqs[max_index] # takes the frequency value from positive frequency corresponding to the positive maximum magnitude
max_magnitude = positive_magnitude[max_index] # takes the value of the positive magnitude

print(f"Dominant Frequency: {dominant_frequency:.2f} Hz")
print(f"Amplitude at that frequency: {max_magnitude:.2f}")

# Optional: plot it
plt.plot(positive_freqs, positive_magnitude)
plt.title("Magnitude Spectrum")
plt.xlabel("Frequency (Hz)")
plt.ylabel("Amplitude")
plt.grid()
plt.show()
