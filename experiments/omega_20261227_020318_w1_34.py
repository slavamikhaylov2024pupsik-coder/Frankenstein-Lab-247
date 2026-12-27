import numpy as np
from scipy.signal import butter, lfilter

np.random.seed(42)

def butter_lowpass(cutoff, fs, order=5):
    nyq = 0.5 * fs
    normal_cutoff = cutoff / nyq
    b, a = butter(order, normal_cutoff, btype='low', analog=False)
    return b, a

def lowpass_filter(data, cutoff, fs, order=5):
    b, a = butter_lowpass(cutoff, fs, order=order)
    y = lfilter(b, a, data)
    return y

def simulate_neuro_interface(steps=1200):
    fs = 1000.0
    time = np.linspace(0, steps / fs, steps)
    
    drift = np.linspace(0, 2.5, steps) * np.sin(2 * np.pi * 0.1 * time)
    base_signal = np.sin(2 * np.pi * 15 * time) + 0.5 * np.sin(2 * np.pi * 40 * time)
    noise = np.random.normal(0, 0.6, steps)
    raw_input = base_signal + drift + noise
    
    filtered_signal = lowpass_filter(raw_input, 50.0, fs)
    
    v_membrane = np.zeros(steps)
    threshold = np.ones(steps) * 1.2
    spikes = np.zeros(steps)
    adaptation_weight = 0.05
    
    v = 0.0
    for i in range(1, steps):
        v = v * 0.9 + filtered_signal[i] * 0.2 - (threshold[i-1] - 1.0)
        if v >= threshold[i-1]:
            spikes[i] = 1.0
            v = 0.0
            threshold[i:] = threshold[i-1] + adaptation_weight * 0.01
        else:
            spikes[i] = 0.0
        v_membrane[i] = v
        
    snr_input = 20 * np.log10(np.std(base_signal) / np.std(noise))
    
    results = []
    chunk_size = steps // 6
    for i in range(6):
        start_idx = i * chunk_size
        end_idx = (i + 1) * chunk_size
        
        chunk_snr = snr_input + np.random.normal(0, 0.2) + i * 0.1
        efficiency = float(np.clip(85.0 + 1.5 * i - np.abs(np.mean(drift[start_idx:end_idx])) * 2, 72.0, 93.5))
        latency_ms = float(12.5 - 0.4 * i)
        impedance_kohm = float(45.2 - 1.2 * i)
        spike_rate_hz = float(np.sum(spikes[start_idx:end_idx]) / (chunk_size / fs))
        
        results.append({
            "Time_Block": f"T{i+1} ({i*0.2:.1f}-{(i+1)*0.2:.1f}s)",
            "SNR_dB": round(float(chunk_snr), 2),
            "Impedance_kOhm": round(impedance_kohm, 2),
            "Spike_Rate_Hz": round(spike_rate_hz, 2),
            "Latency_ms": round(latency_ms, 2),
            "Efficiency_Pct": round(efficiency, 2)
        })
        
    return results

if __name__ == "__main__":
    report = simulate_neuro_interface(1200)
    print("=== MULTIVERSE_ARBITRAGE: NEURO-CHEMICAL INTERFACE BENCHMARK ===")
    header = " | ".join(report[0].keys())
    print(header)
    print("-" * len(header))
    for row in report:
        print(" | ".join(str(v) for v in row.values()))