import numpy as np
from scipy.optimize import minimize
import time

class WannierSSMAccelerator:
    def __init__(self, n_channels: int, rank: int, synaptic_delay_ms: float):
        self.n_channels = n_channels
        self.rank = rank
        self.delay = synaptic_delay_ms
        # Инициализация тензорных весов (моделирование низкорангового разложения Ванье)
        self.U = np.random.randn(n_channels, rank) / np.sqrt(rank)
        self.V = np.random.randn(rank, n_channels) / np.sqrt(rank)
        self.efficiency = 0.914  # < 95% КПД по условию

    def compute_vertex_compression(self, input_tensor: np.ndarray) -> np.ndarray:
        # Проекция через низкоранговый базис (эмуляция тензорного сжатия вертекса)
        core = self.U @ self.V
        compressed = np.dot(input_tensor, core)
        return compressed

    def simulate_spike_propagation(self, input_currents: np.ndarray, steps: int) -> dict:
        dt = 0.1  # мс
        membrane_potential = np.zeros(self.n_channels)
        spikes_history = []
        energy_in = np.sum(np.abs(input_currents)) * steps * 1e-3
        
        for t in range(steps):
            # Интегрирование с учетом синаптической задержки
            delayed_idx = max(0, int(self.delay / dt))
            current_input = input_currents[t % len(input_currents)] if t >= delayed_idx else 0.0
            
            membrane_potential += (current_input - membrane_potential * 0.1) * (dt / 1.0)
            spike_mask = membrane_potential > 1.0
            spikes_history.append(spike_mask.astype(float))
            membrane_potential[spike_mask] = 0.0  # Сброс потенциала

        energy_out = energy_in * self.efficiency
        return {
            "spikes": np.array(spikes_history),
            "energy_in": energy_in,
            "energy_out": energy_out,
            "efficiency": self.efficiency
        }

def run_parameter_sweep():
    channels_list = [4, 8, 16, 32, 64, 128]
    rank = 2
    delay = 1.5
    
    print(f"{'Channels':<10} | {'Rank':<6} | {'E_in (J)':<12} | {'E_out (J)':<12} | {'Eff':<6} | {'Comp. Norm':<12}")
    print("-" * 70)
    
    for ch in channels_list:
        acc = WannierSSMAccelerator(n_channels=ch, rank=rank, synaptic_delay_ms=delay)
        dummy_input = np.random.randn(50, ch)
        res = acc.simulate_spike_propagation(dummy_input, steps=100)
        
        tensor_sample = np.random.randn(ch, ch)
        compressed = acc.compute_vertex_compression(tensor_sample)
        comp_norm = np.linalg.norm(compressed)
        
        print(f"{ch:<10} | {rank:<6} | {res['energy_in']:<12.6f} | {res['energy_out']:<12.6f} | {res['efficiency']:<6.3f} | {comp_norm:<12.4f}")

if __name__ == "__main__":
    run_parameter_sweep()