import numpy as np
from brian2 import *
from scipy.optimize import minimize

# Параметры физической модели: E_in = энергия деградации, E_out = энергия регенерации
# Efficiency = E_out / E_in < 0.95
def simulate_stability(degradation_rate):
    efficiency_limit = 0.95
    # Модель баланса: энергия системы E(t) = E0 - degradation_rate*t + E_regen
    # E_regen = degradation_rate * efficiency
    efficiency = 0.85 
    e_out = degradation_rate * efficiency
    return e_out, degradation_rate

def run_simulation():
    rates = np.linspace(0.1, 1.0, 6)
    print("Degradation_Rate | Energy_Out | Stability_Status")
    print("-" * 45)
    
    for r in rates:
        e_out, rate = simulate_stability(r)
        status = "STABLE" if e_out <= r * 0.95 else "CRITICAL"
        print(f"{rate:.2f}             | {e_out:.2f}       | {status}")

# Спайковая нейронная сеть для управления потоком (Brian2 logic)
def neuron_controller():
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-rest) + I)/tau : volt
    I : volt
    rest : volt
    '''
    G = NeuronGroup(10, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    G.v = -70*mV
    G.rest = -70*mV
    # Симуляция управления связностью матрицы через спайки
    mon = SpikeMonitor(G)
    run(50*ms)
    return mon.num_spikes

if __name__ == "__main__":
    run_simulation()
    spikes = neuron_controller()
    print(f"\nSystem Spikes generated for structural reconfiguration: {spikes}")