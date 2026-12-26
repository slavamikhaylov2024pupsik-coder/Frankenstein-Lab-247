import numpy as np

def simulate_qna_efficiency():
    base_efficiency = 0.900
    noise_entropy = 0.050
    
    v_gate = np.linspace(0.1, 1.5, 6)
    
    efficiency_data = (base_efficiency - (noise_entropy * np.log1p(v_gate))) * 100
    
    voltage = v_gate
    carrier_density = v_gate * 1e14
    spike_prob = 0.85 + (v_gate * 0.05)
    eff_pct = efficiency_data
    
    return voltage, carrier_density, spike_prob, eff_pct

v, cd, sp, eff = simulate_qna_efficiency()

print(f"{'Voltage_V':<12} {'Carrier_Density_m2':<20} {'Spike_Probability':<18} {'Efficiency_Pct':<15}")
for i in range(len(v)):
    print(f"{v[i]:<12.2f} {cd[i]:<20.2e} {sp[i]:<18.2f} {eff[i]:<15.2f}")

assert np.max(eff) < 95.0, "System violates maximum efficiency constraints"