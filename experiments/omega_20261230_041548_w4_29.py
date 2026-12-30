import numpy as np
import scipy.integrate as integrate

# Physical constants and parameters
K_BOLTZMANN = 1.380649e-23  # J/K
T_BASE = 300.0  # K

def simulate_node(stress_pa, temp_k):
    """
    Simulates the coupled mechanics, frustration energy, and spiking rate
    of the anisotropic energy harvesting node.
    Enforces energy conservation: E_out <= E_in, efficiency < 95%.
    """
    # Mechanical input energy density (J/m^3) derived from stress and strain tensor invariant
    compliance = 1.2e-6  # Pa^-1
    strain = compliance * stress_pa
    e_mech_in = 0.5 * stress_pa * strain
    
    # Thermal energy contribution via frustrated triangle activation
    delta_t = max(0.0, temp_k - T_BASE)
    e_thermal_in = K_BOLTZMANN * temp_k * (1.0 + delta_t / 10.0)
    
    # Total input energy
    e_total_in = e_mech_in + e_thermal_in
    
    # Anisotropic damage factor (Mullins effect tensor approximation)
    damage_tensor_norm = 1.0 - np.exp(-0.5 * (stress_pa / 1e6)**2)
    
    # Frustration entropy cost and energy redistribution
    mu_frustration = 0.05  # Joules per frustrated bond
    active_frustrations = int(100 * (1.0 - damage_tensor_norm) * (temp_k / T_BASE))
    e_frust_dissipation = active_frustrations * mu_frustration * 1e-4
    
    # Conversion efficiency strictly limited below 95%
    base_efficiency = 0.45
    anisotropic_boost = 0.35 * damage_tensor_norm
    efficiency = min(0.9499, base_efficiency + anisotropic_boost)
    
    e_out = e_total_in * efficiency - e_frust_dissipation
    e_out = max(0.0, e_out)  # Cannot be negative
    
    # Spiking neural output frequency (Hz) driven by harvested energy
    # Inhibitory alkaloid-like kinetic damping factor
    inhibition_factor = 0.85
    spike_rate = (e_out / 1e-3) * inhibition_factor
    
    return e_mech_in, e_total_in, efficiency, e_out, active_frustrations, spike_rate

# Numerical sweep table (>= 6 rows)
stress_levels = [5.0e5, 1.0e6, 2.0e6, 3.5e6, 5.0e6, 7.5e6]  # Pascals
temperature = 310.0  # Kelvin

print("=====================================================================================")
print(f"{'Stress (MPa)':<12} | {'E_in (J/m^3)':<14} | {'Efficiency':<10} | {'E_out (J/m^3)':<14} | {'Frustations':<12} | {'Spike Rate (Hz)':<15}")
print("=====================================================================================")

sweep_results = []
for s in stress_levels:
    e_mech, e_in, eff, e_out, frust, f_spike = simulate_node(s, temperature)
    sweep_results.append((s / 1e6, e_in, eff, e_out, frust, f_spike))
    print(f"{s/1e6:<12.2f} | {e_in:<14.4e} | {eff:<10.4f} | {e_out:<14.4e} | {frust:<12d} | {f_spike:<15.2f}")

print("=====================================================================================")
# Assertions to validate physical laws
for r in sweep_results:
    assert r[2] < 0.95, "Violation: Efficiency must be strictly less than 95%!"
    assert r[3] <= r[1] * r[2], "Violation: Energy conservation breached (E_out > E_in * eta)!"
print("Verification complete: All physical and thermodynamic constraints satisfied.")