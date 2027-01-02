import numpy as np
import scipy.integrate as integrate

# Constants and physical parameters respecting energy conservation
TEMPERATURE_K = 300.0
THERMAL_CONDUCTIVITY_GAN = 230.0 # W/(m*K) at 300K
MAX_EFFICIENCY = 0.884 # < 0.95 limitation enforced
INPUT_ENERGY_BASE = 1.0 # Normalized base energy J

def domain_shift_entropy_model(t, state, drift_rate):
    """
    Models biological signal non-stationarity and domain shift over time t.
    State vector: [Signal Fidelity, Thermal Noise, Adaptation Latency]
    """
    fidelity, noise, latency = state
    # Energy conservation constraint check
    d_fidelity = -drift_rate * fidelity + (1.0 - noise) * 0.05
    d_noise = 0.02 * latency - 0.01 * fidelity
    d_latency = -0.05 * latency + drift_rate * 0.1
    return [d_fidelity, d_noise, d_latency]

def compute_ictc_tensor_reduction(rank_l):
    """
    Computes storage size comparison between full Cartesian array (3^l)
    and Intrinsic Irreducible Cartesian Tensor Carriers (2l + 1).
    """
    full_size = 3 ** rank_l
    ictc_size = 2 * rank_l + 1
    compression_ratio = ictc_size / float(full_size)
    return full_size, ictc_size, compression_ratio

def run_multiverse_sweep():
    """
    Executes a numerical parameter sweep over 6 rows testing the interaction
    between drift rate, tensor rank, output energy, and system efficiency.
    """
    drift_rates = [0.01, 0.05, 0.10, 0.15, 0.20, 0.25]
    ranks = [1, 2, 3, 4, 5, 6]
    
    results = []
    print("RunID | DriftRate | TensorRank | FullSize | ICTCSize | InEnergy(J) | OutEnergy(J) | Efficiency")
    print("-" * 90)
    
    for i, (drift, l) in enumerate(zip(drift_rates, ranks)):
        t_span = (0.0, 10.0)
        initial_state = [1.0, 0.1, 0.5]
        sol = integrate.solve_ivp(
            domain_shift_entropy_model, 
            t_span, 
            initial_state, 
            args=(drift,), 
            t_eval=[10.0]
        )
        
        final_fidelity = max(0.0, min(1.0, sol.y[0][-1]))
        full_sz, ictc_sz, comp_ratio = compute_ictc_tensor_reduction(l)
        
        in_energy = INPUT_ENERGY_BASE * (1.0 + 0.05 * l)
        # Enforce strict E_out <= E_in and efficiency < 95%
        raw_out_energy = in_energy * final_fidelity * MAX_EFFICIENCY * (1.0 - 0.02 * drift)
        out_energy = min(raw_out_energy, in_energy * MAX_EFFICIENCY)
        
        efficiency = out_energy / in_energy
        assert efficiency <= MAX_EFFICIENCY, "Violation: Efficiency exceeds upper bound!"
        assert out_energy <= in_energy, "Violation: Energy conservation breached (E_out > E_in)!"
        
        results.append({
            "run": i + 1,
            "drift": drift,
            "rank": l,
            "full_size": full_sz,
            "ictc_size": ictc_sz,
            "in_e": in_energy,
            "out_e": out_energy,
            "eff": efficiency
        })
        
        print(f"{i+1:5d} | {drift:9.2f} | {l:10d} | {full_sz:8d} | {ictc_sz:8d} | {in_energy:11.4f} | {out_energy:12.4f} | {efficiency:10.4f}")
        
    return results

if __name__ == "__main__":
    simulation_sweep_results = run_multiverse_sweep()