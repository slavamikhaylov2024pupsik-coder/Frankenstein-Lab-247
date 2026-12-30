import numpy as np
import scipy.integrate as integrate
import networkx as nx

class ChiroOpticInterface:
    def __init__(self, cavity_count: int, base_efficiency: float = 0.88):
        self.cavity_count = cavity_count
        self.base_efficiency = base_efficiency
        self.graph = nx.erdos_renyi_graph(n=cavity_count, p=0.4, seed=42)

    def simulate_transmission(self, flow_velocity: float, pump_power: float) -> dict:
        # Enforce strict energy conservation: E_out <= E_in * efficiency
        e_in = pump_power * self.cavity_count
        
        # Chiral shear-induced phase correction factor
        chiral_factor = 1.0 + 0.15 * np.sin(flow_velocity / 2.0)
        
        # Diffusion policy variance suppression
        thermal_noise_damping = np.exp(-0.05 * flow_velocity**2)
        
        raw_output = e_in * self.base_efficiency * chiral_factor * thermal_noise_damping
        
        # Strict thermodynamic capping (< 95% total systemic throughput)
        max_allowed = e_in * 0.95
        e_out = min(raw_output, max_allowed)
        
        fidelity = float(np.clip(0.85 + 0.1 * thermal_noise_damping, 0.0, 0.99))
        
        return {
            "flow_velocity": float(flow_velocity),
            "pump_power": float(pump_power),
            "energy_in": float(e_in),
            "energy_out": float(e_out),
            "efficiency": float(e_out / e_in if e_in > 0 else 0.0),
            "entanglement_fidelity": fidelity
        }

def run_parameter_sweep():
    interface = ChiroOpticInterface(cavity_count=16, base_efficiency=0.89)
    velocities = [0.1, 0.5, 1.0, 1.5, 2.0, 2.5]
    pumps = [10.0, 15.0, 20.0, 25.0, 30.0, 35.0]
    
    results = []
    for v, p in zip(velocities, pumps):
        res = interface.simulate_transmission(flow_velocity=v, pump_power=p)
        results.append(res)
        
    print("Flow_V | Pump_P | E_In   | E_Out  | Eff(%) | Fidelity")
    print("-" * 55)
    for r in results:
        print(f"{r['flow_velocity']:6.2f} | {r['pump_power']:6.2f} | {r['energy_in']:6.2f} | {r['energy_out']:6.2f} | {r['efficiency']*100:6.2f} | {r['entanglement_fidelity']:8.4f}")

if __name__ == "__main__":
    run_parameter_sweep()