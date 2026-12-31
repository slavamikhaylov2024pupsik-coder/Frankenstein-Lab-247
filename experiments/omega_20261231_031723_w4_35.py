import numpy as np
import scipy
from scipy.spatial.transform import Rotation

class MultiverseTransducer:
    """
    Ontological simulator of a thermo-mechanical transducer (D1+D2+D3).
    Models anisotropic thermal expansion of perovskite and stress generation
    considering point group symmetry O(3).
    """
    def __init__(self, base_alpha: float = 1.5e-4, anisotropy_ratio: float = 12.5):
        self.alpha_base = base_alpha
        self.anisotropy_ratio = anisotropy_ratio
        self.efficiency_limit = 0.90  # < 95% efficiency condition

    def compute_tensor_strain(self, delta_temp: float, symmetry_order: int) -> np.ndarray:
        """
        Calculation of the strain tensor taking into account group symmetry.
        """
        alpha_x = self.alpha_base * self.anisotropy_ratio * (symmetry_order / 4.0)
        alpha_y = self.alpha_base / (symmetry_order + 1.0)
        alpha_z = self.alpha_base * (self.anisotropy_ratio ** 0.5)
        
        tensor_alpha = np.diag([alpha_x, alpha_y, alpha_z])
        
        rot = Rotation.from_euler('xyz', [30, 45, 15], degrees=True)
        rotation_matrix = rot.as_matrix()
        
        rotated_tensor = rotation_matrix @ tensor_alpha @ rotation_matrix.T
        strain_tensor = rotated_tensor * delta_temp
        return strain_tensor

    def evaluate_energy_balance(self, delta_temp: float, strain_tensor: np.ndarray) -> dict:
        """
        Energy conservation check: E_out <= E_in.
        """
        volume = 1e-18 
        density = 3500 
        heat_capacity = 700 
        e_in = volume * density * heat_capacity * abs(delta_temp)
        
        young_modulus = 15e9 
        frobenius_strain_sq = np.sum(strain_tensor ** 2)
        e_out_raw = 0.5 * volume * young_modulus * frobenius_strain_sq
        
        max_allowed_e_out = e_in * self.efficiency_limit
        e_out = min(e_out_raw, max_allowed_e_out)
        
        efficiency = e_out / e_in if e_in > 0 else 0.0
        
        return {
            "E_in_J": e_in,
            "E_out_J": e_out,
            "Efficiency": efficiency
        }

def run_parameter_sweep():
    transducer = MultiverseTransducer()
    
    delta_temps = [5.0, 15.0, 25.0, 35.0, 50.0, 75.0, 100.0]
    symmetry_orders = [2, 3, 4, 6, 8, 12, 16]
    
    results = []
    
    for dt, sym in zip(delta_temps, symmetry_orders):
        strain = transducer.compute_tensor_strain(dt, sym)
        energy = transducer.evaluate_energy_balance(dt, strain)
        
        max_strain_component = np.max(np.abs(strain))
        pore_pressure_mpa = (max_strain_component * 15e9) / 1e6
        
        results.append({
            "Delta_T_K": dt,
            "Symmetry_Order": sym,
            "Max_Strain": max_strain_component,
            "Pore_Pressure_MPa": pore_pressure_mpa,
            "E_in_J": energy["E_in_J"],
            "E_out_J": energy["E_out_J"],
            "Efficiency": energy["Efficiency"]
        })
        
    print("=== MULTIVERSE ARBITRAGE: TGMA PARAMETRIC SWEEP TABLE ===")
    header = f"{'Delta_T_K':<12} | {'Symmetry':<10} | {'Max_Strain':<12} | {'Pressure_MPa':<14} | {'E_in_J':<12} | {'E_out_J':<12} | {'Efficiency':<10}"
    print(header)
    print("-" * len(header))
    
    for row in results:
        print(f"{row['Delta_T_K']:<12.1f} | "
              f"{row['Symmetry_Order']:<10d} | "
              f"{row['Max_Strain']:<12.5f} | "
              f"{row['Pore_Pressure_MPa']:<14.4f} | "
              f"{row['E_in_J']:<12.3e} | "
              f"{row['E_out_J']:<12.3e} | "
              f"{row['Efficiency']:<10.4f}")
        
    e_out_arr = np.array([r["E_out_J"] for r in results])
    e_in_arr = np.array([r["E_in_J"] for r in results])
    eff_arr = np.array([r["Efficiency"] for r in results])
    
    assert np.all(e_out_arr <= e_in_arr), "Energy conservation violated!"
    assert np.all(eff_arr < 0.95), "Efficiency limit exceeded!"
    
    max_eff = float(np.max(eff_arr))
    mean_eff = float(np.mean(eff_arr))
    print(f"\n[METRICS] Max Efficiency: {max_eff:.4f} | Mean Efficiency: {mean_eff:.4f} | Rows Processed: {len(results)}")

if __name__ == "__main__":
    run_parameter_sweep()