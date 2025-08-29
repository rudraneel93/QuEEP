from scipy.optimize import minimize
from probe_circuit import apply_probe
from cost_function import compute_cost

def optimize_probe(psi_circuit, probe_ops, subsystem_qubits, shots, probe_config=None):
    def cost_fn(theta):
        # Expect Hamiltonian H to be passed via probe_config for modularity
        H = probe_config.get('hamiltonian') if probe_config and 'hamiltonian' in probe_config else None
        full_circuit, probe, witness = apply_probe(psi_circuit, theta, subsystem_qubits, probe_config=probe_config)
        return compute_cost(full_circuit, H, subsystem_qubits, shots)
    initial_theta = [0.0] * len(subsystem_qubits)
    result = minimize(cost_fn, x0=initial_theta, method='L-BFGS-B')
    optimal_theta = result.x
    cost_value = result.fun
    # Return witness info from optimal probe
    _, _, witness = apply_probe(psi_circuit, optimal_theta, subsystem_qubits, probe_config=probe_config)
    return optimal_theta, cost_value, witness
