import numpy as np
from state_preparation import prepare_state
from probe_circuit import apply_probe
from cost_function import compute_cost
from optimizer import optimize_probe
from experiments import get_tfim_hamiltonian

# Set up TFIM Hamiltonian for main run
n_qubits = 4
h_field = 1.0  # You can vary this value
H = get_tfim_hamiltonian(n_qubits, h_field)
probe_ops = []  # Placeholder, not used in optimize_probe
subsystem_qubits = list(range(n_qubits))

def queeep_run(H, probe_ops, subsystem_qubits, shots=1024):
    psi = prepare_state(n_qubits=n_qubits, H=H)
    probe_config = {
        'entangling': 'cz',
        'nonlocal_gates': [('cz', 0, 3), ('swap', 1, 2)],
        'custom_gates': [('ry', 2, np.pi/4), ('crz', 0, 1, np.pi/2)],
        'hamiltonian': H
    }
    optimal_theta, cost_value, witness = optimize_probe(
        psi, probe_ops, subsystem_qubits, shots, probe_config=probe_config
    )
    print(f"Signature (C*): {cost_value}")
    print(f"Witness circuit gate counts: {witness['summary']}")
    print(f"Witness circuit gate sequence: {witness['gate_sequence']}")

    # Visualization: cost function landscape (1D scan)
    import matplotlib.pyplot as plt
    scan_range = np.linspace(0, 2*np.pi, 50)
    costs = []
    for val in scan_range:
        theta = np.array(optimal_theta)
        theta[0] = val
        full_circuit, probe, witness = apply_probe(psi, theta, subsystem_qubits, probe_config=probe_config)
        c = compute_cost(full_circuit, H, subsystem_qubits, shots)
        costs.append(c)
    plt.plot(scan_range, costs)
    plt.xlabel('Probe parameter θ₀')
    plt.ylabel('Cost function C(θ)')
    plt.title('QuEEP Cost Landscape (θ₀ scan)')
    plt.show()

    # Visualize witness circuit structure (draw circuit)
    full_circuit, probe, witness = apply_probe(psi, optimal_theta, subsystem_qubits, probe_config=probe_config)
    print("Witness circuit structure:")
    print(probe.draw('text'))
    plt.figure()
    probe.draw('mpl')
    plt.title('Witness Probe Circuit')
    plt.show()

    # Tune probe parameters interactively (example: scan θ₁)
    scan_range2 = np.linspace(0, 2*np.pi, 50)
    costs2 = []
    for val in scan_range2:
        theta = np.array(optimal_theta)
        if len(theta) > 1:
            theta[1] = val
        full_circuit, _, _ = apply_probe(psi, theta, subsystem_qubits, probe_config=probe_config)
        c = compute_cost(full_circuit, H, subsystem_qubits, shots)
        costs2.append(c)
    plt.plot(scan_range2, costs2)
    plt.xlabel('Probe parameter θ₁')
    plt.ylabel('Cost function C(θ)')
    plt.title('QuEEP Cost Landscape (θ₁ scan)')
    plt.show()

if __name__ == "__main__":
    queeep_run(H, probe_ops, subsystem_qubits)
