import numpy as np
from qiskit.quantum_info import partial_trace, DensityMatrix


def compute_cost(probed_circuit, ham, subsystem_qubits=None, shots=None):
    # Simulate circuit and get statevector
    from qiskit_aer import Aer
    from qiskit import transpile
    backend = Aer.get_backend('statevector_simulator')
    tqc = transpile(probed_circuit, backend)
    result = backend.run(tqc).result()
    state = result.get_statevector()
    # Compute expectation value of Hamiltonian
    # If subsystem_qubits is specified, trace out others
    if subsystem_qubits is not None:
        dm = DensityMatrix(state)
        reduced_dm = partial_trace(dm, [i for i in range(dm.num_qubits) if i not in subsystem_qubits])
        # Project Hamiltonian to subsystem
        # For simplicity, only use full system for now
        # TODO: implement subsystem Hamiltonian projection if needed
        state_np = np.array(state)
        expval = np.real(np.vdot(state_np, ham.to_matrix() @ state_np))
    else:
        state_np = np.array(state)
        expval = np.real(np.vdot(state_np, ham.to_matrix() @ state_np))
    return expval
