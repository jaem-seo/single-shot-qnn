import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 0) Basic 1- and 2-qubit gates
# ============================================================
I2 = np.eye(2, dtype=complex)
X2 = np.array([[0, 1], [1, 0]], dtype=complex)
Y2 = np.array([[0, -1j], [1j, 0]], dtype=complex)

def RX(theta): return np.cos(theta/2)*I2 - 1j*np.sin(theta/2)*X2
def RY(theta): return np.cos(theta/2)*I2 - 1j*np.sin(theta/2)*Y2
H2 = (1/np.sqrt(2))*np.array([[1,1],[1,-1]], dtype=complex)

CNOT_01 = np.array([[1,0,0,0],
                    [0,1,0,0],
                    [0,0,0,1],
                    [0,0,1,0]], dtype=complex)

def apply_1q_state(state4, gate2, qubit):
    """Apply 1-qubit gate to 2-qubit statevector (dim=4). qubit=0 (MSB) or 1 (LSB)."""
    psi = state4.reshape(2,2)
    if qubit == 0:
        psi = gate2 @ psi
    else:
        psi = psi @ gate2.T
    return psi.reshape(4)

def p11_from_state(state4):
    amp = state4[3]
    return float(np.real(np.conjugate(amp)*amp))

# ============================================================
# 1) Frozen 2-qubit QNN: build A(x,theta) and true p(x)
# ============================================================
def build_A_unitary_for_x(x, params, L, encode_scale=(1.0, 1.7)):
    """Build 4x4 unitary A(x, params) by applying circuit to basis states."""
    U = np.zeros((4,4), dtype=complex)
    for col in range(4):
        state = np.zeros(4, complex); state[col] = 1.0
        # encoding
        state = apply_1q_state(state, RX(encode_scale[0]*x), 0)
        state = apply_1q_state(state, RX(encode_scale[1]*x), 1)
        # L layers
        for k in range(L):
            a0,b0,a1,b1 = params[4*k:4*k+4]
            state = apply_1q_state(state, RY(a0), 0); state = apply_1q_state(state, RX(b0), 0)
            state = apply_1q_state(state, RY(a1), 1); state = apply_1q_state(state, RX(b1), 1)
            state = CNOT_01 @ state
        U[:, col] = state
    return U

def true_p11(x, params, L, encode_scale=(1.0,1.7)):
    A = build_A_unitary_for_x(x, params, L, encode_scale=encode_scale)
    psi0 = np.zeros(4, complex); psi0[0] = 1.0
    psi = A @ psi0
    return p11_from_state(psi)

# ============================================================
# 2) MC inference: Bernoulli sampling of "good" event |11>
# ============================================================
def mc_estimate_p11(p_true, shots, rng):
    k = rng.binomial(shots, np.clip(p_true, 0, 1))
    return k / shots

# ============================================================
# 3) Canonical QAE (noise-free) via explicit QPE on Grover iterate Q
#    Efficient statevector simulation using "eval-matrix" representation
# ============================================================
def qft_matrix(m):
    M = 2**m
    omega = np.exp(2j*np.pi / M)
    F = np.zeros((M,M), dtype=complex)
    for j in range(M):
        for k in range(M):
            F[j,k] = omega**(j*k) / np.sqrt(M)
    return F

def hadamard_power(m):
    U = np.array([[1]], dtype=complex)
    for _ in range(m):
        U = np.kron(U, H2)
    return U

def build_grover_Q(A):
    """
    For good state |11>:
      S_chi = diag(1,1,1,-1)
      S0    = diag(-1,1,1,1)   (phase flip on |00>)
      Q = -A S0 A† S_chi
    """
    S_chi = np.diag([1,1,1,-1]).astype(complex)
    S0    = np.diag([-1,1,1,1]).astype(complex)
    return -A @ S0 @ A.conj().T @ S_chi

def qae_canonical_single_shot_p11(x, params, L, m_eval, rng, encode_scale=(1.0,1.7)):
    """
    One run of canonical QAE:
      |0>^m |00> --H^m-- A -- controlled-Q^{2^{m-1-k}} -- QFT† -- measure eval -> y
      a_hat = sin^2(pi * min(y/2^m, 1-y/2^m))
    Returns: a_hat (single-shot)
    """
    M = 2**m_eval

    A = build_A_unitary_for_x(x, params, L, encode_scale=encode_scale)
    Q = build_grover_Q(A)

    # state as matrix shape (M, 4): row = eval basis |y>, row-vector = system amplitudes
    state = np.zeros((M,4), dtype=complex)
    state[0,0] = 1.0  # |0..0>_eval |00>_sys

    # H on eval
    Hm = hadamard_power(m_eval)
    state = Hm @ state

    # Apply A on system to every row
    state = (A @ state.T).T

    # Controlled powers (MSB-first): control qubit k controls power 2^(m-1-k)
    for k in range(m_eval):
        power = 2**(m_eval - 1 - k)
        Qp = np.linalg.matrix_power(Q, power)
        mask = 1 << (m_eval - 1 - k)  # which bit of y corresponds to control qubit k
        for y in range(M):
            if (y & mask) != 0:
                state[y,:] = Qp @ state[y,:]

    # inverse QFT on eval
    F_inv = qft_matrix(m_eval).conj().T
    state = F_inv @ state

    # Measure eval (marginalize system)
    probs = np.sum(np.abs(state)**2, axis=1).real
    probs /= probs.sum()

    y = rng.choice(np.arange(M), p=probs)

    phi_hat = y / M
    phi_hat = min(phi_hat, 1.0 - phi_hat)
    a_hat = np.sin(np.pi * phi_hat)**2
    return float(a_hat)

# ============================================================
# 4) Experiment: Fig 2a-style scaling (mean±std over random inputs)
# ============================================================
def run_resource_advantage_demo(
    seed=42,
    L=3,
    n_inputs=10,
    encode_scale=(1.0, 1.7),
    Ns=(1,3,7,15,31,63,127,255,511,1023),
):
    rng = np.random.default_rng(seed)

    # Frozen QNN parameters
    params = rng.uniform(-np.pi, np.pi, size=4*L)

    # Random inputs
    xs = rng.uniform(0.0, 2*np.pi, size=n_inputs)

    # True values
    p_true = np.array([true_p11(x, params, L, encode_scale=encode_scale) for x in xs])

    # Results containers
    mc_mean, mc_std = [], []
    ae_mean, ae_std = [], []
    mcs, aes = [], []

    # Use independent RNG streams for MC and AE for reproducibility
    rng_mc = np.random.default_rng(seed + 10_000)
    rng_ae = np.random.default_rng(seed + 20_000)

    for N in Ns:
        # MC: shots = N
        p_hat_mc = np.array([mc_estimate_p11(p, N, rng_mc) for p in p_true])
        err_mc = np.abs(p_hat_mc - p_true)

        # AE: query budget N = 2^m - 1  -> m = log2(N+1)
        # (Ns is chosen as 2^m - 1 so m is integer)
        m_eval = int(np.round(np.log2(N + 1)))
        assert (2**m_eval - 1) == N, "Ns must be of form 2^m - 1 for canonical AE in this demo."

        p_hat_ae = np.array([
            qae_canonical_single_shot_p11(x, params, L, m_eval, rng_ae, encode_scale=encode_scale)
            for x in xs
        ])
        err_ae = np.abs(p_hat_ae - p_true)

        mc_mean.append(err_mc.mean()); mc_std.append(err_mc.std(ddof=1))
        ae_mean.append(err_ae.mean()); ae_std.append(err_ae.std(ddof=1))
        mcs.append(p_hat_mc); aes.append(p_hat_ae)

    mc_mean, mc_std = np.array(mc_mean), np.array(mc_std)
    ae_mean, ae_std = np.array(ae_mean), np.array(ae_std)
    mcs, aes = np.array(mcs), np.array(aes)

    # Plot Fig 2a-like: mean ± std over inputs
    Ns = np.array(Ns, dtype=float)
    plt.figure(figsize=(3.5, 3))
    plt.errorbar(Ns, mc_mean, yerr=mc_std, marker='o', linestyle='-', label="N-shot MC-QNN")
    plt.errorbar(Ns, ae_mean, yerr=ae_std, marker='o', linestyle='-', label="1-shot AE-QNN (N-gate)")

    # Reference scalings (anchored to the first point of each curve)
    # MC ~ c / sqrt(N), AE ~ c' / N
    ref_mc = 2*mc_mean[0] * np.sqrt(Ns[0]/Ns)
    ref_ae = 0.5*ae_mean[0] * (Ns[0]/Ns)
    plt.plot(Ns, ref_mc, linestyle='--', linewidth=1)#, label=r"ref: $1/\sqrt{N}$")
    plt.plot(Ns, ref_ae, linestyle='--', linewidth=1)#, label=r"ref: $1/N$")

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Resource budget N")
    plt.ylabel("Mean absolute error")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

    qubits_mc = 2*Ns
    qubits_ae = (2 + np.array([int(np.round(np.log2(N + 1))) for N in Ns]))

    plt.figure(figsize=(3.5, 3))
    plt.errorbar(qubits_mc, mc_mean, yerr=mc_std, marker='o', linestyle='-', label="N-shot MC-QNN")
    plt.errorbar(qubits_ae, ae_mean, yerr=ae_std, marker='o', linestyle='-', label="1-shot AE-QNN (N-gate)")

    # Reference scalings (anchored to the first point of each curve)
    # MC ~ c / sqrt(N), AE ~ c' / N
    ref_mc = 2*mc_mean[0] * np.sqrt(qubits_mc[0]/qubits_mc)
    ref_ae = 0.3*ae_mean[0] * 1 / 2**(qubits_ae-2)
    plt.plot(qubits_mc, ref_mc, linestyle='--', linewidth=1)#, label=r"ref: $1/\sqrt{N}$")
    plt.plot(qubits_ae[:-1], ref_ae[:-1], linestyle='--', linewidth=1)#, label=r"ref: $1/N$")

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"Qubit budget $N_{qubit}$")
    plt.ylabel("Mean absolute error")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

    # Optional: Fig 2b-like trace for a single input
    idx = 0
    
    plt.figure(figsize=(3.5, 3))
    plt.plot(Ns, mcs[:,idx], marker='o', linestyle='-', label="N-shot MC-QNN")
    plt.plot(Ns, aes[:,idx], marker='o', linestyle='-', label="1-shot AE-QNN (N-gate)")
    plt.axhline(p_true[idx], linestyle='--', color='k', linewidth=1, label="True y")

    ms = []
    for N in Ns.astype(int):
        m_eval = int(np.round(np.log2(N+1)))
        ms.append(m_eval)
        
    rug_halfwidth = 0.1   # in log10 decade units (converted below)
    max_rugs = 128         # cap number of rugs per N to keep plot readable

    for N, m_eval in zip(Ns.astype(int), ms):
        M = 2**m_eval
        # grid values reachable after symmetry fix: k=0..M/2
        ks = np.arange(0, M//2 + 1)
        grid = np.sin(np.pi * ks / M)**2  # p-grid in [0,1]

        # downsample if too many rugs (for large m)
        if len(grid) > max_rugs:
            idx = np.linspace(0, len(grid)-1, max_rugs).astype(int)
            grid = grid[idx]

        # make a constant-width segment in log-x space (looks nicer on log scale)
        x_center = float(N)
        # convert halfwidth specified in log10 units to multiplicative factor
        factor = 10**rug_halfwidth
        x_left, x_right = x_center / factor, x_center * factor

        for iy, y in enumerate(grid):
            plt.hlines(y, x_left, x_right, alpha=0.5, linewidth=1, color='r')

    plt.xscale("log")
    plt.xlabel("Resource budget N")
    plt.ylabel("Estimated y")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()

    return {
        "params": params,
        "xs": xs,
        "p_true": p_true,
        "Ns": Ns,
        "mc_mean": mc_mean, "mc_std": mc_std,
        "ae_mean": ae_mean, "ae_std": ae_std,
        "mcs": mcs, "aes": aes,
    }

if __name__ == "__main__":
    out = run_resource_advantage_demo(
        seed=42,
        L=3,
        n_inputs=10,
        Ns=(1,3,7,15,31,63,127,255,511,1023),
    )