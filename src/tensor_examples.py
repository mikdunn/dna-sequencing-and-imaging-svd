"""
Tensor operations demo, inspired by 'Tensorcodes.m'.

- n-mode multiplication (mode product)
- Unfoldings
- Tucker (HOSVD) and CP decompositions
- Gaussian example with 3 groups

Outputs: saves factor plots to ../outputs.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import tensorly as tl
from tensorly.decomposition import parafac, tucker
from tensorly.tenalg import mode_dot
from pathlib import Path

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def demo_basic():
    # n-mode multiplication
    X = np.random.randn(2, 3, 4)
    A = np.random.randn(3, 2)
    Y = mode_dot(X, A, mode=1)  # multiply along mode-1

    # Unfoldings
    X2 = np.random.randn(2, 2, 2)
    X1_unf = tl.unfold(X2, mode=0)
    X2_unf = tl.unfold(X2, mode=1)
    X3_unf = tl.unfold(X2, mode=2)

    # Tucker (HOSVD)
    T = tucker(X2, ranks=[2, 2, 2])
    core = T[0]
    factors = T[1]

    # Plot factor norms
    plt.figure(figsize=(6, 3))
    norms = [np.linalg.norm(f, ord='fro') for f in factors]
    plt.bar([1, 2, 3], norms)
    plt.title('Tucker factor Frobenius norms')
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'tensor_tucker_factor_norms.png', dpi=200)
    plt.close()


def demo_gaussian_example():
    # Gaussian example similar to the MATLAB code
    x = np.linspace(-1, 1, 100)
    from scipy.stats import norm
    y = norm.pdf(x, 0, 0.5)
    A1 = np.tile(y, (100, 1))
    A2 = A1.copy(); A2[:, 50:] += 0.1
    A3 = A1.copy(); A3[:, 50:] -= 0.1

    X = np.zeros((90, 100, 100))
    rng = np.random.default_rng(0)
    for i in range(30):
        X[i, :, :] = A1 + rng.normal(0, 0.1, (100, 100))
        X[i+30, :, :] = A2 + rng.normal(0, 0.1, (100, 100))
        X[i+60, :, :] = A3 + rng.normal(0, 0.1, (100, 100))

    # CP decomposition (rank-1 for demo)
    cp = parafac(X, rank=1, init='svd')
    plt.figure()
    plt.plot(cp.factors[0])
    plt.title('CP factor (mode-0)')
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'tensor_cp_factor_mode0.png', dpi=200)
    plt.close()

    # Tucker decomposition
    tk = tucker(X, ranks=[5, 20, 20], init='svd')
    plt.figure()
    plt.plot(tk.factors[0][:, 0])
    plt.title('Tucker first factor (mode-0, comp 1)')
    plt.tight_layout()
    plt.savefig(OUT_DIR / 'tensor_tucker_factor_mode0.png', dpi=200)
    plt.close()


def main():
    tl.set_backend('numpy')
    demo_basic()
    demo_gaussian_example()
    print('Saved tensor demo figures in ../outputs')


if __name__ == '__main__':
    main()
