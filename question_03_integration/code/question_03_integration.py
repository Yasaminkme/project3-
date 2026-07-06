"""
Question 03 - Numerical Integration

This script solves question 3 of Project 3.
It calculates the integral of f(x)=exp(x^2) on [0,1] using composite
trapezoidal rule, composite Simpson rule, and Gauss-Legendre quadrature.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import mpmath as mp
from matplotlib import pyplot as plt
from numpy.polynomial.legendre import leggauss

CURRENT_DIR = Path(__file__).resolve().parent
QUESTION_DIR = CURRENT_DIR.parent
OUTPUT_DIR = QUESTION_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def f(x):
    """The function defined in the question: f(x) = exp(x^2)."""
    return np.exp(x**2)


def trapezoidal_rule(func, a: float, b: float, n: int) -> float:
    """Composite trapezoidal rule."""
    xs = np.linspace(a, b, n + 1)
    ys = func(xs)
    h = (b - a) / n
    return float(h * (0.5 * ys[0] + ys[1:-1].sum() + 0.5 * ys[-1]))


def simpson_rule(func, a: float, b: float, n: int) -> float:
    """Composite Simpson rule. n must be even."""
    if n % 2 != 0:
        raise ValueError("n must be even for Simpson's rule.")
    xs = np.linspace(a, b, n + 1)
    ys = func(xs)
    h = (b - a) / n
    return float((h / 3) * (ys[0] + ys[-1] + 4 * ys[1:-1:2].sum() + 2 * ys[2:-1:2].sum()))


def gaussian_quadrature(func, a: float, b: float, n_points: int) -> float:
    """Gauss-Legendre quadrature on [a,b]."""
    nodes, weights = leggauss(n_points)
    transformed_nodes = (b - a) / 2 * nodes + (a + b) / 2
    transformed_weights = (b - a) / 2 * weights
    return float(np.sum(transformed_weights * func(transformed_nodes)))


def plot_absolute_errors(results: dict[str, float], reference: float) -> Path:
    """Draw absolute error chart for the three numerical methods."""
    labels = list(results.keys())
    errors = [abs(value - reference) for value in results.values()]

    output_path = OUTPUT_DIR / "q3_integration_absolute_error.png"
    plt.figure(figsize=(8.5, 5.2))
    plt.bar(labels, errors)
    plt.ylabel("Absolute error")
    plt.title("Question 3 - Absolute Error of Numerical Integration Methods")
    plt.xticks(rotation=15)
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def main() -> None:
    a, b = 0.0, 1.0
    n_intervals = 100
    n_gauss_points = 10

    trap_result = trapezoidal_rule(f, a, b, n_intervals)
    simpson_result = simpson_rule(f, a, b, n_intervals)
    gauss_result = gaussian_quadrature(f, a, b, n_gauss_points)

    mp.mp.dps = 50
    reference = float(mp.quad(lambda t: mp.e ** (t**2), [a, b]))

    results = {
        f"Trapezoidal n={n_intervals}": trap_result,
        f"Simpson n={n_intervals}": simpson_result,
        f"Gaussian n={n_gauss_points}": gauss_result,
    }
    plot_path = plot_absolute_errors(results, reference)

    lines = []
    lines.append("Question 3 - Numerical integration of f(x)=exp(x^2) on [0,1]")
    lines.append(f"Reference value = {reference:.15f}")
    lines.append("")
    for method, value in results.items():
        lines.append(f"{method}: {value:.15f}")
        lines.append(f"Absolute error: {abs(value - reference):.15e}")
        lines.append("")
    lines.append(f"Error chart saved to: {plot_path}")

    output_file = OUTPUT_DIR / "q3_output_results.txt"
    output_file.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
