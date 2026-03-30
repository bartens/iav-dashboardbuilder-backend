"""
low-level math helpers like Weibull PDF/CDF,
mixture PDF/CDF, lognormal conversion
"""
import numpy as np


def linear_to_log_params(mu_lin: float, sigma_lin: float) -> tuple[float, float]:
    if mu_lin <= 0:
        raise ValueError("mu_lin must be > 0.")
    if sigma_lin <= 0:
        raise ValueError("sigma_lin must be > 0.")

    mu_log = np.log(mu_lin**2 / np.sqrt(sigma_lin**2 + mu_lin**2))
    sigma_log = np.sqrt(np.log(1 + (sigma_lin**2) / (mu_lin**2)))
    return float(mu_log), float(sigma_log)


def weibull_pdf(x: np.ndarray, lam: float, k: float) -> np.ndarray:
    if lam <= 0:
        raise ValueError("lam must be > 0.")
    if k <= 0:
        raise ValueError("k must be > 0.")
    x = np.asarray(x, dtype=float)
    return (k / lam) * (x / lam) ** (k - 1) * np.exp(-((x / lam) ** k))


def weibull_cdf(x: np.ndarray, lam: float, k: float) -> np.ndarray:
    if lam <= 0:
        raise ValueError("lam must be > 0.")
    if k <= 0:
        raise ValueError("k must be > 0.")
    x = np.asarray(x, dtype=float)
    return 1.0 - np.exp(-((x / lam) ** k))


def mixture_pdf(x: np.ndarray, ws, lams, ks) -> np.ndarray:
    y = np.zeros_like(np.asarray(x, dtype=float), dtype=float)
    for w, lam, k in zip(ws, lams, ks):
        y += w * weibull_pdf(x, lam, k)
    return y


def mixture_cdf(x: np.ndarray, ws, lams, ks) -> np.ndarray:
    y = np.zeros_like(np.asarray(x, dtype=float), dtype=float)
    for w, lam, k in zip(ws, lams, ks):
        y += w * weibull_cdf(x, lam, k)
    return y